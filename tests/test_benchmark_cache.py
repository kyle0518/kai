"""Hardware/workload cache tests: standard library and CPU only."""
from copy import deepcopy
import json
import multiprocessing
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from training import benchmark_cache as bc


NOW = 1_700_000_000.0


class Clock:
    def __init__(self, value=NOW):
        self.value = value

    def __call__(self):
        return self.value


@pytest.fixture
def context():
    return {
        'hardware': {
            'gpu_name': 'Fixture GPU', 'architecture': 'fixture_arch',
            'total_memory_bytes': 24_000_000_000, 'selected_gpus': [0],
            'topology': {'kind': 'single', 'links': []},
            'driver_version': 'fixture-driver', 'cuda_version': 'fixture-cuda',
        },
        'software': {
            'python_version': '3.12', 'pytorch': 'fixture-torch',
            'transformers': 'fixture-transformers', 'triton': 'fixture-triton',
            'kernel_versions': {'gdn': 'fixture-gdn', 'attention': 'fixture-attn', 'ce': 'fixture-ce'},
            'execution_version': 'sha256:fixture-execution',
        },
        'model': {'revision_or_digest': 'sha256:fixture-model', 'config_digest': 'sha256:fixture-config'},
        'workload': {
            'stage': 'sft', 'model_options': {'mtp': False, 'ple': False}, 'precision': 'bf16',
            'tf32': False, 'optimizer': 'adamw', 'parallel_mode': 'single', 'rank_count': 1,
            'sharding': 'none', 'gradient_accumulation': 2, 'microbatch': {'batch_size': 2, 'length': 128},
            'length_summary': {'max': 128, 'mean': 96},
            'supervision_summary': {'ratio': 0.75, 'count': 144},
            'packing': False, 'token_budget': None,
            'data_distribution': {'kind': 'fixed_length_synthetic', 'seed': 371},
        },
        'execution': {'ce_backend': 'chunked', 'ce_chunk': 128, 'gdn_path': 'fixture-gdn-kernel',
                      'attention_path': 'sdpa'},
        'method': {'kind': 'fixed_length_synthetic', 'warmup_steps': 1, 'samples': 3},
    }


@pytest.fixture
def measurement():
    return dict(status='passed', measured_at=NOW, step_seconds=[0.2, 0.3, 0.4],
                effective_tokens=240, supervised_tokens=180,
                measured_peak_bytes=[8_000_000_000], peak_estimated_bytes=[7_000_000_000],
                peak_method='torch.cuda.max_memory_allocated + benchmark harness reset')


@pytest.fixture
def cache(tmp_path):
    return bc.BenchmarkCache(tmp_path / 'cache', ttl_seconds=3600, clock=Clock())


def test_stable_key_order_and_full_context_differences(cache, context):
    reordered = json.loads(json.dumps(context, sort_keys=True))
    assert bc.make_key(context) == bc.make_key(reordered)
    # Every required leaf change must invalidate, including nested summaries.
    paths = [path.split('.') for path in bc.REQUIRED_FIELDS]
    for parts in paths:
        changed = deepcopy(context)
        target = changed
        for part in parts[:-1]:
            target = target[part]
        key = parts[-1]
        old = target[key]
        if type(old) is bool:
            target[key] = not old
        elif type(old) is int:
            target[key] = old + 1
        elif isinstance(old, str):
            target[key] = old + '-changed'
        elif isinstance(old, list):
            target[key] = [*old, 1]
        elif isinstance(old, dict):
            target[key]['fixture_digest'] = 'changed'
        elif old is None:
            target[key] = 128
        else:
            raise AssertionError((parts, old))
        assert bc.make_key(changed) != bc.make_key(context), parts


def test_free_vram_is_not_hardware_identity(cache, context):
    context['hardware']['free_memory_bytes'] = 1
    key = bc.make_key(context)
    other = deepcopy(context)
    other['hardware']['free_memory_bytes'] = 2
    assert key == bc.make_key(other)


def test_missing_fields_raise_and_cannot_be_stored(cache, context, measurement):
    for path in bc.REQUIRED_FIELDS:
        changed = deepcopy(context)
        target = changed
        parts = path.split('.')
        for part in parts[:-1]:
            target = target[part]
        del target[parts[-1]]
        with pytest.raises(ValueError, match='missing required'):
            bc.make_key(changed)
    assert not cache.store_context({}, measurement).status == 'stored'


def test_private_fields_and_local_model_paths_rejected(context):
    for field in ('password', 'raw_text', 'raw_tokens', 'data_path', 'user_data', 'api_key'):
        changed = deepcopy(context)
        changed[field] = 'secret'
        with pytest.raises(ValueError, match='private field'):
            bc.make_key(changed)
    context['model']['revision_or_digest'] = '/home/user/model'
    with pytest.raises(ValueError, match='local path'):
        bc.make_key(context)


def test_cold_then_hit_after_reopening(cache, tmp_path, context, measurement):
    key = bc.make_key(context)
    assert cache.lookup(key).status == 'miss'
    assert cache.store(key, measurement).status == 'stored'
    reopened = bc.BenchmarkCache(cache.directory, ttl_seconds=3600, clock=Clock())
    found = reopened.lookup(key)
    assert found.hit and found.measurement['supervised_tokens_per_second'] == pytest.approx(600)
    assert list(cache.directory.iterdir()) == [cache.path_for(key)]


@pytest.mark.parametrize('age,expected', [(3599.999, 'hit'), (3600, 'expired'), (3600.001, 'expired')])
def test_ttl_boundary(cache, context, measurement, age, expected):
    key = bc.make_key(context)
    cache.store(key, measurement)
    assert cache.lookup(key, NOW + age).status == expected


@pytest.mark.parametrize('status', ['oom', 'host_oom', 'timeout', 'nonfinite', 'unsupported', 'skipped', 'failed'])
def test_unsuccessful_trials_not_written(cache, context, measurement, status):
    bad = dict(measurement, status=status)
    key = bc.make_key(context)
    assert cache.store(key, bad).status == 'skipped'
    assert cache.lookup(key).status == 'miss'


@pytest.mark.parametrize('field,value', [
    ('effective_tokens', -1), ('supervised_tokens', -1), ('effective_tokens', float('nan')),
    ('step_seconds', [0.1, float('inf')]), ('step_seconds', [-0.1]),
    ('measured_peak_bytes', [-1]), ('peak_estimated_bytes', [float('nan')]),
    ('measured_at', float('nan')), ('supervised_tokens', 99999),
])
def test_invalid_measurements_never_hit(cache, context, measurement, field, value):
    key = bc.make_key(context)
    bad = dict(measurement, **{field: value})
    assert cache.store(key, bad).status == 'skipped'
    assert not cache.lookup(key).hit


@pytest.mark.parametrize('missing', ['measured_at', 'step_seconds', 'effective_tokens', 'supervised_tokens',
                                     'measured_peak_bytes', 'peak_estimated_bytes', 'peak_method'])
def test_missing_measurement_fields_miss(cache, context, measurement, missing):
    key = bc.make_key(context)
    measurement.pop(missing)
    cache.store(key, measurement)
    assert cache.lookup(key).status == 'miss'


def test_corrupt_and_truncated_json(cache, context, measurement):
    key = bc.make_key(context)
    path = cache.path_for(key)
    for content in ('{', '[]', 'null'):
        path.write_text(content)
        assert cache.lookup(key).status == 'corrupt'
    path.write_bytes(b'\xff')
    assert cache.lookup(key).status == 'corrupt'


def test_wrong_version_and_mismatched_key(cache, context, measurement):
    key = bc.make_key(context)
    cache.store(key, measurement)
    path = cache.path_for(key)
    record = json.loads(path.read_text())
    record['schema_version'] = 999
    path.write_text(json.dumps(record))
    assert cache.lookup(key).status == 'version_mismatch'
    record['schema_version'] = bc.SCHEMA_VERSION
    record['key'] = '0' * 64
    path.write_text(json.dumps(record))
    assert cache.lookup(key).status == 'corrupt'


def test_interrupted_replace_keeps_old_record_and_cleans_temp(cache, context, measurement):
    key = bc.make_key(context)
    cache.store(key, measurement)
    before = cache.path_for(key).read_bytes()
    with patch.object(bc.os, 'replace', side_effect=OSError('simulated crash')):
        assert cache.store(key, dict(measurement, measured_at=NOW + 1)).status == 'io_error'
    assert cache.path_for(key).read_bytes() == before
    assert list(cache.directory.iterdir()) == [cache.path_for(key)]
    assert cache.lookup(key).hit


@pytest.mark.parametrize('operation', ['replace', 'fsync'])
def test_disk_full_and_readonly_are_nonfatal(cache, context, measurement, operation):
    key = bc.make_key(context)
    error = PermissionError('read only') if operation == 'replace' else OSError(28, 'disk full')
    with patch.object(bc.os, operation, side_effect=error):
        assert cache.store(key, measurement).status == 'io_error'
    assert cache.lookup(key).status == 'miss'
    assert not list(cache.directory.glob('*.tmp'))


def test_two_writers_and_reader_leave_complete_json(tmp_path, context, measurement):
    directory = tmp_path / 'race'
    directory.mkdir()
    stop = multiprocessing.Event()
    observations = multiprocessing.Queue()

    def writer(number):
        cache = bc.BenchmarkCache(directory)
        key = bc.make_key(context)
        for index in range(20):
            result = cache.store(key, dict(measurement, step_seconds=[0.2, 0.3, 0.4],
                                           supervised_tokens=180 + number))
            assert result.status == 'stored', result

    def reader():
        key = bc.make_key(context)
        cache = bc.BenchmarkCache(directory, clock=Clock())
        statuses = set()
        while not stop.is_set():
            statuses.add(cache.lookup(key).status)
        observations.put(statuses)

    # Real processes race on one file; no training or CUDA work is involved.
    readers = [multiprocessing.Process(target=reader) for _ in range(1)]
    processes = [multiprocessing.Process(target=writer, args=(number,)) for number in range(2)]
    for process in readers + processes:
        process.start()
    for process in processes:
        process.join(20)
        assert process.exitcode == 0
    stop.set()
    for process in readers:
        process.join(20)
        assert process.exitcode == 0
    assert observations.get(timeout=5) <= {'miss', 'hit'}
    key = bc.make_key(context)
    result = bc.BenchmarkCache(directory, clock=Clock()).lookup(key)
    assert result.hit
    assert list(directory.iterdir()) == [directory / f'{key}.json']


def test_prune_expiry_capacity_and_ownership(cache, context, measurement, tmp_path):
    cache.directory.mkdir(parents=True, exist_ok=True)
    key = bc.make_key(context)
    cache.store(key, measurement)
    cache.store(bc.make_key(dict(context, workload=dict(context['workload'], stage='cpt'))),
                dict(measurement, measured_at=NOW - 7200))
    unrelated = cache.directory / 'user.json'
    unrelated.write_text('do not delete')
    foreign_temp = cache.directory / '.other.tmp'
    foreign_temp.write_text('do not delete')
    result = cache.prune()
    assert result.expired == 1 and result.remaining == 1
    assert unrelated.exists() and foreign_temp.exists()
    small = bc.BenchmarkCache(cache.directory, ttl_seconds=None, max_entries=0, max_bytes=1, clock=Clock())
    assert small.prune().remaining == 0
    assert unrelated.exists() and foreign_temp.exists()


def test_stale_owned_temp_removed_but_fresh_kept(cache):
    old = cache.directory / '.benchmark-cache-abcd.tmp'
    new = cache.directory / '.benchmark-cache-efgh.tmp'
    old.write_text('partial')
    new.write_text('active')
    os.utime(old, (NOW - 90000, NOW - 90000))
    os.utime(new, (NOW, NOW))
    result = cache.prune()
    assert result.removed == 1 and not old.exists() and new.exists()


def test_worker_counters_hit_force_and_one_changed_candidate(cache, context, measurement):
    counts = {'worker': 0}

    def worker():
        counts['worker'] += 1
        return measurement

    def eligibility(_context, measurement):
        return bc.check_eligibility(context, hardware_matches=True, free_memory_bytes=[10_000_000_000],
                                    safety_margin_bytes=1_000_000_000, kernels_available=True,
                                    compatibility_checks_passed=True, measurement=measurement)

    first = cache.measure(context, worker, eligibility=eligibility)
    reopened = bc.BenchmarkCache(cache.directory, ttl_seconds=3600, clock=Clock())
    second = reopened.measure(context, worker, eligibility=eligibility)
    forced = reopened.measure(context, worker, eligibility=eligibility, force=True)
    changed = deepcopy(context)
    changed['execution']['ce_chunk'] = 256
    reopened.measure(changed, worker, eligibility=eligibility)
    assert [first['status'], second['status'], forced['status']] == ['measured', 'hit', 'remeasured']
    assert counts['worker'] == 3
    assert second['source'] == 'cache' and forced['source'] == 'worker'


def test_hit_blocked_without_current_checks_and_on_oom_or_kernel_loss(cache, context, measurement):
    cache.store(bc.make_key(context), measurement)

    def worker():
        pytest.fail('blocked hit must not invoke worker')

    blocked = cache.measure(context, worker)
    assert blocked['status'] == 'blocked' and blocked['cache_status'] == 'hit'
    for free, kernels in [(1, True), (10_000_000_000, False), (10_000_000_000, None)]:
        def eligibility(_context, found, free=free, kernels=kernels):
            return bc.check_eligibility(context, hardware_matches=True, free_memory_bytes=[free],
                                        safety_margin_bytes=1_000_000_000, kernels_available=kernels,
                                        compatibility_checks_passed=True, measurement=found)
        assert cache.measure(context, worker, eligibility=eligibility)['status'] == 'blocked'
    assert bc.check_eligibility(context, hardware_matches=True, free_memory_bytes=[10_000_000_000],
                                safety_margin_bytes=1_000_000_000, kernels_available=True,
                                compatibility_checks_passed=None, measurement=measurement)['eligible'] is False


def test_worker_failures_not_cached_and_retried(cache, context, measurement):
    calls = []

    def worker():
        calls.append(1)
        return dict(status='oom', error='fixture OOM')

    for _ in range(2):
        assert cache.measure(context, worker)['status'] == 'oom'
    assert len(calls) == 2 and cache.lookup(bc.make_key(context)).status == 'miss'
    assert cache.measure(context, lambda: measurement)['status'] == 'measured'


def test_peak_card_count_must_match_context(cache, context, measurement):
    measurement['measured_peak_bytes'] = [8_000_000_000, 9_000_000_000]
    measurement['peak_estimated_bytes'] = [7_000_000_000, 8_000_000_000]
    assert cache.store(bc.make_key(context), measurement).status == 'skipped'
    assert cache.lookup(bc.make_key(context)).status == 'miss'


def test_expired_still_runs_new_trial(cache, context, measurement):
    calls = []

    def worker():
        calls.append(1)
        return dict(measurement, measured_at=cache.clock.value)

    cache.measure(context, worker)
    cache.clock.value = NOW + 3600
    result = cache.measure(context, worker)
    assert result['status'] == 'measured' and len(calls) == 2
    cache.measure(context, worker, eligibility=lambda *_:
                  bc.check_eligibility(context, hardware_matches=True, free_memory_bytes=[10_000_000_000],
                                       safety_margin_bytes=1_000_000_000, kernels_available=True,
                                       compatibility_checks_passed=True, measurement=measurement))
    assert cache.lookup(bc.make_key(context)).hit


def test_negative_and_unknown_context_values_rejected(context):
    for path, value in [('hardware.total_memory_bytes', -1), ('workload.gradient_accumulation', -2),
                        ('workload.microbatch', 0), ('execution.gdn_path', 'unknown')]:
        changed = deepcopy(context)
        target = changed
        parts = path.split('.')
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = value
        with pytest.raises(ValueError):
            bc.make_key(changed)
