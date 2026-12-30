"""Offline integration checks for packed execution, timing and strict resume."""
import io
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from training import benchmark_cache, data_cache_compat, execution, plan_training, update_stream, verify
from training.planning import hardware
from training.planning import workload as trial_workload


def test_even_timing_cache_and_live_benchmark_use_the_same_median():
    from time import time

    measured = benchmark_cache.validate_measurement(dict(
        status='passed', measured_at=time(), step_seconds=[.8, 1.2], supervised_tokens=100,
        effective_tokens=120, measured_peak_bytes=[11], peak_estimated_bytes=[10], peak_method='cuda'))
    assert measured['median_step_seconds'] == 1
    assert measured['supervised_tokens_per_second'] == 100


def test_prepared_trial_retains_global_work_and_supervision_across_world_sizes():
    from training.train import token_count

    args = NS(max_length=24, stage='sft', token_budget=20, packing='bfd', seed=3)
    prepared = ([12, 9, 18, 7, 3, 14, 9, 7], [4, 1, 15, 4, 1, 9, 7, 3])
    shapes = []
    for world in [1, 2]:
        spec = trial_workload.workload(args, world=world, accumulation=4 // world,
                                       microbatches=4 // world, prepared=prepared)
        shapes.append(sorted(tuple(row) for shard in spec['ranks'] for batch in shard for row in batch))
        actual = 0
        for rank in range(world):
            rows, fallback, _ = trial_workload.materialize(spec, rank, 31)
            actual += sum(token_count(batch) for batch in rows)
            if None in rows:
                assert fallback is not None
        assert actual == spec['supervised_tokens']
        assert spec['effective_tokens'] > actual
    assert shapes[0] == shapes[1]


def test_plan_challenges_auto_kernel_and_only_selects_a_measured_path():
    args = NS(goal='throughput', model='tiny', architecture='dense', optimizer='adafactor', max_length=16,
              batch_size=1, stage='cpt', packing='bfd', token_budget=32, gradient_accumulation=2)
    card = plan_training.GPU(0, 'test', 1000, 2000, True)
    layout = plan_training.Layout('single', (card,), (NS(required=10, margin=10),),
                                  linear_ce=dict(backend='standard'))
    def worker(_layout, _visible, *, payload):
        backend = payload.get('varlen_attention') or 'native'
        return dict(status='passed', tokens_per_second=100 if backend == 'native' else 120,
                    varlen={'attention': dict(backend=backend), 'gdn': dict(backend='segmented')})
    with patch('training.plan_benchmark.worker_command', side_effect=worker):
        _, comparison = plan_training.compare_layouts(args, layout, [layout], dict(config={}, parameters=8), 1)
    assert len(comparison['runs']) == 2
    assert comparison['runs'][1]['selected']
    assert comparison['runs'][1]['varlen']['attention']['backend'] == 'segmented'


def test_rank_consensus_preserves_explicit_native():
    group = NS(all_finite=lambda *_: False)
    assert execution._decision('auto', [(True, 'ok')], group, None)['backend'] == 'segmented'
    with pytest.raises(RuntimeError, match='another rank'):
        execution._decision('native', [(True, 'ok')], group, None)


def test_disabled_stream_does_not_create_queue_or_collective():
    group = NS(rank=1, size=2)
    args = NS(batch_size=1, max_length=16)
    with (patch.object(update_stream, 'Prefetcher', side_effect=AssertionError),
          patch.object(update_stream, 'StepProfiler', side_effect=AssertionError),
          update_stream.profiling(args, group) as profiler):
        assert profiler is None
        stream = update_stream.updates([(0, [0]), (1, [2, 1, 0])], ['a', 'b', 'c'],
                                       args=args, epoch=0, start=1, plan=None, group=group, device=None)
        assert [(i, read()) for i, _, read in stream] == [(1, ([['b'], []], 'c'))]


def test_packed_checkpoint_source_changes_are_atomic():
    c = data_cache_compat
    sources = {**c.INTEGRATED_EXECUTION, **{k: v for k, v in c.ENGINE_SPLIT.items() if k != 'rl.py'}}
    sources['execution.py'] = c.COMPILE_EXECUTION['execution.py'][1]
    sources['varlen_gdn.py'] = c.PACKED_CONV_PROBE['varlen_gdn.py'][1]
    sources.update({name: pair[1] for name, pair in c.LENGTH_BUCKETS.items()})
    signature = dict(stage='sft', batching={'seed': 42}, data='fixed',
                     packed_execution=dict(full_attention='segmented-sdpa', gated_delta_net='segmented-stock-forward'),
                     source_sha256=sources)
    previous = dict(signature, source_sha256={**sources, **{k: v[0] for k, v in c.LENGTH_BUCKETS.items()},
                                               'execution.py': c.INTEGRATED_EXECUTION['execution.py'],
                                               'varlen_gdn.py': c.INTEGRATED_EXECUTION['varlen_gdn.py']})
    assert c.pre_cpt_tokens_match(previous, signature)
    assert not c.pre_cpt_tokens_match(previous, dict(signature, data='changed'))
    native = dict(signature['packed_execution'], gated_delta_net='native-varlen')
    assert not c.pre_cpt_tokens_match(previous, dict(signature, packed_execution=native))
    assert c.pre_cpt_tokens_match(dict(previous, packed_execution=native), dict(signature, packed_execution=native))
    assert not c.pre_cpt_tokens_match(previous, dict(signature, source_sha256={**sources, 'varlen_gdn.py': 'unknown'}))
    old = dict(signature, source_sha256={**c.PRE_EXECUTION, **{k: v[0] for k, v in c.SCALABLE_PACKING.items()}})
    assert c.pre_cpt_tokens_match(old, signature)
    recorded = dict(old, validation={'config': {'padding_free': True}},
                    source_sha256={**old['source_sha256'], 'train.py': c.TRAINER_SIGNATURE_INTEGRATION[0]})
    current = dict(signature, validation=recorded['validation'])
    assert c.pre_cpt_tokens_match(recorded, current)
    assert not c.pre_cpt_tokens_match(recorded, dict(current, validation={'config': {'padding_free': False}}))
    assert not c.pre_cpt_tokens_match(dict(old, data='changed'), signature)
    for name in sources:
        assert not c.pre_cpt_tokens_match(old, dict(signature, source_sha256={**sources, name: 'unknown'}))
    assert not c.pre_cpt_tokens_match(old, dict(signature, packed_execution={
        **signature['packed_execution'], 'gated_delta_net': 'native-varlen'}))
    root = Path(__file__).resolve().parents[1]
    from training.prepare_sft import file_hash
    for name, expected in sources.items():
        path = root / ('kai_model' if name.startswith('varlen') else 'training') / name
        if name in c.NWAY_MP:
            assert expected == c.NWAY_MP[name][0]
            expected = c.NWAY_MP[name][1]
        if name in c.FSDP_POLICIES:
            assert expected == c.FSDP_POLICIES[name][0]
            expected = c.FSDP_POLICIES[name][1]
        if name in c.LASTKV_OFF:
            assert expected == c.LASTKV_OFF[name][0]
            expected = c.LASTKV_OFF[name][1]
        if name in c.CPT_EXECUTION:
            assert expected == c.CPT_EXECUTION[name][0]
            expected = c.CPT_EXECUTION[name][1]
        if name in c.CHECKPOINT_CONSISTENCY:
            assert expected == c.CHECKPOINT_CONSISTENCY[name][0]
            expected = c.CHECKPOINT_CONSISTENCY[name][1]
        if name in c.PHYSICAL_PADDED_BFD:
            assert expected == c.PHYSICAL_PADDED_BFD[name][0]
            expected = c.PHYSICAL_PADDED_BFD[name][1]
        if name in c.LIGER_WORKSPACE:
            assert expected == c.LIGER_WORKSPACE[name][0]
            expected = c.LIGER_WORKSPACE[name][1]
        for changes in (c.PLAN_PREFETCH_DEFAULTS, c.INDEPENDENT_OFFLOAD, c.SHARED_CE, c.LASTKV_COMPILE_SEAM,
                        c.LIGER_OPS_COVERAGE, c.PACKING_RUNTIME, c.HYBRID_CE, c.PACKED_PROJECTION_BATCH, c.CHECKPOINT_STORAGE):
            if name in changes:
                assert expected == changes[name][0]
                expected = changes[name][1]
        assert file_hash(path) == expected


def timed(times, **kwargs):
    row = dict(status='passed', gradients=[.1, -.2], first_loss=4., first_grad_norm=3.,
               tokens_per_second=100/median(times), effective_tokens_per_second=120/median(times),
               measured_peak_bytes=[1000], supervised_tokens=100, effective_tokens=120, step_seconds=times)
    return {**row, **kwargs}


def test_ablation_needs_parity_low_noise_and_persistent_gain():
    base = timed([1.]*5)
    for candidate, expected in [
        (timed([.8]*5), 'FASTER'), (timed([.98, .7, 1., 1., .7]), 'SIMILAR'),
        (timed([.7, .8, 1., 1., 1.2]), 'NOISY'), (timed([1.3]*5), 'SLOWER'),
        (timed([.8]*5, gradients=[.2, .1]), 'MISMATCH'),
        (timed([.8]*5, supervised_tokens=99), 'MISMATCH'),
        (timed([.8, .8, .8, 1.1, 1.1]), 'INCONCLUSIVE')]:
        assert verify.compare(base, candidate, 'off')['verdict'] == expected


def test_budget_keeps_completed_rows_and_skips_late_launches():
    fake = NS(cuda=NS(device_count=lambda: 1, mem_get_info=lambda _: (12, 16),
                      get_device_name=lambda _: 'test'),
              __version__='test', version=NS(cuda='test'))
    now = [0.]
    def worker(*_args, **kwargs):
        assert kwargs['payload']['end_by'] == 10
        now[0] += 4.
        return timed([1.] * 5)
    args = NS(device='cuda', model='mock', revision=None, stage='cpt', started=0., budget_seconds=10,
              parallelism='single', nproc=None, mixed_precision='off', max_length=32, data=None, examples=4,
              token_budget=None, repeats=5, chunk_size=16, optimizer='adafactor', fused=False, timeout=60)
    budget = dict(single=(5, 2), config=dict(max_position_embeddings=128))
    with (patch.object(verify, 'perf_counter', side_effect=lambda: now[0]),
          patch.object(hardware, 'model_budget', return_value=(None, budget)),
          patch('training.plan_benchmark.worker_command', side_effect=worker) as timed_run,
          redirect_stdout(io.StringIO())):
        report = verify.run(args, fake)
    assert timed_run.call_count == 2 and report['ok']
    assert report['runs'][2]['status'] == 'skipped'


def test_ablation_confirms_only_when_the_reverse_pair_wins():
    fake = NS(cuda=NS(device_count=lambda: 1, mem_get_info=lambda _: (12, 16),
                      get_device_name=lambda _: 'test'),
              __version__='test', version=NS(cuda='test'))
    args = NS(device='cuda', model='mock', revision=None, stage='cpt', started=0., budget_seconds=60,
              parallelism='single', nproc=None, mixed_precision='off', max_length=32, data=None, examples=4,
              token_budget=None, repeats=5, chunk_size=16, optimizer='adafactor', fused=False, timeout=60)
    budget = dict(single=(5, 2), config=dict(max_position_embeddings=128))
    for second, verdict in [(.8, 'CONFIRMED'), (1.01, 'INCONCLUSIVE')]:
        cases = [timed([1.]*5), timed([.8]*5), timed([.8]*5), timed([.8]*5, varlen={}),
                 dict(status='fallback', error='no native'), timed([second]*5), timed([1.]*5)]
        with (patch.object(verify, 'perf_counter', return_value=0.),
              patch.object(hardware, 'model_budget', return_value=(None, budget)),
              patch('training.plan_benchmark.worker_command', side_effect=cases) as worker,
              redirect_stdout(io.StringIO())):
            report = verify.run(args, fake)
        assert report['ok']
        assert report['runs'][1]['comparison']['verdict'] == verdict
        assert worker.call_args_list[4].kwargs['payload']['probe_kind'] == 'gdn'
        assert worker.call_args_list[5].kwargs['payload'] == worker.call_args_list[1].kwargs['payload']
        assert worker.call_args_list[6].kwargs['payload'] == worker.call_args_list[0].kwargs['payload']


def test_live_single_gpu_trial_cache_round_trip_and_memory_recheck(tmp_path):
    from training.planning import cache as trial_cache

    gpu = NS(name='test', major=8, minor=0, total_memory=4 << 30, uuid='stable')
    fake = NS(cuda=NS(get_device_properties=lambda _: gpu), version=NS(cuda='13'), __version__='test')
    spec = verify.spec_for([[0, 10, 9], [1, 7, 5]], 1, False, 16, False)
    payload = dict(model='test', config={}, mode='single', optimizer='adafactor', stage='sft',
                   mixed_precision='bf16', tf32=False, workload=spec, microbatches=1, batch_size=2,
                   selected_gpus=[0], benchmark_cache=str(tmp_path), free_bytes=[3 << 30],
                   estimated_bytes=[1 << 30])
    hardware = dict(attention_backend='sdpa')
    with (patch.object(Path, 'read_text', return_value='NVIDIA test driver'),
          patch.object(trial_cache, 'version', return_value='test'),
          patch.object(trial_cache, 'source_digest', return_value='tested')):
        handle, _, status = trial_cache.lookup(fake, payload, hardware, 1, 2)
        assert status == 'miss'
        assert trial_cache.save(handle, payload, [.5, .7], [1 << 30]) == 'stored'
        assert trial_cache.lookup(fake, payload, hardware, 1, 2)[2] == 'hit'
        payload['free_bytes'] = [1 << 30]
        assert trial_cache.lookup(fake, payload, hardware, 1, 2)[2] == 'ineligible'


def test_prefetch_cpt_tail_uses_only_one_reader():
    import threading

    reads = []
    class Records:
        def __getitem__(self, index):
            reads.append(threading.get_ident())
            return index

    group = NS(rank=1, size=2, all_finite=lambda flag, device: flag)
    args = NS(batch_size=1, max_length=16, prefetch_depth=1, prefetch_mib=4)
    stream = update_stream.updates([(0, [2, 1, 0])], Records(), args=args, epoch=0,
                                   start=0, plan=None, group=group, device=None)
    assert [read() for _, _, read in stream] == [([[1], []], 2)]
    assert len(reads) == 2 and len(set(reads)) == 1


def test_prefetched_cached_split_has_a_dedicated_read_only_connection(tmp_path):
    import sqlite3
    from contextlib import closing
    from training import data_cache as cache

    with closing(sqlite3.connect(tmp_path / 'test.sqlite3')) as db:
        db.execute('CREATE TABLE metadata (key TEXT, stats TEXT)')
        db.execute("INSERT INTO metadata VALUES ('k','s')")
        db.execute('CREATE TABLE train (id INTEGER PRIMARY KEY,prompt BLOB,target BLOB,answer TEXT,crc INTEGER)')
        tokens = cache._packed([1]), cache._packed([2]), ''
        db.execute('INSERT INTO train VALUES (0,?,?,?,?)', (*tokens, cache._checksum(*tokens)))
        db.commit()
        split = cache.CachedSplit(db, 'train', (1, 1, 2), 'sft')
        args = NS(batch_size=1, max_length=16, prefetch_depth=1, prefetch_mib=4)
        stream = update_stream.updates([(0, [0])], split, args=args, epoch=0,
                                       start=0, plan=None, group=None, device=None)
        assert [read() for _, _, read in stream] == [([split[0]], None)]


def test_short_trial_preserves_real_per_rank_budget_and_partition():
    from training import token_batching

    args = NS(max_length=32, stage='cpt', token_budget=320, token_budget_scope='global',
              packing='bfd', seed=3, gradient_accumulation=8)
    lengths = [21, 20, 18, 17, 16, 15, 14, 13, 12, 11]
    targets = [n - 1 for n in lengths]
    spec = trial_workload.workload(args, world=2, accumulation=8,
                                   microbatches=2, prepared=(lengths, targets))
    assert spec['token_budget'] == 20
    policy = token_batching.policy_from_args(NS(packing='bfd', token_budget=20, seed=3,
                                                 gradient_accumulation=2), 2)
    data = NS(example_lengths=lambda: lengths, supervised_lengths=lambda: targets)
    plan = token_batching.build_epoch_plan(data, policy, world=2, epoch=0)
    for rank, batches in enumerate(spec['ranks']):
        assert [[row[1] for row in b] for b in batches] == [
            [lengths[i] for i in b] for b in plan.rank_bins(0, rank)]


def test_layout_summary_rejects_a_fast_trial_without_memory_headroom():
    from training import plan_search

    rows = [dict(mode='single', status='insufficient_vram', tokens_per_second=120),
            dict(mode='single', status='passed', tokens_per_second=100)]
    assert plan_search.best_runs(rows)['single', False] == rows[1]


@pytest.mark.parametrize('stage', ['cpt', 'sft', 'qat', 'rl'])
def test_engine_extraction_requires_all_reviewed_sources(stage):
    from training import prepare_sft, rl, rl_rewards, train
    from training.engine.signature import engine_sources

    modules = [train, rl, rl_rewards] if stage == 'rl' else [train]
    sources = {Path(m.__file__).name: prepare_sft.file_hash(Path(m.__file__)) for m in modules}
    sources.update(engine_sources())
    if stage != 'rl':
        sources['activations.py'] = data_cache_compat.PACKED_PROJECTION_BATCH['activations.py'][1]
    current = dict(stage=stage, source_sha256=sources, optimizer='unchanged')
    old_sources = {'train.py': data_cache_compat.INTEGRATED_EXECUTION['train.py']}
    if stage == 'rl':
        current['objective'] = 'rloo-exact-v1'
        old_sources['rl.py'] = '012bc554cf0775d4ea67041230fd604454bba253cbcd32df351e29cd2a66ff70'
    previous = dict(current, source_sha256=old_sources)
    match = data_cache_compat.pre_cpt_tokens_match
    assert match(previous, current)
    assert not match(previous, dict(current, optimizer='changed'))
    for name in sources:
        incomplete = dict(sources)
        del incomplete[name]
        assert not match(previous, dict(current, source_sha256=incomplete))
        assert not match(previous, dict(current, source_sha256={**sources, name: 'changed'}))
    assert not match(previous, dict(current, source_sha256={**sources, 'engine/extra.py': 'new'}))
