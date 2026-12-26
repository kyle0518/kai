"""Offline integration checks for packed execution, timing and strict resume."""
import io
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from training import benchmark_cache, data_cache_compat, execution, plan_training, trial_workload, update_stream, verify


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
    sources = dict(c.INTEGRATED_EXECUTION)
    signature = dict(stage='sft', batching={'seed': 42}, data='fixed',
                     packed_execution=dict(full_attention='segmented-sdpa', gated_delta_net='segmented-stock-forward'),
                     source_sha256=sources)
    old = dict(signature, source_sha256={**c.PRE_EXECUTION, **{k: v[0] for k, v in c.SCALABLE_PACKING.items()}})
    assert c.pre_cpt_tokens_match(old, signature)
    assert not c.pre_cpt_tokens_match(dict(old, data='changed'), signature)
    for name in sources:
        assert not c.pre_cpt_tokens_match(old, dict(signature, source_sha256={**sources, name: 'unknown'}))
    assert not c.pre_cpt_tokens_match(old, dict(signature, packed_execution={
        **signature['packed_execution'], 'gated_delta_net': 'native-varlen'}))
    root = Path(__file__).resolve().parents[1]
    from training.prepare_sft import file_hash
    for name, expected in sources.items():
        path = root / ('kai_model' if name.startswith('varlen') else 'training') / name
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
    fake = NS(cuda=NS(device_count=lambda: 1, get_device_name=lambda _: 'test'),
              __version__='test', version=NS(cuda='test'))
    now = [0.]
    def worker(*_args, **kwargs):
        assert kwargs['payload']['end_by'] == 10
        now[0] += 4.
        return timed([1.] * 5)
    args = NS(device='cuda', model='mock', revision=None, stage='cpt', started=0., budget_seconds=10,
              parallelism='single', nproc=None, mixed_precision='off', max_length=32, data=None, examples=4,
              token_budget=None, repeats=5, chunk_size=16, optimizer='adafactor', fused=False, timeout=60)
    config = NS(max_position_embeddings=128, to_dict=lambda: {})
    with (patch.object(verify, 'perf_counter', side_effect=lambda: now[0]),
          patch.object(plan_training, 'model_revision', return_value=None),
          patch('training.qwen.config_for_model', return_value=config),
          patch('training.plan_benchmark.worker_command', side_effect=worker) as timed_run,
          redirect_stdout(io.StringIO())):
        report = verify.run(args, fake)
    assert timed_run.call_count == 2 and report['ok']
    assert report['runs'][2]['status'] == 'skipped'
