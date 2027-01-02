"""Replay the single-replica OOM with real pinned shapes and a simulated GPU inventory."""
from types import SimpleNamespace as NS

import pytest
import torch

from training.activations import split_policy
from training import plan_benchmark, precision, verify


@pytest.fixture
def machine(monkeypatch):
    calls = []
    free = [14.46, 14.46]
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: len(free))
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda i: f'fixture-{i}')
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda i: (int(free[i] * 2**30), 48 * 2**30))
    monkeypatch.setattr(precision, 'capable', lambda *_: NS(bf16=False))
    monkeypatch.setattr(torch.distributed, 'is_nccl_available', lambda: True)

    def worker(layout, visible, *, payload, **kwargs):
        calls.append(payload)
        spec = payload['workload']
        info = {}
        if payload['compile_mode'] != 'off':
            info['compile'] = dict(mode=payload['compile_mode'], graphs=2)
        if split_policy(payload.get('activation_checkpointing'), payload.get('activation_offload'))[1]:
            info['offloaded_bytes'] = 256
        if spec['packing'] == 'bfd':
            info['varlen'] = {kind: dict(backend='segmented', reason='fixture')
                              for kind in ('attention', 'gdn')}
        return dict(status='passed', gradients=[.1], first_loss=1., first_grad_norm=3., **info,
                    tokens_per_second=100., effective_tokens_per_second=100., gdn_dispatch=['torch'],
                    supervised_tokens=spec['supervised_tokens'], effective_tokens=spec['effective_tokens'],
                    step_seconds=[11.] * payload['samples'], warmup_seconds=12.,
                    measured_peak_bytes=[10 << 30] * len(layout.cards))

    monkeypatch.setattr(plan_benchmark, 'worker_command', worker)

    def run(*extra):
        calls.clear()
        return verify.main(['cpt', '--focus', 'combo', '--model', 'Qwen/Qwen3.5-0.8B',
                            '--optimizer', 'mix', '--kai', '--repeats', '3', *extra])

    return run, free, calls


def test_bare_cpt_sweep_fits_each_group_and_pins_backbone(machine, capsys):
    _, _, calls = machine
    report = verify.main(['cpt'])
    anchor = calls[0]
    assert report['memory_fit']['mode'] == 'mp'
    assert report['max_sample_chunks'] >= 3 and report['examples'] == 4
    assert report['shapes'] == 'synthetic mixed lengths'
    assert report['mtp_depths'] == [2, 1, 2, 1]
    assert report['optimizer'] == 'mix' and anchor['linear_ce']['backend'] == 'chunked'
    assert anchor['ple_groups'] and anchor['mtp_depth'] == 2
    assert report['coverage']['matched'] >= 8
    assert {group for lane in report['lanes'] for group in lane['groups']} == set(report['sweep_groups'])
    assert report['max_concurrent_lanes'] == 2
    assert any(len(lane['cuda_indices']) == 1 for lane in report['lanes'])
    assert 'parallel' not in report['sweep_groups']
    assert any(len(lane['cuda_indices']) == 2 for lane in report['lanes'])  # model/arm memory needs placement
    assert all(p.get('fsdp_policy', 'full') == 'full' and not p.get('fsdp_prefetch_depth')
               and not p.get('mp_pipeline') and not p.get('ddp_batched_grad_copy') for p in calls)
    for trial in calls:
        for key in ('architecture_config', 'ple_groups', 'mtp_depth', 'mtp_min_depth', 'optimizer_mix',
                    'lastkv_chunk_size'):
            assert trial[key] == anchor[key]
        assert sorted(row[0] for rank in trial['workload']['ranks'] for batch in rank for row in batch) == list(range(trial['workload']['examples']))
        assert trial['verify_combo'] and trial['activation_checkpointing']
    by_name = {row['name']: row for row in report['runs']}
    for row in report['runs']:
        if row.get('comparison') and row.get('control'):
            control = by_name[row['control']]
            assert row['lane'] == control['lane']
            assert row['cuda_indices'] == control['cuda_indices']
            assert row['precision'] == control['precision']
            assert row['supervised_tokens'] == control['supervised_tokens']
            assert row['effective_tokens'] == control['effective_tokens']
    assert {trial['compile_mode'] for trial in calls} == {'off', 'block', 'mlp'}
    assert {trial['activation_checkpointing'] for trial in calls} == {
        'alternate', 'full', 'mixer', 'mlp', 'off', 'offload', 'off+offload'}
    assert all('gradients' not in r for r in report['runs'])
    assert 'Coverage |' in capsys.readouterr().out


def test_requested_sweep_group_exercises_parallelism_and_overlapping_copies(machine):
    _, free, calls = machine
    free[:] = [48., 48.]
    report = verify.main(['cpt', '--checks', 'parallel', 'transfer', '--parallelism', 'fsdp2'])
    assert report['examples'] == 4 and all(p['mode'] == 'fsdp2' for p in calls)
    assert {p['fsdp_policy'] for p in calls} == {'full', 'accumulate', 'keep', 'keep-accumulate'}
    assert all(p['fsdp_prefetch_depth'] == 0 and p['microbatches'] == 2 for p in calls)
    assert any(p['h2d_prefetch'] == 'on' for p in calls)
    assert report['coverage']['matched'] == 4


def test_only_explicit_gdn_ablation_can_change_the_gdn_backend(machine, monkeypatch):
    from kai_model import ce

    _, _, calls = machine
    original = plan_benchmark.worker_command
    monkeypatch.setattr(ce, 'fused_availability', lambda: dict(installed=False, version=None, reason='missing'))

    def worker(*args, payload, **kwargs):
        row = original(*args, payload=payload, **kwargs)
        if payload['gdn_kernels'] == 'auto':
            row.update(gdn_dispatch=['fla+causal-conv1d'])
        return row

    monkeypatch.setattr(plan_benchmark, 'worker_command', worker)
    report = verify.main(['cpt', '--checks', 'kernels'])
    assert report['coverage']['matched'] == 1
    assert [p['gdn_kernels'] for p in calls] == ['auto', 'off']
    assert report['runs'][0]['comparison']['verdict'] == 'REFERENCE'
    measured = [c for c in report['checks'] if c['status'] == 'matched']
    assert [c['name'] for c in measured] == ['torch-gdn']
    monkeypatch.setattr(plan_benchmark, 'worker_command', original)
    with pytest.raises(SystemExit) as outcome:
        verify.main(['cpt', '--checks', 'kernels'])
    assert outcome.value.code == 1


def test_auto_sizes_for_standard_ce_and_reuses_the_same_cut(machine, capsys):
    run, _, calls = machine
    report = run()
    fit = report['memory_fit']
    assert fit['fits_all'] and fit['mode'] == 'mp' and fit['requested_length'] is None
    assert 514 <= fit['max_length'] < 1024 and report['max_sample_chunks'] >= 3
    assert fit['required_bytes']['without-ce'][0] > fit['required_bytes']['combined'][0]
    assert all(max(arm) < 14.46 * 2**30 for arm in fit['required_bytes'].values())
    assert len(calls) == 4 and report['examples'] == 1 and report['matched'] == 3
    assert calls[0]['linear_ce']['chunk_size'] == report['chunk_size'] == 128
    for p in calls:
        assert p['mode'] == 'split' and p['mp_cuts'] == tuple(report['mp_cuts'])
        assert p['max_length'] == fit['max_length'] and p['lastkv_chunk_size'] == 256
        assert p['workload'] == calls[0]['workload'] and p['architecture_config'] == report['architecture']
        assert p['mtp_depth'] == 2 and p['ple_groups'] and p['optimizer'] == 'mix'
        assert p['progress_timeout'] and p['end_by'] is None and 'warmup_limit' not in p
    assert 'Shortened default length' in capsys.readouterr().out


def test_pinned_inputs_are_never_resized_and_show_risk(machine, capsys):
    run, _, calls = machine
    report = run('--parallelism', 'single', '--max-length', '1024', '--examples', '2', '--timeout', '120')
    assert not report['memory_fit']['fits_all']
    assert report['memory_fit']['requested_length'] == 1024
    assert report['examples'] == 2
    assert all(p['mode'] == 'single' and p['max_length'] == 1024 and 'warmup_limit' not in p for p in calls)
    assert 'OOM risk' in capsys.readouterr().out
    report = run('--max-length', '1024', '--examples', '2')
    assert report['max_length'] == 1024 and report['parallelism'] == 'mp'
    assert not report['memory_fit']['fits_all']


def test_auto_uses_one_gpu_when_full_pair_fits_and_honors_mp_override(machine):
    run, free, calls = machine
    free[1] = 42.
    report = run()
    assert report['max_length'] == 1024 and report['parallelism'] == 'single'
    assert report['cuda_indices'] == [1] and all(p['verify_lastkv_blend'] for p in calls)
    report = run('--parallelism', 'mp', '--mp-size', '2', '--mp-cuts', '4', '--max-length', '704')
    assert report['cuda_indices'] == [0, 1] and report['mp_cuts'] == [4]
    assert all(p['mp_cuts'] == (4,) for p in calls)


def test_fsdp2_also_sizes_the_controls(machine):
    run, _, calls = machine
    report = run('--parallelism', 'fsdp2', '--nproc', '2', '--max-length', '1024', '--examples', '2')
    assert not report['memory_fit']['fits_all'] and report['memory_fit']['mode'] == 'fsdp2'
    required = report['memory_fit']['required_bytes']
    assert required['combined'][0] < required['without-ce'][0]
    assert all(p['mode'] == 'fsdp2' and len(p['workload']['ranks']) == 2 for p in calls)


def test_auto_keeps_the_bf16_device_it_sized(machine, monkeypatch):
    run, free, _ = machine
    free[:] = [46., 42.]
    monkeypatch.setattr(precision, 'capable', lambda torch, i: NS(bf16=i == 1))
    report = run('--mixed-precision', 'bf16')
    assert report['cuda_indices'] == [1] and report['memory_fit']['devices'] == (1,)


def test_auto_prefers_one_complete_pair_to_a_longer_unusable_test():
    from training.verification.fit import Fit

    def fit(length, combined, control):
        return Fit('single', (0,), length, (), {'combined': [combined], 'without-ce': [control]}, (100,))

    assert fit(704, 95, 97).score() > fit(1024, 111, 97).score()
    assert fit(768, 90, 105).score() > fit(704, 85, 102).score()


def test_oom_preserves_resident_and_startup_memory_without_more_collectives():
    from training.benchmarking.checks import oom_note

    checks = dict(startup_peak_bytes=[13 * 2**30], post_warmup_allocated_bytes=[9 * 2**30])
    note = oom_note(NS(hidden_size=1024, vocab_size=248320), checks, 1, 1)
    assert 'update 1' in note and '13.00' in note and '9.00' in note and '970.00 MiB' in note
    error = RuntimeError('CUDA out of memory')
    error._kai_trial_memory = note
    assert note in plan_benchmark.exception_diagnostic(error, 'Measuring')['detail']


def test_verify_fit_accounts_for_per_rank_accumulation(machine,monkeypatch):
    from training import plan_memory
    run,free,calls=machine
    free[:]=[64.,64.]
    original=plan_memory.stage_estimator
    accumulations=[]
    def stage(*a,**kw):
        accumulations.append(kw['gradient_accumulation'])
        return original(*a,**kw)
    monkeypatch.setattr(plan_memory,'stage_estimator',stage)
    report=run('--parallelism','single','--max-length','1024','--batch-size','1','--examples','2')
    assert report['max_length']==1024 and accumulations and set(accumulations)=={2}
    assert calls and all(p['microbatches']==2 for p in calls)
    accumulations.clear()
    run('--parallelism','ddp','--nproc','2','--max-length','1024','--batch-size','1','--examples','4')
    assert accumulations and set(accumulations)=={2}
    assert calls and all(p['microbatches']==2 for p in calls)
