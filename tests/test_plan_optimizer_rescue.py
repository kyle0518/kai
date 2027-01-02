"""Automatic optimizer rescue must preserve model, context and total deadline."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from training import checkpoint_storage, cli, kernels, plan_benchmark, plan_eta, plan_training
from training.plan_memory import GIB
from training.planning import budget, trials, tournament, compile_trials
from training.planning.display import print_report


def run_plan(tmp_path, monkeypatch, *, optimizer='auto', failure='oom', seconds=100, stage='cpt',
             offload='off', offload_witness=False):
    # Keep both optimizers estimated as legal even when the estimate is
    # improved in a separate patch. All measured memory outcomes are mocked.
    import torch
    assert hasattr(torch.optim, 'Muon')
    (tmp_path / 'train.jsonl').touch()
    lengths = [4095] * 16
    targets = plan_eta.Targets(len(lengths), sum(lengths), lengths.__getitem__)
    cards = [plan_training.GPU(0, 'Simulated CUDA', 48*GIB, 49*GIB, True, True, True, 82)]
    monkeypatch.setattr(plan_training, 'detect', lambda _: (cards, 1, False, []))
    monkeypatch.setattr(plan_eta, 'prepared_targets', lambda *_: nullcontext(targets))
    monkeypatch.setattr(kernels, 'for_model', lambda *_, **__: ())
    monkeypatch.setattr(kernels, 'installed', lambda *_: None)
    from training.planning import checkpoint_trials
    monkeypatch.setattr(checkpoint_trials, 'available_host_bytes', lambda: 8*GIB)
    monkeypatch.setattr(checkpoint_storage.shutil, 'disk_usage', lambda _: SimpleNamespace(free=100*GIB))
    now = [100.]
    for module in (budget, trials, tournament, compile_trials):
        monkeypatch.setattr(module, 'perf_counter', lambda: now[0])
    calls = []
    preferred = 'muon' if stage == 'cpt' else 'adamw'
    def worker(layout, visible, *, payload, **kw):
        calls.append(payload.copy())
        assert payload['end_by'] == 100+seconds
        assert now[0] < payload['end_by']
        now[0] += 1
        if payload['optimizer'] == preferred and payload.get('activation_checkpointing') != 'offload':
            return dict(status=failure, error='simulated allocation witness')
        spec = payload['workload']
        rate = 100.
        witness = (dict(activation_offload_exercised=True, offloaded_bytes=128<<20,
                        activation_offload_timed=dict(moved_bytes=128<<20)) if offload_witness else {})
        return dict(status='passed', tokens_per_second=rate, **witness,
                    measured_peak_bytes=[8*GIB], startup_peak_bytes=[8*GIB],
                    gdn_dispatch=['torch'], cache='off', effective_tokens=spec['effective_tokens'],
                    supervised_tokens=spec['supervised_tokens'],
                    step_seconds=[spec['supervised_tokens']/rate] * payload.get('samples', 2),
                    warmup_seconds=1., setup_seconds=1.,
                    effective_tokens_per_second=rate*spec['effective_tokens']/spec['supervised_tokens'])
    monkeypatch.setattr(plan_benchmark, 'worker_command', worker)
    doc = cli.main(['plan', stage, '--kai', '--model', 'Qwen/Qwen3.5-0.8B',
                    '--data', str(tmp_path), '--output', str(tmp_path/'output'), '--optimizer', optimizer,
                    '--max-length', '4096', '--batch-size', '1', '--gradient-accumulation', '2',
                    '--search', 'quick', '--goal', 'throughput', '--loss-backend', 'chunked',
                    '--logit-chunk-size', '32', '--activation-checkpointing', 'full',
                    '--activation-offload', offload, '--h2d-prefetch', 'off', '--gdn-kernels', 'off',
                    '--fused-ops', 'torch', '--compile', 'off', '--async-checkpoint-mib', '0',
                    '--prefetch-depth', '0', '--budget-seconds', str(seconds), '--json'])
    assert calls and all(p['max_length']==4096 and p['parameters']==813585767 for p in calls)
    assert all(p['architecture_config']==calls[0]['architecture_config'] for p in calls)
    return doc, calls


@pytest.mark.parametrize('stage,failure',[('cpt','oom'),('cpt','insufficient_vram'),('sft','oom')])
def test_automatic_optimizer_memory_rescue_is_measured_and_keeps_kai_context(tmp_path, monkeypatch, capsys, stage, failure):
    doc, calls = run_plan(tmp_path, monkeypatch, stage=stage, failure=failure)
    capsys.readouterr()
    preferred = 'muon' if stage == 'cpt' else 'adamw'
    assert doc['optimizer']=='adafactor' and doc['requested_optimizer']=='auto'
    assert doc['recommendation']=='single' and doc['max_length']==4096
    assert '--optimizer adafactor' in doc['recommended_usage'] and '--max-length 4096' in doc['recommended_usage']
    assert '--kai' in doc['recommended_usage']
    assert {p['optimizer'] for p in calls} == {preferred,'adafactor'}
    assert doc['optimizer_attempts'][0]['optimizer']==preferred
    assert any(r['status']==failure for r in doc['optimizer_attempts'][0]['runs'])
    assert doc['optimizer_attempts'][-1]['optimizer']=='adafactor'
    assert doc['optimizer_attempts'][-1]['recommendation']=='single'
    assert sum(a['workers_launched'] for a in doc['optimizer_attempts']) == len(calls)
    assert doc['optimizer_search_elapsed_seconds']==len(calls)
    assert all(p['end_by']==200 for p in calls)
    assert 'measured memory check' in doc['optimizer_reason']
    print_report(doc)
    assert 'Auto optimizer rescue' in capsys.readouterr().out


@pytest.mark.parametrize('optimizer,failure,seconds', [('muon','oom',100),('auto','timeout',100),('auto','oom',1)])
def test_no_optimizer_rescue_for_a_pin_nonmemory_error_or_exhausted_budget(tmp_path, monkeypatch, optimizer, failure, seconds):
    doc,calls = run_plan(tmp_path,monkeypatch,optimizer=optimizer,failure=failure,seconds=seconds)
    assert not doc['recommendation'] and 'optimizer_attempts' not in doc
    assert {p['optimizer'] for p in calls}=={'muon'}


@pytest.mark.parametrize('failure,offload,ram,expect', [
    ('oom','auto',8,True), ('insufficient_vram','auto',8,True),
    ('timeout','auto',8,False), ('oom','off',8,False), ('oom','auto',1,False),
])
def test_quick_oom_rescue_promotes_actual_offload_menu_once(monkeypatch, failure, offload, ram, expect):
    from training.plan_memory import Peak
    from training.planning import batch_search, checkpoint_trials
    from training.planning.layouts import Layout
    from training.planning.quick_search import QuickSearch
    from training.planning.shortlist import Shortlist

    monkeypatch.setattr(checkpoint_trials, 'available_host_bytes', lambda: ram*GIB)
    args = SimpleNamespace(stage='cpt', goal='throughput', activation_offload=offload,
                           activation_offload_mib=1024, compile_mode='off', float8='off')
    base = Layout('single', (plan_training.GPU(0, 'fixture', 24*GIB, 25*GIB, True),), (Peak(8*GIB, 19*GIB, GIB),),
                  batches=batch_search.Batches(1), linear_ce=dict(backend='chunked',chunk_size=1024),
                  activation_options=(('offload',(Peak(8*GIB, 18*GIB, GIB),)),))
    scan = Shortlist([base], {}, None, args)
    quick = QuickSearch(scan, None, args)
    selected, _, _ = quick.next([],[])
    assert selected == base
    scan.attempted.add(id(base))
    row = dict(status=failure)
    quick.observe_failure(base,row)
    scan.observe(base,row)
    trial = quick.next([base],[row])
    if not expect:
        assert trial is None and not quick.offload_rescues
        return
    rescued, phase, _ = trial
    assert phase=='rescue' and rescued.activation_checkpointing=='offload'
    assert rescued.probe_only and rescued.memory_probe==(('activation_offload','on'),)
    assert rescued.peaks==dict(base.activation_options)['offload']
    assert rescued.batches==base.batches
    scan.attempted.add(id(rescued))
    quick.observe_failure(rescued,dict(status='oom'))
    assert quick.next([base,rescued],[row,dict(status='oom')]) is None
    assert len(quick.offload_rescues)==1


@pytest.mark.parametrize('witness',[True,False])
def test_cli_offload_rescue_requires_real_savings_and_capacity_witness(tmp_path,monkeypatch,witness):
    doc,calls = run_plan(tmp_path,monkeypatch,optimizer='muon',offload='auto',offload_witness=witness)
    assert all(p['optimizer']=='muon' for p in calls)
    assert any(p['activation_checkpointing']=='offload' for p in calls)
    assert doc['benchmark']['search']['quick']['offload_rescues']==1
    if witness:
        assert doc['recommendation']=='single' and doc['activation_offload']=='on'
        row = next(r for r in doc['benchmark']['runs'] if r.get('selected'))
        assert row['capacity_witness']['status']=='passed' and row['memory_probe_measured']
        assert '--activation-offload on' in doc['recommended_usage']
    else:
        assert not doc['recommendation']
        assert any('offload was not exercised' in r.get('error','') for r in doc['benchmark']['runs'])
