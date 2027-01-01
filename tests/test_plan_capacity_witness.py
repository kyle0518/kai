"""Production-size shape coverage; CUDA worker boundary is simulated on CPU."""
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from training import plan_benchmark, plan_eta
from training.plan_memory import GIB, Peak
from training.planning import capacity, options, trials, batch_search, workload
from training.planning.layouts import Layout
from . import test_plan_training
from .test_plan_training import card


def prepared_shapes():
    # The intended SFT collection size, with genuinely rare multi-turn tails.
    return ((250,) * 1200 + (512,) * 450 + (1024,) * 140 + (2048,) * 10,
            (80,) * 1200 + (128,) * 450 + (256,) * 140 + (768,) * 10)


def test_capacity_envelope_covers_missing_long_tail_and_actual_accumulation():
    opts = NS(max_length=2048, stage='sft', batch_size=2, seed=42, packing=None, token_budget=None)
    layout = Layout('ddp', (card(0, 16), card(1, 16)), (Peak(4*GIB, 15*GIB, GIB),)*2)
    data = prepared_shapes()
    sampled = batch_search.sample(data, 16, 42)
    assert max(sampled[0]) == 1024
    spec = workload.workload(opts, world=2, accumulation=4, microbatches=4, prepared=sampled, matched=True)
    witness = capacity.workload(opts, layout, data, 4)
    assert not capacity.covers(spec, witness, {})
    assert all(len(rank) == 4 for rank in witness['ranks'])
    assert all(len(batch) == 2 and all(row[1:] == [2048, 768] for row in batch)
               for rank in witness['ranks'] for batch in rank)
    assert capacity.covers(witness, witness, {})
    assert not capacity.covers(witness, witness, dict(mtp_depth=3, mtp_min_depth=1))


@pytest.mark.parametrize('safe', [False, True])
def test_plan_probe_only_uses_separate_full_witness_for_near_fit(tmp_path, monkeypatch, safe):
    (tmp_path/'train.jsonl').touch()
    args = options.parse(['sft', '--model','Qwen/Qwen3.5-0.8B', '--goal','throughput',
                          '--data', str(tmp_path), '--max-length','2048','--batch-size','2',
                          '--gradient-accumulation','4','--optimizer','adafactor','--compile','off',
                          '--gdn-kernels','off','--fused-ops','liger','--async-checkpoint-mib','0',
                          '--prefetch-depth','0','--h2d-prefetch','off'])[1]
    args._global_units = None
    layout = Layout('single', (card(0, 10),), (Peak(4*GIB, 10*GIB, GIB),), mixed_precision='off',
                    linear_ce=dict(backend='chunked',chunk_size=128), probe_only=True,
                    memory_probe=(('fused_ops','liger'),))
    data = prepared_shapes()
    monkeypatch.setattr(trials,'batching_lengths',lambda *_: data)
    monkeypatch.setattr(plan_eta,'prepared_targets',lambda *_: nullcontext(plan_eta.Targets(len(data[0]),sum(data[1]),data[1].__getitem__)))
    model = dict(test_plan_training.PlanTests.budget,config={},parameters=799000000,linear_ce=layout.linear_ce)
    calls = []
    def worker(_layout, _visible, *, payload, **kwargs):
        calls.append(payload)
        spec = payload['workload']
        peak = 8*GIB if spec['kind']=='capacity-envelope' else 6*GIB
        if spec['kind']=='capacity-envelope' and not safe:
            return dict(status='oom', error='full-length batch does not fit')
        rate = 100
        return dict(status='passed',tokens_per_second=rate,measured_peak_bytes=[peak],
                    startup_peak_bytes=[peak],effective_tokens=spec['effective_tokens'],
                    supervised_tokens=spec['supervised_tokens'],gdn_dispatch=['torch'])
    monkeypatch.setattr(plan_benchmark,'worker_command',worker)
    winner, report = trials._compare(args, layout, [layout], model, 1, None, None)
    assert calls[0]['workload']['kind']=='prepared-lengths'
    assert max(n for rank in calls[0]['workload']['ranks'] for b in rank for _,n,_ in b) < 2048
    assert calls[1]['workload']['kind']=='capacity-envelope'
    assert calls[1]['microbatches']==4 and calls[1]['samples']==1
    row = report['runs'][0]
    if safe:
        assert winner is not None and not winner.probe_only
        assert row['status']=='passed' and row['capacity_witness']['status']=='passed'
        assert row['measured_peak_bytes']==[8*GIB]
        assert row['tokens_per_second']==100
    else:
        assert winner is None and row['status']=='oom'
        assert row['capacity_witness']['status']=='oom'


def test_variable_capacity_never_promotes_uncovered_incompatible_extrema():
    opts = NS(max_length=2048, stage='sft', batch_size=1,seed=42,packing='bucket',token_budget=2048)
    layout = Layout('single',(card(0,16),),(Peak(4*GIB,15*GIB,GIB),))
    assert capacity.workload(opts,layout,prepared_shapes(),4) is None
    assert capacity.workload(NS(**{**vars(opts),'packing':'bfd'}),layout,prepared_shapes(),4) is None
