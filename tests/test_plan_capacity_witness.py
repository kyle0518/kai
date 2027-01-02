"""Production-size shape coverage; CUDA worker boundary is simulated on CPU."""
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from training import plan_benchmark, plan_eta
from training.plan_memory import GIB, Peak, Shape
from training.planning import capacity, options, trials, batch_search, workload
from training.planning.layouts import Layout
from training.planning.hardware import GPU


def card(index, free):
    return GPU(index, 'fixture', int(free*GIB), max(24,free+1)*GIB, True)


MODEL_BUDGET = dict(single=(14*GIB,2*GIB),split=((7*GIB,2*GIB),(8*GIB,GIB//8)),cut=2,
    shape=Shape(2048,6144,248320,8,256,16,128,128,509198336,510000000,
                (70000000,)*4,('linear_attention','full_attention')*2,((0,),(1,),(2,),(3,))),
    shapes=((24576,12288),))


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
    model = dict(MODEL_BUDGET,config={},parameters=799000000,linear_ce=layout.linear_ce)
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


@pytest.mark.parametrize('safe',[False,True])
@pytest.mark.parametrize('search',['quick','thorough'])
def test_ordinary_finalist_must_witness_rare_full_shape(monkeypatch,safe,search):
    # Ordinary estimated fit (no optional native/near-fit probe) can still
    # have an incorrect peak formula. The first screen and its matched
    # repeat omit ten legal long rows in a real-size 1,800-example split.
    args = options.parse(['sft','--goal','throughput','--search',search,'--data','unused',
                          '--max-length','4096','--batch-size','2','--gradient-accumulation','4',
                          '--optimizer','adafactor','--compile','off','--gdn-kernels','off',
                          '--fused-ops','torch','--async-checkpoint-mib','0','--prefetch-depth','0',
                          '--h2d-prefetch','off','--tf32','on','--attention-backend','sdpa'])[1]
    args._global_units = None
    layout = Layout('single',(card(0,10),),(Peak(4*GIB,7*GIB,GIB),),mixed_precision='off',tf32=True,
                    linear_ce=dict(backend='chunked',chunk_size=128))
    data=((250,)*1200+(512,)*450+(1024,)*140+(4096,)*10,
          (80,)*1200+(128,)*450+(256,)*140+(768,)*10)
    monkeypatch.setattr(plan_eta,'has_training_file',lambda *_: True)
    monkeypatch.setattr(trials,'batching_lengths',lambda *_: data)
    monkeypatch.setattr(plan_eta,'prepared_targets',lambda *_: nullcontext(plan_eta.Targets(len(data[0]),sum(data[1]),data[1].__getitem__)))
    model=dict(MODEL_BUDGET,config={},parameters=799000000,linear_ce=layout.linear_ce)
    calls=[]
    def worker(_layout,_visible,*,payload,**kwargs):
        calls.append(payload)
        spec=payload['workload']
        longest=max(n for rank in spec['ranks'] for batch in rank for _,n,_ in batch)
        capacity_run=spec['kind']=='capacity-envelope'
        assert (longest==4096)==capacity_run
        assert payload['max_length']==4096 and payload['optimizer']=='adafactor'
        if capacity_run and not safe:
            return dict(status='oom',error='legal long-tail full-length batch does not fit')
        rate=100 if not capacity_run else 5
        total=spec['supervised_tokens']; effective=spec['effective_tokens']; duration=total/rate
        peak=(8 if capacity_run else 6)*GIB
        return dict(status='passed',tokens_per_second=rate,measured_peak_bytes=[peak],startup_peak_bytes=[peak],
                    effective_tokens=effective,supervised_tokens=total,gdn_dispatch=['torch'],
                    step_seconds=[duration]*payload.get('samples',2),warmup_seconds=1.,setup_seconds=1.,
                    cache='off',attention_backend='sdpa',effective_tokens_per_second=effective/duration)
    monkeypatch.setattr(plan_benchmark,'worker_command',worker)
    winner,report=trials._compare(args,layout,[layout],model,1,None,None)
    assert sum(p['workload']['kind']=='capacity-envelope' for p in calls)==1
    trial=calls[-1]
    assert trial['microbatches']==4 and trial['samples']==1 and len(trial['workload']['ranks'][0])==4
    row=report['runs'][0]
    assert '_capacity_payload' not in row and '_capacity_visible' not in row
    assert row['tokens_per_second']==100 # capacity speed is intentionally not ranked
    if safe:
        assert winner is not None and report['capacity_verified']
        assert row['capacity_witness']['status']=='passed' and row['measured_peak_bytes']==[8*GIB]
    else:
        assert winner is None and not report['capacity_verified']
        assert row['status']=='oom' and row['capacity_witness']['status']=='oom'


def test_final_capacity_covered_and_budget_unverified_without_duplicate_worker(monkeypatch):
    from training.planning.budget import TrialBudget
    opts=options.parse(['cpt','--max-length','4096','--batch-size','1','--gradient-accumulation','2'])[1]
    layout=Layout('single',(card(0,16),),(Peak(4*GIB,10*GIB,GIB),))
    witness=capacity.workload(opts,layout,None,2)
    row=dict(gradient_accumulation=2,trial_global_batch_size=2,measured_peak_bytes=[8*GIB],
             trial_effective_tokens=witness['effective_tokens'],trial_supervised_tokens=witness['supervised_tokens'],
             effective_tokens=witness['effective_tokens'],supervised_tokens=witness['supervised_tokens'],
             _capacity_payload=dict(workload=witness))
    monkeypatch.setattr(plan_benchmark,'worker_command',lambda *_a,**_k: pytest.fail('unneeded extra worker'))
    clock=TrialBudget(1)
    result=capacity.final_witness(opts,layout,row,None,{},clock,None,snapshot_path=None,reuse_snapshot=False)
    assert result['status']=='passed'
    row.pop('_capacity_payload')
    monkeypatch.setattr(clock,'can_start',lambda *_a,**_k: False)
    result=capacity.final_witness(opts,layout,row,None,{},clock,None,snapshot_path=None,reuse_snapshot=False)
    assert result['status']=='unverified' and 'budget' in result['reason']


def test_short_split_never_repeats_configured_full_accumulation_for_capacity():
    opts = NS(max_length=4096,stage='cpt',batch_size=1,seed=42,packing=None,token_budget=None)
    layout = Layout('single',(card(0,24),),(Peak(4*GIB,15*GIB,GIB),))
    data = ((4096,4096),(4095,4095))
    witness = capacity.workload(opts,layout,data,16)
    assert witness['examples']==2 and witness['microbatches']==2
    assert capacity.covers(witness,witness,{})
    ddp=Layout('ddp',(card(0,24),card(1,24)),(Peak(4*GIB,15*GIB,GIB),)*2)
    witness=capacity.workload(opts,ddp,data,16)
    assert len(witness['ranks'])==2 and all(len(rank)==1 for rank in witness['ranks'])
    wider=NS(**{**vars(opts),'batch_size':8})
    witness=capacity.workload(wider,layout,data,16)
    assert witness['examples']==2 and witness['microbatches']==1
