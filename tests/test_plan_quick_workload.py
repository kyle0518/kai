"""Real CLI scheduling witnesses; rates are deterministic, not physical GPU claims."""
import pytest

from training.planning import batch_search
from .test_plan_autotune import plan
from training.plan_memory import GIB


def ample_host(monkeypatch):
    from training import host_memory
    monkeypatch.setattr(host_memory,'available_bytes',lambda:64*GIB)


def test_quick_one_nearby_batch_expansion_can_overturn_short_winner(tmp_path,monkeypatch):
    ample_host(monkeypatch)
    doc,calls=plan(tmp_path,monkeypatch,lambda p:350 if p['batch_size']>=4 else 100,
                   '--search','quick','--max-length','2048','--parallelism','fsdp2','--nproc','2',
                   lengths=[2047]*160)
    b=doc['benchmark']
    assert doc['batch_size']==4 and doc['recommendation']=='fsdp2'
    assert doc['tokens_per_second']==350
    assert b['search']['quick']['workload_expansion']==dict(
        status='measured',initial_examples=4,expanded_examples=8)
    expanded=[p for p in calls if p['workload']['examples']==8]
    assert {p['batch_size'] for p in expanded} >= {2,4}
    assert 1<=len([p for p in calls if p['workload']['examples']==16])<=2
    selected=next(r for r in b['runs'] if r.get('selected'))
    assert selected['trial_global_batch_size']==selected['global_batch_size']==16
    assert selected['microbatches_per_step']==selected['gradient_accumulation']==2
    assert all(r.get('screening_only') for r in b['runs'] if r is not selected and r['status']=='passed')
    assert b['full_update']['scope']=='selected_recipe' and b['full_update']['status']=='measured'
    assert all(p['end_by'] is None for p in calls)
    assert len(calls)<=7


def test_accumulation_runtime_challenger_gets_real_microbatches(tmp_path,monkeypatch):
    ample_host(monkeypatch)
    def rate(p):
        if p['fsdp_policy'] in ('accumulate','keep-accumulate'):
            assert p['microbatches']>=2
            return 300
        return 100
    doc,calls=plan(tmp_path,monkeypatch,rate,'--search','quick','--max-length','2048',
                   '--parallelism','fsdp2','--nproc','2',lengths=[2047]*160)
    b=doc['benchmark']
    assert doc['fsdp_policy'] in ('accumulate','keep-accumulate')
    assert doc['tokens_per_second']==300
    chosen=next(r for r in b['runs'] if r.get('selected'))
    assert chosen['microbatches_per_step']==doc['gradient_accumulation']
    assert any(p.get('fsdp_policy')=='accumulate' and p['microbatches']>=2 for p in calls)
    assert b['workers_by_phase'].get('selected full update',0)<=1
    assert len(calls)<=7
    assert all(p['end_by'] is None for p in calls)


def test_sample_escalation_keeps_longest_rare_shape():
    rows=([17]*100+[2048],[16]*100+[2047])
    enlarged=batch_search.sample_with_longest(rows,4,42)
    assert len(enlarged[0])==4
    assert (2048,2047) in zip(*enlarged)


def test_full_selected_update_oom_never_promotes_short_only_recipe(tmp_path,monkeypatch):
    ample_host(monkeypatch)
    def rate(p):
        if p['workload']['examples']==16 and p.get('samples')==1:
            return dict(status='oom',error='full update did not fit')
        return 100
    doc,calls=plan(tmp_path,monkeypatch,rate,'--search','quick','--max-length','2048',
                   '--parallelism','fsdp2','--nproc','2',lengths=[2047]*160)
    b=doc['benchmark']
    assert b.get('failed_full_updates')
    assert b['workers_by_phase'].get('selected full update',0)<=2
    # A genuine full-workload failure invalidates that exact recipe.
    for row in b['runs']:
        if row.get('error')=='full update did not fit':
            assert row['status']=='oom' and not row.get('selected')
    if doc['recommendation']:
        chosen=next(r for r in b['runs'] if r.get('selected'))
        assert chosen['status']=='passed'
        assert chosen['microbatches_per_step']==chosen['gradient_accumulation']
        assert chosen['trial_global_batch_size']==chosen['global_batch_size']


def test_quick_noisy_rival_gets_a_bounded_matched_recheck(tmp_path,monkeypatch):
    ample_host(monkeypatch)
    def rate(p):
        if p['mode']=='ddp':
            shape=p['workload']['supervised_tokens']
            return dict(rate=200,step_seconds=[shape/200]*p.get('samples',2))
        if p['mode']=='single':
            shape=p['workload']['supervised_tokens']
            if 'compile_mode' not in p:
                return dict(rate=120,step_seconds=[shape/250,2*shape/120-shape/250])
            return 100
        return 70
    doc,calls=plan(tmp_path,monkeypatch,rate,'--search','quick','--batch-size','1',free=22)
    b=doc['benchmark']
    assert doc['recommendation']=='ddp'
    # If the short race exercised the credible noisy challenger, repeat
    # both on the same specimen, never declare the 40% gap a stable tie.
    assert any(r['mode']=='single' and r['status']=='passed' for r in b['runs'])
    assert len(b.get('noisy_recheck',[]))==2
    assert len(b['recheck_order'])<=3


def test_explicit_budget_can_interrupt_expansion_without_mixing_work(tmp_path,monkeypatch):
    ample_host(monkeypatch)
    doc,calls=plan(tmp_path,monkeypatch,lambda p:350 if p['batch_size']>=4 else 100,
                   '--search','quick','--max-length','2048','--parallelism','fsdp2','--nproc','2',
                   '--budget-seconds','35',seconds=10,lengths=[2047]*160)
    b=doc['benchmark']
    expansion=b['search']['quick']['workload_expansion']
    assert expansion['status']=='incomplete'
    assert b['sample']['examples']==4
    assert len([p for p in calls if p['workload']['examples']==8])==1
    assert all(r.get('screening_only') for r in b['runs'] if r['trial_global_batch_size']==8)
    assert all(p['end_by']<=135 for p in calls)
