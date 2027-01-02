"""Default quick Plan uses a few actual matched workers, not a total time cap."""
import json
import shlex

import pytest

from training import experiment_report
from training.planning import batch_search, options
from .test_plan_autotune import plan
from .test_plan_hierarchy import t4_plan


@pytest.mark.parametrize('kai,old_workers', [(False,8),(True,9)])
def test_default_quick_t4_real_meta_model_and_large_capacity(tmp_path,monkeypatch,capsys,kai,old_workers):
    doc,calls=t4_plan(tmp_path,monkeypatch,kai,search=None)  # No --search flag: user default.
    capsys.readouterr()
    b=doc['benchmark']
    with capsys.disabled():
        print('quick actual worker launches:', 'KAI' if kai else 'Dense',
              old_workers,'->',len(calls),b['workers_by_phase'],
              'first matched',b['first_matched_comparison']['worker'])
    assert b['search']['policy']=='quick' and not b['search']['exhaustive']
    assert doc['recommendation'] and b['workers_launched']==len(calls)<=15
    assert sum(b['workers_by_phase'].values())==len(calls)
    assert b['first_matched_comparison']['worker']==2 and 'calibration' not in b
    assert b['budget_seconds'] is None and not b['budget_limited']
    assert all(p['end_by'] is None for _,p in calls)
    assert len(b['recheck_order'])<=2
    # The short common screen remains small. At most one nearby capacity
    # pair uses an expanded matched sample, and only the selected recipe
    # pays for a real-size update verification.
    fixed=[r for r in b['runs'] if r['screening_round']=='capacity']
    assert ('fsdp2' if kai else 'split') in {r['mode'] for r in fixed}
    assert doc['batch_size'] in (2,4) and doc['recommendation']==('fsdp2' if kai else 'split')
    assert len(calls)<=old_workers+1 and b['sample']['examples'] in (4,8) and b['sample_limited']
    assert calls[0][1]['workload']['examples']==4 and calls[1][1]['workload']['examples']==4
    assert b['workers_by_phase'].get('selected full update',0)<=1
    assert len([p for _,p in calls if p['workload']['examples']>8 and p['workload']['kind']!='capacity-envelope'])<=1
    assert sum(p['workload']['kind']=='capacity-envelope' for _,p in calls)<=1
    assert max(p['batch_size'] for _,p in calls)<=4
    assert b['recheck']=='selected_recipe_verified'
    assert doc['parameters']==(813585767 if kai else 752393024)
    assert doc['optimizer']=='mix' and doc['max_length']==1024
    assert b['search']['hierarchy']['deferred']>0
    assert all(p.get('compile_mode','off')=='off' for _,p in calls)
    command=shlex.split(doc['recommended_usage'])
    assert '--search' not in command and ('--kai' in command)==kai
    assert ['--optimizer','mix']==command[command.index('--optimizer'):command.index('--optimizer')+2]
    selected=[r for r in b['runs'] if r.get('selected')]
    assert len(selected)==1 and selected[0]['status']=='passed'
    report=experiment_report.render('plan',[],doc)
    assert 'Quick search' in report and '--search thorough' in report and 'unmeasured' in report
    json.dumps(doc,allow_nan=False)


def test_quick_keeps_searching_distinct_families_after_oom_and_timeout(tmp_path,monkeypatch):
    tried=[]
    def speed(p):
        family=(p['mode'],p['mp_pipeline'])
        if family not in tried:
            tried.append(family)
        if family==tried[0]:
            return dict(status='oom',error='simulated memory failure')
        if len(tried)>1 and family==tried[1]:
            return dict(status='timeout',timeout_phase='startup',budget_exhausted=False)
        return 120
    doc,calls=plan(tmp_path,monkeypatch,speed,'--search','quick','--batch-size','1',free=22,seconds=201)
    b=doc['benchmark']
    assert len(tried)>=3 and doc['recommendation']
    assert b['runs'][0]['status']=='oom' and b['runs'][1]['status']=='timeout'
    assert b['elapsed_seconds']>600 and not b['budget_limited']
    assert all(p['end_by'] is None and p['startup_timeout']>0 and p['measurement_timeout']>0 for p in calls)


def test_quick_does_not_abandon_only_family_when_first_loss_path_fails(tmp_path,monkeypatch):
    def speed(p):
        if p['linear_ce']['backend']=='streamed':
            return 170
        return dict(status='oom',error='simulated base loss workspace OOM')
    doc,calls=plan(tmp_path,monkeypatch,speed,'--search','quick','--loss-backend','auto','--batch-size','1',devices=1)
    assert doc['recommendation']=='single' and doc['linear_ce']['backend']=='streamed'
    assert {p['linear_ce']['backend'] for p in calls} >= {'standard','streamed'}
    assert any(r['status']=='oom' for r in doc['benchmark']['runs'])
    assert any(r['status']=='passed' for r in doc['benchmark']['runs'])


def test_quick_reopens_new_recipe_if_fresh_control_invalidates_every_pass(tmp_path,monkeypatch):
    bad=set()
    def speed(p):
        # Every first tested hardware family passes short timing but its
        # fresh recheck fails. A not-yet-used family/recipe can still pass.
        key=(p['mode'],p['mp_pipeline'],p['linear_ce']['backend'])
        if 'compile_mode' not in p and len(bad)<2:
            bad.add(key)
        if 'compile_mode' in p and key in bad:
            return dict(status='oom')
        return 130 if key in bad else 140
    doc,calls=plan(tmp_path,monkeypatch,speed,'--search','quick','--batch-size','1',free=22)
    assert doc['recommendation'] and any(r['status']=='oom' for r in doc['benchmark']['runs'])
    assert any(r['status']=='passed' and r.get('selected') for r in doc['benchmark']['runs'])


def test_quick_preserves_explicit_pins_and_time_budget(tmp_path,monkeypatch):
    doc,calls=plan(tmp_path,monkeypatch,lambda p:100,'--search','quick','--parallelism','fsdp2',
                   '--nproc','2','--fsdp-policy','keep','--batch-size','2','--budget-seconds','600',seconds=2)
    assert doc['parallelism']=='fsdp2' and doc['batch_size']==2
    assert {p['fsdp_policy'] for p in calls}=={'keep'}
    assert all(p['end_by']<=700 for p in calls)
    assert '--search' not in doc['recommended_usage']
    _,args=options.parse(['cpt'])
    assert args.search=='quick'
    _,args=options.parse(['cpt','--search','thorough'])
    assert args.search=='thorough'


def test_explicit_compile_auto_remains_available_in_quick(tmp_path,monkeypatch):
    def result(p):
        if p.get('compile_mode') in ('mlp','block'):
            return dict(rate=160,compile=dict(graphs=1,stable=True,coverage_verified=True))
        return 100
    doc,calls=plan(tmp_path,monkeypatch,result,'--search','quick','--compile','auto','--batch-size','1',
                   devices=1)
    assert {p['compile_mode'] for p in calls if p.get('compile_mode') in ('mlp','block')}=={'mlp','block'}
    assert doc['recommendation']


def test_quick_explicit_token_budget_compares_grouping_on_measured_leader(tmp_path,monkeypatch):
    from .test_planning_batches import plan as grouping_plan
    doc=grouping_plan(tmp_path,monkeypatch,dict(bucket=120),'--token-budget','64',
                      '--max-steps','2',search=None)
    assert doc['batching']['grouping']=='length-v1'
    assert '--packing bucket --token-budget 64' in doc['recommended_usage']
    assert {r['batching'] for r in doc['benchmark']['runs'] if r['mode']=='ddp'} >= {'bucket','bfd'}


def test_quick_flat_capacity_boundary_earns_one_midpoint(tmp_path,monkeypatch):
    from .test_planning_batches import plan as grouping_plan
    doc=grouping_plan(tmp_path,monkeypatch,{'fixed/2':200},search=None)
    assert doc['batch_size']==2 and doc['global_batch_size']==16


def test_notebook_magic_keeps_original_quick_cli_command(monkeypatch):
    from training import notebook
    seen=[]
    monkeypatch.setattr(notebook,'run_in_notebook',lambda argv:seen.append(argv))
    notebook.kai('plan cpt --data data/cpt --model Qwen/Qwen3.5-0.8B --optimizer mix --max-length 1024 --goal throughput --kai')
    assert seen[0][2:4]==['plan','cpt']
    _,args=options.parse(seen[0][3:])
    assert args.search=='quick' and args.kai and args.max_length==1024


def test_quick_all_failed_reports_no_recommendation_without_time_cap(tmp_path,monkeypatch,capsys):
    doc,calls=t4_plan(tmp_path,monkeypatch,False,fail=True,search=None)
    capsys.readouterr()
    b=doc['benchmark']
    assert not doc['recommendation'] and not doc.get('recommended_usage')
    assert b['budget_seconds'] is None and not b['budget_limited']
    assert b['selection_scope']=='no_completed_measurement'
    assert len({p['mode'] for _,p in calls})>=3
    assert b['search']['hierarchy']['deferred']>0
    assert b['workers_launched']==len(calls)
    with capsys.disabled():
        print('quick all failed:',len(calls),'actual launches, phases',b['workers_by_phase'])


def report_witness(tmp_path,monkeypatch):
    """Recreate the reported T4 failure/tie pattern; no physical CUDA."""
    from training.planning import budget,trials,tournament,compile_trials
    from training.plan_memory import GIB
    now=[100.]
    for module in (budget,trials,tournament,compile_trials):
        monkeypatch.setattr(module,'perf_counter',lambda:now[0])

    def simulated(layout,payload,row):
        size=payload['batch_size']
        kind=payload['linear_ce']['backend']
        # The estimator in this offline fixture admits smaller boundaries
        # than Kyle's measured device (8/4 rather than 16/8). Both
        # still recreate the observed excessive capacity warm-up failure.
        if ((layout.mode=='split' and size>=8) or (layout.mode=='fsdp2' and size>=4)):
            now[0]+=300
            return dict(status='timeout',timeout_phase='warmup',budget_exhausted=False)
        rate={'fsdp2':398.,'split':298.5,'single':200.,'ddp':380.,
              'cp':280.,'cp-fsdp2':270.}[layout.mode]
        if layout.mode=='fsdp2' and kind=='fused':
            rate=399.
        peak=(10.66 if layout.mode=='fsdp2' and kind=='fused' else
              9.76 if layout.mode=='fsdp2' else 10.50)
        # Fixed cold-process cost plus actual requested optimizer-update
        # work. This is a scheduling simulation, never a GPU time forecast.
        spec=payload['workload']; duration=spec['supervised_tokens']/rate
        samples=payload.get('samples',2)
        now[0]+=85+(samples+1)*duration
        return dict(row,tokens_per_second=rate,effective_tokens_per_second=spec['effective_tokens']/duration,
                    step_seconds=[duration]*samples,warmup_seconds=duration,setup_seconds=85.,
                    measured_peak_bytes=[int(peak*GIB)]*len(layout.cards),
                    startup_peak_bytes=[int(peak*GIB)]*len(layout.cards))

    # Keep this simulated matched-rival race within the corrected memory
    # envelope. The fixture models an alternate usable-memory inventory,
    # not a claim about the actual T4's allocator measurements.
    return t4_plan(tmp_path,monkeypatch,True,search=None,lengths=[1023]*320,
                   override=simulated,synthetic=True,free=15.2)


def test_quick_real_report_pattern_avoids_capacity_timeouts_and_rechecks_only_safest(tmp_path,monkeypatch,capsys):
    doc,calls=report_witness(tmp_path,monkeypatch)
    capsys.readouterr()
    b=doc['benchmark']
    work=sum(p['workload']['supervised_tokens']*(p.get('samples',2)+1) for _,p in calls)
    with capsys.disabled():
        print('report-shaped simulation:',len(calls),'launches;',b['elapsed_seconds'],
              'simulated seconds;',work,'requested supervised token-updates;',
              b['workers_by_phase'],'sample',b['sample'],
              'first pair',b['first_matched_comparison']['elapsed_seconds'])
    assert doc['recommendation']=='fsdp2' and doc['linear_ce']['backend']=='chunked'
    assert b['workers_launched']==len(calls)<=7 and b['workers_by_phase']['matched rechecks']==1
    assert b['workers_by_phase'].get('runtime tuning',0)<=1
    assert calls[0][1]['workload']['examples']==4 and calls[1][1]['workload']['examples']==4
    assert all(p['batch_size']<=4 for _,p in calls)
    assert len([p for _,p in calls if p['workload']['examples']>8 and p['workload']['kind']!='capacity-envelope'])<=1
    assert sum(p['workload']['kind']=='capacity-envelope' for _,p in calls)<=1
    assert b['workers_by_phase'].get('selected full update',0)==1
    # The regular selection budget remains small; a distinct final safety
    # witness may force maximum MTP depth even on the same physical rows.
    capacity_seconds=b.get('capacity_witness',{}).get('worker_seconds',0.)
    assert b['elapsed_seconds']-capacity_seconds<800  # deterministic scheduling simulation, not T4 wall-clock guarantee
    assert not any(r['status']=='timeout' for r in b['runs'])
    # Forecast changes can reserve a refinement rather than reject a
    # particular family by name. The actual invariant is that the slower
    # matched rival never incurs a larger-capacity worker.
    assert b['search']['quick']['capacity_deferred']
    slower = next(layout.mode for layout, _ in calls[:2] if layout.mode != 'fsdp2')
    assert sum(layout.mode == slower for layout, _ in calls) == 1
    assert b['first_matched_comparison']['worker']==2 and b['sample_limited']
    assert b['recheck']=='selected_recipe_verified' and not b.get('winner_unrechecked')
    assert next(r for r in b['runs'] if r.get('selected'))['quick_verified']
    json.dumps(doc,allow_nan=False)


def test_quick_uncertain_398_vs_399_chooses_measured_safer_recipe():
    from dataclasses import replace
    from training import plan_search
    from training.plan_memory import GIB,Peak
    from training.planning.layouts import Layout
    from .test_plan_training import card
    a,b=card(0,14.46),card(1,14.46)
    # Base has ample forecast clearance; the nominal 0.25% winner
    # has only 0.13 GiB after its forecast safety margin.
    base=Layout('fsdp2',(a,b),(Peak(5*GIB,10*GIB,2*GIB),)*2,
                linear_ce=dict(backend='chunked',chunk_size=512))
    challenger=replace(base,peaks=(Peak(5*GIB,int(12.33*GIB),2*GIB),)*2,linear_ce=dict(backend='fused'))
    def observed(rate,peak,verified):
        return dict(status='passed',tokens_per_second=rate,step_seconds=[1000/rate]*2,
                    effective_tokens=1000,supervised_tokens=1000,measured_peak_bytes=[int(peak*GIB)]*2,
                    startup_peak_bytes=[int(peak*GIB)]*2,cache='off',quick_verified=verified)
    rows=[observed(398.,9.76,True),observed(399.,10.66,False)]
    win,decision=plan_search.select_trial([base,challenger],rows,quick=True)
    assert win==base and decision=='near_tie' and rows[0]['selected']
    # Thorough ranking remains the original throughput-based ranking.
    assert plan_search.select_trial([base,challenger],rows)[0]==challenger
    rows[1]=observed(500.,10.66,False)
    assert plan_search.select_trial([base,challenger],rows,quick=True)[0]==challenger


def test_quick_short_sample_does_not_discard_untried_larger_strategy():
    from types import SimpleNamespace as NS
    from training.plan_memory import GIB,Peak
    from training.planning import quick_search
    from training.planning.layouts import Layout
    from training.planning.shortlist import Shortlist
    from .test_plan_training import card
    a,b=card(0,24),card(1,24)
    peaks=(Peak(8*GIB,10*GIB,GIB),)
    one=Layout('single',(a,),peaks,batches=batch_search.Batches(1),linear_ce=dict(backend='standard'))
    larger=Layout('fsdp2',(a,b),peaks*2,batches=batch_search.Batches(4),linear_ce=dict(backend='chunked',chunk_size=128))
    args=NS(stage='cpt',goal='throughput',search='quick',max_length=1024,_global_units=16)
    full=([1024]*16,[1023]*16); short=quick_search.initial_sample(args,full,2,[one,larger])
    assert len(short[0])==4
    shortlist=Shortlist([one,larger],{},full,args)
    state=quick_search.QuickSearch(shortlist,short,args,full_sample=full)
    p,phase,_=state.next([],[])
    assert p==one and phase=='initial'
    shortlist.attempted.add(id(p))
    p,phase,_=state.next([one],[dict(status='oom')])
    assert p==larger and phase=='rescue' and state.sample==full
