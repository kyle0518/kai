"""Default quick Plan uses a few actual matched workers, not a total time cap."""
import json
import shlex

import pytest

from training import experiment_report
from training.planning import batch_search, options
from .test_plan_autotune import plan
from .test_plan_hierarchy import t4_plan


@pytest.mark.parametrize('kai,old_workers', [(False,43),(True,36)])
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
    # The initial small-batch race must not exclude a much larger competing
    # FSDP or MP capacity. Both boundary recipes in this fixture matter.
    fixed=[r for r in b['runs'] if r['screening_round']=='capacity']
    assert {r['mode'] for r in fixed}==({'split','fsdp2'} if kai else {'split','ddp'})
    assert doc['batch_size']==(4 if kai else 8) and doc['recommendation']==('fsdp2' if kai else 'split')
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
