"""Bounded physical-strategy search with pinned model metadata and mock timings."""
from contextlib import nullcontext
from dataclasses import replace
import json

import pytest

from kai_model import ce
from training import cli, kernels, plan_benchmark, plan_eta, plan_training
from training.plan_memory import GIB, Peak
from training.planning import batch_search, checkpoint_trials
from training.planning.layouts import Layout
from training.planning.shortlist import Shortlist
from .test_plan_training import card


def t4_plan(tmp_path, monkeypatch, kai=False, fail=False, search='thorough', *, lengths=None, override=None,
            synthetic=False, free=14.46):
    cards = [plan_training.GPU(i, 'Tesla T4', int(free*GIB), int((free+.10)*GIB),
                               False, True, False, 40, ()) for i in range(2)]
    if not synthetic:
        (tmp_path / 'train.jsonl').touch()
    lengths = lengths or [1023,900,512,260,1022,140,850,670]*40
    targets = plan_eta.Targets(len(lengths), sum(lengths), lengths.__getitem__)
    monkeypatch.setattr(plan_training, 'detect', lambda _: (cards, 2, True, []))
    monkeypatch.setattr(plan_eta, 'prepared_targets', lambda *_: nullcontext(targets))
    monkeypatch.setattr(ce, 'fused_availability', lambda: dict(installed=True, version='0.8.7'))
    monkeypatch.setattr(kernels, 'for_model', lambda *_, **__: ())
    monkeypatch.setattr(kernels, 'installed', lambda *_: None)
    monkeypatch.setattr(checkpoint_trials, 'available_host_bytes', lambda: 8*GIB)
    from training import host_memory
    monkeypatch.setattr(host_memory, 'available_bytes', lambda: 64*GIB)
    calls = []

    def worker(layout, visible, *, payload, **kw):
        calls.append((layout, payload.copy()))
        if fail:
            return dict(status='oom' if layout.mode == 'ddp' else 'timeout', budget_exhausted=False)
        # Scheduling witnesses only: these rates are not actual T4 measurements.
        rate = {'ddp':190, 'single':110, 'split':145, 'cp':135, 'fsdp2':160, 'cp-fsdp2':125}[layout.mode]
        rate *= 1.24 if layout.mp_pipeline else 1
        rate *= 1 + .055*min(5, payload['batch_size']-1)
        spec = payload['workload']
        peaks = [max(0, min(p.estimated, gpu.free-p.margin)) for p, gpu in zip(layout.peaks, layout.cards)]
        row = dict(status='passed', tokens_per_second=rate, measured_peak_bytes=peaks, startup_peak_bytes=peaks,
                    activation_offload_exercised=True, offloaded_bytes=128 << 20,
                    activation_offload_timed=dict(moved_bytes=128 << 20), gdn_dispatch=['torch'], cache='off',
                    effective_tokens=spec['effective_tokens'], supervised_tokens=spec['supervised_tokens'],
                    step_seconds=[spec['supervised_tokens']/rate]*payload.get('samples',2),
                    warmup_seconds=1., setup_seconds=1.,
                    effective_tokens_per_second=rate*spec['effective_tokens']/spec['supervised_tokens'])
        return override(layout,payload,row) if override else row

    monkeypatch.setattr(plan_benchmark, 'worker_command', worker)
    doc = cli.main(['plan','cpt','--data',str(tmp_path),'--model','Qwen/Qwen3.5-0.8B',
                    '--optimizer','mix','--max-length','1024','--goal','throughput','--json',
                    *(['--kai'] if kai else []), *(['--search',search] if search else [])])
    return doc, calls


@pytest.mark.parametrize('kai,old_initial,old_workers', [(False, 45, 206), (True, 18, 107)])
def test_actual_t4_model_shape_has_a_small_initial_screen(tmp_path, monkeypatch, capsys, kai, old_initial, old_workers):
    doc, calls = t4_plan(tmp_path, monkeypatch, kai)
    capsys.readouterr()
    report = doc['benchmark']
    search, hierarchy = report['search'], report['search']['hierarchy']
    with capsys.disabled():
        print('KAI', kai, 'estimated', search['estimated'], 'eligible', search['eligible'],
              'retained', search['shortlisted'], 'initial', search['initial_trials'],
              'rounds', hierarchy['rounds'], 'deferred', hierarchy['deferred'],
              'measured', search['measured'], 'launches', report['workers_launched'],
              'phases', report['workers_by_phase'],
              'first matched comparison worker', report['first_matched_comparison']['worker'])
    initial = hierarchy['rounds']['initial']
    assert initial['planned'] == search['initial_trials'] <= 2*hierarchy['strategies']
    assert initial['planned'] < old_initial / 2
    assert report['workers_launched'] == len(calls) < old_workers * .4
    assert hierarchy['rounds']['capacity']['planned'] <= 4*hierarchy['strategies']
    assert hierarchy['rounds']['refinement']['planned'] <= batch_search.REFINEMENT_PER_LEADER + batch_search.REFINEMENT_PER_RUNNER
    assert hierarchy['deferred'] > 0 and not report['budget_limited']
    assert doc['recommendation'] and all(p['end_by'] is None for _, p in calls)
    assert sum(report['workers_by_phase'].values()) == len(calls)
    assert report['first_completed_trial']['worker'] < report['first_matched_comparison']['worker'] <= 5
    assert 0 <= report['first_matched_comparison']['elapsed_seconds'] <= report['elapsed_seconds']
    assert doc['parameters'] == (813585767 if kai else 752393024)
    assert doc['optimizer'] == 'mix' and doc['max_length'] == 1024
    json.dumps(doc, allow_nan=False)


def test_failed_search_cannot_replay_every_deferred_recipe():
    from types import SimpleNamespace as NS
    cards = (card(0, 24), card(1, 24))
    base = Layout('fsdp2', cards, (Peak(8*GIB,10*GIB,GIB),)*2,
                  batches=batch_search.Batches(1), linear_ce=dict(backend='chunked', chunk_size=512))
    layouts = [replace(base, linear_ce=dict(backend='chunked', chunk_size=n),
                       activation_options=((f'{mode}', base.peaks),))
               for n in (512,256,128,64,32) for mode in ('off','mixer','mlp','alternate')]
    scan = Shortlist(layouts, {}, None, NS(stage='cpt',goal='throughput'))
    first, later = batch_search.screen(scan.shortlisted)
    scan.attempted.update(map(id, first))
    scan.hierarchy_pending.update(map(id, later))
    rescued = []
    while (p := scan.fallback()) is not None:
        rescued.append(p)
        scan.attempted.add(id(p))
    assert len(first) <= 2
    assert 0 < len(rescued) <= batch_search.RESCUE_PER_STRATEGY
    assert len(scan.attempted) < len(layouts)


def test_distinct_hardware_and_capacity_are_not_lost():
    # Exact GPU order and type remain distinct, but arbitrary MP cuts and
    # CE tile permutations never multiply the initial queue.
    g0, g1, g2 = card(0, 24), card(1, 24), card(2, 40, name='fast')
    b = batch_search.Batches
    peaks = (Peak(8*GIB,10*GIB,GIB),)*2
    base = Layout('split', (g0,g1), peaks, cuts=(2,), batches=b(1),
                  linear_ce=dict(backend='chunked', chunk_size=512))
    layouts = [replace(base, cards=cards, cuts=(cut,), batches=b(size),
                       linear_ce=dict(backend=backend, chunk_size=128))
               for cards in ((g0,g1),(g0,g2)) for cut in (1,2,3)
               for size in (1,2,4) for backend in ('chunked','streamed')]
    first, later = batch_search.screen(layouts)
    assert len(first) == 2
    assert len({batch_search.strategy(p) for p in first}) == 2
    rows = [dict(status='passed', tokens_per_second=100 if p.cards[-1] == g1 else 80) for p in first]
    capacity = batch_search.finalists(later, first, rows, ([16]*8,[15]*8))
    assert {(p.cards[-1].index,p.batches.size) for p in capacity} == {(1,4),(2,4)}


def test_all_failed_t4_search_stops_after_bounded_rescues(tmp_path, monkeypatch, capsys):
    doc, calls = t4_plan(tmp_path, monkeypatch, fail=True)
    capsys.readouterr()
    report = doc['benchmark']
    hierarchy = report['search']['hierarchy']
    assert not doc['recommendation'] and not doc.get('recommended_usage')
    assert hierarchy['rescues_admitted'] <= hierarchy['rescue_strategies'] * batch_search.RESCUE_PER_STRATEGY
    assert hierarchy['deferred'] > 0 and report['workers_launched'] < 55
    assert hierarchy['rounds']['refinement']['planned'] == 0
    assert sum(report['workers_by_phase'].values()) == len(calls)
    assert any(p['mode']=='split' and not p['mp_pipeline'] for _,p in calls)
    with capsys.disabled():
        print('T4 all failed:', 'attempted', report['search']['measured'],
              'launches', report['workers_launched'], 'unmeasured', hierarchy['deferred'])


def test_symmetric_gpu_orders_share_initial_strategy_but_asymmetry_does_not():
    a,b = card(0,24), card(1,24)
    peaks = (Peak(8*GIB,10*GIB,GIB),)*2
    mp=Layout('split',(a,b),peaks,cuts=(2,),batches=batch_search.Batches(1),
              linear_ce=dict(backend='chunked',chunk_size=512))
    reverse=replace(mp,cards=(b,a),cuts=(3,))
    assert batch_search.strategy(mp)==batch_search.strategy(reverse)
    assert batch_search.placement(mp)!=batch_search.placement(reverse)
    unequal=replace(mp,cards=(a,replace(b,free=b.free-GIB)))
    peer=replace(mp,cards=(replace(a,peers=(1,)),b))
    assert batch_search.strategy(unequal)!=batch_search.strategy(mp)
    assert batch_search.strategy(peer)!=batch_search.strategy(mp)
    first,later=batch_search.screen([mp,reverse,unequal,peer])
    assert len(first)==3 and len(later)==1


def test_failed_base_must_first_prove_rescue_before_big_batch():
    from types import SimpleNamespace as NS

    a,b = card(0,24),card(1,24)
    p = Layout('fsdp2',(a,b),(Peak(8*GIB,10*GIB,GIB),)*2,
               batches=batch_search.Batches(1),linear_ce=dict(backend='standard'))
    rescue=replace(p,linear_ce=dict(backend='chunked',chunk_size=128),
                   activation_options=(('off',p.peaks),))
    future=replace(rescue,batches=batch_search.Batches(4))
    scan=Shortlist([p,rescue,future],{},None,NS(stage='cpt',goal='throughput'))
    sample=([16]*8,[15]*8)
    initial=[p]
    reports=[dict(status='oom')]
    scan.attempted.add(id(p))
    later=[rescue,future]
    capacity=scan.narrow(later,initial,reports,sample)
    assert capacity==[rescue]
    scan.attempted.add(id(rescue))
    assert scan.narrow([future],[p,rescue],[reports[0],dict(status='oom')],sample,reopen=True)==[]
    promoted=scan.narrow([future],[p,rescue],[reports[0],dict(status='passed',tokens_per_second=100)],
                         sample,reopen=True)
    assert promoted==[future]
    assert scan.capacity_counts[batch_search.strategy(p)]==2


def test_plain_segmented_singletons_are_not_special_memory_probes():
    a = card(0,24)
    base=Layout('single',(a,),(Peak(8*GIB,10*GIB,GIB),),
                batches=batch_search.Batches(1),linear_ce=dict(backend='standard'))
    segmented=replace(base,batches=batch_search.Batches(1,'bfd',64),required_varlen_attention='segmented')
    native=replace(segmented,required_varlen_attention='native')
    rows=[dict(status='passed',tokens_per_second=100)]
    assert batch_search.finalists([segmented],[base],rows,([35,60,62],[34,59,61])) == []
    assert batch_search.finalists([native],[base],rows,([35,60,62],[34,59,61])) == [native]


def test_observed_oom_only_defers_greater_identical_memory_path():
    a=card(0,24)
    base=Layout('single',(a,),(Peak(8*GIB,10*GIB,GIB),),
                batches=batch_search.Batches(1),linear_ce=dict(backend='chunked',chunk_size=128))
    larger=replace(base,batches=batch_search.Batches(2),peaks=(Peak(8*GIB,13*GIB,GIB),))
    smaller=replace(base,linear_ce=dict(backend='chunked',chunk_size=64))
    streamed=replace(base,linear_ce=dict(backend='streamed',chunk_size=128))
    saved=replace(larger,activation_checkpointing='offload')
    assert batch_search.memory_retry_dominated(base,larger)
    assert not any(batch_search.memory_retry_dominated(base,p) for p in (smaller,streamed,saved))

def test_explicit_requested_loss_arm_can_promote_nonleader():
    cards=[card(i,24,name=f'g{i}') for i in range(3)]
    a,b,c=[Layout('single',(gpu,),(Peak(8*GIB,10*GIB,GIB),),
                  linear_ce=dict(backend='standard')) for gpu in cards]
    requested=replace(c,linear_ce=dict(backend='fused-hybrid',chunk_size=128))
    rows=[dict(status='passed',tokens_per_second=v) for v in (160,150,100)]
    assert batch_search.refinements([requested],[a,b,c],rows,None,requested=('fused-hybrid',))==[requested]


def test_runtime_refinement_stops_only_after_relevant_negative_evidence():
    from training.planning.compile_trials import Finalist

    finalist = object.__new__(Finalist)
    finalist.report = {'runs': [
        dict(fsdp_policy='keep', prefetch_depth=0, status='passed', comparison=dict(verdict='SIMILAR')),
        dict(fsdp_policy='accumulate', prefetch_depth=0, status='passed', comparison=dict(verdict='SLOWER')),
    ]}
    settings = dict(fsdp_policy='full', prefetch_depth=0)
    assert finalist.redundant_refinement(settings, dict(fsdp_policy='keep-accumulate'))
    finalist.report['runs'][1]['comparison']['verdict'] = 'INCONCLUSIVE'
    assert finalist.redundant_refinement(settings, dict(fsdp_policy='keep-accumulate')) is None
    finalist.report['runs'] = [dict(fsdp_policy='full', prefetch_depth=1, status='failed',
                                   error='Worker did not exercise CPU prefetch')]
    assert finalist.redundant_refinement(settings, dict(prefetch_depth=2))
    finalist.report['runs'][0].update(status='passed', error=None)
    assert finalist.redundant_refinement(settings, dict(prefetch_depth=2)) is None


def test_partial_search_report_keeps_non_timing_evidence(capsys):
    from training.planning.display import print_search
    print_search(dict(runs=[], search=dict(estimated=5,eligible=3,shortlisted=2,rescued=0,
                                           completed=0,measured=1,pruned={'insufficient VRAM':2})),True)
    output=capsys.readouterr().out
    assert '5 estimated' in output and 'insufficient VRAM' in output
    assert 'Trial workers' not in output
