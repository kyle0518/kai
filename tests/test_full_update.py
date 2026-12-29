"""The short race screens candidates. Only equal full updates can settle a close race."""
import pytest

from training import plan_training
from .test_plan_autotune import plan
from .test_plan_training import card


def test_memory_retry_does_not_strand_close_finalists_behind_secondary_controls():
    from collections import deque
    from dataclasses import replace
    from types import SimpleNamespace as NS
    from training.planning.batch_search import Batches
    from training.planning.full_update import prioritize_retries, reserve_for_finalists

    args = NS(stage='cpt')
    clock = NS(typical=56., remaining=378.)
    ddp = plan_training.Layout('ddp', (card(0, 22), card(1, 22)), (), batches=Batches(1))
    retry = replace(ddp, linear_ce=dict(backend='chunked', chunk_size=64))
    fsdp = replace(ddp, mode='fsdp2')
    pipeline = replace(ddp, mode='split', mp_pipeline=True)
    serial = replace(pipeline, mp_pipeline=False)
    single = replace(ddp, mode='single', cards=(ddp.cards[0],))
    pending = deque([serial, single, retry])
    profiles = [ddp, fsdp, pipeline]
    reports = [dict(status='oom')]
    for rate, duration, accumulation in [(452.8, 62., 8), (392., 50., 16)]:
        reports.append(dict(status='passed', tokens_per_second=rate, step_seconds=[4092 / rate] * 2,
                            worker_seconds=duration, batch_size=1, trial_global_batch_size=4,
                            global_batch_size=16, gradient_accumulation=accumulation))
    prioritize_retries(pending, profiles, reports)
    assert pending.popleft() == retry
    clock.remaining -= 25.
    reserved = reserve_for_finalists(args, [*profiles, retry], [*reports, dict(status='oom')], pending, None, clock)
    assert round(reserved) == 316 and clock.remaining - reserved < clock.typical
    assert list(pending) == [serial, single]


def test_slow_optional_control_cannot_invade_the_reserved_update_window(tmp_path, monkeypatch):
    from training.planning import batch_search
    original = batch_search.screen

    def order(layouts):
        first, later = original(layouts)
        first.sort(key=lambda p: (p.mode not in ('ddp', 'fsdp2'), p.mode != 'ddp'))
        return first, later

    monkeypatch.setattr(batch_search, 'screen', order)
    doc, calls = plan(tmp_path, monkeypatch, race, '--batch-size', '1', '--budget-seconds', '82', seconds=6, free=22)
    report = doc['benchmark']
    assert report['full_update']['status'] == 'measured'
    single = next(p for p in calls if p['mode'] == 'single')
    assert single['end_by'] < 182 - 4 * 6
    assert report['full_update']['available_seconds'] >= report['full_update']['estimated_seconds']


def race(p):
    if p['mode'] == 'ddp':
        return 130 if p['workload']['examples'] < 16 else 112
    if p['mode'] == 'fsdp2':
        return 125 if p['workload']['examples'] < 16 else 145
    return 62


@pytest.mark.parametrize('prepared', [True, False])
def test_full_training_update_can_reverse_order(tmp_path, monkeypatch, capsys, prepared):
    doc, calls = plan(tmp_path, monkeypatch, race, '--batch-size', '1', '--benchmark-cache', str(tmp_path),
                      prepared=prepared, lengths=[31, 63, 52, 16] * 40, free=22)
    b = doc['benchmark']
    assert doc['parallelism'] == 'fsdp2' and b['recheck'] == 'order_reversed'
    assert doc['trial_global_batch_size'] == doc['global_batch_size'] == 16
    assert b['full_update']['status'] == 'measured' and 'batch_warning' not in doc
    assert b['microbatches_per_step'] == doc['gradient_accumulation'] == 8
    rows = [r for r in b['runs'] if not r['screening_only']]
    assert {r['mode'] for r in rows} == {'ddp', 'fsdp2'}
    assert all(r['screening_examples'] == 4 and len(r['step_seconds']) == 3 for r in rows)
    assert all(r['trial_supervised_tokens'] == r['supervised_tokens'] == b['full_update']['supervised_tokens']
               for r in rows)
    assert all(r['trial_global_batch_size'] == 4 for r in b['runs'] if r['screening_only'])
    full = [p for p in calls if p['workload']['examples'] == 16]
    assert [p['mode'] for p in full[:2]] == ['fsdp2', 'ddp']
    expected = full[0]['workload']['ranks']
    assert all(p['workload']['ranks'] == expected and 'benchmark_cache' not in p for p in full)
    assert all(p['microbatches'] == len(expected[0]) == 8 for p in full)
    assert '--gradient-accumulation 8' in doc['recommended_usage']
    capsys.readouterr()
    plan_training.print_report(doc)
    text = capsys.readouterr().out
    assert 'Full update | 16 examples' in text and 'screen only' in text
    assert 'Trial uses 2 microbatches' not in text and 'Single GPU baseline' not in text


def test_explicit_global_batch_already_timed(tmp_path, monkeypatch):
    doc, calls = plan(tmp_path, monkeypatch, race, '--global-batch-size', '16')
    assert all(p['workload']['examples'] == 16 for p in calls)
    assert 'full_update' not in doc['benchmark']


def test_no_partial_promotion_when_budget_is_too_small(tmp_path, monkeypatch, capsys):
    doc, calls = plan(tmp_path, monkeypatch, race, '--batch-size', '1', '--budget-seconds', '60', seconds=6, free=22)
    assert doc['benchmark']['full_update']['status'] == 'skipped'
    assert all(p['workload']['examples'] == 4 and p['end_by'] <= 160 for p in calls)
    assert doc['trial_global_batch_size'] == 4 and doc['global_batch_size'] == 16
    assert 'reserved_full_update_seconds' not in doc['benchmark']
    capsys.readouterr()
    plan_training.print_report(doc)
    assert 's needed,' in capsys.readouterr().out


@pytest.mark.parametrize('budget,reserved', [(72, True), (150, False)])
def test_single_gpu_control_cannot_spend_the_last_slot_for_a_full_pair(
        tmp_path, monkeypatch, budget, reserved, capsys):
    from training.planning import batch_search

    # Model the parallel-first order of the real hardware shortlist. The tiny
    # fixture has no layer costs, so its equal work estimates are unordered.
    # A near-fit DDP retains the distinct pipeline candidate (6s), so at
    # 72s roughly 54s remain for both full-update controls (52.4s needed).
    original = batch_search.screen

    def parallel_first(layouts):
        first, later = original(layouts)
        first.sort(key=lambda p: (p.mode not in ('ddp', 'fsdp2'), p.mode != 'ddp'))
        return first, later

    monkeypatch.setattr(batch_search, 'screen', parallel_first)
    doc, calls = plan(tmp_path, monkeypatch, race, '--batch-size', '1', '--budget-seconds', str(budget), seconds=6, free=22)
    report = doc['benchmark']
    assert ('reserved_full_update_seconds' in report) is reserved
    assert any(p['mode'] == 'single' for p in calls) is not reserved
    assert report['full_update']['status'] == 'measured'
    assert report['full_update']['samples'] == (2 if reserved else 3)
    assert doc['parallelism'] == 'fsdp2' and doc['trial_global_batch_size'] == 16
    assert report['elapsed_seconds'] <= budget
    capsys.readouterr()
    plan_training.print_report(doc)
    assert ('Deferred screening' in capsys.readouterr().out) is reserved


def test_only_secondary_batch_sweeps_can_yield_the_last_full_pair_slot():
    from dataclasses import replace
    from types import SimpleNamespace as NS
    from training.planning.batch_search import Batches
    from training.planning.full_update import reserve_for_finalists

    args = NS(stage='cpt')
    clock = NS(typical=45., remaining=340.)
    fsdp = plan_training.Layout('fsdp2', (card(0, 22), card(1, 22)), (), batches=Batches(1))
    pipeline = replace(fsdp, mode='split', mp_pipeline=True)
    rows = [dict(status='passed', batch_size=1, gradient_accumulation=n, global_batch_size=16,
                 trial_global_batch_size=4, tokens_per_second=409.2, worker_seconds=45.,
                 step_seconds=[10., 10.], warmup_seconds=10.) for n in (8, 16)]

    def reserve(*pending):
        return reserve_for_finalists(args, [fsdp, pipeline], rows, pending, None, clock)

    bigger = replace(fsdp, batches=Batches(2))
    assert reserve(bigger, replace(pipeline, batches=Batches(2))) == pytest.approx(297.)
    assert reserve(bigger, replace(bigger, mode='ddp')) is None
    assert reserve(bigger, replace(fsdp, linear_ce=dict(backend='chunked', chunk_size=64))) is None
    assert reserve(replace(bigger, batches=Batches(2, 'bfd', 4096))) is None
    args.compare_streamed = True
    assert reserve(bigger) is None


def test_promoted_single_microbatch_reopens_delayed_sync_and_prefetch(tmp_path):
    from types import SimpleNamespace as NS
    from training.planning.compile_trials import Finalist
    from training.planning.full_update import FullUpdate

    args = NS(h2d_prefetch='auto', stage='cpt', max_steps=5, data=tmp_path)
    layout = NS(mode='fsdp2', mp_pipeline=False, activation_options=(), fsdp_prefetch_slot=0)
    row = dict(gradient_accumulation=4, tokens_per_second=100., supervised_tokens=30,
               microbatches_per_step=1, trial_global_batch_size=2)
    contender = Finalist(args, 0, layout, row, ('0,1', dict(microbatches=1)), reuse_snapshot=False)
    assert not contender.prefetch and contender.sharding == ['keep']
    contender.payload.update(microbatches=4, measurement_timeout=60,
                             workload=dict(examples=8, effective_tokens=120, supervised_tokens=120,
                                           sequences_per_batch=1., padding_ratio=0.))
    FullUpdate(args, None, {}).promote(contender)
    assert contender.prefetch and 'accumulate' in contender.sharding
    assert contender.tokens == 600


@pytest.mark.parametrize('failure', ['oom', 'unmatched', 'timeout', 'total_budget'])
def test_half_pair_never_mixes_short_and_full_timings(tmp_path, monkeypatch, failure):
    def speed(p):
        if p['mode'] == 'ddp' and p['workload']['examples'] == 16:
            if failure == 'unmatched':
                return dict(rate=999, supervised_tokens=1)
            return dict(status='timeout' if failure == 'total_budget' else failure,
                        budget_exhausted=failure == 'total_budget')
        return race(p)

    flags = ('--budget-seconds', '600') if failure == 'total_budget' else ()
    doc, _ = plan(tmp_path, monkeypatch, speed, '--batch-size', '1', *flags, free=22)
    b = doc['benchmark']
    assert b['full_update']['status'] == 'incomplete'
    assert doc['trial_global_batch_size'] == 4
    assert all(r['trial_global_batch_size'] == 4 for r in b['runs'])
    assert all(r['tokens_per_second'] < 140 for r in b['runs'])
    if failure == 'total_budget':
        # A true whole-plan cutoff is not evidence that an earlier pass failed.
        assert next(r for r in b['runs'] if r['mode'] == 'ddp')['status'] == 'passed'
    else:
        assert doc['parallelism'] == 'fsdp2'
        assert next(r for r in b['runs'] if r['mode'] == 'ddp')['status'] == failure


def test_small_dataset_never_repeats_rows_to_manufacture_a_full_batch(tmp_path, monkeypatch):
    doc, calls = plan(tmp_path, monkeypatch, race, '--batch-size', '1', lengths=[63] * 9, free=22)
    assert doc['benchmark']['full_update']['reason'] == 'too few training rows'
    assert all(p['workload']['examples'] == 4 for p in calls)
