"""Plan's optional total deadline must never remove a worker watchdog."""
from collections import deque
from dataclasses import replace
import json
from math import inf
from training import experiment_report
from training.plan_memory import Peak
from training.planning import budget, options
from training.planning.full_update import prioritize_unproven
from training.planning.layouts import Layout
from . import test_open_budget
from .test_plan_autotune import plan
from .test_plan_training import card


def test_optional_total_clock_and_json_deadline(monkeypatch):
    now = [100.]
    monkeypatch.setattr(budget, 'perf_counter', lambda: now[0])
    _, args = options.parse(['cpt', '--batch-size', '1'])
    assert args.budget_seconds is None
    _, args = options.parse(['cpt', '--batch-size', '1', '--budget-seconds', '600'])
    assert args.budget_seconds == 600
    opened = budget.TrialBudget()
    limited = budget.TrialBudget(600)
    now[0] = 701.
    assert opened.deadline == opened.remaining == inf
    assert opened.screen_deadline() == inf and opened.can_start(inf, estimate=10000)
    assert opened.worker_deadline() is None and opened.worker_deadline(inf) is None
    assert opened.remaining_seconds is None
    assert opened.remaining_label() == 'no total time limit'
    assert args.gdn_probe_seconds is None
    assert limited.deadline == 700 and limited.remaining == 0
    assert not limited.can_start(limited.deadline) and limited.worker_deadline() == 700
    assert json.loads(json.dumps(opened.summary(), allow_nan=False))['budget_seconds'] is None
    assert not opened.summary()['budget_limited'] and limited.summary()['budget_limited']


def fallback_speed(payload):
    # Only the FSDP/serial backup can finish. Each worker's simulated wall
    # time is below its independent startup+timed duration, but three such
    # launches can exceed the old 600s whole-plan cap.
    if payload['mode'] in ('ddp', 'single'):
        return dict(status='oom', error='synthetic CUDA allocation failure')
    if payload['mode'] in ('cp', 'cp-fsdp2', 'split'):
        return dict(status='timeout', timeout_phase='startup', budget_exhausted=False)
    return 150


def test_public_plan_unlimited_reaches_a_real_backup_after_600_seconds(tmp_path, monkeypatch, capsys):
    doc, calls = plan(tmp_path, monkeypatch, fallback_speed, '--batch-size', '1',
                      '--gdn-kernels', 'off', seconds=201)
    report = doc['benchmark']
    assert report['budget_seconds'] is None and not report['budget_limited']
    assert report['elapsed_seconds'] > 600 and report['skipped_for_budget'] == 0
    assert doc['recommendation'] == 'fsdp2'
    assert all(p['end_by'] is None for p in calls)
    assert all(p['startup_timeout'] == 900 and p['measurement_timeout'] > 0 and p['progress_timeout'] for p in calls)
    assert report['workers_launched'] == len(calls) < 30
    assert any(r['mode'] == 'ddp' and r['status'] == 'oom' for r in report['runs'])
    assert any(r['mode'] == 'split' and r['status'] == 'timeout' for r in report['runs'])
    assert any(r['mode'] == 'fsdp2' and r.get('selected') and r['status'] == 'passed' for r in report['runs'])
    # Strict JSON rules and the same renderer as the notebook completion.
    json.dumps(doc, allow_nan=False)
    rendered = experiment_report.render('plan', [], doc)
    assert 'no total time limit' in rendered and 'Per-worker without progress' in rendered
    assert 'GDN probe: no separate time limit' in rendered and report['per_layout_timeout'] is None
    assert '/Nones' not in rendered and 'infs left' not in rendered
    capsys.readouterr()


def test_explicit_600_seconds_still_stops_all_workers_and_rechecks(tmp_path, monkeypatch):
    doc, calls = plan(tmp_path, monkeypatch, fallback_speed, '--batch-size', '1',
                      '--gdn-kernels', 'off', '--budget-seconds', '600', seconds=201)
    report = doc['benchmark']
    assert report['budget_seconds'] == 600 and report['budget_limited']
    assert report['elapsed_seconds'] <= 600 and len(calls) <= 3
    assert all(p['end_by'] is not None and p['end_by'] <= 700 for p in calls)
    assert not doc.get('recommendation') and not doc.get('recommended_usage')


def test_unlimited_gdn_cold_probe_still_falls_back_once(tmp_path, monkeypatch):
    def speed(payload):
        if payload['gdn_kernels'] == 'auto':
            return dict(status='timeout', timeout_phase='gdn_probe', error='cold probe')
        return 120

    doc, calls = plan(tmp_path, monkeypatch, speed, '--batch-size', '1', seconds=205)
    assert calls[0].get('probe_seconds') is None and calls[0]['progress_timeout']
    assert calls[1]['mode'] == calls[0]['mode'] and calls[1]['gdn_kernels'] == 'off'
    assert all(p['end_by'] is None for p in calls)
    assert sum(p['gdn_kernels'] == 'auto' for p in calls) == 1
    assert doc['benchmark']['gdn_fallback']['timeout_phase'] == 'gdn_probe'
    assert '--gdn-kernels off' in doc['recommended_usage']


def test_unlimited_finalist_compile_trials_keep_independent_worker_windows(tmp_path, monkeypatch):
    def speed(p):
        if p.get('compile_mode') in ('mlp', 'block'):
            return dict(rate=170, compile=dict(graphs=1, stable=True, coverage_verified=True))
        return 100 if p['mode'] == 'single' else 120
    doc, calls = plan(tmp_path, monkeypatch, speed, '--batch-size', '1', '--compile', 'auto', devices=1)
    compiled = [p for p in calls if p.get('compile_mode') in ('mlp', 'block')]
    assert {p['compile_mode'] for p in compiled} == {'mlp', 'block'}
    assert all(p['end_by'] is None and p['startup_timeout'] > 0 and p['measurement_timeout'] > 0 for p in calls)
    assert not doc['benchmark']['budget_limited']
    json.dumps(doc, allow_nan=False)


def test_failed_collective_cannot_starve_untried_fit_family():
    cards = (card(0, 22), card(1, 22))
    ddp = Layout('ddp', cards, (Peak(6, 8, 2),) * 2)
    cp = replace(ddp, mode='cp')
    cp_other = replace(cp, linear_ce=dict(backend='chunked', chunk_size=64))
    fsdp = replace(ddp, mode='fsdp2')
    mp = replace(ddp, mode='split', cuts=(2,))
    pending = deque([cp, cp_other, fsdp, mp])
    prioritize_unproven(pending, [ddp], [dict(status='oom')])
    assert pending.popleft() == mp
    prioritize_unproven(pending, [ddp, mp], [dict(status='oom'), dict(status='timeout')])
    assert pending.popleft() == fsdp
    prioritize_unproven(pending, [ddp, mp, fsdp], [dict(status='oom'), dict(status='timeout'), dict(status='passed')])
    assert list(pending) == [cp, cp_other]


def test_legacy_fixed_window_caller_still_stops_stalled_startup_and_measurement():
    fixture = test_open_budget.TrialProgressTests()
    now, failure, stopped = fixture.simulate([], finish=100., progress_timeout=False,
                                             startup_timeout=10., timeout=5.)
    assert now == 10 and stopped and failure['timeout_phase'] == 'startup'
    assert not failure['budget_exhausted']
    now, failure, stopped = fixture.simulate(
        [(4., dict(name='Measuring', timing=True, completed=1))], finish=100.,
        progress_timeout=False, startup_timeout=10., timeout=5.)
    assert now == 9 and stopped and failure['timeout_phase'] == 'measurement'
    assert not failure['budget_exhausted'] and 'measurement limit' in failure['error']


def test_fit_trials_share_the_same_open_budget_and_report(tmp_path, monkeypatch):
    doc, calls = plan(tmp_path, monkeypatch, lambda p: 100, '--goal', 'fit', '--batch-size', '1')
    assert calls and all(p['end_by'] is None for p in calls)
    assert doc['benchmark']['budget_seconds'] is None
    assert 'no total time limit' in experiment_report.render('plan', [], doc)
    json.dumps(doc, allow_nan=False)


def test_long_gdn_probe_crosses_old_startup_and_probe_limits_without_fallback(tmp_path, monkeypatch):
    def rate(payload):
        assert payload.get('probe_seconds') is None
        assert payload['startup_timeout'] == 900 and payload['progress_timeout']
        assert payload['plan_gdn_progress']
        return 175

    doc, calls = plan(tmp_path, monkeypatch, rate, '--batch-size', '1', seconds=500)
    assert calls and all(p['gdn_kernels'] == 'auto' for p in calls)
    assert doc['recommendation'] and 'gdn_fallback' not in doc['benchmark']
    assert doc['benchmark']['elapsed_seconds'] >= 500


def test_long_gdn_compile_actual_progress_not_passive_liveness():
    fixture = test_open_budget.TrialProgressTests()
    phases = [(1., dict(name='Probing Gated DeltaNet')),
              (400., dict(name='GDN +400s | compiled candidate 1')),
              (800., dict(name='GDN +800s | compiled candidate 2')),
              (1100., dict(name='GDN +1100s | finished')),
              (1150., dict(name='Measuring', timing=True, completed=1)),
              (1200., dict(name='Measuring', completed=2))]
    now, failure, stopped = fixture.simulate(phases, finish=1250., startup_timeout=900., timeout=120.)
    assert now == 1250 and failure is None and not stopped
    heartbeats = [(float(t), dict(name='GDN +heartbeat', progress=False)) for t in range(100, 1200, 100)]
    now, failure, stopped = fixture.simulate(phases[:1]+heartbeats, finish=1250., startup_timeout=900.)
    assert now == 901 and stopped and failure['timeout_phase'] == 'gdn_probe'
    assert 'No worker progress' in failure['error']
    now, failure, stopped = fixture.simulate(phases, finish=1250., end_by=650., startup_timeout=900.)
    assert now == 650 and stopped and failure['budget_exhausted']


def test_explicit_probe_cap_is_opt_in_and_kept_on_rechecks(tmp_path, monkeypatch):
    doc, calls = plan(tmp_path, monkeypatch, lambda _: 110, '--batch-size', '1',
                      '--gdn-probe-seconds', '75', '--benchmark-startup-timeout', '500')
    assert doc['recommendation']
    assert all(p['probe_seconds'] == 75 and p['startup_timeout'] == 500 for p in calls)
    assert doc['benchmark']['gdn_probe_seconds'] == 75
    fixture = test_open_budget.TrialProgressTests()
    now, failure, stopped = fixture.simulate(
        [(1., dict(name='Probing Gated DeltaNet', probe_seconds=75)),
         (50., dict(name='GDN +49s | advanced candidate', probe_seconds=26))],
        finish=500., startup_timeout=500.)
    assert now == 76 and stopped and failure['timeout_phase'] == 'gdn_probe'
