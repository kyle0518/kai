"""Progress is a display of observed work, not a new search heuristic."""
import io
import json
import os
from unittest.mock import patch

from training import cli, plan_benchmark, progress_style
from training.planning import budget, trial_progress
from .test_plan_autotune import plan


def test_adaptive_progress_does_not_invent_a_total(monkeypatch):
    now = [100.]
    monkeypatch.setattr(budget, 'perf_counter', lambda: now[0])
    monkeypatch.setattr(trial_progress, 'perf_counter', lambda: now[0])
    clock = budget.TrialBudget()
    progress = progress_style.CommandProgress('Plan', 5, stream=io.StringIO())
    progress.stage(4, 'Layout trials', 'Starting')
    reports = []
    clock.display = trial_progress.TrialDisplay(clock, progress, reports)
    view = trial_progress.worker_view(clock, progress, 'FSDP2 fused-deferred/auto fixed/2', 'quick initial',
                                      queued=0)
    now[0] += 180
    text = view.detail('Probing Gated DeltaNet forward/backward (180s in this stage)')
    assert '0 workers completed' in text and '0 additional queued now' in text
    assert 'future total unknown' in text and 'search elapsed 180s' in text
    assert 'no completed comparable trial' in text and 'Current: worker #1' in text
    assert 'worker elapsed 180s' in text and 'Gated DeltaNet' in text
    assert '%' not in text
    clock.record(100, dict(status='passed'), phase='initial')
    reports.append(dict(mode='fsdp2', status='passed', batching='fixed/2', tokens_per_second=398,
                        linear_ce=dict(backend='chunked', chunk_size=256), trial_global_batch_size=4))
    reports.append(dict(mode='ddp', status='passed', tokens_per_second=900, screening_only=True))
    view = trial_progress.worker_view(clock, progress, 'FSDP2 fixed/2', 'matched rechecks')
    now[0] += 6
    text = view.detail('Measuring', (1, 2, 'timed updates'))
    assert '1 workers completed' in text and 'initial 1' in text
    assert 'Current: worker #2 | matched rechecks' in text
    assert 'FSDP2 chunked/256 fixed/2 | 398 supervised tok/s' in text
    assert '1/2 timed updates' in text and '900' not in text


def test_public_plan_live_notebook_dashboard_matches_json_search(tmp_path, monkeypatch, capsys):
    flags = ('--search', 'quick', '--batch-size', '1', '--gdn-kernels', 'off')
    speed = lambda p: 160 if p['mode'] == 'ddp' else 100
    reference, reference_calls = plan(tmp_path, monkeypatch, speed, *flags)
    capsys.readouterr()
    actual_cli = cli.main

    def with_live_output(argv):
        worker = plan_benchmark.worker_command

        def traced(layout, visible, *, payload, show_progress=None):
            if show_progress is not None:
                show_progress('Probing Gated DeltaNet forward/backward (may compile Triton)')
                show_progress('Warming up (may compile kernels)')
                show_progress('Measuring', count=(1, payload.get('samples', 2), 'timed updates'))
            return worker(layout, visible, payload=payload, show_progress=show_progress)

        monkeypatch.setattr(plan_benchmark, 'worker_command', traced)
        monkeypatch.setenv('KAI_NOTEBOOK_PROGRESS', 'events')
        return actual_cli([arg for arg in argv if arg != '--json'])

    monkeypatch.setattr(cli, 'main', with_live_output)
    result, calls = plan(tmp_path, monkeypatch, speed, *flags)
    assert result['recommended_usage'] == reference['recommended_usage']
    assert result['benchmark']['workers_by_phase'] == reference['benchmark']['workers_by_phase']
    assert [(p['mode'], p['batch_size'], p.get('compile_mode')) for p in calls] == [
        (p['mode'], p['batch_size'], p.get('compile_mode')) for p in reference_calls]
    output = capsys.readouterr()
    events = [json.loads(line[len(progress_style.NOTEBOOK_PREFIX):]) for line in output.err.splitlines()
              if line.startswith(progress_style.NOTEBOOK_PREFIX)]
    screens = [e['line'] for e in events if 'Current: worker #' in e['line']]
    assert screens and any('1/2 timed updates' in s for s in screens)
    assert any('initial 1' in s and 'Provisional leader:' in s for s in screens)
    assert any('matched rechecks' in s and 'Next candidates chosen from evidence' in s for s in screens)
    assert all('workers completed' in s and 'search elapsed' in s and 'worker elapsed' in s for s in screens)
    assert events[-1] == dict(channel='plan', line='')
    assert 'Recommended usage:' in output.out


def test_terminal_dashboard_wraps_and_clears_without_leaking_to_final_report(monkeypatch):
    class Terminal(io.StringIO):
        def isatty(self):
            return True
        def fileno(self):
            return 2

    monkeypatch.setenv('TERM', 'xterm')
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.delenv('KAI_NOTEBOOK_PROGRESS', raising=False)
    for name in ('JPY_PARENT_PID', 'JPY_SESSION_NAME', 'KAGGLE_KERNEL_RUN_TYPE', 'COLAB_RELEASE_TAG'):
        monkeypatch.delenv(name, raising=False)
    out = Terminal()
    with patch.object(os, 'get_terminal_size', return_value=os.terminal_size((60, 24))):
        with progress_style.CommandProgress('Plan', 5, stream=out, transient=True) as progress:
            progress.stage(4, 'Layout trials', 'starting')
            progress.update('3 workers completed\nCurrent: FSDP2 ' + 'x' * 90 + '\nStep: Warming up')
            lines = progress.active_lines
            assert lines > 3
            assert 'Step: Warming up' in out.getvalue()
            # Collapse to a one-line report and erase all old dashboard rows.
            progress.finish('Finalizing')
            assert progress.active_lines == 1
            assert out.getvalue().count('\x1b[1A') == lines - 1
            progress.dismiss()
            assert progress.active_lines == 0
    assert not out.getvalue().endswith('\n')
