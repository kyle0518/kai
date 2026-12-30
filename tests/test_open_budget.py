"""Deterministic CPU checks for optional totals and genuine-progress watchdogs."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from training import plan_benchmark, trial_guard
from training.benchmarking import gdn, process


class TrialProgressTests(unittest.TestCase):
    def simulate(self, events, *, finish=100., end_by=None, progress_timeout=True,
                 startup_timeout=10., timeout=10.):
        now = [0.]
        stopped = []

        def poll(timeout):
            now[0] = min(finish, now[0] + timeout)
            output = ''.join(plan_benchmark.PHASE_MARKER + json.dumps(dict(at=stamp, **event)) + '\n'
                             for stamp, event in events if stamp <= now[0])
            if now[0] == finish:
                return output, ''
            raise subprocess.TimeoutExpired('fixture', timeout, output=output.encode())

        with patch.object(plan_benchmark, 'perf_counter', side_effect=lambda: now[0]):
            _, failure = plan_benchmark.wait_for_trial(
                NS(communicate=poll), lambda: stopped.append(True), started=0.,
                startup_timeout=startup_timeout, timeout=timeout, end_by=end_by,
                progress_timeout=progress_timeout)
        return now[0], failure, stopped

    def test_progress_can_outlast_fixed_startup_and_measurement_windows(self):
        events = [(1., dict(name='setup')), (8., dict(name='warming', completed=0)),
                  (16., dict(name='forward', completed=0)), (24., dict(name='Measuring', timing=True, completed=1)),
                  (32., dict(name='Measuring', completed=2)), (40., dict(name='Measuring', completed=3))]
        now, failure, stopped = self.simulate(events, finish=46.)
        self.assertEqual(now, 46.)
        self.assertIsNone(failure)
        self.assertFalse(stopped)
        # Explicit fixed-window callers retain their existing policy.
        now, failure, stopped = self.simulate(events, finish=46., progress_timeout=False)
        self.assertEqual(now, 10.)
        self.assertEqual(failure['timeout_phase'], 'startup')
        self.assertTrue(stopped)

    def test_passive_heartbeats_and_replayed_output_cannot_hide_a_stall(self):
        events = [(1., dict(name='setup'))] + [
            (float(t), dict(name='GDN stack heartbeat', progress=False)) for t in (3, 5, 7, 9, 11, 13)]
        now, failure, stopped = self.simulate(events)
        self.assertEqual(now, 11.)
        self.assertIn('No worker progress', failure['error'])
        self.assertFalse(failure['budget_exhausted'])
        self.assertTrue(stopped)

    def test_explicit_total_budget_remains_absolute_despite_progress(self):
        events = [(float(t), dict(name='update', completed=t, timing=t == 1)) for t in range(1, 50, 3)]
        now, failure, stopped = self.simulate(events, end_by=25.)
        self.assertEqual(now, 25.)
        self.assertTrue(failure['budget_exhausted'])
        self.assertIn('Total time budget exhausted', failure['error'])
        self.assertTrue(stopped)

    def test_explicit_probe_limit_and_default_probe_inactivity_are_distinct(self):
        now, failure, _ = self.simulate([(1., dict(name='Probing Gated DeltaNet', probe_seconds=4.))])
        self.assertEqual(now, 5.)
        self.assertEqual(failure['timeout_phase'], 'gdn_probe')
        self.assertIn('probe exceeded', failure['error'])
        now, failure, _ = self.simulate([(1., dict(name='Probing Gated DeltaNet', probe_seconds=None))])
        self.assertEqual(now, 11.)
        self.assertEqual(failure['timeout_phase'], 'gdn_probe')
        self.assertIn('No worker progress', failure['error'])

    def test_worker_sidecar_touched_only_for_genuine_progress(self):
        def train_trial(payload, *, phase):
            phase('real')
            phase('passive', progress=False)
            phase('next')

        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as output:
            path = Path(folder) / 'progress'
            payload = dict(progress_timeout=True, progress_path=str(path))
            with (patch.object(plan_benchmark, 'train_trial', side_effect=train_trial),
                  patch.object(Path, 'touch', autospec=True) as touch):
                self.assertEqual(plan_benchmark.worker_main(json.dumps(payload)), 0)
            self.assertEqual(touch.call_count, 3)  # parsed request, real, next; never passive
        events = list(plan_benchmark.worker_phases(output.getvalue()))
        self.assertFalse(next(e for e in events if e['name'] == 'passive')['progress'])

    def test_gdn_monitor_distinguishes_progress_from_liveness(self):
        events = []
        trace = gdn.Trace(lambda name, **kw: events.append(kw['progress']), None)
        calls = [0]

        def wait(_seconds):
            calls[0] += 1
            if calls[0] == 2:
                trace.counts['main_trials'] += 1
            return calls[0] >= 4

        with patch.object(gdn, '_stacks', return_value='fixture'):
            trace.monitor(NS(wait=wait))
        self.assertEqual(events, [False, True, False])


    def test_plan_probe_trace_wraps_real_probe_and_restores_hooks(self):
        import sys
        from training import qwen, triton_warmup

        events = []
        kernel = lambda *_a, **_kw: 'native'
        def probe(*_a, **_kw):
            return qwen.probe_gdn_kernels()
        with (patch.object(qwen, 'probe_gdn_kernels', kernel),
              patch.object(triton_warmup, 'probe', probe),
              patch.dict(sys.modules, {'triton': None})):
            with gdn.plan_probe_trace(lambda name, **kw: events.append((name, kw)), None):
                self.assertEqual(triton_warmup.probe(), 'native')
            self.assertIs(triton_warmup.probe, probe)
            self.assertIs(qwen.probe_gdn_kernels, kernel)
        self.assertTrue(any('native forward/backward' in name and kw['progress'] for name, kw in events))
        self.assertEqual(events[-1][0], 'Gated DeltaNet probe completed; building model')


class ExternalWatchdogTests(unittest.TestCase):
    def simulate_guard(self, *, events, finish, total=float('inf')):
        now, killed = [0.], []
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'progress'
            launcher = NS(returncode=None)
            pending = list(events)

            def poll():
                if now[0] >= finish:
                    launcher.returncode = 0
                return launcher.returncode

            def kill():
                killed.append(True)
                launcher.returncode = -9

            def sleep(seconds):
                now[0] = round(now[0] + seconds, 7)
                while pending and now[0] >= pending[0]:
                    path.write_text('progress ' + str(pending.pop(0)), encoding='utf-8')

            launcher.poll, launcher.kill, launcher.wait = poll, kill, poll
            with (patch.object(trial_guard, 'adopt_orphans'), patch.object(trial_guard, 'drain') as drain,
                  patch.object(trial_guard.signal, 'signal'),
                  patch.object(trial_guard.os, 'getppid', return_value=123),
                  patch.object(trial_guard.subprocess, 'Popen', return_value=launcher),
                  patch.object(trial_guard.time, 'perf_counter', side_effect=lambda: now[0]),
                  patch.object(trial_guard.time, 'sleep', side_effect=sleep)):
                outcome = trial_guard.supervise(123, total, ['cpu-fixture'],
                                                progress_path=path, idle_timeout=2.)
            drain.assert_called_once()
        return now[0], outcome, killed

    def test_guard_progress_keeps_long_worker_and_still_reaps_stale_worker(self):
        self.assertEqual(self.simulate_guard(events=[1., 2., 3., 4., 5.], finish=6.), (6., 0, []))
        now, code, killed = self.simulate_guard(events=[1.], finish=20.)
        self.assertEqual((now, code, killed), (3., trial_guard.IDLE_TIMEOUT_EXIT, [True]))
        now, code, killed = self.simulate_guard(events=[1., 2., 3., 4., 5.], finish=6., total=3.5)
        self.assertEqual((now, code, killed), (3.5, 124, [True]))

    def test_doctor_parent_polling_without_total_budget_tracks_progress(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'report.json'
            now = [0.]
            pending = [1., 2., 3., 4., 5.]
            worker = NS(returncode=None)

            def wait(*, timeout):
                now[0] = min(6., now[0] + timeout)
                while pending and now[0] >= pending[0]:
                    path.write_text('progress ' + str(pending.pop(0)), encoding='utf-8')
                if now[0] == 6.:
                    worker.returncode = 0
                    return 0
                raise subprocess.TimeoutExpired('fixture', timeout)

            worker.wait = wait
            with (patch.object(process, 'perf_counter', side_effect=lambda: now[0]),
                  patch.object(process.subprocess, 'Popen', return_value=worker) as launch,
                  patch.object(process, 'stop') as stop,
                  patch.object(process, 'GUARDED', True)):
                self.assertEqual(process.run_live(['fixture'], deadline=None,
                                                  progress_path=path, idle_timeout=2.), 0)
                command = launch.call_args.args[0]
                self.assertIn('inf', command)
                self.assertIn('--idle-seconds', command)
                self.assertIn(str(path), command)
                stop.assert_not_called()


if __name__ == '__main__':
    unittest.main()
