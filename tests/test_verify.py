"""Deadline and backend controls for the GPU verifier, using a simulated clock."""
from contextlib import redirect_stdout
import io
import json
import os
import subprocess
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from training import plan_benchmark, plan_training, verify


class VerifyTests(unittest.TestCase):
    def test_probe_timeout_applies_only_to_the_current_stage(self):
        for advanced in (False, True):
            now = [0.]

            def poll(timeout):
                now[0] += timeout
                phases = [dict(at=0., name='probe', probe_seconds=4)]
                if advanced and now[0] >= 2:
                    phases.append(dict(at=2., name='weights'))
                output = ''.join(plan_benchmark.PHASE_MARKER + json.dumps(p) + '\n' for p in phases)
                raise subprocess.TimeoutExpired('test', timeout, output=output.encode())

            with patch.object(plan_benchmark, 'perf_counter', side_effect=lambda: now[0]):
                _, failure = plan_benchmark.wait_for_trial(
                    NS(communicate=poll), lambda: None, started=0., startup_timeout=10, timeout=5)
            self.assertEqual(failure['timeout_phase'], 'startup' if advanced else 'gdn_probe')
            self.assertEqual(now[0], 10 if advanced else 4)

    def simulate(self, first, second, *, memory=(12,), parallelism="single", **options):
        fake = NS(cuda=NS(device_count=lambda: len(memory), mem_get_info=lambda i: (memory[i], 16),
                          get_device_name=lambda _: 'test'),
                  __version__='test', version=NS(cuda='test'))
        args = NS(device='cuda', model='mock', revision=None, stage='cpt', started=0., budget_seconds=300,
                  parallelism=parallelism, nproc=None, mixed_precision='off', max_length=32, data=None, examples=4,
                  token_budget=None, repeats=5, chunk_size=16, optimizer='adafactor', fused=False,
                  timeout=120, **options)
        budget = dict(single=(5, 2), config=dict(max_position_embeddings=128))
        calls = []
        self.visibility = []

        def worker(layout, visible, *, payload, **kwargs):
            self.visibility.append(visible)
            calls.append(payload)
            row = dict(status='passed', gradients=[.1], first_loss=4., first_grad_norm=3.,
                       tokens_per_second=100., effective_tokens_per_second=120., varlen={},
                       measured_peak_bytes=[1000], supervised_tokens=100, effective_tokens=120,
                       gdn_dispatch=['torch'], step_seconds=[1.] * 5)
            return {**row, **(first if len(calls) == 1 else second if len(calls) == 2 else {})}

        with (patch.object(verify, 'perf_counter', return_value=0.),
              patch.object(plan_training, 'model_budget', return_value=(None, budget)),
              patch.object(plan_benchmark, 'worker_command', side_effect=worker),
              redirect_stdout(io.StringIO())):
            return verify.run(args, fake), calls

    def test_auto_uses_the_free_card_and_preserves_the_original_visibility(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='GPU-busy,GPU-free'):
            report, _ = self.simulate({}, {}, memory=(.43, 14), parallelism='auto')
        self.assertEqual(report['cuda_indices'], [1])
        self.assertEqual(set(self.visibility), {'GPU-free'})
        self.assertTrue(report['ok'])
        self.assertTrue(any(r['name'] == 'ddp' and r['status'] == 'skipped' for r in report['runs']))

    def test_best_control_device_is_also_first_in_ddp(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='5,3,7'):
            report, _ = self.simulate({}, {}, memory=(10, 14, .43), parallelism='auto')
        self.assertEqual(report['cuda_indices'], [1, 0])
        self.assertEqual(self.visibility[:3], ['3', '3', '3,5'])

    def test_no_worker_when_requested_replicas_cannot_fit(self):
        for memory, mode in [((.43, 7), 'auto'), ((.43, 12), 'ddp')]:
            with self.assertRaisesRegex(ValueError, 'nvidia-smi'):
                self.simulate({}, {}, memory=memory, parallelism=mode)
            self.assertFalse(self.visibility)

    def test_cold_control_restarts_once_and_keeps_the_same_backend(self):
        report, calls = self.simulate(dict(status='timeout', timeout_phase='gdn_probe', error='cold'), {})
        self.assertTrue(report['ok'])
        self.assertEqual(calls[0]['probe_seconds'], 45)
        self.assertEqual(calls[0]['workload'], calls[1]['workload'])
        self.assertEqual(calls[0]['linear_ce'], calls[1]['linear_ce'])
        self.assertTrue(all(c['gdn_kernels'] == 'off' and c['probe_seconds'] is None for c in calls[1:]))
        self.assertEqual(report['runs'][2]['control'], 'standard')
        self.assertEqual(report['runs'][-1]['status'], 'skipped')

    def test_no_backend_change_after_baseline_or_on_other_timeouts(self):
        cold = dict(status='timeout', timeout_phase='gdn_probe', error='cold')
        for first, second in [({}, cold), (dict(cold, timeout_phase='startup'), {})]:
            report, calls = self.simulate(first, second)
            self.assertTrue(all(c['gdn_kernels'] == 'auto' for c in calls))
            self.assertNotIn('gdn_fallback', report)

    def test_mixed_backends_cannot_win(self):
        report, _ = self.simulate({}, dict(gdn_dispatch=['fla+causal-conv1d']))
        self.assertFalse(report['ok'])
        self.assertEqual(report['runs'][1]['status'], 'skipped')

    def test_explicit_off_avoids_probes(self):
        report, calls = self.simulate({}, {}, gdn_kernels='off')
        self.assertTrue(report['ok'])
        self.assertTrue(all(c['probe_seconds'] is None and 'probe_kind' not in c for c in calls))
