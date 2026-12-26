"""Deadline and backend controls for the GPU verifier, using a simulated clock."""
from contextlib import redirect_stdout
import io
import json
import os
import subprocess
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from training import plan_benchmark, plan_training, verify, verify_weights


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

    def simulate(self, first, second, *, memory=(12,), parallelism="single",
                 durations=(), extra=(), **options):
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
        now = [0.]

        def worker(layout, visible, *, payload, **kwargs):
            self.visibility.append(visible)
            calls.append(payload)
            row = dict(status='passed', gradients=[.1], first_loss=4., first_grad_norm=3.,
                       tokens_per_second=100., effective_tokens_per_second=120., varlen={},
                       measured_peak_bytes=[1000], supervised_tokens=100, effective_tokens=120,
                       gdn_dispatch=['torch'], step_seconds=[1.] * 5)
            index = len(calls) - 1
            now[0] += durations[index] if index < len(durations) else 0.
            responses = (first, second, *extra)
            return {**row, **(responses[index] if index < len(responses) else {})}

        with (patch.object(verify, 'perf_counter', side_effect=lambda: now[0]),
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

    def test_ce_matrix_keeps_global_examples_and_distinct_controls(self):
        report, calls = self.simulate({}, {}, memory=(12, 12), parallelism='auto', focus='ce')
        self.assertEqual([(c['mode'], c['linear_ce']['backend']) for c in calls],
                         [('single', 'standard'), ('single', 'chunked'),
                          ('ddp', 'standard'), ('ddp', 'chunked')])
        self.assertEqual([r['control'] for r in report['runs']], [None, 'standard', 'standard', 'chunked'])
        for c in calls:
            self.assertEqual([b for rank in c['workload']['ranks'] for b in rank],
                             calls[0]['workload']['ranks'][0])
        report, calls = self.simulate(dict(status='oom'), {}, memory=(12, 12), parallelism='auto', focus='ce')
        self.assertTrue(report['ok'])
        self.assertEqual(calls[-1]['mode'], 'ddp')
        self.assertEqual(calls[-1]['linear_ce']['backend'], 'chunked')
        self.assertNotIn('vs_standard', report['runs'][-1])

    def test_reverse_fastest_throughput_before_cold_probe_can_consume_budget(self):
        def speed(rate):
            return dict(step_seconds=[100 / rate] * 5, tokens_per_second=rate, gdn_dispatch=['fla'])

        report, calls = self.simulate(
            dict(speed(100), snapshot_status='saved', initialization_seconds=15), speed(80),
            extra=[speed(140), speed(120), speed(60), speed(110), speed(140), speed(100)],
            durations=[50, 33, 35, 35, 32, 31, 35, 34], parallelism='auto', memory=(12, 12))
        # Padding-free wins a larger percentage against BFD, but DDP standard is fastest.
        runs = {r['name']: r for r in report['runs']}
        self.assertEqual(runs['ddp-standard']['comparison']['verdict'], 'CONFIRMED')
        self.assertAlmostEqual(runs['ddp']['vs_standard'], .2)
        self.assertEqual(runs['gdn']['status'], 'skipped')
        self.assertEqual(runs['repeat-candidate']['control'], 'ddp-standard')
        self.assertEqual(runs['repeat-control']['control'], 'standard')
        self.assertLess(calls[4]['end_by'], 235)
        self.assertEqual(calls[-1]['end_by'], 300)
        self.assertLess(report['elapsed_seconds'], 300)
        self.assertFalse(calls[0]['reuse_snapshot'])
        self.assertTrue(all(c['reuse_snapshot'] for c in calls[1:]))
        self.assertNotIn('snapshot_path', json.dumps(report))

    def test_packing_targets_native_kernel_and_long_ce_has_no_padding(self):
        native = dict(gdn_dispatch=['fla'])
        report, calls = self.simulate(native, native, focus='packing', extra=[native, dict(status='fallback')])
        self.assertEqual(calls[0]['linear_ce']['backend'], 'chunked')
        self.assertEqual(calls[-1]['probe_kind'], 'gdn')
        self.assertEqual(calls[-1]['workload'], calls[-2]['workload'])
        report, calls = self.simulate({}, {}, focus='long-ce')
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertEqual(call['batch_size'], 1)
            self.assertEqual(call['workload']['ranks'], [[[[0, 32, 31]]]])

    def test_private_snapshot_restores_ties_nonpersistent_buffers_and_rng(self):
        import torch

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.input = torch.nn.Embedding(8, 4)
                self.head = torch.nn.Linear(4, 8, bias=False)
                self.register_buffer('rope', torch.rand(4), persistent=False)
                self.tie_weights()

            def tie_weights(self):
                self.head.weight = self.input.weight

        with verify_weights.snapshot() as path, torch.random.fork_rng(devices=[]):
            if not path:
                self.skipTest('requires Linux procfs')
            def load(mode, reuse):
                payload = dict(snapshot_path=path, mode=mode, reuse_snapshot=reuse)
                return verify_weights.initialize(torch, Tiny, payload, lambda _: None)

            with patch('shutil.disk_usage', return_value=NS(free=0)):
                seeded, status = load('single', False)
                self.assertEqual(status, 'seeded')
            with patch('shutil.disk_usage', return_value=NS(free=2 << 30)):
                original, status = load('single', False)
                self.assertEqual(status, 'saved')
            self.assertTrue(torch.equal(seeded.input.weight, original.input.weight))
            expected = torch.rand(5)
            for mode in ('single', 'ddp'):
                restored, status = load(mode, True)
                self.assertEqual(status, 'reused')
                self.assertIs(restored.input.weight, restored.head.weight)
                self.assertTrue(torch.equal(restored.rope, original.rope))
                self.assertTrue(torch.equal(restored.input.weight, original.input.weight))
                self.assertTrue(torch.equal(torch.rand(5), expected))
                with torch.no_grad():
                    restored.input.weight.zero_()
                    restored.rope.zero_()
        self.assertFalse(os.path.exists(path))

    def test_focus_cli_defaults_and_conflicts(self):
        from contextlib import redirect_stderr
        with patch.object(verify, 'run', return_value=dict(ok=True)) as run:
            verify.main(['--focus', 'long-ce'])
            args = run.call_args.args[0]
            self.assertEqual((args.max_length, args.examples, args.parallelism), (2048, 1, 'single'))
            for options in (['long-ce', '--data', 'train'], ['long-ce', '--examples', '4'],
                            ['packing', '--fused'], ['packing', '--parallelism', 'ddp']):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    verify.main(['--focus', *options])
            self.assertEqual(run.call_count, 1)

    def test_packing_rechecks_both_arms_in_reverse_and_reports_net_gain(self):
        def speed(rate):
            return dict(step_seconds=[1276 / rate] * 5, tokens_per_second=rate)

        for rate, expected in [(282., 'CONFIRMED'), (350., 'INCONCLUSIVE')]:
            report, calls = self.simulate(speed(327.8), speed(280.6), focus='packing',
                                          extra=[speed(351.7), speed(353.3), speed(rate)],
                                          durations=[48, 36, 31, 30, 37])
            self.assertEqual(len(calls), 5)
            self.assertEqual(calls[2]['workload'], calls[3]['workload'])
            self.assertEqual(calls[1]['workload'], calls[4]['workload'])
            runs = {r['name']: r for r in report['runs']}
            self.assertEqual(runs['repeat-control']['status'], 'passed')
            result = runs['padding-free']
            self.assertEqual(result['comparison']['verdict'], expected)
            self.assertAlmostEqual(result['recheck']['speed_delta'], 353.3 / rate - 1)
            self.assertAlmostEqual(result['vs_chunked'], 351.7 / 327.8 - 1)

    def test_grouped_candidate_is_remeasured_too(self):
        fast = dict(step_seconds=[.8] * 5, tokens_per_second=125.)
        report, calls = self.simulate({}, fast, focus='packing', extra=[fast, fast, {}])
        self.assertEqual(len(calls), 5)
        self.assertEqual(calls[1]['workload'], calls[3]['workload'])
        self.assertEqual(calls[0]['workload'], calls[4]['workload'])
        self.assertEqual(report['runs'][1]['comparison']['verdict'], 'CONFIRMED')

    def test_no_bfd_start_when_padding_would_use_recheck_budget(self):
        fast = dict(step_seconds=[3.] * 5, tokens_per_second=130.)
        report, calls = self.simulate(
            dict(step_seconds=[4.] * 5, snapshot_status='saved', initialization_seconds=15),
            dict(step_seconds=[4.] * 5, warmup_seconds=4.), memory=(12, 12), parallelism='auto',
            extra=[fast, {}, fast, dict(step_seconds=[4.] * 5)],
            durations=[46, 32, 31, 91, 31, 31])
        runs = {r['name']: r for r in report['runs']}
        self.assertEqual(runs['bfd-padded']['status'], 'skipped')
        self.assertIn('estimate', runs['bfd-padded']['reason'])
        self.assertEqual(runs['ddp-standard']['comparison']['verdict'], 'CONFIRMED')
        self.assertEqual(len(calls), 6)
