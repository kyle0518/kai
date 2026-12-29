"""CPU fixtures for quick Verify: real CLI requests, matched geometry and evidence."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from statistics import mean
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from training import cli, plan_benchmark, qwen
from training.benchmarking import weights
from training.planning import hardware
from training.verification import screen, workload
from training.verification.parallel import _same_control
from training.verification.experiment import Experiment


class QuickVerifyTests(TestCase):
    def test_representative_shapes_keep_bucket_and_both_bfd_paths_distinct(self):
        args = NS(data=None, examples=4, max_length=768, stage='cpt', _quick_shape_ranks=1)
        rows = workload.shapes(args, None)
        self.assertEqual([row[1] for row in rows], [768, 288, 256, 96])
        base = workload.spec_for(rows, 1, False, 960, False, batch_size=1)
        bucket = workload.spec_for(rows, 1, False, 960, False, bucket=True)
        physical = workload.spec_for(rows, 1, False, 960, False, grouped=True)
        packed = workload.spec_for(rows, 1, True, 960, False)
        paired = workload.spec_for(rows, 1, True, 960, False, grouped=True)
        for a, b in ((base, bucket), (bucket, physical), (physical, packed)):
            self.assertFalse(workload.same_groups(a, b))
        self.assertTrue(workload.same_groups(physical, paired))
        self.assertGreater(workload.padded_positions(physical), physical['effective_tokens'])
        for spec in (base, bucket, physical, packed, paired):
            self.assertEqual(spec['supervised_tokens'], base['supervised_tokens'])
            self.assertLessEqual(max(m * n for rank in workload.batch_shapes(spec) for m, n in rank), 960)

    def test_matched_prefix_rejects_fabricated_early_results_and_depths(self):
        payload = dict(quick_verify=True, warmup_steps=1, samples=3, mtp_depth=2, mtp_min_depth=1,
                       screen_reference=[10., 15., 12.])
        reference = dict(quick_verify=True, warmup_steps=1, mtp_depths=[2, 1, 2, 1],
                         step_seconds=[10., 15., 12.], supervised_tokens=100,
                         screen_peak_bytes=[100], measured_peak_bytes=[140])
        candidate = dict(quick_verify=True, warmup_steps=1, mtp_depths=[2, 1, 2],
                         step_seconds=[11., 16.5], screen_stop='SCREEN_SLOWER', supervised_tokens=100,
                         screen_peak_bytes=[90], measured_peak_bytes=[90])
        self.assertTrue(screen.allowed_result(payload, candidate, 3))
        self.assertFalse(screen.allowed_result(payload, dict(candidate, step_seconds=[9., 12.]), 3))
        self.assertFalse(screen.allowed_result(payload, dict(candidate, mtp_depths=[2, 1, 1]), 3))
        self.assertFalse(screen.allowed_result(payload, dict(candidate, screen_peak_bytes=[]), 3))
        self.assertFalse(screen.allowed_result(dict(payload, quick_verify=False), candidate, 3))
        result = screen.compare(reference, candidate)
        self.assertEqual(result['verdict'], 'SCREEN_SLOWER')
        self.assertEqual(result['matched_updates'], 2)
        self.assertAlmostEqual(result['speed_delta'], 25/27.5 - 1)
        self.assertAlmostEqual(result['peak_saving'], .1)  # same two timed updates, NOT 140
        self.assertIsNone(screen.stop_reason([10., 15., 12.], [9., 14.]))
        self.assertIsNone(screen.stop_reason([10., 15., 12.], [9., 18.]))
        self.assertEqual(screen.stop_reason([10., 15.], [10.01, 15.01]), 'SCREEN_SIMILAR')

    def test_worker_result_boundary_only_accepts_valid_paired_screen(self):
        import json

        layout = NS(mode='single', cards=[0])
        payload = dict(mode='single', device='cpu', quick_verify=True, verify=True,
                       warmup_steps=1, samples=3, screen_reference=[10., 15., 12.])
        result = dict(quick_verify=True, screen_stop='SCREEN_SLOWER', mtp_depths=[],
                      tokens_per_step=100, step_seconds=[11., 16.5],
                      measured_peak_bytes=[], screen_peak_bytes=[])

        def invoke(marker):
            output = plan_benchmark.MARKER + json.dumps(marker)
            with (patch.object(plan_benchmark.subprocess, 'Popen', return_value=NS(returncode=0)),
                  patch.object(plan_benchmark, 'wait_for_trial', return_value=(output, None))):
                return plan_benchmark.worker_command(layout, '', payload=payload)

        passed = invoke(result)
        self.assertEqual(passed['status'], 'passed')
        self.assertAlmostEqual(passed['tokens_per_second'], 200/27.5)
        self.assertEqual(invoke(dict(result, step_seconds=[9., 13.]))['status'], 'failed')
        self.assertEqual(invoke(dict(result, screen_stop='SCREEN_SIMILAR'))['status'], 'failed')

    def test_public_verify_screens_in_worker_and_reuses_full_control(self):
        import torch
        calls = []
        config = dict(num_hidden_layers=24, max_position_embeddings=4096, model_type='qwen3_5_text',
                      layer_types=['linear_attention'] * 24)

        def worker(layout, visible, *, payload, **kwargs):
            # A simulated worker response follows the same early-stop rule
            # as the actual training worker. Count *actual* measured steps.
            calls.append(payload)
            spec = payload['workload']
            full = payload['samples']
            backend = payload['linear_ce']['backend']
            times = [1., 1.5, 1.] if payload.get('quick_verify') else [1.] * full
            if backend == 'standard':
                times = [t * 1.15 for t in times]
            elif backend == 'streamed':
                # Direction differs by depth: must complete the third step.
                times = [t * m for t, m in zip(times, (.9, 1.12, .95))]
            quick = payload.get('quick_verify', False)
            extra = {}
            if quick:
                reason = screen.stop_reason(payload.get('screen_reference') or (), times[:2])
                if reason:
                    times = times[:2]
                    extra['screen_stop'] = reason
                extra.update(quick_verify=True, warmup_steps=1, screen_peak_bytes=[],
                             mtp_depths=screen.depths(payload, 1, full)[:1 + len(times)])
                self.assertTrue(screen.allowed_result(payload, dict(extra, step_seconds=times,
                                                                    measured_peak_bytes=[]), full))
            rate = spec['supervised_tokens'] / mean(times)
            packed = spec['packing'] == 'bfd'
            return dict(status='passed', gradients=[.1, .2], first_loss=4., first_grad_norm=3.,
                        varlen={kind: dict(backend='segmented', reason='fixture')
                                for kind in ('attention', 'gdn')} if packed else {},
                        tokens_per_second=rate, effective_tokens_per_second=rate,
                        measured_peak_bytes=[], gdn_dispatch=['torch'],
                        supervised_tokens=spec['supervised_tokens'], effective_tokens=spec['effective_tokens'],
                        step_seconds=times, warmup_seconds=1., **extra)

        flags = ['verify', 'cpt', '--device', 'cpu', '--model', 'fixture', '--kai',
                 '--checks', 'ce', 'checkpoint', 'packing', '--max-length', '768']
        with (patch.object(weights, 'snapshot', return_value=nullcontext(None)),
              patch.object(hardware, 'model_revision', return_value='fixture-revision'),
              patch.object(qwen, 'config_for_model', return_value=NS(to_dict=lambda: config)),
              patch.object(plan_benchmark, 'worker_command', side_effect=worker),
              redirect_stdout(StringIO())):
            report = cli.main(flags)
        rows = {r['name']: r for r in report['runs']}
        self.assertTrue(report['ok'])
        self.assertTrue(report['quick_verify'])
        self.assertEqual(report['mtp_depths'], [2, 1, 2, 1])
        self.assertEqual(report['quick_shape_ratios'], ['1', '3/8', '1/3', '1/8'])
        self.assertEqual(len(rows['chunked']['step_seconds']), 3)
        self.assertEqual(rows['standard']['comparison']['verdict'], 'SCREEN_SLOWER')
        self.assertEqual(len(rows['standard']['step_seconds']), 2)
        self.assertEqual(len(rows['streamed']['step_seconds']), 3)
        self.assertEqual(len(rows['bfd-padded']['step_seconds']), 3)  # feeds matched padding-free
        self.assertTrue(all('screen_reference' not in p for p in calls
                            if p['workload']['grouping'] == 'physical-bfd-v1' and p['workload']['packing'] == 'off'))
        self.assertTrue(any('screen_reference' in p for p in calls))
        self.assertLess(sum(len(r['step_seconds']) for r in rows.values() if 'step_seconds' in r),
                        3 * sum('step_seconds' in r for r in rows.values()))
        # Explicit full measurement preserves the old length distribution,
        # all timed updates, and the original sample-depth schedule.
        calls.clear()
        with (patch.object(weights, 'snapshot', return_value=nullcontext(None)),
              patch.object(hardware, 'model_revision', return_value='fixture-revision'),
              patch.object(qwen, 'config_for_model', return_value=NS(to_dict=lambda: config)),
              patch.object(plan_benchmark, 'worker_command', side_effect=worker),
              redirect_stdout(StringIO())):
            full = cli.main(flags + ['--repeats', '3'])
        self.assertFalse(full['quick_verify'])
        self.assertNotIn('quick_shape_ratios', full)
        self.assertTrue(all(not p.get('quick_verify') and 'screen_reference' not in p for p in calls))
        self.assertEqual(full['mtp_depths'], [1, 1, 1, 2])
        self.assertEqual([n for rank in calls[0]['workload']['ranks'] for batch in rank for _, n, _ in batch],
                         [768, 576, 192, 384])

    def test_only_same_device_layout_and_workload_share_control(self):
        from dataclasses import replace
        args = NS(parallelism='single', optimizer='mix', batch_size=1, focus='all', sweep=True,
                  chunk_size=128, data=None, warmup_updates=1, repeats=3, quick_verify=True)
        exp = Experiment(args, 'all', 'single', 'off', 'rev', {}, {}, 2, [0],
                         [[0, 8, 7], [1, 4, 3]], 16, False, float('inf'), None)
        self.assertTrue(_same_control(exp, exp))
        self.assertFalse(_same_control(exp, replace(exp, indices=[1])))
        self.assertFalse(_same_control(exp, replace(exp, rows=[[0, 4, 3], [1, 8, 7]])))
        self.assertFalse(_same_control(exp, replace(exp, precision='bf16')))
