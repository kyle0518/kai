"""CPU-only verification dispatch and coverage regressions."""
from contextlib import nullcontext, redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from training import cli, plan_benchmark, qwen, verify
from training.benchmarking import weights
from training.planning import hardware
from training.verification import options, recipe, sweep
from training.verification.request import Arm


class VerificationDefaultTests(unittest.TestCase):
    def invoke(self, flags, *, elapsed=1, budget=None, expected_exit=None):
        clock, calls = [0.], []
        config = dict(num_hidden_layers=24, max_position_embeddings=4096, model_type='qwen3_5_text',
                      layer_types=['linear_attention'] * 24)

        def worker(layout, visible, *, payload, **_):
            calls.append(payload)
            clock[0] += elapsed
            spec = payload['workload']
            varlen = {kind: {'backend': 'segmented', 'reason': 'fixture'}
                      for kind in ('attention', 'gdn')} if spec['packing'] == 'bfd' else {}
            return dict(status='passed', gradients=[.1, .2], first_loss=4., first_grad_norm=3., varlen=varlen,
                        tokens_per_second=100., effective_tokens_per_second=100.,
                        measured_peak_bytes=[], gdn_dispatch=['torch'],
                        supervised_tokens=spec['supervised_tokens'], effective_tokens=spec['effective_tokens'],
                        step_seconds=[1.] * payload['samples'], warmup_seconds=1.)

        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            path = Path(folder) / 'verify.json'
            args = ['verify', 'cpt', '--device', 'cpu', '--model', 'fixture', '--json', str(path), *flags]
            if budget is not None:
                args.extend(('--budget-seconds', str(budget)))
            with (patch.object(verify, 'perf_counter', side_effect=lambda: clock[0]),
                  patch.object(weights, 'snapshot', return_value=nullcontext(None)),
                  patch.object(hardware, 'model_revision', return_value='fixture-revision'),
                  patch.object(qwen, 'config_for_model', return_value=NS(to_dict=lambda: config)),
                  patch.object(plan_benchmark, 'worker_command', side_effect=worker)):
                if expected_exit is None:
                    cli.main(args)
                else:
                    with self.assertRaises(SystemExit) as error:
                        cli.main(args)
                    self.assertEqual(error.exception.code, expected_exit)
            return json.loads(path.read_text()), calls

    def test_all_default_groups_apply_to_kai_dense_and_custom_model(self):
        for flags, architecture, ple in (
                ([], 'dualloop', True),
                (['--dense'], 'dense', False),
                (['--loop', '--ple'], 'dualloop', True)):
            with self.subTest(flags=flags):
                report, calls = self.invoke(flags)
                self.assertEqual(tuple(report['sweep_groups']), recipe.CHECKS)
                self.assertIsNone(report['budget_seconds'])
                self.assertEqual(report['idle_timeout_seconds'], 900)
                self.assertTrue(all(p['end_by'] is None and p['progress_timeout'] for p in calls))
                self.assertEqual(report['architecture']['architecture'], architecture)
                self.assertGreaterEqual(report['examples'], 4)
                self.assertEqual(report['shapes'], 'synthetic mixed lengths')
                self.assertEqual({row['group'] for row in report['checks']}, set(recipe.CHECKS))
                self.assertTrue(any(p['workload']['packing'] == 'bfd' for p in calls))
                self.assertTrue(any(p['activation_checkpointing'] == 'alternate' for p in calls))
                self.assertTrue(all(p['architecture_config'] == calls[0]['architecture_config']
                                    and bool(p.get('ple_groups')) == ple for p in calls))
                self.assertTrue(all(p['workload']['effective_tokens'] == calls[0]['workload']['effective_tokens']
                                    and p['workload']['supervised_tokens'] == calls[0]['workload']['supervised_tokens']
                                    for p in calls))
                self.assertGreater(report['coverage']['matched'], 0)
                self.assertGreater(report['coverage']['unavailable'], 0)
                self.assertTrue(report['coverage']['deferred'])  # CPU compile needs a focused test.
                self.assertEqual(report['coverage']['pending'], 0)
                self.assertFalse(report['coverage']['all_requested_tested'])
                self.assertEqual(report['coverage']['status'], 'scoped_complete')

    def test_budget_exhaustion_is_not_a_success_and_preserves_group_order(self):
        report, calls = self.invoke(['--dense', '--checks', 'checkpoint', 'ce'],
                                    elapsed=10, budget=25, expected_exit=1)
        self.assertEqual(report['sweep_groups'], ['checkpoint', 'ce'])
        self.assertEqual(report['budget_seconds'], 25)
        self.assertTrue(all(p['end_by'] <= 25 for p in calls))
        self.assertEqual(calls[1]['activation_checkpointing'], 'alternate')
        self.assertEqual(report['coverage']['matched'], 1)
        self.assertGreater(report['coverage']['pending'], 0)
        self.assertFalse(report['ok'])
        self.assertFalse(report['coverage']['complete'])

    def test_all_unavailable_parallel_checks_do_not_launch_or_pass(self):
        report, calls = self.invoke(['--dense', '--checks', 'parallel'], expected_exit=1)
        self.assertEqual(calls, [])
        self.assertEqual(report['coverage']['matched'], 0)
        self.assertGreater(report['coverage']['unavailable'], 0)
        self.assertFalse(report['ok'])

    def test_explicit_focus_retains_legacy_route(self):
        _, args = options.parse(['cpt', '--dense', '--focus', 'ce'], started=0, description='')
        self.assertFalse(args.sweep)
        self.assertEqual(args.focus, 'ce')
        self.assertEqual(args.optimizer, 'adafactor')

    def test_fp8_drift_and_native_fallback_are_not_parity_matches(self):
        from training.verification.float8 import compare_cost

        control = dict(status='passed', first_loss=4., first_grad_norm=3.,
                       tokens_per_second=100., effective_tokens=15, supervised_tokens=15,
                       policy={'backend': 'standard'}, cuda_indices=[0], gdn_dispatch=['torch'],
                       world=1, microbatches=1, physical_positions=15,
                       gradients=[.1, .2], measured_peak_bytes=[100], step_seconds=[.15] * 3)
        fp8 = dict(control, first_loss=4.1, gradients=[.15, .3], tokens_per_second=120.,
                   float8={'recipe': 'tensorwise', 'modules': 2})
        drift = compare_cost({'precision': 'bf16', 'samples': 3, 'float8': 'tensorwise'}, control, fp8)
        self.assertGreater(drift['loss_abs'], .03)
        report = dict(ok=True, failed=[], sweep_groups=['kernels', 'packing'],
                      checks=[dict(group='kernels', name='float8-tensorwise'),
                              dict(group='packing', name='native-gdn'),
                              dict(group='kernels', name='liger-ops')],
                      runs=[dict(name='float8-tensorwise', status='passed', cost_comparison=drift),
                            dict(name='native-gdn', status='fallback', error='no native kernel'),
                            dict(name='liger-ops', status='skipped', reason='insufficient budget')])
        with redirect_stdout(io.StringIO()):
            sweep.coverage(report)
        self.assertEqual(report['coverage']['matched'], 0)
        self.assertEqual(report['coverage']['drift_measured'], 1)
        self.assertEqual(report['coverage']['unavailable'], 1)
        self.assertEqual(report['coverage']['pending'], 1)
        self.assertFalse(report['ok'])

    def test_selected_layout_and_architecture_gate_candidates(self):
        from kai_model import ce
        from training import kernels, float8_training
        _, args = options.parse(['cpt', '--dense', '--parallelism', 'fsdp2'],
                                started=0, description='')
        config = dict(model_type='qwen3_5_text', layer_types=['linear_attention'])
        exp = NS(args=args, precision='bf16', cpu=False, count=2, indices=[0, 1],
                 layout='fsdp2', config=config, rows=[[0, 16, 15], [1, 12, 11],
                                                        [2, 8, 7], [3, 4, 3]],
                 token_budget=16, batch_size=1)
        available = dict(installed=True, version='fixture', reason=None)
        base = Arm(policy={'backend': 'chunked', 'chunk_size': 32}, world=2)
        with (patch.object(ce, 'fused_availability', return_value=available),
              patch.object(ce, 'cut_availability', return_value=available),
              patch.object(kernels, 'installed', return_value='fixture'),
              patch.object(kernels, 'for_model', return_value=('flash_attention_2',)),
              patch.object(float8_training, 'supported', return_value=True),
              patch.object(float8_training, 'validate_config')):
            candidates = {c.name: c for c in sweep.candidates(exp, base)}
            self.assertIsNone(candidates['flash_attention_2'].unavailable)
            self.assertIsNone(candidates['fsdp-prefetch'].unavailable)
            self.assertEqual(candidates['fsdp-prefetch-1'].arm.fsdp_depth, 1)
            self.assertTrue(candidates['batched-copy'].deferred)
            self.assertTrue(candidates['float8-tensorwise'].deferred)
            self.assertIsNone(candidates['native-gdn'].unavailable)
            self.assertTrue(candidates['cp'].deferred)
            self.assertIn('--dense', sweep.retry_command(NS(**vars(exp), revision=None),
                                                          '--checks parallel --parallelism ddp'))
            exp.layout = 'mp'
            serial = {c.name: c for c in sweep.candidates(exp, Arm(policy=base.policy))}
            self.assertIsNone(serial['mp-pipeline'].unavailable)
            self.assertTrue(serial['mp-pipeline'].arm.pipeline)
            exp.layout = 'single'
            single = {c.name: c for c in sweep.candidates(exp, Arm(policy=base.policy))}
            self.assertIsNone(single['float8-tensorwise'].unavailable)
            self.assertEqual(single['float8-tensorwise'].arm.fp8, 'tensorwise')
            args.lastkv_chunk_size = 8
            changed = {c.name: c for c in sweep.candidates(exp, Arm(policy=base.policy))}
            self.assertIn('LastKV', changed['flash_attention_2'].unavailable)
            self.assertIn('segmented', changed['native-gdn'].unavailable)
            self.assertIn('unmodified', changed['float8-tensorwise'].unavailable)
            self.assertIn('repeated', changed['fsdp-prefetch'].unavailable)


if __name__ == '__main__':
    unittest.main()
