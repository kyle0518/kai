"""Individual trial selection, matched dependencies and capacity (CPU fixtures)."""
from contextlib import redirect_stdout, redirect_stderr
import io
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from tests import test_verify_defaults as defaults
from training import cli, verify
from training.verification import fit, options, selection


class TrialSelectionTests(unittest.TestCase):
    def parse(self, *flags):
        return options.parse(['cpt', '--dense', *flags], started=0, description='')[1]

    def test_listing_is_available_without_running_verify(self):
        output = io.StringIO()
        with redirect_stdout(output), patch.object(verify, 'run', side_effect=AssertionError('must not run')):
            cli.main(['verify', '--list-trials', '--liger-chunk-mem-const', '1'])
        self.assertIn('padding-free-matched | also runs bfd-padded', output.getvalue())
        self.assertIn('offload-no-recompute | also runs no-recompute', output.getvalue())
        self.assertIn('native-varlen | also runs native-attention, native-gdn', output.getvalue())
        self.assertIn('fused-deferred', output.getvalue())
        self.assertIn('fused-1', output.getvalue())

    def test_deferred_retry_round_trips_custom_optimizer_and_kernel_settings(self):
        from pathlib import Path
        from shlex import split
        from training.verification import sweep
        config = Path(__file__).resolve().parents[1] / 'training' / 'optimizer_mix.json'
        args = self.parse('--optimizer', 'mix', '--optimizer-config', str(config), '--gdn-kernels', 'off',
                          '--gdn-probe-seconds', '200', '--gdn-compile-workers', '2', '--chunk-size', '128',
                          '--checks', 'parallel')
        exp = NS(args=args, precision='off', revision=None)
        retry = split(sweep.retry_command(exp, '--checks parallel --parallelism fsdp2'))
        parsed = options.parse(retry[2:], started=0, description='')[1]
        self.assertEqual(parsed.optimizer_mix, args.optimizer_mix)
        self.assertEqual(parsed.optimizer_config, config)
        self.assertEqual((parsed.gdn_kernels, parsed.gdn_probe_seconds, parsed.gdn_compile_workers, parsed.chunk_size),
                         ('off', 200, 2, 128))

    def test_checks_constrain_scope_and_dependencies_are_transitive(self):
        args = self.parse('--trials', 'native-varlen', 'offload-no-recompute', 'compile-block')
        selected = args._trial_selection
        self.assertEqual(args.checks, ['packing', 'checkpoint', 'compile'])
        self.assertEqual(selected['included'], ['padding-free', 'native-attention', 'native-gdn',
                                               'native-varlen', 'no-recompute', 'offload-no-recompute',
                                               'compile-block'])
        self.assertEqual(selected['auto_controls'], ['padding-free', 'native-attention', 'native-gdn', 'no-recompute'])
        self.assertTrue(args.quick_verify)
        self.assertIn('packing', selection.workload_groups(self.parse('--trials', 'compile-block')))
        self.assertIn('compile-mlp', selected['filtered'])
        skipped = self.parse('--checks', 'checkpoint', '--skip-trials', 'no-recompute', 'alternate')
        self.assertEqual(skipped._trial_selection['auto_controls'], ['no-recompute'])
        self.assertEqual(skipped._trial_selection['filtered'], ['alternate'])
        fixed = self.parse('--checks', 'packing', 'compile', '--trials', 'compile-block', '--repeats', '5')
        self.assertEqual(fixed.checks, ['compile'])
        self.assertEqual(selection.workload_groups(fixed), ['packing', 'compile'])
        self.assertFalse(fixed.quick_verify)
        self.assertEqual(fixed.repeats, 5)
        for flags in (
            ('--trials', 'unknown'),
            ('--trials', 'fused-1'),
            ('--checks', 'compile', '--trials', 'streamed'),
            ('--checks', 'compile', '--skip-trials', 'compile-mlp', 'compile-block'),
            ('--trials', 'streamed', '--skip-trials', 'fused'),
            ('--focus', 'combo', '--trials', 'streamed'),
        ):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse(*flags)

    def test_cli_runs_only_requested_arms_and_matched_controls(self):
        report, calls = defaults.VerificationDefaultTests().invoke([
            '--dense', '--trials', 'padding-free-matched', 'streamed',
            '--max-length', '768', '--repeats', '3'])
        self.assertEqual([c['name'] for c in report['checks']],
                         ['bfd-padded', 'padding-free-matched', 'streamed'])
        self.assertEqual(report['trial_selection']['auto_controls'], ['bfd-padded'])
        self.assertEqual(report['coverage']['requested_measured'], 2)
        self.assertEqual(report['coverage']['filtered'], len(report['trial_selection']['filtered']))
        self.assertTrue(report['coverage']['complete'])
        matched = next(c for c in report['checks'] if c['name'] == 'padding-free-matched')
        self.assertEqual(matched['control'], 'bfd-padded')
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(p['samples'] == 3 for p in calls))
        self.assertEqual([p['linear_ce']['backend'] for p in calls], ['chunked'] * 3 + ['streamed'])
        self.assertNotIn('standard', {r['name'] for r in report['runs']})
        from training.experiment_report import render
        notebook = render('verify', [], report)
        self.assertIn('Filtered out (not tested; not a compatibility failure)', notebook)
        self.assertIn('Required trials auto-included as controls | bfd-padded', notebook)
        self.assertIn('Requested measured: 2', notebook)

    def test_cli_missing_requested_native_path_is_not_control_success(self):
        report, calls = defaults.VerificationDefaultTests().invoke([
            '--dense', '--trials', 'native-varlen', '--max-length', '768'], expected_exit=1)
        self.assertFalse(report['ok'])
        self.assertEqual(report['coverage']['requested_measured'], 0)
        self.assertEqual(report['coverage']['requested_unverified'], ['native-varlen'])
        self.assertEqual(report['trial_selection']['auto_controls'], ['padding-free', 'native-attention', 'native-gdn'])
        self.assertEqual({c['name'] for c in report['checks']},
                         {'padding-free', 'native-attention', 'native-gdn', 'native-varlen'})
        self.assertTrue(calls)  # segmented matched control itself is runnable

    def test_skip_cli_filters_without_running_other_group_arms(self):
        report, calls = defaults.VerificationDefaultTests().invoke([
            '--dense', '--checks', 'checkpoint', '--skip-trials',
            'alternate', 'mixer', 'mlp', 'offload-no-recompute'])
        self.assertEqual([c['name'] for c in report['checks']], ['no-recompute'])
        self.assertEqual([p['activation_checkpointing'] for p in calls], ['full', 'off'])
        self.assertEqual(report['coverage']['requested_measured'], 1)
        self.assertEqual(report['shapes'], 'fixed full-length sequences')
        self.assertEqual(report['coverage']['filtered'], 4)
        self.assertEqual(report['coverage']['unavailable'], 0)

    def test_rerun_keeps_original_default_workload_unless_scope_changes(self):
        full, _ = defaults.VerificationDefaultTests().invoke(['--dense', '--max-length', '768'])
        selected, calls = defaults.VerificationDefaultTests().invoke([
            '--dense', '--max-length', '768', '--trials', 'streamed'])
        self.assertEqual(selected['examples'], full['examples'])
        self.assertEqual(selected['shapes'], full['shapes'])
        self.assertEqual(selected['workload'], full['workload'])
        self.assertEqual(len(calls), 2)
        scoped, _ = defaults.VerificationDefaultTests().invoke([
            '--dense', '--max-length', '768', '--checks', 'ce', '--trials', 'streamed'])
        self.assertEqual(scoped['shapes'], 'fixed full-length sequences')
        self.assertEqual(scoped['examples'], 1)

    def test_fit_uses_selected_actual_arms_not_the_whole_group(self):
        from training import kernels
        args = self.parse('--trials', 'offload-no-recompute', '--max-length', '768')
        model = {'config': dict(model_type='qwen3_5_text', layer_types=['linear_attention'] * 24)}
        with patch.object(kernels, 'for_model', return_value=()), patch.object(kernels, 'installed', return_value=False):
            arms = selection.fit_arms(args, args, model, 'mp', (0, 1), 'off')
        self.assertEqual(set(arms), {'combined', 'no-recompute', 'offload-no-recompute'})
        self.assertEqual([a['checkpointing'] for a in arms.values()], ['full', 'off', 'off+offload'])

    def test_fit_prefers_compatible_single_then_multi_without_dropping_trials(self):
        args = self.parse('--trials', 'offload-no-recompute', '--max-length', '768')
        model = {'shape': True, 'config': {'max_position_embeddings': 4096}}
        torch = NS(cuda=NS(mem_get_info=lambda i: (100-i, 100)), distributed=NS(is_nccl_available=lambda: True))
        def estimate(_args, _model, mode, devices, free, native, length):
            # Card 0 cannot run this selected arm, card 1 can. Both fit baseline.
            runnable = int(devices != (0,))
            memory = {'combined': [20] * len(devices)}
            if runnable:
                memory['selected'] = [30] * len(devices)
            return fit.Fit(mode, devices, length, (), memory, free, runnable)
        with (patch.object(fit, '_layouts', return_value=[('single', (0,)), ('mp', (0, 1))]),
              patch.object(fit.precision, 'capable', return_value=NS(bf16=False)),
              patch.object(fit, '_estimate', side_effect=estimate)):
            chosen = fit.choose(args, torch, 2, model)
        self.assertEqual(chosen.devices, (1,))
        self.assertEqual(chosen.runnable, 1)


if __name__ == '__main__':
    unittest.main()
