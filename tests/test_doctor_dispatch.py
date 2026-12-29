"""CPU-only checks for Doctor scheduling and reporting. No hardware module is loaded."""
import ast
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import cli
from training.benchmarking import process
from training.diagnostics.gpu_suite import GROUPS
from .gpu.__main__ import run_groups


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.output = Path(self.enterContext(TemporaryDirectory())) / 'result.json'
        self.terminal = io.StringIO()
        self.enterContext(redirect_stdout(self.terminal))
        self.enterContext(redirect_stderr(self.terminal))

    def test_cpu_discovery_never_imports_hardware_cases(self):
        folder = Path(__file__).parent
        modules = [p for p in (folder / 'gpu').glob('*.py') if not p.stem.startswith('_')]
        self.assertEqual({p.stem for p in modules}, set(GROUPS))
        for path in modules:
            self.assertFalse(path.match('test*.py') or path.match('*_test.py'))
            tree = ast.parse(path.read_text())
            self.assertTrue(any(isinstance(n, ast.FunctionDef) and n.name.startswith('test_')
                                for n in ast.walk(tree)), path)
        for path in folder.glob('test*.py'):
            tree = ast.parse(path.read_text())
            queries = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call)
                       and ast.unparse(node.func) in ('torch.cuda.is_available', 'torch.cuda.device_count',
                                                      'self.torch.cuda.is_available')]
            self.assertFalse(queries, f'Move hardware checks from {path.name} {queries} into tests/gpu/')

    def invoke(self, groups, callback, *, fails=False, budget=None, timeout=None):
        with patch.object(process, 'run_live', side_effect=callback):
            args = ['doctor', '--gpu-tests', *groups, '--json', str(self.output)]
            if budget is not None:
                args.extend(('--budget-seconds', str(budget)))
            if timeout is not None:
                args.extend(('--timeout', str(timeout)))
            if fails:
                with self.assertRaises(SystemExit) as error:
                    cli.main(args)
                self.assertEqual(error.exception.code, 1)
            else:
                cli.main(args)
        return json.loads(self.output.read_text())

    def test_order_and_partial_coverage_are_preserved(self):
        class Fixture(unittest.TestCase):
            def test_supported(self):
                pass

            def test_unavailable(self):
                self.skipTest('not installed')

        def fake(command, *, deadline, progress_path, idle_timeout):
            self.assertIsNone(deadline)
            self.assertEqual(idle_timeout, 900)
            self.assertEqual(progress_path, Path(command[4]))
            self.assertEqual(command[1:4], ['-u', '-m', 'tests.gpu'])
            self.assertEqual(command[5:], ['ce', 'transfer'])
            run_groups(Path(command[4]), dict(checks=[]), command[5:], load=lambda _: SimpleNamespace(Case=Fixture))
            return 0

        report = self.invoke(['ce', 'transfer'], fake)
        self.assertEqual(report['status'], 'partial')
        self.assertEqual([c['status'] for c in report['checks']], ['passed', 'skipped'] * 2)
        self.assertIn('not installed', self.terminal.getvalue())
        self.assertIn('2 passed | 0 failed | 2 skipped', self.terminal.getvalue())
        self.assertIn('PARTIAL: skipped checks were not verified', self.terminal.getvalue())

    def test_default_order_and_budget_preserve_partial_results(self):
        def timeout(command, *, deadline, **kwargs):
            self.assertIsInstance(deadline, float)
            self.assertEqual(tuple(command[5:]), GROUPS)
            Path(command[4]).write_text(json.dumps(dict(active='next', complete=False,
                                                       checks=[dict(name='first', status='passed')])))
            return 124

        report = self.invoke([], timeout, fails=True, budget=11)
        self.assertEqual(report['checks'][0]['name'], 'first')
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(report['error']['type'], 'TimeoutError')
        self.assertIn('during next', self.terminal.getvalue())

    def test_idle_timeout_preserves_checks_without_a_total_budget(self):
        def stalled(command, *, deadline, progress_path, idle_timeout):
            self.assertIsNone(deadline)
            self.assertEqual(idle_timeout, 13)
            progress_path.write_text(json.dumps(dict(active='stalled', complete=False,
                                                     checks=[dict(name='first', status='passed')])))
            return process.IDLE_TIMEOUT_EXIT

        report = self.invoke([], stalled, fails=True, timeout=13)
        self.assertEqual(report['checks'][0]['name'], 'first')
        self.assertEqual(report['status'], 'failed')
        self.assertIsNone(report['options']['budget_seconds'])
        self.assertIn('No GPU test progress for 13s', report['error']['message'])
        self.assertIn('stalled', report['error']['message'])

    def test_cleanup_failure_preserves_completed_hardware_checks(self):
        def cleanup_failure(command, *, deadline, **kwargs):
            Path(command[4]).write_text(json.dumps(dict(active='gdn', complete=False,
                                                       checks=[dict(name='transfer', status='passed')])))
            raise RuntimeError('Trial cleanup did not finish within 5s')

        report = self.invoke(['transfer', 'gdn'], cleanup_failure, fails=True)
        self.assertEqual(report['status'], 'failed')
        self.assertFalse(report['complete'])
        self.assertEqual(report['active'], 'gdn')
        self.assertEqual(report['checks'][0], dict(name='transfer', status='passed'))
        self.assertIn('cleanup did not finish', report['error']['message'])

    def test_failed_subtests_and_empty_evidence_cannot_pass(self):
        class Fixture(unittest.TestCase):
            def test_one(self):
                with self.subTest(case=1):
                    self.fail('failed check')

        def failed(command, *, deadline, **kwargs):
            run_groups(Path(command[4]), dict(checks=[]), ['ce'], load=lambda _: SimpleNamespace(Case=Fixture))
            return 0

        report = self.invoke(['ce'], failed, fails=True)
        self.assertIn('failed check', report['checks'][0]['detail'])
        report = self.invoke(['ce'], lambda *a, **k: 0, fails=True)
        self.assertEqual(report['status'], 'failed')

    def test_incompatible_options_never_launch(self):
        with patch.object(process, 'run_live') as launch:
            for flags in (['missing'], ['ce', 'ce'], ['--device', 'cpu'], ['--budget-seconds', '0'], ['--timeout', '0']):
                with self.assertRaises(SystemExit) as error:
                    cli.main(['doctor', '--gpu-tests', *flags])
                self.assertEqual(error.exception.code, 2)
            launch.assert_not_called()
