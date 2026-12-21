"""Offline checks using the prepared v0.1 data and a simulated model."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from evaluation import runner
from evaluation.report import report
from evaluation.runner import execute, parse_args, preview


class ProfileTests(unittest.TestCase):
    def test_membership_and_preview(self):
        groups = {}
        for name, cases, turns in [('quick', 30, 30), ('standard', 334, 334), ('full', 667, 730)]:
            args = parse_args(['--suite', 'legacy', '--profile', name, '--dry-run'])
            groups[name] = {uid for ids in args.selected.values() for uid in ids}
            self.assertEqual(len(groups[name]), cases)
            with redirect_stdout(StringIO()) as out:
                preview(args)
            self.assertIn(f'{cases} cases, {turns} turns', out.getvalue())
        self.assertTrue(groups['quick'] < groups['standard'] < groups['full'])
        memory = {uid for uid in groups['standard'] if uid.startswith('lai_memory:00:')}
        self.assertEqual(len(memory), 7)
        self.assertTrue(memory <= groups['quick'])

    def test_flags(self):
        for extra in (['--sets', 'mmlu'], ['--limit', '3'], ['--full'],
                      ['--mode', 'likelihood'], ['--resume']):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(['--suite', 'legacy', '--profile', 'full', '--dry-run', *extra])
        args = parse_args(['--suite', 'legacy', '--full', '--limit', '3', '--dry-run'])
        self.assertEqual(args.sets, ['mmlu', 'ceval', 'truthfulqa'])
        self.assertTrue(args.full)
        self.assertIsNone(args.profile)
        self.assertEqual(args.limit, 3)

    def test_timing_on_resume(self):
        model = Mock(info={'weights': 'mock'})
        model.infer.return_value = dict(answers=['A'], likelihood=None, calls=[])
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            folder = Path(tmp) / 'runs' / 'quick'
            args = ['lai', '--profile', 'quick', '--output', str(folder), '--mode', 'generate']
            with patch.object(runner, 'REPO', Path(tmp)), patch.object(
                    runner, 'isolated', return_value=nullcontext(model)), patch('sys.argv', args):
                runner.main()
                timing = folder / 'timing.json'
                first = json.loads(timing.read_text())['elapsed_s']
                self.assertGreater(first, 0)
                args.append('--resume')
                args[2] = 'standard'
                with self.assertRaisesRegex(ValueError, 'configuration changed'):
                    runner.main()
                self.assertEqual(json.loads(timing.read_text())['elapsed_s'], first)
                args[2] = 'quick'
                runner.main()
                self.assertGreater(json.loads(timing.read_text())['elapsed_s'], first)
                self.assertEqual(model.infer.call_count, 10)

    def test_results_and_resume(self):
        for name, count in [('quick', 30), ('standard', 334), ('full', 667)]:
            with self.subTest(name=name), TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                folder = Path(tmp)
                model = Mock(info={'weights': 'mock'})
                model.infer.return_value = dict(answers=['ALPHA'], likelihood=None, calls=[])
                args = parse_args(['--suite', 'legacy', '--profile', name, '--output', 'runs/test', '--mode', 'generate'])
                execute(model, args, folder)
                summary = report(folder)
                self.assertEqual(sum(x['planned'] for x in summary.values()), count)
                self.assertEqual(sum(x['processed'] for x in summary.values()), count)
                self.assertEqual(sum(x['review'] for x in summary.values()), 217 if name == 'full' else 0)
                if name == 'quick':
                    execute(model, args, folder)
                    self.assertEqual(model.infer.call_count, count)
                    other = parse_args(['--suite', 'legacy', '--profile', 'standard', '--output', 'runs/test', '--mode', 'generate'])
                    with self.assertRaisesRegex(ValueError, 'configuration changed'):
                        execute(model, other, folder)
                    path = folder / 'mmlu/00001.json'
                    path.write_text(json.dumps({'id': 'wrong'}))
                    with self.assertRaisesRegex(ValueError, 'IDs do not match'):
                        report(folder)
