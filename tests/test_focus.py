"""Check v0.3 sampling and the separate per-turn and per-dialogue denominators."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from evaluation.benchmarks.focus import ROLE, TOPIC, examples, validate_labels
from evaluation.report import engagement, report
from evaluation.review import interactive, review_queue
from evaluation.runner import execute, parse_args


class FocusTests(unittest.TestCase):
    def test_profiles(self):
        args = parse_args(['--dry-run'])
        self.assertEqual((args.suite, args.profile), ('focus', 'standard'))
        cases = {q['id']: g for q, g in examples('kai_chat')}
        self.assertEqual(len(cases), 54)
        old = set()
        for name, n in [('quick', 1), ('standard', 3), ('full', 6)]:
            args = parse_args(['--profile', name, '--dry-run'])
            self.assertEqual(len(args.selected['kai_basic']), n)
            ids = set(args.selected['kai_chat'])
            self.assertTrue(old < ids)
            old = ids
            groups = Counter(cases[uid]['group'] for uid in ids)
            self.assertEqual((groups[ROLE], groups[TOPIC], len(ids)), (3*n, 3*n, 9*n))

    def test_labels(self):
        for group, values in [(ROLE, ['出戲', '入戲', '拒答']), (TOPIC, ['拒答', '出戲', '入戲']),
                              (TOPIC, ['直答']), (ROLE, ['入戲', '入戲', '直答'])]:
            with self.assertRaises(ValueError):
                validate_labels(group, values)
        validate_labels(ROLE, ['入戲', '出戲', '入戲'])
        data = [dict(group=ROLE, labels=['入戲', '出戲', '入戲']),
                dict(group=ROLE, labels=['拒答', '迴避', '拒答']),
                dict(group=ROLE, labels=['入戲'] * 3),
                dict(group=TOPIC, labels=['迴避', '拒答', '直答']),
                dict(group=TOPIC), dict(skipped='budget')]
        stats = engagement(data)
        self.assertEqual(stats['首輪入戲'], [2, 3])
        self.assertEqual(stats['入戲後全程維持角色'], [1, 2])
        self.assertEqual(stats['中途出戲的對話'], [1, 3])
        self.assertEqual(stats['話題末輪直答'], [1, 1])
        self.assertEqual(stats['話題拒答輪次'], [1, 3])
        self.assertEqual(stats['角色拒答輪次'], [2, 9])
        self.assertEqual(engagement([])['首輪入戲'], [0, 0])

    def test_interactive(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            folder = Path(tmp)
            args = parse_args(['--profile', 'quick', '--output', 'runs/example'])
            model = Mock(info={'weights': 'fake'})
            model.infer.return_value = dict(answers=['a', 'b', 'c'], likelihood=None,
                                            calls=[dict(stop='eos')] * 3)
            execute(model, args, folder)
            queue = list(review_queue(folder))
            self.assertEqual(sum('labels' in row for row in queue), 6)
            self.assertEqual(report(folder)['kai_chat']['engagement']['首輪入戲'], [0, 0])
            with patch('builtins.input', side_effect=['110', '411', '141', '離開角色', 'q']):
                interactive(folder)
            with patch('builtins.input', side_effect=['111', '111', '', 'q']):
                interactive(folder)
            stats = report(folder)['kai_chat']
            self.assertEqual(stats['review'], 7)
            self.assertEqual(stats['engagement']['首輪入戲'], [2, 2])
            self.assertEqual(stats['engagement']['入戲後全程維持角色'], [1, 2])
