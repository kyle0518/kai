"""End-to-end tests of the bundled KAI Chat suite. No public datasets or server needed."""
from contextlib import redirect_stderr, redirect_stdout
from collections import Counter
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from evaluation.benchmarks.chat import CHAT_STYLE, DIMENSIONS, DIALOGUES, examples
from evaluation.grading import candidates
from evaluation.report import report
from evaluation.review import interactive, review_queue
from evaluation.runner import execute, parse_args, preview


class ChatTests(unittest.TestCase):
    def test_nested_profiles(self):
        self.assertEqual(parse_args(['--dry-run']).profile, 'standard')
        previous = set()
        for name, size in [('quick', 10), ('standard', 30), ('full', 60)]:
            args = parse_args(['--suite', 'chat', '--profile', name, '--dry-run'])
            self.assertEqual(args.sets, ['kai_chat', 'kai_basic'])
            ids = {uid for part in args.selected.values() for uid in part}
            self.assertTrue(previous < ids)
            previous = ids
            self.assertEqual(len(ids), size)
            self.assertEqual(len(args.selected['kai_basic']), size // 5)
            groups = Counter(g['group'] for q, g in examples('kai_chat') if q['id'] in ids)
            self.assertEqual(groups, {k: size // 10 for k in DIALOGUES})
            with redirect_stdout(StringIO()) as out:
                preview(args)
            self.assertIn(f'{size} cases, {size * 26 // 10} turns', out.getvalue())

    def test_examples(self):
        for name, count in [('kai_chat', 48), ('kai_basic', 12)]:
            rows = list(examples(name))
            self.assertEqual(len({q['id'] for q, _ in rows}), count)
            self.assertEqual(len({q['turns'][0] for q, _ in rows}), count)
            for q, g in rows:
                self.assertEqual(q['id'], g['id'])
                self.assertEqual(set(q), {'id', 'turns', 'max_tokens'})
                if name == 'kai_chat':
                    self.assertEqual(len(q['turns']), 3)
                    self.assertNotIn(g['target'], ''.join(q['turns']))
                    self.assertEqual(candidates(q), [])
                else:
                    self.assertIn(g['target'], candidates(q))
                    self.assertEqual(len(candidates(q)), 4)

    def test_custom(self):
        self.assertEqual(parse_args(['--sets', 'kai_memory', '--dry-run']).suite, 'legacy')
        self.assertEqual(parse_args(['--sets', 'kai_basic', '--mode', 'likelihood', '--dry-run']).suite, 'focus')
        for flags in [['--mode', 'likelihood'], ['--sets', 'kai_chat', 'mmlu'],
                      ['--suite', 'chat', '--profile', 'quick', '--limit', '2']]:
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args([*flags, '--dry-run'])

    def test_style_and_interactive_resume(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            folder = Path(tmp)
            model = Mock(info={'weights': 'fake'})
            model.infer.return_value = dict(answers=['a', 'b', 'c'], likelihood=None,
                                            calls=[dict(stop='eos')] * 3)
            flags = ['--suite', 'chat', '--sets', 'kai_chat', '--limit', '2', '--output', 'runs/example']
            execute(model, parse_args(flags), folder)
            req = model.infer.call_args.args[0]
            self.assertEqual(req['history'], [dict(role='system', content=CHAT_STYLE)])
            raw = parse_args([*flags, '--raw-chat'])
            self.assertIsNone(raw.chat_style)
            with self.assertRaisesRegex(ValueError, 'configuration changed'):
                execute(model, raw, folder)
            with patch('builtins.input', side_effect=['bad', '201', '第一段', 'q']):
                interactive(folder)
            self.assertEqual(report(folder)['kai_chat']['review'], 1)
            with patch('builtins.input', side_effect=['020', '第二段']):
                interactive(folder)
            stats = report(folder)['kai_chat']
            self.assertEqual(stats['chat']['n'], 2)
            self.assertEqual(stats['chat']['averages'], dict(zip(DIMENSIONS, [1, 1, .5])))
            self.assertIn('第一段', (folder / 'report.md').read_text())
            with TemporaryDirectory() as other:
                execute(model, raw, Path(other))
                self.assertNotIn('history', model.infer.call_args.args[0])

    def test_review(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), patch('evaluation.profiles.ROOT', Path(tmp)):
            folder = Path(tmp)
            model = Mock(info={'weights': 'mock'})
            def answer(q, options, generate):
                chat = len(q['turns']) == 3
                self.assertEqual(options, [] if chat else list('ABCD'))
                return dict(answers=['早', '好', ''] if chat else ['B'], likelihood=None,
                            calls=[dict(stop='limit' if chat else 'eos')])
            model.infer.side_effect = answer
            args = parse_args(['--suite', 'chat', '--profile', 'quick', '--output', 'runs/example'])
            execute(model, args, folder)
            summary = report(folder)
            self.assertEqual(summary['kai_basic']['generate']['correct'], 1)
            self.assertEqual(summary['kai_chat']['chat']['empty'], 8)
            self.assertEqual(summary['kai_chat']['chat']['limited'], 8)
            self.assertEqual(summary['kai_chat']['chat']['averages'], {})
            reviews = list(review_queue(folder))
            self.assertEqual(len(reviews), 8)
            def store():
                (folder / 'review.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in reviews))
            reviews[0]['scores'] = dict(zip(DIMENSIONS, [2, 1, 0]))
            reviews[1]['scores'][DIMENSIONS[0]] = 0
            store()
            stats = report(folder)['kai_chat']
            self.assertEqual(stats['review'], 7)
            self.assertEqual(stats['chat']['averages'], reviews[0]['scores'])
            self.assertEqual(stats['groups']['自然接話']['n'], 1)
            self.assertNotIn('generate', stats)
            for value in [True, -1, 3, '0']:
                reviews[0]['scores'][DIMENSIONS[0]] = value
                store()
                with self.assertRaisesRegex(ValueError, 'Invalid chat scores'):
                    report(folder)
            reviews[0]['scores'][DIMENSIONS[0]] = 1
            reviews[0]['turns'][0] = 'different'
            store()
            with self.assertRaisesRegex(ValueError, 'rubric changed'):
                report(folder)
