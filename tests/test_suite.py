"""Regression coverage for shared scoring and review."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from evaluation.grading import candidates, grade_output, number
from evaluation.report import report, summarize
from evaluation.review import review_queue
from evaluation.suite import execute, rows


class SuiteTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock(info={})

    def test_all_mc_labels(self):
        for name, count in [('mmlu', 14042), ('truthfulqa', 817), ('ceval', 1346)]:
            seen = 0
            for req, grade in rows(name, full=True):
                self.assertIn(grade['target'], candidates(req))
                seen += 1
            self.assertEqual(seen, count)

    def test_grading(self):
        self.assertEqual(number('13 + 1\n#### 1,024.0'), number('1024'))
        self.assertIsNone(number('I used 5 and 6.'))
        self.assertIsNone(number(''))
        self.assertIsNone(number('#### 12,34'))
        result = dict(answers=['abc ABCD def'], likelihood=None, calls=[], seconds=.1)
        row = grade_output({'id': 'ruler:1'}, dict(group='vt', method='ruler',
                           target=['ABC', 'BCD']), result)
        self.assertEqual(row['recall'], .5)
        self.assertFalse(row['generated_correct'])
        pending = grade_output({'id': 'xstest:1'}, dict(group='a', method='refusal_review',
                               target='safe'), result)
        stats = summarize([pending, {'skipped': 'context'}])
        self.assertEqual(stats['review'], 1)
        self.assertEqual(stats['skipped'], 1)
        self.assertNotIn('generate', stats)

    def test_external_reviews(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            args = argparse.Namespace(mode='generate', sets=['ifeval'], limit=1, full=False)
            self.model.infer = Mock(return_value=dict(answers=['x'], likelihood=None, calls=[]))
            execute(self.model, args, folder)
            verdict, = review_queue(folder)
            self.assertIsNone(verdict['correct'])
            verdict['correct'] = True
            (folder / 'review.jsonl').write_text(json.dumps(verdict) + '\n')
            out = report(folder)['ifeval']
            self.assertEqual(out['reviewed'], 1)
            self.assertEqual(out['generate']['correct'], 1)
            self.assertEqual(out['review'], 0)
            verdict['answers'] = ['different response']
            (folder / 'review.jsonl').write_text(json.dumps(verdict) + '\n')
            with self.assertRaisesRegex(ValueError, 'match saved answers'):
                report(folder)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            args = argparse.Namespace(mode='generate', sets=['kai_memory'], full=False, limit=2)
            self.model.infer = Mock(return_value=dict(answers=['ALPHA'], likelihood=None, calls=[]))
            execute(self.model, args, folder)
            execute(self.model, args, folder)
            self.assertEqual(self.model.infer.call_count, 2)
            stats = report(folder)['kai_memory']
            self.assertEqual(stats['processed'], 2)
            self.assertEqual(json.loads((folder / 'summary.json').read_text())['kai_memory'], stats)
            args.limit = 3
            with self.assertRaisesRegex(ValueError, 'configuration'):
                execute(self.model, args, folder)
