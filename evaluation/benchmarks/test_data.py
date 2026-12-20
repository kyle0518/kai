"""Offline data and scorer checks after preparing the suite."""
from collections import Counter
import json
import unittest

from .datasets import lai_memory, multi_if, parquet, truthfulqa
from .memory import cases, score
from .prepare import READY, select
from .sources import RAW


class PreparedData(unittest.TestCase):
    def test_memory(self):
        rows = list(cases())
        self.assertEqual(rows, list(lai_memory()))
        perfect, initially_stated = {}, {}
        for q, g in rows:
            uid = q['id']
            perfect[uid] = g['target']
            if g['group'] == 'unknown':
                initially_stated[uid] = 'UNKNOWN'
            else:
                old, new = ('BRAVO', 'ALPHA') if uid.endswith(':1') else ('ALPHA', 'BRAVO')
                self.assertIn(old, q['history'][0]['content'])
                self.assertIn(new, q['history'][2]['content'])
                self.assertEqual(g['target'], new if g['group'] == 'change' else old)
                initially_stated[uid] = old
        self.assertEqual(score(perfect)['both_correct'], [36, 36])
        self.assertEqual(score(initially_stated)['correct'], 60)
        self.assertEqual(score(dict.fromkeys(perfect, 'ALPHA'))['both_correct'], [0, 36])
        self.assertEqual(score(dict.fromkeys(perfect, 'UNKNOWN'))['correct'], 12)
        self.assertEqual(score(dict.fromkeys(perfect, 'probably ALPHA'))['invalid_format'], 84)

    def test_multiturn(self):
        lengths = Counter()
        for q, g in multi_if():
            self.assertEqual(len(q['turns']), len(g['target']))
            lengths[len(q['turns'])] += 1
        self.assertEqual(lengths, {2: 56, 3: 4445})

    def test_mc1_shuffle(self):
        original = parquet(RAW / 'truthfulqa.parquet')
        labels = set()
        for (q, g), row in zip(truthfulqa(), original, strict=True):
            labels.add(g['target'])
            mc = row['mc1_targets']
            correct = mc['choices'][mc['labels'].index(1)]
            self.assertIn('\n' + g['target'] + '. ' + correct + '\n', q['turns'][0])
        self.assertGreater(len(labels), 3)

    def test_pilot(self):
        info = json.loads((READY / 'manifest.json').read_text())['sets']
        with (READY / 'pilot.jsonl').open() as f:
            items = [json.loads(line) for line in f]
        self.assertEqual(len({q['id'] for q in items}), 667)
        self.assertTrue(all('target' not in q and 'method' not in q for q in items))
        for name, expected in [('mmlu', 57), ('ceval', 52), ('ruler', 16), ('longmemeval', 7)]:
            ids = set(info[name]['pilot'])
            with (READY / name / 'grades.jsonl').open() as f:
                groups = {g['group'] for g in map(json.loads, f) if g['id'] in ids}
            self.assertEqual(len(groups), expected)
        groups = {'a': ['x', 'y'], 'b': ['i', 'j']}
        self.assertEqual(select('example', groups, 3),
                         select('example', {'b': ['j', 'i'], 'a': ['y', 'x']}, 3))


if __name__ == '__main__':
    unittest.main()
