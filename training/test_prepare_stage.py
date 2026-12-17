"""Offline, dependency-free data-contract checks."""
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import prepare_stage as stage


class PrepareStageTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / 'split'
        self.source = self.root / 'raw.jsonl'

    def write(self, rows):
        self.source.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')

    def test_smoke_and_wrong_phase(self):
        for name in stage.SCHEMA:
            out = self.root / name
            with redirect_stdout(io.StringIO()):
                stage.main([name, '--smoke', '--output', str(out)])
                stage.main([name, '--check', '--output', str(out)])
            self.assertEqual(stage.verify(out, name)['counts']['accepted'], 6)
            with self.assertRaises(ValueError):
                stage.verify(out, 'cpt' if name == 'rl' else 'rl')
            with self.assertRaises(FileExistsError):
                stage.prepare(name, out)
            (out / 'train.jsonl').write_text('bad\n')
            with self.assertRaisesRegex(ValueError, 'Checksum'):
                stage.verify(out, name)

    def test_group_leakage_and_cleaning(self):
        a, b, c, d, *_ = stage.SEEDS['cpt']
        self.write([a, dict(a, doc_id='same'), dict(b, doc_id='same'), c, d,
                    dict(d, text='這是一段含聯絡資料的文章，請寄到 abc@example.org。'),
                    dict(d, text='這是一段不應出現在訓練語料中的文字 <|im_end|>'),
                    dict(d, text='这是一段来自其他地区的简体中文文章，不适合放进来。')])
        meta = stage.prepare('cpt', self.output, [self.source], 'internal', .5)
        self.assertEqual(meta['counts']['accepted'], 4)
        self.assertEqual(meta['counts']['duplicate'], 1)
        self.assertEqual(meta['counts']['possible_private_data'], 1)
        rows = [json.loads(line) for f in self.output.glob('*.jsonl') for line in f.read_text().splitlines()]
        self.assertEqual(len({r['family_id'] for r in rows if r['text'] in (a['text'], b['text'])}), 1)

    def test_conflicts_and_risk_checks(self):
        a, b, *_ = stage.SEEDS['rl']
        self.write([a, b, dict(a, answer='錯誤答案')])
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            stage.prepare('rl', self.output, [self.source], 'internal')
        self.assertFalse(self.output.exists())
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            stage.main(['rl', '--input', str(self.source), '--output', str(self.output)])

    def test_validation_families_survive_new_data(self):
        seeds = [row['text'] for row in stage.SEEDS['cpt']]
        self.write([dict(doc_id=f'doc{i}', text=t) for i, t in enumerate(seeds[:4])])
        first = self.root / 'v1'
        stage.prepare('cpt', first, [self.source], 'internal', .5)
        kept = stage.previous_validation(first)
        self.assertEqual(len(kept), 2)

        more = self.root / 'more.jsonl'
        more.write_text(''.join(json.dumps(dict(doc_id=f'doc{i}', text=t)) + '\n'
                                for i, t in enumerate(seeds[4:], 4)), encoding='utf-8')
        second = self.root / 'v2'
        meta = stage.prepare('cpt', second, [self.source, more], 'internal', .5, keep=kept)
        after = stage.previous_validation(second)
        self.assertTrue(kept <= after, 'a family left validation when data was added')
        self.assertEqual(len(after), 3)
        self.assertEqual(meta['kept_from_previous'], 2)

    def test_unknown_kept_families_are_refused(self):
        self.write([dict(doc_id=f'doc{i}', text=t) for i, t in enumerate(
            [row['text'] for row in stage.SEEDS['cpt']][:4])])
        with self.assertRaisesRegex(ValueError, 'previous validation families'):
            stage.prepare('cpt', self.root / 'v1', [self.source], 'internal', .5, keep={'nope'})

    def test_budget_holds_out_whole_books_up_to_the_trainer_limit(self):
        seeds = [row['text'] for row in stage.SEEDS['cpt']]
        self.write([dict(doc_id=f'doc{i}', text=t) for i, t in enumerate(seeds)])
        loose = stage.prepare('cpt', self.root / 'loose', [self.source], 'internal', budget=120)
        held = stage.previous_validation(self.root / 'loose')
        self.assertLessEqual(loose['validation_tokens'], 120)
        self.assertLessEqual(len(held), len(seeds) // 2)
        tight = stage.prepare('cpt', self.root / 'tight', [self.source], 'internal', budget=1)
        self.assertEqual(len(stage.previous_validation(self.root / 'tight')), 1)
        self.assertGreater(tight['validation_tokens'], 1, 'at least one whole book is held out')

    def test_held_out_family(self):
        secret = next(iter(stage.audit.reserved_turns()))
        rows = stage.SEEDS['rl']
        self.write([dict(prompt=secret, answer='秘密', family_id='x'),
                    dict(rows[0], family_id='x'), *rows[1:]])
        counts = stage.prepare('rl', self.output, [self.source], 'internal')['counts']
        self.assertEqual(counts['held_out'], 1)
        self.assertEqual(counts['held_out_family'], 1)
