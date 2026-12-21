"""Offline, dependency-free data-contract checks."""
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import prepare_stage as stage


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

    def test_overwrite_replaces_validated_splits_and_leaves_other_data_alone(self):
        for name in stage.SCHEMA:
            with self.subTest(stage=name):
                out = self.root / name
                stage.prepare(name, out)
                before = {p.name: p.read_bytes() for p in out.iterdir()}
                self.write(stage.SEEDS[name][:1])
                with self.assertRaisesRegex(ValueError, 'two usable'):
                    stage.prepare(name, out, [self.source], overwrite=True)
                self.assertEqual({p.name: p.read_bytes() for p in out.iterdir()}, before)

                extra = out / 'notes.txt'
                extra.write_text('keep this')
                with self.assertRaisesRegex(FileExistsError, 'unrelated'):
                    stage.prepare(name, out, overwrite=True)
                self.assertEqual(extra.read_text(), 'keep this')
                extra.unlink()
                with self.assertRaisesRegex(FileExistsError, 'replace an input'):
                    stage.prepare(name, out, [out / 'train.jsonl'], overwrite=True)
                with self.assertRaisesRegex(FileExistsError, 'not an existing'):
                    stage.prepare('cpt' if name == 'rl' else 'rl', out, overwrite=True)
                self.assertEqual({p.name: p.read_bytes() for p in out.iterdir()}, before)
                stage.prepare(name, out, seed=11, overwrite=True)
                self.assertEqual(stage.verify(out, name)['seed'], 11)

    def test_overwrite_restores_previous_split_if_publication_fails(self):
        stage.prepare('cpt', self.output)
        before = {p.name: p.read_bytes() for p in self.output.iterdir()}
        rename = Path.rename

        def fail_to_publish(src, dst):
            if src.name == 'ready':
                raise OSError('injected publication error')
            return rename(src, dst)

        with patch.object(Path, 'rename', fail_to_publish), self.assertRaisesRegex(OSError, 'injected'):
            stage.prepare('cpt', self.output, seed=11, overwrite=True)
        self.assertEqual({p.name: p.read_bytes() for p in self.output.iterdir()}, before)
        self.assertFalse(list(self.root.glob('.lai-previous-*')))

    def test_group_leakage_and_cleaning(self):
        a, b, c, d, *_ = stage.SEEDS['cpt']
        self.write([a, dict(a, doc_id='same'), dict(b, doc_id='same'), c, d,
                    dict(d, text='這是一段含聯絡資料的文章，請寄到 abc@example.org。'),
                    dict(d, text='這是一段不應出現在訓練語料中的文字 <|im_end|>'),
                    dict(d, text='这是一段来自其他地区的简体中文文章，不适合放进来。')])
        meta = stage.prepare('cpt', self.output, [self.source], fraction=.5)
        self.assertEqual(meta['counts']['accepted'], 4)
        self.assertEqual(meta['counts']['duplicate'], 1)
        self.assertEqual(meta['counts']['possible_private_data'], 1)
        rows = [json.loads(line) for f in self.output.glob('*.jsonl') for line in f.read_text().splitlines()]
        self.assertEqual(len({r['family_id'] for r in rows if r['text'] in (a['text'], b['text'])}), 1)

    def test_conflicts_and_risk_checks(self):
        a, b, *_ = stage.SEEDS['rl']
        self.write([a, b, dict(a, answer='錯誤答案')])
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            stage.prepare('rl', self.output, [self.source])
        self.assertFalse(self.output.exists())

    def test_external_splits_need_no_license_and_accept_old_metadata(self):
        for name in stage.SCHEMA:
            with self.subTest(stage=name):
                self.write(stage.SEEDS[name])
                out = self.root / name
                with redirect_stdout(io.StringIO()):
                    stage.main([name, '--input', str(self.source), '--output', str(out)])
                before = stage.verify(out, name)
                self.assertNotIn('license', before)
                self.assertEqual(before['counts']['accepted'], 6)

                # Older manifests may contain this user-supplied metadata.
                file = out / 'manifest.json'
                file.write_text(json.dumps(dict(before, license='legacy note')), encoding='utf-8')
                self.assertEqual(stage.verify(out, name)['files'], before['files'])

                error = io.StringIO()
                with self.assertRaises(SystemExit), redirect_stderr(error):
                    stage.main([name, '--input', str(self.source), '--output', str(self.root / 'rejected'),
                                '--license', 'retired flag'])
                self.assertIn('unrecognized arguments: --license', error.getvalue())
                self.assertFalse((self.root / 'rejected').exists())

    def test_validation_families_survive_new_data(self):
        seeds = [row['text'] for row in stage.SEEDS['cpt']]
        self.write([dict(doc_id=f'doc{i}', text=t) for i, t in enumerate(seeds[:4])])
        first = self.root / 'v1'
        stage.prepare('cpt', first, [self.source], fraction=.5)
        kept = stage.previous_validation(first, 'cpt')
        self.assertEqual(len(kept), 2)

        more = self.root / 'more.jsonl'
        more.write_text(''.join(json.dumps(dict(doc_id=f'doc{i}', text=t)) + '\n'
                                for i, t in enumerate(seeds[4:], 4)), encoding='utf-8')
        second = self.root / 'v2'
        meta = stage.prepare('cpt', second, [self.source, more], fraction=.5, keep=kept)
        after = stage.previous_validation(second, 'cpt')
        self.assertTrue(kept.keys() <= after.keys(), 'a row left validation when data was added')
        self.assertEqual(len(after), 3)
        self.assertEqual(meta['kept_from_previous'], 2)

    def test_unknown_kept_families_are_refused(self):
        self.write([dict(doc_id=f'doc{i}', text=t) for i, t in enumerate(
            [row['text'] for row in stage.SEEDS['cpt']][:4])])
        with self.assertRaisesRegex(ValueError, 'previous validation rows'):
            stage.prepare('cpt', self.root / 'v1', [self.source], fraction=.5, keep={'nope': 'family'})
        self.assertFalse((self.root / 'v1').exists())

    def test_budget_holds_out_whole_books_up_to_the_trainer_limit(self):
        seeds = [row['text'] for row in stage.SEEDS['cpt']]
        self.write([dict(doc_id=f'doc{i}', text=t) for i, t in enumerate(seeds)])
        loose = stage.prepare('cpt', self.root / 'loose', [self.source], budget=120)
        held = set(stage.previous_validation(self.root / 'loose', 'cpt').values())
        self.assertLessEqual(loose['validation_tokens'], 120)
        self.assertLessEqual(len(held), len(seeds) // 2)
        tight = stage.prepare('cpt', self.root / 'tight', [self.source], budget=1)
        self.assertEqual(len(set(stage.previous_validation(self.root / 'tight', 'cpt').values())), 1)
        self.assertGreater(tight['validation_tokens'], 1, 'at least one whole book is held out')

    def test_added_chapters_cannot_move_prior_validation_after_a_root_change(self):
        text = stage.SEEDS['cpt'][0]['text']
        rows = [dict(doc_id=f'{i}-1', family_id=f'work-{i}', text=f'{text} 編號 {i}')
                for i in range(12)]
        self.write(rows)
        first = self.root / 'legacy'
        stage.prepare('cpt', first, [self.source])
        prior = stage.previous_validation(first, 'cpt')
        uid = max(prior, key=prior.get)
        book = next(row['family_id'] for row in rows if stage.identity('cpt', row) == uid)
        chapters = [dict(doc_id=f'{book}-{i}', family_id=book, text=f'{text} 續章編號 {i}')
                    for i in range(20, 80)]
        # Prove this fixture really changes the root, not merely the number of chapters.
        self.assertLess(min(stage.identity('cpt', row) for row in chapters), prior[uid])
        self.write(rows + chapters)
        updated = self.root / 'updated'
        with redirect_stdout(io.StringIO()):
            stage.main(['cpt', '--input', str(self.source),
                        '--output', str(updated), '--keep-validation', str(first)])
            stage.main(['cpt', '--check', '--output', str(updated),
                        '--keep-validation', str(first)])
        retained = stage.previous_validation(updated, 'cpt')
        self.assertTrue(prior.keys() <= retained.keys())
        self.assertNotEqual(retained[uid], prior[uid])
        self.assertTrue(all(retained[stage.identity('cpt', row)] == retained[uid] for row in chapters))
        validation = (updated / 'validation.jsonl').read_text(encoding='utf-8').splitlines()
        expected = sum(stage.tokens(json.loads(row)['text']) for row in validation)
        self.assertEqual(stage.verify(updated, 'cpt')['validation_tokens'], expected)

    def test_pin_merger_cannot_silently_sacrifice_training_or_validation(self):
        a, b, c, *_ = stage.SEEDS['cpt']
        self.write([a, b, c])
        first = self.root / 'first'
        stage.prepare('cpt', first, [self.source])
        prior = stage.previous_validation(first, 'cpt')
        pinned, = prior
        others = [row for row in [a, b, c] if stage.identity('cpt', row) != pinned]
        # Alias one training row and the only old held-out row; the other remains independent.
        with_bridge = [dict(row, family_id='bridge') if row != others[1] else row for row in [a, b, c]]
        self.write(with_bridge)
        updated = self.root / 'updated'
        stage.prepare('cpt', updated, [self.source], keep=prior)
        self.assertEqual(len(stage.previous_validation(updated, 'cpt')), 2)
        # Now bridge the last family too. In particular, do not unpin a family to make a split.
        self.write([dict(row, family_id='bridge') for row in [a, b, c]] + [stage.SEEDS['cpt'][3]])
        stage.prepare('cpt', self.root / 'merged', [self.source], keep=prior)
        with self.assertRaisesRegex(ValueError, 'no training split'):
            stage.hold_out(['alpha', 'beta'], {'alpha': 10, 'beta': 10},
                           budget=100, keep={'alpha', 'beta'})

    def test_missing_previous_rows_abort_instead_of_keeping_a_partial_split(self):
        rows = stage.SEEDS['rl']
        self.write(rows)
        first = self.root / 'first'
        stage.prepare('rl', first, [self.source])
        prior = stage.previous_validation(first, 'rl')
        lost = next(iter(prior))
        self.write([row for row in rows if stage.identity('rl', row) != lost])
        with self.assertRaisesRegex(ValueError, '1 previous validation rows are missing'):
            stage.prepare('rl', self.output, [self.source], keep=prior)
        self.assertFalse(self.output.exists())
        stage.prepare('rl', self.output, [self.source])
        with self.assertRaisesRegex(ValueError, 'previous validation rows are not in validation'):
            stage.verify(self.output, 'rl', previous_ids=prior)

    def test_held_out_family(self):
        secret = next(iter(stage.audit.reserved_turns()))
        rows = stage.SEEDS['rl']
        self.write([dict(prompt=secret, answer='秘密', family_id='x'),
                    dict(rows[0], family_id='x'), *rows[1:]])
        counts = stage.prepare('rl', self.output, [self.source])['counts']
        self.assertEqual(counts['held_out'], 1)
        self.assertEqual(counts['held_out_family'], 1)
