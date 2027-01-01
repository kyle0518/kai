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
        self.assertFalse(list(self.root.glob('.kai-previous-*')))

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

    def test_related_content_links_families_and_cross_split_check_is_independent(self):
        shared = '清晨的海風吹過市場。\n晚上的街燈照著行人。\n大家在河岸邊散步。'
        a = dict(doc_id='甲', text=shared + '\n天色漸暗。')
        b = dict(doc_id='乙', text='沿河走去。\n' + shared)
        self.write([a, b, *stage.SEEDS['cpt'][:3]])
        meta = stage.prepare('cpt', self.output, [self.source], fraction=.4)
        self.assertEqual(len(meta['overlap_links']), 1)
        # Rebuild a split with distinct IDs and checksums that would otherwise pass.
        rows = [json.loads(line) for name in ('train', 'validation')
                for line in (self.output / f'{name}.jsonl').read_text().splitlines()]
        pair = [row for row in rows if row['text'] in (a['text'], b['text'])]
        self.assertEqual(pair[0]['family_id'], pair[1]['family_id'])
        pair[0]['family_id'] = 'different'
        for name, contents in [('validation', [pair[0]]), ('train', [r for r in rows if r != pair[0]])]:
            file = self.output / f'{name}.jsonl'
            file.write_text(''.join(json.dumps(r) + '\n' for r in contents))
            meta['files'][name] = dict(rows=len(contents), sha256=stage.audit.file_hash(file))
        (self.output / 'manifest.json').write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, 'Cross-split document overlap'):
            stage.verify(self.output, 'cpt')

    def test_long_excerpt_joins_large_documents_below_report_threshold(self):
        excerpt = '森林中的小屋' * 300
        self.write([dict(doc_id='甲', text='東' * 10000 + '\n' + excerpt),
                    dict(doc_id='乙', text='西' * 10000 + '\n' + excerpt), stage.SEEDS['cpt'][0]])
        meta = stage.prepare('cpt', self.output, [self.source])
        self.assertEqual(meta['train_families'] + meta['validation_families'], 2)
        self.assertLess(meta['overlap_links'][0]['shorter_coverage'], .2)

    def test_separate_volumes_stay_together_without_text_overlap(self):
        names = ['小說. 上', '小說. 下', '另一部. 1', '另一部. ２', '一九八四', '一九八五']
        self.write([dict(row, doc_id=name) for name, row in zip(names, stage.SEEDS['cpt'])])
        meta = stage.prepare('cpt', self.output, [self.source], fraction=.5)
        self.assertEqual(meta['train_families'] + meta['validation_families'], 4)
        groups = {r['row']: r['family_id'] for path in self.output.glob('*.jsonl')
                  for r in map(json.loads, path.read_text().splitlines())}
        self.assertEqual(groups[1], groups[2])
        self.assertEqual(groups[3], groups[4])
        self.assertNotEqual(groups[5], groups[6])

    def test_balanced_budget_and_previous_train_exclusion(self):
        weights = {'a': 31, 'b': 41, 'c': 18, 'd': 5, 'e': 22}
        chosen, used = stage.balanced_holdout(list(weights), weights, 3, 72, {'a'})
        self.assertEqual(set(chosen), {'a', 'c', 'e'})
        self.assertEqual(used, 71)
        with self.assertRaisesRegex(ValueError, 'Cannot fit'):
            stage.balanced_holdout(list(weights), weights, 3, 50, {'a'})
        first = self.root / 'old'
        self.write(stage.SEEDS['cpt'][:4])
        stage.prepare('cpt', first, [self.source], fraction=.25)
        held = stage.previous_validation(first, 'cpt')
        self.write(stage.SEEDS['cpt'])
        with redirect_stdout(io.StringIO()):
            stage.main(['cpt', '--input', str(self.source), '--output', str(self.output),
                        '--validation-families', '3', '--keep-validation', str(first), '--no-progress'])
        expected = set(held) | {stage.identity('cpt', row) for row in stage.SEEDS['cpt'][4:]}
        self.assertEqual(set(stage.previous_validation(self.output, 'cpt')), expected)
        with self.assertRaisesRegex(ValueError, 'Cannot fit'):
            stage.prepare('cpt', self.root / 'impossible', [self.source], keep=held, validation_families=4,
                          previous_train=first / 'train.jsonl')

    def test_prior_training_volume_alias_survives_absent_books_and_next_generation(self):
        seed = stage.SEEDS['cpt']
        old_book = dict(doc_id='霧海 第1冊', text=seed[0]['text'] * 3)
        pinned = dict(doc_id='雨夜短篇', text=seed[1]['text'])
        new_book = dict(doc_id='霧海 第2冊', text=seed[2]['text'] * 3)
        independent = dict(doc_id='另一長篇', text=seed[3]['text'] * 5)
        first = self.root / 'old'
        self.write([old_book, pinned])
        stage.prepare('cpt', first, [self.source], budget=stage.tokens(pinned['text']))
        kept = stage.previous_validation(first, 'cpt')
        self.assertEqual(set(kept), {stage.identity('cpt', pinned)})
        self.write([pinned, new_book, independent])
        with self.assertRaisesRegex(ValueError, 'Cannot fit'):
            stage.prepare('cpt', self.output, [self.source], keep=kept, validation_families=2,
                          budget=stage.tokens(pinned['text']) + stage.tokens(new_book['text']),
                          previous_train=first / 'train.jsonl')
        stage.prepare('cpt', self.output, [self.source], keep=kept, validation_families=2,
                      budget=1000, previous_train=first / 'train.jsonl')
        retained = stage.previous_validation(self.output, 'cpt')
        self.assertEqual(set(retained), {stage.identity('cpt', a) for a in (pinned, independent)})
        self.assertIn(stage.audit.digest(['volume_series', '霧海']),
                      stage.verify(self.output, 'cpt')['historical_train_aliases'])
        # Remove the entire series in an intermediate release, not just one volume.
        middle = self.root / 'middle'
        other = dict(doc_id='新書', text=seed[5]['text'] * 5)
        self.write([pinned, independent, other])
        stage.prepare('cpt', middle, [self.source], keep=retained, validation_families=2,
                      budget=2000, previous_train=self.output / 'train.jsonl')
        self.assertIn(stage.audit.digest(['volume_series', '霧海']),
                      stage.verify(middle, 'cpt')['historical_train_aliases'])
        later = self.root / 'later'
        volume3 = dict(doc_id='霧海 第3冊', text=seed[4]['text'] * 3)
        independent2 = dict(doc_id='不同題材', text=seed[0]['text'] + seed[4]['text'] + '故事於此結束。')
        # Use fresh, unrelated prose; no shared paragraphs with earlier volumes.
        self.write([pinned, independent, volume3, other, independent2])
        stage.prepare('cpt', later, [self.source], keep=retained, validation_families=3,
                      budget=2000, previous_train=middle / 'train.jsonl')
        self.assertNotIn(stage.identity('cpt', volume3), stage.previous_validation(later, 'cpt'))

    def test_legacy_prior_missing_book_cannot_enlarge_validation(self):
        first = self.root / 'legacy'
        rows = stage.SEEDS['cpt'][:3]
        self.write(rows)
        stage.prepare('cpt', first, [self.source], fraction=1/3)
        kept = stage.previous_validation(first, 'cpt')
        manifest = stage.verify(first, 'cpt')
        for key in ('family_lineage', 'historical_train_aliases', 'legacy_prior_lineage_incomplete'):
            manifest.pop(key)
        (first / 'manifest.json').write_text(json.dumps(manifest))
        still = [r for r in rows if stage.identity('cpt', r) in kept]
        self.write(still + stage.SEEDS['cpt'][3:])
        with self.assertRaisesRegex(ValueError, 'Legacy CPT reference lacks family lineage'):
            stage.prepare('cpt', self.output, [self.source], keep=kept, validation_families=2,
                          previous_train=first / 'train.jsonl')
        stage.prepare('cpt', self.output, [self.source], keep=kept, previous_train=first / 'train.jsonl')
        self.assertEqual(set(stage.previous_validation(self.output, 'cpt')), set(kept))
        self.assertTrue(stage.verify(self.output, 'cpt')['legacy_prior_lineage_incomplete'])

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
