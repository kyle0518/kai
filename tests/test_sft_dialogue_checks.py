"""Offline regression cases for the Studio and training boundaries."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sft_studio.dialogue import opening_text
from sft_studio.pipeline import build_generator_input, validate_messages
from sft_studio.quality import analyze
from sft_studio.scenarios import dialogue_pack
from training import prepare_sft as prep


PRINT = next(s for s in dialogue_pack() if s['id'] == 'tw-budget-01')


def conversation(answer='每本收三十八元就能打平。', *, card='讀書會總務', opening=None,
                 update='等一下，改印五十本，還是送五本。'):
    scenario = dict(PRINT, character_card=card, opening=opening or PRINT['opening'])
    lines = [
        build_generator_input(scenario), '總共一千四百元。',
        '其中有五本要送人。', '好，那會有三十五本可以賣。',
        update, '我會以你最新的印量為準。',
        '每本至少收多少整數元才不會虧？', answer,
    ]
    return [dict(role=('user', 'assistant')[i % 2], content=text) for i, text in enumerate(lines)]


class DialogueChecks(unittest.TestCase):
    def collect(self, rows):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'raw.jsonl'
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            return prep.collect([path], None, 42, jobs=1)

    def test_wrapped_plain_and_legacy_duplicates_without_rewriting_messages(self):
        first = conversation()
        other = conversation(card={'name': '小編', 'description': '熟悉校刊的會計。' * 20})
        legacy = json.loads(other[0]['content'])
        legacy.update(user_goal='私人目標', setting='在校刊社討論')
        other[0]['content'] = json.dumps(legacy)
        plain = conversation()
        plain[0]['content'] = PRINT['opening']
        sessions = [dict(id=str(i), family_id=str(i), messages=m)
                    for i, m in enumerate((first, other, plain))]
        before = deepcopy(sessions)
        report = analyze(sessions)
        self.assertEqual(report['exact_canonical_by_id'], {'0': '0', '1': '0', '2': '0'})
        rows, _ = self.collect(sessions)
        self.assertEqual(len({row['family_id'] for row in rows}), 1)
        with self.assertRaisesRegex(ValueError, 'independent families'):
            prep.split(rows, 42, .1)
        self.assertEqual(sessions, before)
        self.assertEqual({r['id'] for r in rows}, {prep.digest(s['messages']) for s in sessions})

    def test_different_answers_kept_together_and_different_openings_separate(self):
        a = conversation()
        b = conversation('成本一千七百元，平均分給四十五本，向上取整後是三十八元。', card='會計')
        c = conversation('先確認是否要加印，等確認後再報價。', opening='我們還需要加印多少本？')
        sessions = [dict(id=str(i), family_id=str(i), messages=m) for i, m in enumerate((a, b, c))]
        self.assertEqual(analyze(sessions)['duplicate_groups'], [])
        rows, _ = self.collect(sessions)
        parts = prep.split(rows, 42, .1)
        self.assertIn({1, 2}, [{r['row'] for r in part} for part in parts.values()])

    def test_verify_detects_old_cross_split_even_with_valid_checksums(self):
        manifest = dict(review_required=False, files={}, counts={'accepted': 2},
                        held_out_sha256=prep.Holdout().sha256)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ('train', 'validation'):
                turns = conversation(card=name)
                path = folder / (name + '.jsonl')
                path.write_text(json.dumps(dict(messages=turns, family_id=name, id=prep.digest(turns))) + '\n')
                manifest['files'][name] = dict(rows=1, sha256=prep.file_hash(path))
            (folder / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'overlap'):
                prep.verify(folder, jobs=1)

    def test_short_hidden_holdout_and_json_fallback(self):
        reserved = prep.Holdout()
        prompt = min(reserved.prompts, key=len)
        turns = conversation(opening=prompt)
        self.assertFalse(reserved.overlaps([prep.key(turns[0]['content'])]))
        with self.assertRaisesRegex(ValueError, 'held_out'):
            self.collect([dict(messages=turns)])
        for raw in ('{', '{"opening":"普通資料"}', '{"opening":42,"character_card":{},"setting":"x"}',
                    '{"opening":"abc","character_card":"c","setting":"s","task":"other"}'):
            self.assertEqual(opening_text(raw), raw)

    def test_print_cost_recomputed_from_user_updates_at_both_boundaries(self):
        wrong = conversation('每本收三十七元就能打平。')
        errors, warnings = validate_messages(wrong)
        self.assertFalse(warnings)
        self.assertIn('print_price_mismatch', errors[0])
        self.assertIn('38', errors[0])
        explained = conversation('總成本是 1700 元，所以每本至少要收 37 元。')
        self.assertIn('print_price_mismatch', validate_messages(explained)[0][0])
        with self.assertRaisesRegex(ValueError, 'print_price_mismatch'):
            prep.messages(dict(messages=wrong))
        rows, meta = self.collect([dict(messages=wrong), dict(messages=conversation())])
        self.assertEqual(meta['counts']['print_price_mismatch'], 1)
        self.assertEqual([r['row'] for r in rows], [2])
        for turns in (conversation(), conversation('每本至少收 ３８ 元。'),
                      conversation('34元', update='改印50本，改成送0本。'),
                      conversation('每本收40元。', opening='印25本，每本30元，製版費是50元。',
                                   update='改印25本，還是送5本。')):
            self.assertEqual(validate_messages(turns), ([], []))
            self.assertEqual(prep.messages(dict(messages=turns)), turns)

    def test_ambiguous_price_is_a_warning_not_a_rejection(self):
        for turns in (conversation('37元不夠，應該收38元。'),
                      conversation('40元', update='改印五十本，還要多付90元運費。'),
                      conversation('40元', update='改印五十本，另外有一筆100元製版費。'),
                      conversation('40元', update='改印五本，還是送五本。')):
            errors, warnings = validate_messages(turns)
            self.assertFalse(errors)
            self.assertIn('print_price_unverified', warnings[0])
        self.assertEqual(validate_messages(conversation('37元', opening='桌上有幾本書？')), ([], []))
