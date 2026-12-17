"""Offline coverage for cleaning raw TXT corpora into CPT documents."""
import json
from pathlib import Path
import tempfile
import unittest

from . import clean_text


class RuleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def rules(self, body, name='rules.txt'):
        path = self.root / name
        path.write_text(body, encoding='utf-8')
        return clean_text.load_rules([path])

    def test_whole_line_and_substring_modes(self):
        rules = self.rules('# comment\n\n第\\s*\\d+\\s*章\nsearch: 版權所有\n')
        self.assertEqual(clean_text.clean_line('第 3 章', rules=rules), ('', 'template_rule'))
        self.assertEqual(clean_text.clean_line('版權所有，翻印必究', rules=rules)[1], 'template_rule')
        self.assertEqual(clean_text.clean_line('這一章版權所有問題很複雜，但不該整段丟掉。',
                                               rules=rules)[1], 'template_rule',
                         'search: matches anywhere by design')

    def test_whole_line_rule_does_not_match_inside_prose(self):
        rules = self.rules('封面')
        self.assertEqual(clean_text.clean_line('封面', rules=rules)[1], 'template_rule')
        self.assertEqual(clean_text.clean_line('他在封面寫下自己的名字，然後把書放回架上。',
                                               rules=rules)[1], 'accepted')

    def test_invalid_regex_names_the_file_and_line(self):
        path = self.root / 'bad.txt'
        path.write_text('# a\nok\n[unclosed\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, r'bad\.txt:3'):
            clean_text.load_rules([path])

    def test_shipped_rules_cover_non_prose_lines(self):
        rules = clean_text.load_rules([clean_text.DEFAULT_RULES])
        for junk in ('閱讀方向', '輕觸顯示/ 隱藏工具列', '封面', '章節 1', '返回 NaN%', '譯者簡介',
                     '出版者：木馬文化', '本書由日本講談社正式授權，版權所有，未經同意不得翻印。'):
            with self.subTest(junk=junk):
                self.assertEqual(clean_text.clean_line(junk, rules=rules), ('', 'template_rule'))


class CleanLineTests(unittest.TestCase):
    def setUp(self):
        self.rules = clean_text.load_rules([clean_text.DEFAULT_RULES])

    def dropped(self, line):
        cleaned, reason = clean_text.clean_line(line, rules=self.rules)
        self.assertEqual(cleaned, '', f'{line!r} should have been dropped')
        return reason

    def test_page_markers_and_percentages(self):
        for junk in ('第 3-4 頁 / 100 頁', '本章第 1 頁 / 2 頁', '0.00%', '1.00', '---'):
            with self.subTest(junk=junk):
                self.assertIn(self.dropped(junk), ('template_rule', 'numeric'))

    def test_dialogue_is_prose(self):
        for line in ('「對。」', '「什麼？」', '「嗯。」'):
            with self.subTest(line=line):
                self.assertEqual(clean_text.clean_line(line, rules=self.rules), (line, 'accepted'))

    def test_simplified_private_and_links(self):
        self.assertEqual(clean_text.clean_line('这是一段简体中文的说明文字。')[1], 'simplified_text')
        self.assertEqual(clean_text.clean_line('寫信到 someone@example.com 詢問細節。')[1],
                         'url_or_contact')

    def test_long_paragraph_quoting_a_notice_survives(self):
        line = ('他在筆記本上抄下「版權所有，翻印必究」這行字，然後盯著那八個字看了很久，'
                '想起編輯說過這種話通常印在書的最前面，也想起自己從來沒有讀完那一頁，'
                '最後還是把筆記本合上，走出圖書館，沿著騎樓一路走到車站。')
        self.assertGreaterEqual(len(line), 80)
        self.assertEqual(clean_text.clean_line(line, rules=self.rules)[1], 'accepted')

    def test_footnote_markers_are_stripped_not_dropped(self):
        line, reason = clean_text.clean_line('真理部──新語[1]稱之為「真部」──和其他建物不同。',
                                             rules=self.rules)
        self.assertEqual(reason, 'accepted')
        self.assertNotIn('[1]', line)


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.raw = self.root / 'raw'
        self.raw.mkdir()
        self.rules = clean_text.load_rules([clean_text.DEFAULT_RULES])

    def doc(self, name, paragraphs, folder=None):
        target = (folder or self.raw) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('\n\n'.join(paragraphs), encoding='utf-8')

    def build(self, **kwargs):
        return clean_text.build(self.raw, self.root / 'out.jsonl', rules=self.rules,
                                rule_files=[clean_text.DEFAULT_RULES], **kwargs)

    def test_one_file_is_one_document_with_its_own_family(self):
        self.doc('甲.txt', ['閱讀方向', '第一段正常的正文內容，提到市場與天氣。',
                           '「對。」', '第二段正常的正文內容，說明後續的行程。'])
        report = self.build()
        row = json.loads((self.root / 'out.jsonl').read_text(encoding='utf-8'))
        self.assertEqual(report['documents'], 1)
        self.assertEqual(row['doc_id'], row['family_id'])
        self.assertNotIn('閱讀方向', row['text'])
        self.assertIn('「對。」', row['text'])
        self.assertEqual(report['rules'][0]['file'], 'non_prose.txt')
        self.assertEqual(len(report['rules'][0]['sha256']), 64)

    def test_page_overlap_duplicates_are_dropped_once(self):
        long = '這是一段夠長的正文內容，用來模擬跨頁重複的情形，長度必須超過門檻才會被去重。' * 2
        self.doc('乙.txt', [long, long, '結尾的另一段正文，內容與前者不同。'])
        self.assertEqual(self.build()['reasons']['duplicate_paragraph'], 1)

    def test_short_repeats_survive(self):
        self.doc('丙.txt', ['「好。」', '「好。」', '「好。」', '第四段正文，長度足夠且內容獨立。'])
        self.assertEqual(self.build()['reasons'].get('duplicate_paragraph', 0), 0)

    def test_a_file_with_almost_no_prose_is_reported_not_written(self):
        self.doc('丁.txt', ['閱讀方向', '章節 1', '0.00%', '1.00'])
        report = self.build()
        self.assertEqual(report['documents'], 0)
        self.assertEqual(report['dropped'][0]['reason'], 'too_few_paragraphs')

    def test_refuses_to_overwrite_and_reports_duplicate_names(self):
        self.doc('戊.txt', ['一段正文。', '第二段正文。', '第三段正文。'])
        (self.root / 'out.jsonl').write_text('x', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            self.build()
        (self.root / 'out.jsonl').unlink()
        self.doc('戊.txt', ['重複檔名。', '第二段。', '第三段。'], folder=self.raw / 'nested')
        with self.assertRaisesRegex(ValueError, 'Duplicate document names'):
            self.build()

    def test_only_the_given_rules_apply(self):
        own = self.root / 'own.txt'
        own.write_text('閱讀方向\n', encoding='utf-8')
        self.doc('己.txt', ['閱讀方向', '封面', '第一段正常的正文內容，說明後續的行程。',
                           '第二段正常的正文內容，補上結尾與注意事項。'])
        rules = clean_text.load_rules([own])
        report = clean_text.build(self.raw, self.root / 'own.jsonl', rules=rules, rule_files=[own])
        row = json.loads((self.root / 'own.jsonl').read_text(encoding='utf-8'))
        self.assertIn('封面', row['text'], 'bundled rules must not apply when only own rules are loaded')
        self.assertNotIn('閱讀方向', row['text'])
        self.assertEqual(report['rules'][0]['file'], 'own.txt')

    def test_cli_rules_replace_the_preset(self):
        own = self.root / 'cli-own.txt'
        own.write_text('閱讀方向\n', encoding='utf-8')
        self.doc('辛.txt', ['閱讀方向', '封面', '第一段正常的正文內容，說明後續的行程。',
                           '第二段正常的正文內容，補上結尾與注意事項。'])
        clean_text.main(['--input', str(self.raw), '--output', str(self.root / 'cli.jsonl'),
                         '--rules', str(own)])
        row = json.loads((self.root / 'cli.jsonl').read_text(encoding='utf-8'))
        self.assertIn('封面', row['text'], 'the preset must not be loaded once --rules is given')
        self.assertNotIn('閱讀方向', row['text'])

    def test_check_replays_the_rules_recorded_in_the_manifest(self):
        own = self.root / 'replay-rules.txt'
        own.write_text('閱讀方向\n', encoding='utf-8')
        self.doc('壬.txt', ['閱讀方向', '封面', '第一段正常的正文內容，說明後續的行程。',
                           '第二段正常的正文內容，補上結尾與注意事項。'])
        out, manifest = self.root / 'replay.jsonl', self.root / 'replay.manifest.json'
        clean_text.main(['--input', str(self.raw), '--output', str(out),
                         '--rules', str(own), '--manifest', str(manifest)])
        result = clean_text.main(['--check', '--output', str(out), '--manifest', str(manifest)])
        self.assertEqual(result['documents'], 1)

    def test_a_rule_file_edited_after_the_build_is_refused(self):
        own = self.root / 'stale-rules.txt'
        own.write_text('閱讀方向\n', encoding='utf-8')
        self.doc('癸.txt', ['閱讀方向', '第一段正常的正文內容，說明後續的行程。',
                           '第二段正常的正文內容，補上結尾與注意事項。'])
        manifest = self.root / 'stale.manifest.json'
        clean_text.main(['--input', str(self.raw), '--output', str(self.root / 'stale.jsonl'),
                         '--rules', str(own), '--manifest', str(manifest)])
        own.write_text('閱讀方向\n封面\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'changed since that build'):
            clean_text.recorded_rules(manifest)

    def test_verify_rejects_a_paragraph_that_was_never_cleaned(self):
        self.doc('庚.txt', ['一段正文。', '第二段正文。', '第三段正文。'])
        self.build()
        path = self.root / 'out.jsonl'
        row = json.loads(path.read_text(encoding='utf-8'))
        row['text'] = row['text'] + '\n閱讀方向'
        path.write_text(json.dumps(row, ensure_ascii=False) + '\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Dirty paragraph'):
            clean_text.verify(path, rules=self.rules)


if __name__ == '__main__':
    unittest.main()
