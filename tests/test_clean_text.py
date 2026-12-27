"""Offline coverage for cleaning raw TXT corpora into CPT documents."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training import clean_text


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


class ShippedRulesTests(unittest.TestCase):
    """The shipped rule file must drop furniture and leave prose alone."""

    FURNITURE = [
        '閱讀方向', '輕觸顯示/ 隱藏工具列', '封面', '封底', '目錄', '版權', '下一頁', '結束',
        '章節 1', '全文 45%', '全文 0%．本章第 1 頁 / 1 頁', '返回 NaN%', '返回第 0-1 頁',
        '第 12 頁', '第 1-2 頁 / 97 頁', '第 3 章 邊界條件', '第一章　薩琳娜', '第一章／房間',
        '第一章、龍捲風來了',
        '版權所有，翻印必究', '本書由日本講談社正式授權，版權所有，未經同意不得翻印。',
        'Copyright © 2023 Harukimurakami', 'ISBN：9786267483497(EPUB)',
        '出版者：木馬文化', '出版日期：2021 年 3 月', '發行人：某某', '定價：350 元',
        '初版一刷', '總編輯：某某', '作者：金浩然', '譯者：陳品芳',
        '劃撥帳號　19598343', '電話：（02）2218-1417　傳真：（02）8667-1065',
    ]

    PROSE = [
        '「對。」',
        '他翻到第 12 頁，卻發現那一頁被人撕掉了，只剩下參差不齊的紙邊黏在書脊上。',
        '第 3 章提到的那個假設，在他後來的論文裡被推翻了，他卻一直沒有把話說清楚。',
        '他翻到下一頁，繼續讀下去，窗外已經完全黑了。',
        '定價這種事，他向來覺得是書店老闆說了算，從來不和人爭。',
        '作者沒有多說什麼，只是把稿子推回桌子中央，然後起身去倒水。',
        '編輯部的燈還亮著，最後一個離開的人把門帶上，走廊只剩下腳步聲。',
        '那本書的封面上有一只鳥，顏色像是被雨洗過，翅膀的地方有點褪色。',
        '全文檢索的功能在這個版本被拿掉了，他只好一頁一頁往回翻。',
        '她把版權頁撕下來夾進筆記本，說這樣就不會忘記這本書是從哪裡來的。',
    ]

    def setUp(self):
        self.rules = clean_text.load_rules([clean_text.DEFAULT_RULES])

    def test_furniture_is_dropped(self):
        for line in self.FURNITURE:
            with self.subTest(line=line):
                self.assertEqual(clean_text.clean_line(line, rules=self.rules), ('', 'template_rule'))

    def test_prose_survives_the_rules(self):
        for line in self.PROSE:
            with self.subTest(line=line):
                text, reason = clean_text.clean_line(line, rules=self.rules)
                self.assertTrue(text, f'rules dropped prose: {line} ({reason})')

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

    def test_containment_reports_a_book_in_an_anthology_without_modifying_either(self):
        shared = ['清晨有霧。', '河畔有風。', '小船出港。']
        self.doc('A合集.txt', ['卷首題記。', '昨晚下雨。', *shared, '船已歸來。'])
        self.doc('B單冊.txt', ['新版序言。', '清晨，有霧！', *shared[1:]])
        target, manifest = self.root / 'out.jsonl', self.root / 'manifest.json'
        report = self.build(manifest=manifest, jobs=1, cache=self.root / 'cache')
        saved = target.read_bytes()
        self.assertEqual(report['documents'], 2)
        self.assertEqual(report['containment']['pairs'], 1)
        match, = report['containment']['matches']
        self.assertEqual((match['shorter'], match['longer']), ('B單冊', 'A合集'))
        self.assertFalse(match['identical'])
        self.assertEqual((match['shared_chars'], match['shared_paragraphs']), (12, 3))
        self.assertEqual((match['shorter_coverage'], match['longer_coverage']), (.75, .5))
        self.assertEqual(match['longest_run'], dict(paragraphs=3, shorter_start=2, longer_start=3))
        self.assertNotIn('清晨', manifest.read_text())
        self.assertEqual(json.loads(manifest.read_text())['containment'], report['containment'])
        check = clean_text.main(['--check', '--output', str(target), '--manifest', str(manifest),
                                 '--jobs', '2', '--no-progress'])
        self.assertEqual(check['containment'], report['containment'])
        self.assertEqual(target.read_bytes(), saved)
        cached = self.build(overwrite=True, jobs=2, cache=self.root / 'cache')
        self.assertEqual(cached['containment'], report['containment'])
        disabled = self.build(overwrite=True, containment=False)
        self.assertIsNone(disabled['containment'])
        self.assertEqual(target.read_bytes(), saved)

    def test_containment_counts_occurrences_once_and_separates_runs(self):
        self.doc('短篇.txt', ['甲乙', '甲乙', '丙丁', '戊己'])
        self.doc('長篇.txt', ['甲乙', '丙丁', '旅途漫長', '戊己'])
        match, = self.build()['containment']['matches']
        self.assertEqual(match['shared_paragraphs'], 3)
        self.assertEqual(match['shorter_coverage'], .75)
        self.assertEqual(match['longest_run']['paragraphs'], 2)

    def test_auto_excludes_only_direct_matches_and_keeps_raw_files(self):
        story = ['清晨有霧' * 12, '河畔有風' * 12, '小船出港' * 12]
        self.doc('A單冊.txt', ['序言', *story])
        self.doc('B合集.txt', [*story, '風浪平靜' * 20])
        self.doc('C複本.txt', [*story, '風浪平靜' * 20])
        self.doc('D異序.txt', [*reversed(story), '序言'])
        before = {p: p.read_bytes() for p in self.raw.iterdir()}
        result = self.build(auto_threshold=.90, jobs=1)
        rows = [json.loads(line) for line in (self.root / 'out.jsonl').read_text().splitlines()]
        self.assertEqual([r['doc_id'] for r in rows], ['B合集', 'D異序'])
        self.assertEqual({d['reason'] for d in result['dropped']}, {'contained', 'identical'})
        self.assertTrue(all(d['kept'] == 'B合集' for d in result['dropped']))
        self.assertEqual(result['chars'], sum(r['chars'] for r in rows))
        self.assertEqual(result['reasons']['accepted'], sum(r['paragraphs'] for r in rows))
        self.assertEqual(before, {p: p.read_bytes() for p in self.raw.iterdir()})
        with self.assertRaisesRegex(ValueError, 'threshold'):
            self.build(auto_threshold=.20, overwrite=True)

    def test_auto_near_editions_preserve_cleaner_text(self):
        shared = ['清晨有霧' * 12, '河畔有風' * 12, '小船出港' * 12]
        self.doc('短篇.txt', ['他望著窗外。', *shared])
        self.doc('新版.txt', ['她等著小船回來。', '受損句子\ufffd', *shared])
        result = self.build(auto_threshold=.90)
        removed, = result['dropped']
        self.assertEqual((removed['reason'], removed['kept']), ('edition', '短篇'))
        self.assertEqual(result['documents'], 1)

    def test_containment_ignores_isolated_refrains_and_low_coverage(self):
        self.doc('甲.txt', ['「好。」'] * 25 + ['潮水漲了。'])
        self.doc('乙.txt', ['「好。」'] * 25 + ['潮水退了。'])
        for name in ('雪', '雨'):
            self.doc(name + '.txt', ['甲乙', '丙丁', '戊己', name * 30])
        self.assertEqual(self.build()['containment']['pairs'], 0)

    def test_identical_normalized_documents_and_ties_are_order_independent(self):
        self.doc('A.txt', ['「好。」', '晚安。', '「好。」'])
        self.doc('B.txt', ['好！好！', '晚安。', '「好。」'])
        self.doc('C.txt', ['「好！」', '晚安！', '「好。」'])
        report = self.build()['containment']
        match, = report['matches']
        self.assertTrue(match['identical'])
        self.assertEqual((match['shorter'], match['longer']), ('A', 'C'))
        target = self.root / 'out.jsonl'
        target.write_bytes(b''.join(reversed(target.read_bytes().splitlines(keepends=True))))
        self.assertEqual(clean_text.verify(target)['containment'], report)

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
        self.doc('戊.txt', ['再一份正文。', '第二段。', '第三段。'], folder=self.raw / 'nested/deeper')
        self.doc('己.txt', ['一段正文。', '第二段。', '第三段。'])
        self.doc('己.txt', ['再一份正文。', '第二段。', '第三段。'], folder=self.raw / 'nested')
        with self.assertRaisesRegex(ValueError, 'Duplicate document names') as caught:
            self.build()
        for name in ('戊.txt', 'nested/戊.txt', 'nested/deeper/戊.txt', '己.txt', 'nested/己.txt'):
            self.assertIn(str(self.raw / name), str(caught.exception))
        self.assertFalse((self.root / 'out.jsonl').exists())

    def test_overwrite_preserves_the_old_file_on_failure_and_protects_raw_input(self):
        paragraphs = ['一段正文。', '第二段正文。', '第三段正文。']
        self.doc('甲.txt', paragraphs)
        self.doc('乙.txt', paragraphs)
        self.build()
        target = self.root / 'out.jsonl'
        before = target.read_bytes()
        clean = clean_text.clean_source

        def break_second_doc(path, **kwargs):
            if path.name == '乙.txt':
                raise OSError('injected read failure')
            return clean(path, **kwargs)

        with patch.object(clean_text, 'clean_source', break_second_doc), self.assertRaisesRegex(OSError, 'injected'):
            clean_text.build(self.raw, target, overwrite=True, jobs=1)
        self.assertEqual(target.read_bytes(), before)
        self.assertFalse(list(self.root.glob('.kai-data-*')))
        with self.assertRaisesRegex(FileExistsError, 'replace an input'):
            clean_text.build(self.raw, self.raw / '乙.txt', overwrite=True)

    def test_only_environment_directory_names_are_excluded_at_every_depth(self):
        paragraphs = ['一段正文。', '第二段正文。', '第三段正文。']
        for name in ('.venv', '.git', 'venv', '.conda', '.tox', '.nox', '.hg', '.svn',
                     'node_modules', '__pycache__', '.cache', '.pytest_cache',
                     '.mypy_cache', '.ruff_cache'):
            self.doc('讀者.txt', paragraphs, folder=self.raw / '卷一' / name / 'deeper')
        self.doc('讀者.txt', paragraphs, folder=self.raw / '卷一' / 'venv-notes')
        self.doc('第二篇.txt', paragraphs, folder=self.raw / '.正文')
        report = self.build()
        rows = [json.loads(line) for line in (self.root / 'out.jsonl').read_text(
            encoding='utf-8').splitlines()]
        self.assertEqual(report['files'], 2)
        self.assertEqual({Path(row['source']) for row in rows},
                         {Path('卷一/venv-notes/讀者.txt'), Path('.正文/第二篇.txt')})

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
