"""Offline coverage for cleaning raw book TXT into CPT documents."""
import json
from pathlib import Path
import tempfile
import unittest

from . import clean_books


class CleanLineTests(unittest.TestCase):
    def dropped(self, line):
        cleaned, reason = clean_books.clean_line(line)
        self.assertEqual(cleaned, '', f'{line!r} should have been dropped')
        return reason

    def test_reader_chrome_is_dropped(self):
        for junk in ('閱讀方向', '輕觸顯示/ 隱藏工具列', '返回 0%', '返回 NaN%', '返回', '封面', '封底',
                     '書封', '章節 1', '0.00%', '1.00', '本章第 1 頁 / 1 頁', '第 3-4 頁 / 100 頁',
                     '目錄', '全文 0%．本章第 1 頁 / 2 頁'):
            with self.subTest(junk=junk):
                self.assertIn(self.dropped(junk), ('reader_ui', 'page_marker'))

    def test_reasons_name_the_actual_problem(self):
        self.assertEqual(self.dropped('閱讀方向'), 'reader_ui')
        self.assertEqual(self.dropped('第 3-4 頁 / 100 頁'), 'page_marker')
        self.assertEqual(self.dropped('这是一段简体中文的说明文字。'), 'simplified_text')
        self.assertEqual(self.dropped('寫信到 someone@example.com 詢問細節。'), 'url_or_contact')

    def test_dialogue_is_prose(self):
        for line in ('「對。」', '「什麼？」', '「嗯。」'):
            with self.subTest(line=line):
                self.assertEqual(clean_books.clean_line(line), (line, 'accepted'))

    def test_punctuation_only_and_symbol_lines_are_dropped(self):
        for junk in ('……', '—', '🐾', '---'):
            with self.subTest(junk=junk):
                self.assertEqual(clean_books.clean_line(junk)[0], '')

    def test_simplified_and_private_text_are_rejected(self):
        self.assertEqual(clean_books.clean_line('这是一段简体中文的说明文字。')[1], 'simplified_text')
        self.assertEqual(clean_books.clean_line('寫信到 someone@example.com 詢問細節。')[1], 'url_or_contact')

    def test_credits_isbn_and_rights_notices_are_dropped(self):
        for line in ('ISBN：9786267483497(EPUB)', 'ＩＳＢＮ─9786263969049', '著作權所有　侵權必究',
                     'All rights reserved.', '譯者簡介', '出版者：木馬文化',
                     '本書由日本講談社正式授權，版權所有，未經同意，不得翻印。'):
            with self.subTest(line=line):
                self.assertEqual(self.dropped(line), 'rights_or_publisher')

    def test_prose_that_merely_mentions_credit_words_survives(self):
        for line in ('「我打電話給你。」',
                     '他走進出版社的大門，櫃檯小姐抬頭看了他一眼，說要等編輯下來。'):
            with self.subTest(line=line):
                self.assertEqual(clean_books.clean_line(line)[1], 'accepted')

    def test_a_long_paragraph_quoting_a_notice_survives(self):
        line = ('他在筆記本上抄下「版權所有，翻印必究」這行字，然後盯著那八個字看了很久，'
                '想起編輯說過這種話通常印在書的最前面，也想起自己從來沒有讀完那一頁，'
                '最後還是把筆記本合上，走出圖書館，沿著騎樓一路走到車站。')
        self.assertGreaterEqual(len(line), 80)
        self.assertEqual(clean_books.clean_line(line)[1], 'accepted')

    def test_footnote_markers_are_stripped_not_dropped(self):
        line, reason = clean_books.clean_line('真理部──新語[1]稱之為「真部」──和其他建物不同。')
        self.assertEqual(reason, 'accepted')
        self.assertNotIn('[1]', line)


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.raw = self.root / 'raw'
        self.raw.mkdir()

    def book(self, name, paragraphs):
        (self.raw / name).write_text('\n\n'.join(paragraphs), encoding='utf-8')

    def build(self, **kwargs):
        return clean_books.build(self.raw, self.root / 'out.jsonl', **kwargs)

    def test_one_book_is_one_document_with_its_own_family(self):
        self.book('甲.txt', ['閱讀方向', '第一段正常的正文內容，提到市場與天氣。',
                            '「對。」', '第二段正常的正文內容，說明後續的行程。'])
        report = self.build()
        row = json.loads((self.root / 'out.jsonl').read_text(encoding='utf-8'))
        self.assertEqual(report['documents'], 1)
        self.assertEqual(row['doc_id'], row['family_id'])
        self.assertNotIn('閱讀方向', row['text'])
        self.assertIn('「對。」', row['text'])
        self.assertEqual(row['paragraphs'], 3)
        self.assertGreater(row['tokens'], 0)

    def test_page_overlap_duplicates_are_dropped_once(self):
        long = '這是一段夠長的正文內容，用來模擬跨頁重複的情形，長度必須超過門檻才會被去重。' * 2
        self.book('乙.txt', [long, long, '結尾的另一段正文，內容與前者不同。'])
        report = self.build()
        self.assertEqual(report['reasons']['duplicate_paragraph'], 1)

    def test_short_repeats_survive(self):
        self.book('丙.txt', ['「好。」', '「好。」', '「好。」', '第四段正文，長度足夠且內容獨立。'])
        report = self.build()
        self.assertEqual(report['reasons'].get('duplicate_paragraph', 0), 0)

    def test_a_file_with_almost_no_prose_is_reported_not_written(self):
        self.book('丁.txt', ['閱讀方向', '章節 1', '0.00%', '1.00'])
        report = self.build()
        self.assertEqual(report['documents'], 0)
        self.assertEqual(report['dropped'][0]['reason'], 'too_few_paragraphs')

    def test_refuses_to_overwrite_and_reports_duplicate_names(self):
        self.book('戊.txt', ['一段正文。', '第二段正文。', '第三段正文。'])
        (self.root / 'out.jsonl').write_text('x', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            self.build()
        (self.root / 'out.jsonl').unlink()
        (self.raw / 'nested').mkdir()
        self.book('nested/戊.txt', ['重複檔名。', '第二段。', '第三段。'])
        with self.assertRaisesRegex(ValueError, 'Duplicate book names'):
            self.build()

    def test_verify_rejects_a_paragraph_that_was_never_cleaned(self):
        self.book('己.txt', ['一段正文。', '第二段正文。', '第三段正文。'])
        self.build()
        path = self.root / 'out.jsonl'
        row = json.loads(path.read_text(encoding='utf-8'))
        row['text'] = row['text'] + '\n閱讀方向'
        path.write_text(json.dumps(row, ensure_ascii=False) + '\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Dirty paragraph'):
            clean_books.verify(path)


if __name__ == '__main__':
    unittest.main()
