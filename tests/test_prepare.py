"""Small offline checks. No model weights or training corpus required."""
from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models

from training import prepare as p
from training.package import package

TEXT = '臺灣的午後下了一場大雨，我們在台北車站附近等車。朋友提議先去巷子裡的咖啡店坐坐，等雨停了再走。'


class CleaningTests(unittest.TestCase):
    def test_filter(self):
        markers = p.markers()
        self.assertEqual(p.clean_line(TEXT, markers), (TEXT, 'accepted'))
        self.assertEqual(p.clean_line(TEXT.replace('臺灣', '台湾'), markers)[1], 'simplified_marker')
        self.assertEqual(p.clean_line(TEXT + ' <|endoftext|>', markers)[1], 'markup_or_noise')
        self.assertEqual(p.clean_line(TEXT + ' a@b.org', markers)[1], 'possible_contact')
        self.assertEqual(p.clean_line(TEXT + ' 0912-345-678', markers)[1], 'possible_contact')
        self.assertEqual(p.clean_line('簡介', markers)[1], 'short_or_fragment')
        self.assertEqual(p.clean_line('Abcd' * 70 + '。', markers)[1], 'low_han_ratio')

    def test_prose_across_topics(self):
        # Exercise the full source reader, including filtering before clean_line.
        article = ('候鳥遷徙\n每到秋天，白晝逐漸縮短，候鳥便開始準備漫長的旅程。'
                   '牠們沿著山脈或海岸飛行，途中會在食物充足的濕地停留，等到體力恢復再出發。\n'
                   '有些鳥類在白天飛行，利用上升的氣流節省體力。另一些則在夜間啟程，'
                   '避開白天的高溫，也降低了在空中遭遇猛禽的機會。\n'
                   '為了瞭解牠們在旅途中如何辨認方向，研究人員曾經在室內模擬星空，'
                   '觀察幼鳥在不同條件下選擇的飛行方向。\n'
                   '早期的研究人員會在鳥腳上套上刻有編號的金屬環。只要有人在遠方發現這些鳥，'
                   '寄回環上的編號，研究人員就能知道牠們曾經到過哪些地方。\n'
                   '隨著追蹤器逐漸輕巧，研究人員得以記錄更多細節，也發現同一群鳥在春天北返的時候，'
                   '有時會選擇一條與秋天南下完全不同的路線。')
        with tempfile.TemporaryDirectory() as tmp, patch.object(p, 'ROOT', Path(tmp)), \
                patch.object(p, 'SHARDS', {'wiki.parquet': ''}):
            folder = Path(tmp) / 'raw/roots-zh-tw-wikipedia/data'
            folder.mkdir(parents=True)
            pq.write_table(pa.table({'text': ['短篇', article], 'meta': ['Q1', 'Q2']}), folder/'wiki.parquet')
            stats = dict(documents=Counter(), paragraphs=Counter())
            rows = list(p.candidates(stats))
            self.assertEqual([(r['qid'], r['row']) for r in rows], [('Q2', 1)])
            self.assertIn('候鳥', rows[0]['text'])

    def test_dense_list(self):
        self.assertEqual(p.clean_line('大同、民生、青島、交通、民權、文化、江南、仁愛、博愛、忠孝、三民、光明、和平、光復、南門、重慶、新生。', p.markers())[1], 'dense_list')

    def test_title_and_duplicate(self):
        counts = Counter()
        title, body = p.clean_article('台湾\n\n簡介\n' + TEXT + '\n\n' + TEXT, p.markers(), counts)
        self.assertEqual(title, '台湾')
        self.assertEqual(body, TEXT)
        self.assertEqual(counts['duplicate_in_article'], 1)
        self.assertNotIn('台湾', body)

    def test_no_overlap(self):
        a = dict(qid='Q1', text=TEXT)
        b = dict(qid='Q2', text=TEXT.replace('，', ' ') + '\n\n另一段')
        c = dict(qid='Q3', text='其他內容')
        rows = list(p.unique([a,b,c], Counter()))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows, list(p.unique([c,b,a], Counter())))
        self.assertEqual(len(list(p.unique([a,dict(qid='Q1', text='不同文')], Counter()))), 1)

    def test_partial_overlap(self):
        rows = [dict(qid='Q1', text=TEXT + '\n\n' + '甲乙丙。' * 80),
                dict(qid='Q2', text=TEXT + '\n\n' + '丁戊己。' * 80)]
        kept = list(p.unique(rows, Counter()))
        self.assertEqual(len(kept), 2)
        self.assertEqual(sum(TEXT in r['text'] for r in kept), 1)

    def test_file_round_trip_and_corruption(self):
        from tokenizers import decoders
        tok = Tokenizer(models.WordLevel({'甲': 0, '乙': 1}))
        tok.decoder = decoders.Fuse()
        rows = []
        for n, name in enumerate(('train', 'validation')):
            uid = next('Q'+str(i) for i in range(10000) if p.split('Q'+str(i)) == name)
            rows.append(dict(qid=uid, text='甲乙'[n]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(p, 'check_inputs', return_value=tok), \
                patch.object(p, 'candidates', return_value=rows):
            path = Path(tmp) / 'prepared'
            path.mkdir()
            p.build(path)
            (path/'extra.txt').write_text('unrelated file')
            package(path)
            with ZipFile(path.with_suffix('.zip')) as archive:
                self.assertEqual(set(archive.namelist()), {
                    'manifest.json', 'train.parquet', 'train.u32', 'validation.parquet', 'validation.u32'
                })
                self.assertEqual(archive.read('train.u32'), (path/'train.u32').read_bytes())
            with self.assertRaises(FileExistsError):
                package(path)
            (path/'validation.u32').write_bytes(b'test')
            with self.assertRaisesRegex(ValueError, 'Checksum'):
                p.verify(path)
