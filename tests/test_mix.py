"""Offline checks for corpus assembly. No network, GPU or private corpus needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

from training.mix import EOS, TOKEN_SHA, SPLITS, archive, digest, eligible, partition, verify, write_split


class MixTests(unittest.TestCase):
    def test_screen(self):
        self.assertTrue(eligible('雨停了，我們還要去公園嗎？\n好啊，我回家換雙鞋就來。'))
        for noise in ('免運費', '禁止改作', '快來訂購', '１２３４－５６７８'):
            self.assertFalse(eligible(noise))
        self.assertEqual(partition('同一個故事'), partition('同一個故事'))

    def test_mixing(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'dataset'
            path.mkdir()
            streams = {'wiki': np.array([10, EOS, 11, 12, EOS], dtype='<u4'),
                       'web': np.array([13, 14, EOS, 15, EOS], dtype='<u4')}
            groups = {
                'train': [('wiki', 0, 2, 'wiki', 1, 0), ('web', 0, 3, 'web', 1, 0)],
                'validation': [('wiki', 2, 3, 'wiki', 1, 1), ('web', 3, 2, 'web', 1, 1)]}
            splits = {s: write_split(path, s, groups[s], streams) for s in SPLITS}
            meta = dict(tokenizer_sha256=TOKEN_SHA, eos=EOS, dtype='<u4', splits=splits,
                        files={f.name: digest(f) for f in path.iterdir()})
            manifest = path/'manifest.json'
            manifest.write_text(json.dumps(meta))
            verify(path, target=3)
            with self.assertRaisesRegex(ValueError, 'budget'):
                verify(path, target=4)
            archive(path)
            with ZipFile(path.with_suffix('.zip')) as z:
                self.assertEqual(z.read('train.u32'), (path/'train.u32').read_bytes())
            with self.assertRaises(FileExistsError):
                archive(path)
            # Recompute checksum to exercise structural checks beyond file hashes.
            name = 'validation.parquet'
            table = pq.read_table(path/name)
            rows = table.to_pylist()
            rows[0]['row'] = 0
            pq.write_table(type(table).from_pylist(rows),path/name)
            meta['files'][name] = digest(path/name)
            manifest.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, 'Overlap'):
                verify(path, target=3)


class AuditTests(unittest.TestCase):
    def test_review_flags(self):
        from training.audit import flags
        self.assertEqual(flags('路過熟悉的小店，才想起那天我們原本打算去海邊。'), 'pass')
        self.assertEqual(flags('貸款借款小額信貸低利率車貸房貸'), 'review')
        self.assertEqual(flags('不同地區貸款快速出貨' * 6), 'priority')
