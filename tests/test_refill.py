from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from training import refill
from training.rescreen import reason
from training.mix import EOS, digest


class ScreenTests(unittest.TestCase):
    def test_clean(self):
        for s in ['你問我房貸利率？我也想知道。', '怎麼借錢？問銀行。', '你的優惠券呢？我沒拿到。']:
            self.assertEqual(reason(s, 12), '')

    def test_suspect(self):
        for s, label in [
            ('快速借錢 車貸 貸款哪家銀行好 免費估貸', 'loan_spam'),
            ('這是摘要[...]' * 5, 'listing'),
            ('?9 &b 42 $f U6 x5 gH ~= 新聞內文', 'broken_prefix'),
            ('特價中促銷價' * 4, 'sales_spam'),
            ('美國黑金偉哥' * 2, 'product_spam'),
            (''.join(chr(0x4e00+i) for i in range(500)), 'scrambled'),
        ]:
            self.assertEqual(reason(s, len(s)), label)


class RefillTests(unittest.TestCase):
    def test_rewrite(self):
        with TemporaryDirectory() as tmp, patch.object(refill, 'OUT', Path(tmp)):
            base = Path(tmp)
            dst = base/'new'
            dst.mkdir()
            np.array([1,EOS,2,EOS,3,EOS], dtype='<u4').tofile(base/'train.u32')
            rows = [dict(source=src, row=i%2, shard=1, tokens=2, offset=i*2)
                    for i,src in enumerate(['wiki','web','web'])]
            pq.write_table(pa.Table.from_pylist(rows), base/'train.parquet')
            extra = [(dict(source='web', row=2, shard=1, tokens=3, offset=123),
                      np.array([4,5,EOS],dtype='<u4').tobytes())]
            stats = refill.rebuild(dst, {(1,0):'listing'}, extra, digest(base/'train.u32'))
            self.assertEqual(stats['text_tokens'], 4)
            self.assertEqual(stats['articles'], 3)
            ids = np.fromfile(dst/'train.u32',dtype='<u4')
            kept = {}
            for r in pq.read_table(dst/'train.parquet').to_pylist():
                start = r['offset']
                kept[r['source'],r['row']] = ids[start:start+r['tokens']].tolist()
            self.assertEqual(kept, {('wiki',0):[1,EOS],('web',1):[2,EOS],('web',2):[4,5,EOS]})
