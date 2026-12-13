"""Read-only sample audit. No raw text is saved and no model API is called."""
import argparse
from collections import Counter
import json
import re
import time

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from .mix import OUT, EOS, TOKEN_SHA, digest
from .prepare import TOKENIZER

PROMO = re.compile('貸款|借款|車貸|房貸|小額信貸|現金借|代辦|二胎|融資|試算|放款|借錢|信用貸|免審|低利率|轉貸|代償|專人服務|優惠|折扣|折價|特惠|團購|促銷|熱銷|超值|推薦購買|快速出貨|包郵|批發|清倉')
SPACE = re.compile(r'[\W_]+')

def flags(text):
    norm = SPACE.sub('', text)
    grams = max(0, len(norm)-7)
    repeated = 1-len({norm[i:i+8] for i in range(grams)}) / grams if grams else 0
    hits = PROMO.findall(norm)
    dense = len(hits)>=6 and len(hits)*100>=len(norm)
    if repeated>=.35 or (dense and repeated>=.15):
        return 'priority'
    if dense or repeated>=.20:
        return 'review'
    return 'pass'


def audit(count, show, folder=OUT):
    started = time.monotonic()
    if digest(TOKENIZER)!=TOKEN_SHA:
        raise ValueError('Wrong tokenizer')
    tok=Tokenizer.from_file(str(TOKENIZER))
    ids=np.memmap(folder/'train.u32', mode='r', dtype='<u4')
    index=pq.read_table(folder/'train.parquet', columns=['source','offset','tokens'])
    web=np.flatnonzero(index['source'].to_numpy()!='wiki')
    sample=np.random.default_rng(7183).choice(web,size=count,replace=False)
    counts=Counter()
    for r in index.take(np.sort(sample)).to_pylist():
        pos=r['offset']
        end=pos+r['tokens']
        if ids[end-1]!=EOS:
            raise ValueError('Broken record')
        text=tok.decode(ids[pos:end-1].tolist(),skip_special_tokens=False)
        flag=flags(text)
        counts[flag]+=1
        if counts[flag]<=show:
            print(flag,pos,text[:65].replace('\n',' '))
    print(json.dumps(dict(sample=count, counts=counts, seconds=round(time.monotonic()-started,2))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count',type=int,default=3000)
    parser.add_argument('--show',type=int,default=0,help='preview N local snippets per group')
    parser.add_argument('--v2', action='store_true', help='use the screened and refilled dataset')
    args = parser.parse_args()
    folder = OUT
    if args.v2:
        from .refill import DEST
        folder = DEST
    audit(args.count,args.show,folder)
