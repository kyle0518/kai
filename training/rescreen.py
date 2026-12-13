"""Scan the original web rows and spare candidates. Do not modify v1."""
import json
from pathlib import Path
import re
import subprocess
from collections import Counter
from .mix import OUT, STAGE, PREP, digest
from .encode_web import PARTS
import pyarrow.parquet as pq

CACHE = PREP/'web-screen-v2'
LOAN = re.compile('貸款|信貸|借款|借錢|借貸|車貸|房貸|二胎|轉貸|小額貸|融資|代償|增貸')
PITCH = re.compile('快速借|哪[裡裏邊]可以借|免費估貸|哪家銀行|免[審保]|急需用錢|快速貸|過件|好過件|輕鬆貸|率利|好貸|馬上借|當天撥|代辦|急用錢|貸款推薦|借錢管道|如何貸款|如何借錢|貸款利率最低|比較低|哪一家|專人服務|貸款首選|易通過')
DRUG = re.compile('偉哥|壯陽藥|美國黑金|威而鋼|犀利士|必利勁|催情藥|持久液|黑金剛香煙')
SALES = re.compile('哪裡買|便宜買|哪裏買|折價券|比價|限時搶購|免運費|特價中|網購推薦|最便宜|熱賣中|好康報報|最優惠|限時特惠|團購價|促銷價')
JUNK = re.compile(r"(?:[A-Za-z0-9{}\[\]~%^&*#\\!$()'\x60+=?_:;-]{1,3} ){7,}")
HAN = re.compile('[一-鿿]+')


def reason(text, tokens):
    if text.count('[...]') + text.count('[…]') >= 4:
        return 'listing'
    if JUNK.search(text[:64]):
        return 'broken_prefix'
    if '貸' in text or '借' in text:
        hits = LOAN.findall(text)
        if len(hits)>=3 and len(PITCH.findall(text))>=2:
            return 'loan_spam'
    if any(k in text for k in ('偉哥','黑金','壯陽','威而','犀利士','必利','催情','持久液')):
        hits = DRUG.findall(text)
        if len(hits)>=4 and len(set(hits))>=2:
            return 'product_spam'
    if any(k in text for k in ('哪裡買','優惠','便宜','比價','特惠','搶購','促銷','好康','折價','熱賣','團購')):
        hits = SALES.findall(text)
        if len(hits)>=6 and len(hits)*100>=len(text):
            return 'sales_spam'
    # Long scrambled character strings have few common multi-character words.
    # Require predominantly Han and almost no repeated bigrams as well.
    if len(text)>=450 and tokens>len(text)*.89:
        han=''.join(HAN.findall(text))
        if len(han)>.83*len(text) and len(set(zip(han,han[1:])))>.96*len(han):
            return 'scrambled'
    return ''


def scan(name, expected):
    path = STAGE/name
    part = PARTS/name[:4]
    meta=json.loads((part/'meta.json').read_text())
    if digest(path)!=expected or meta['input_sha256']!=expected:
        raise ValueError('Input mismatch')
    idx=pq.read_table(part/'index.parquet',columns=['row','tokens']).to_pylist()
    findings={}
    with subprocess.Popen(['zstd','-dcq',path],stdout=subprocess.PIPE) as proc:
        for line,r in zip(proc.stdout,idx,strict=True):
            row,_,text=json.loads(line)
            if r['row']!=row:
                raise ValueError('Source index mismatch')
            flag=reason(text,r['tokens']-1)
            if flag:
                findings[row]=flag
        if proc.wait():
            raise ValueError('Invalid shard')
    tmp=CACHE/(name+'.tmp')
    tmp.write_text(json.dumps(dict(code=digest(Path(__file__)),input=expected,findings=findings)))
    tmp.replace(CACHE/(name+'.json'))
    print(name,Counter(findings.values()),flush=True)


if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    for name, info in json.loads((OUT/'manifest.json').read_text())['web']['hashes'].items():
        scan(name,info['cleaned'])
