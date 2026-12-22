"""Mix whole articles into train and held-out Qwen streams, and verify the archive."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import time
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .fetch_web import REPO, REV, digest, inventory
from .prepare import OUTPUT, MODEL, MODEL_REV, EOS, TOKEN_SHA, check_inputs
from .encode_web import PREP, PARTS, TARGET, STAGE, encode, validate

OUT = PREP/'kai-zh-hant-1b-v1'
SEED = 71235
SPLITS = ('train','validation')
# Exclude whole pages when the remaining prose contains commerce or site boilerplate.
DROP = """本網站 本站所有 本服務 會員權益 網站使用 版權聲明 隱私權 隱私條款 禁止改作 歡迎加入 立即加入
購買連結 原價 優惠價 商品編號 優惠活動 促銷 特賣 特價 下單 付款方式 退換貨 訂購 購物車 免運費
免費註冊 免費諮詢 線上客服 馬上購買 加入會員 立即預約 立即申請 按此下載 聯繫我們 註冊帳號
加盟專線 來電洽詢 加入收藏 訂閱電子報 請洽 附件下載 色情網站 成人影片 免費觀看 在線觀看
代購 購買網址 全文閱讀 章節目錄 限時優惠 購買商品 立即下載 快速到貨 商品規格
REDACTED http:// https:// www. 客服電話 統一編號 電話號碼""".split()
PHONE = re.compile(r'[0-9０-９](?:[ .()（）－+-]*[0-9０-９]){7}')


def eligible(text):
    if any(x in text for x in DROP) or PHONE.search(text):
        return False
    # Discard long runs of recycled substrings such as SEO keywords.
    return len(text)<400 or text.count(text[len(text)//2:len(text)//2+24])<4


def partition(text):
    # Stable across appends, without placing alternate versions of the same text
    # into different splits just because their source row numbers differ.
    key = hashlib.sha256(text.encode()).digest()
    return 'validation' if int.from_bytes(key[:4], 'little') % 100 == 0 else 'train'


def batches(name, part, tok):
    index = pq.read_table(part/'index.parquet').to_pylist()
    tokens = np.memmap(part/'data.u32', mode='r', dtype='<u4')
    with subprocess.Popen(['zstd','-dcq',STAGE/name], stdout=subprocess.PIPE) as proc:
        offset = 0
        for n, (record, line) in enumerate(zip(index, proc.stdout, strict=True)):
            row, source, body = json.loads(line)
            end = offset+record['tokens']
            if (row!=record['row'] or source!=record['source'] or offset!=record['offset']
                    or tokens[end-1]!=EOS or record['tokens']<2):
                raise ValueError(f'Bad index {name} {row}')
            if n%997==0 and tok.decode(tokens[offset:end-1].tolist(), skip_special_tokens=False)!=body:
                raise ValueError('Roundtrip mismatch')
            offset = end
            if eligible(body):
                yield partition(body), record
        if proc.wait() or offset!=len(tokens):
            raise ValueError('Bad input '+name)


def get_part(name, tok, wait):
    folder = PARTS/name[:4]
    deadline = time.monotonic()+1200
    while wait and not folder.exists() and time.monotonic()<deadline:
        time.sleep(4)
    if not folder.exists():
        PARTS.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=PARTS) as tmp:
            build = Path(tmp)/'part'
            build.mkdir()
            encode(tok, STAGE/name, build)
            build.rename(folder)
    return folder, validate(STAGE/name, folder)


def collect(tok, pipeline):
    wiki = json.loads((OUTPUT/'manifest.json').read_text())
    groups = {s: [] for s in SPLITS}
    inputs = {}
    for s in SPLITS:
        for ext in ['.parquet','.u32']:
            if digest(OUTPUT/(s+ext))!=wiki['files'][s+ext]:
                raise ValueError('Wiki mismatch')
        inputs['wiki-'+s] = OUTPUT/(s+'.u32')
        for r in pq.read_table(OUTPUT/(s+'.parquet'), columns=['row','shard','offset','tokens']).to_pylist():
            groups[s].append(('wiki-'+s, r['offset'], r['tokens'], 'wiki', r['shard'], r['row']))
    total = wiki['splits']['train']['text_tokens']
    web_total = 0
    hashes = {}
    stop = (TARGET-wiki['splits']['train']['tokens_with_eos'])*1.02
    for name, raw_sha in inventory().items():
        folder, num = get_part(name,tok,pipeline and web_total<stop)
        web_total += num
        piece = name[:4]
        inputs[piece] = folder/'data.u32'
        hashes[name] = dict(raw=raw_sha, cleaned=digest(STAGE/name), encoded=digest(inputs[piece]))
        for split, r in batches(name,folder,tok):
            if total>=TARGET:
                continue
            groups[split].append((piece,r['offset'],r['tokens'],r['source'],int(piece),r['row']))
            if split=='train':
                total+=r['tokens']-1
        print(name, 'net train text tokens', total, flush=True)
        if total>=TARGET:
            return inputs, groups, hashes
    raise ValueError('Insufficient data')


def write_split(out, split, rows, streams):
    random.Random(SEED).shuffle(rows)
    offset = 0
    counts = Counter()
    schema = pa.schema([('source',pa.string()),('shard',pa.int32()),('row',pa.int32()),
                        ('offset',pa.int64()),('tokens',pa.int32())])
    with pq.ParquetWriter(out/(split+'.parquet'),schema,compression='zstd') as writer, \
            (out/(split+'.u32')).open('xb') as stream:
        for start in range(0,len(rows),8192):
            indices = []
            for part,pos,n,source,shard,row in rows[start:start+8192]:
                stream.write(streams[part][pos:pos+n].tobytes())
                indices.append(dict(source=source,shard=shard,row=row,offset=offset,tokens=n))
                offset += n
                counts[source] += n
            writer.write_table(pa.Table.from_pylist(indices,schema=schema))
    return dict(articles=len(rows),text_tokens=offset-len(rows),tokens_with_eos=offset,by_source=counts)


def verify(folder, target=TARGET):
    meta = json.loads((folder/'manifest.json').read_text())
    if meta['tokenizer_sha256']!=TOKEN_SHA or meta['eos']!=EOS or meta['dtype']!='<u4':
        raise ValueError('Tokenizer or format mismatch')
    seen=set()
    for split in SPLITS:
        for ext in ('.u32','.parquet'):
            name = split+ext
            if digest(folder/name)!=meta['files'][name]:
                raise ValueError('Checksum '+name)
        ids = np.memmap(folder/(split+'.u32'), mode='r',dtype='<u4')
        offset = count = 0
        by_source=Counter()
        for batch in pq.ParquetFile(folder/(split+'.parquet')).iter_batches(batch_size=8192):
            for row in batch.to_pylist():
                n=row['tokens']
                key=(row['source']=='wiki',row['shard'],row['row'])
                if key in seen or n<2 or row['offset']!=offset or ids[offset+n-1]!=EOS:
                    raise ValueError('Overlap or broken index')
                seen.add(key)
                by_source[row['source']]+=n
                count+=1
                offset+=n
        info=meta['splits'][split]
        if (len(ids)!=offset or count!=info['articles'] or info['tokens_with_eos']!=offset
                or offset-count!=info['text_tokens'] or by_source!=info['by_source']
                or sum(np.count_nonzero(ids[i:i+4000000]==EOS) for i in range(0,len(ids),4000000))!=count):
            raise ValueError('Split mismatch')
        if split=='train' and offset-count<target:
            raise ValueError('Training budget not met')
        print('Verified',split,info,flush=True)


def archive(folder):
    final=folder.with_suffix('.zip')
    if final.exists():
        raise FileExistsError(final)
    with TemporaryDirectory(dir=folder.parent) as temp:
        tmp=Path(temp)/'kai.zip'
        with ZipFile(tmp,'x',compression=ZIP_DEFLATED,compresslevel=1) as z:
            for name in ['manifest.json','train.u32','validation.u32','train.parquet','validation.parquet']:
                z.write(folder/name,name)
        with ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise ValueError('Corrupt ZIP')
        final.hardlink_to(tmp)
    print(final,final.stat().st_size,digest(final),flush=True)


def build(pipeline):
    if OUT.exists():
        raise FileExistsError(OUT)
    inputs,groups,hashes = collect(check_inputs(),pipeline)
    if shutil.disk_usage(PREP).free < 8*2**30:
        raise OSError('Less than 8 GiB free')
    streams={part:np.memmap(path,dtype='<u4',mode='r') for part,path in inputs.items()}
    with TemporaryDirectory(dir=PREP) as td:
        path=Path(td)/'dataset'
        path.mkdir()
        splits={s:write_split(path,s,groups[s],streams) for s in SPLITS}
        groups.clear()
        streams.clear()
        meta=dict(splits=splits,seed=SEED,tokenizer=MODEL,tokenizer_sha256=TOKEN_SHA,
                  tokenizer_revision=MODEL_REV,dtype='<u4',eos=EOS,
                  wiki=json.loads((OUTPUT/'manifest.json').read_text()),
                  web=dict(source=REPO,revision=REV,config='raw',hashes=hashes,
                           attribution='agentlans/traditional-chinese (ODC-BY), via CC100, CulturaX, FineWeb2 and HPLT 2.0. Original content rights may vary.',
                           url='https://huggingface.co/datasets/'+REPO),
                  code={name:digest(Path('training')/name) for name in
                        ['fetch_web.py','clean_web.py','web_filter/src/main.rs','encode_web.py','mix.py']},
                  files={f.name:digest(f) for f in path.iterdir()})
        (path/'manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
        verify(path)
        path.rename(OUT)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pipeline', action='store_true', help='wait for concurrent encode_web --wait')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--zip', action='store_true')
    args=parser.parse_args()
    if args.check:
        verify(OUT)
    else:
        build(args.pipeline)
    if args.zip:
        archive(OUT)
