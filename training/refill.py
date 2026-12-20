"""Replace rejected training rows with unseen screened rows. Preserve the v1 holdout."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import rescreen
from .mix import OUT, PREP, SEED, TARGET, EOS, archive, batches, digest, get_part, verify
from .prepare import TOKENIZER, TOKEN_SHA, Tokenizer

DEST = PREP/'lai-zh-hant-1b-v2'


def rejected(meta):
    flags = {}
    code = digest(Path(rescreen.__file__))
    for name, hashes in meta['web']['hashes'].items():
        entry = json.loads((rescreen.CACHE/(name+'.json')).read_text())
        if entry['input'] != hashes['cleaned'] or entry['code'] != code:
            raise ValueError('Stale screen '+name)
        flags.update({(int(name[:4]),int(row)): label for row,label in entry['findings'].items()})
    return flags


def replacements(name, last, needed, flags, hashes):
    if digest(TOKENIZER) != TOKEN_SHA:
        raise ValueError('Wrong tokenizer')
    tok = Tokenizer.from_file(str(TOKENIZER))
    part, _ = get_part(name, tok, False)
    if digest(part/'data.u32') != hashes['encoded']:
        raise ValueError('Encoded shard mismatch')
    ids = np.memmap(part/'data.u32', mode='r', dtype='<u4')
    result = []
    for split, r in batches(name, part, tok):
        key = (int(name[:4]), r['row'])
        if needed<=0 or split!='train' or key<=last or key in flags:
            continue
        start = r['offset']
        result.append((dict(r,shard=key[0]), ids[start:start+r['tokens']].tobytes()))
        needed -= r['tokens']-1
    if needed>0:
        raise ValueError('Insufficient unused rows in last shard')
    return result


def plan(meta, flags):
    last = (0,0)
    reasons, removed = Counter(), Counter()
    for s in ('train','validation'):
        path = OUT/(s+'.parquet')
        if digest(path)!=meta['files'][path.name]:
            raise ValueError('Bad index')
        for batch in pq.ParquetFile(path).iter_batches(columns=['source','shard','row','tokens']):
            for source, shard, row, n in zip(*(col.to_pylist() for col in batch.columns), strict=True):
                if source=='wiki':
                    continue
                key=(shard,row)
                last=max(last,key)
                if s=='train' and key in flags:
                    reasons[flags[key]]+=1
                    removed[flags[key]]+=n-1
    needed = TARGET-meta['splits']['train']['text_tokens']+sum(removed.values())
    name = f'{last[0]:04d}.jsonl.zst'
    extra = replacements(name,last,needed,flags,meta['web']['hashes'][name])
    report = dict(removed_articles=reasons,removed_text_tokens=removed,
                  added_articles=len(extra),added_text_tokens=sum(r['tokens']-1 for r,_ in extra),
                  last_original_web_key=last)
    print(report,flush=True)
    return extra,report


def rebuild(folder, flags, extra, original, seed=SEED):
    rng = random.Random(seed)
    rng.shuffle(extra)
    # Insert replacements at randomly chosen boundaries, keeping the original
    # byte stream sequential on disk. Never split an article.
    index = pq.ParquetFile(OUT/'train.parquet')
    positions = sorted(rng.sample(range(index.metadata.num_rows), len(extra)), reverse=True)
    counts = Counter()
    offset = count = i = 0
    old_sha = hashlib.sha256()
    with (OUT/'train.u32').open('rb') as src, (folder/'train.u32').open('xb') as dst, \
            pq.ParquetWriter(folder/'train.parquet', index.schema_arrow, compression='zstd') as writer:
        def emit(r, data):
            nonlocal offset, count
            if len(data)!=4*r['tokens'] or data[-4:]!=EOS.to_bytes(4,'little'):
                raise ValueError('Truncated article')
            dst.write(data)
            rows.append(dict(r,offset=offset))
            offset+=r['tokens']
            count+=1
            counts[r['source']]+=r['tokens']

        for batch in index.iter_batches(batch_size=8192):
            rows=[]
            for r in batch.to_pylist():
                if positions and positions[-1]==i:
                    positions.pop()
                    emit(*extra.pop())
                i+=1
                data=src.read(4*r['tokens'])
                old_sha.update(data)
                if r['source']!='wiki' and (r['shard'],r['row']) in flags:
                    continue
                emit(r,data)
            if rows:
                writer.write_table(pa.Table.from_pylist(rows,schema=index.schema_arrow))
        if src.read(1) or old_sha.hexdigest()!=original or extra:
            raise ValueError('Source or insertion mismatch')
    return dict(articles=count,text_tokens=offset-count,tokens_with_eos=offset,by_source=counts)


def build():
    if DEST.exists():
        raise FileExistsError(DEST)
    if shutil.disk_usage(PREP).free<7*2**30:
        raise OSError('Less than 7 GiB free')
    meta=json.loads((OUT/'manifest.json').read_text())
    flags=rejected(meta)
    extra, report=plan(meta,flags)
    report['parent_manifest']=digest(OUT/'manifest.json')
    report['parent']=OUT.name
    meta['refill']=report
    meta['code'].update({p.name:digest(p) for p in (Path(rescreen.__file__),Path(__file__))})
    with TemporaryDirectory(dir=PREP) as tmp:
        folder=Path(tmp)/'dataset'
        folder.mkdir()
        for file in ('validation.u32','validation.parquet'):
            shutil.copyfile(OUT/file,folder/file)
            if digest(folder/file)!=meta['files'][file]:
                raise ValueError(file)
        info=rebuild(folder,flags,extra,meta['files']['train.u32'])
        expected=meta['splits']['train']['text_tokens']-sum(report['removed_text_tokens'].values())+report['added_text_tokens']
        if info['text_tokens']!=expected or expected<TARGET:
            raise ValueError('Target mismatch')
        meta['splits']['train']=info
        print('Written',info,flush=True)
        meta['files']={p.name:digest(p) for p in folder.iterdir()}
        (folder/'manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
        verify(folder)
        folder.rename(DEST)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--zip',action='store_true')
    args=parser.parse_args()
    if args.check:
        verify(DEST)
    else:
        build()
    if args.zip:
        archive(DEST)
