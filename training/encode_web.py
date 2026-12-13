"""Build resumable Qwen shards with source row IDs. Start after or during cleaning."""
import argparse
import json
import subprocess
import time
from collections import Counter
from itertools import islice
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .fetch_web import ROOT, REV, digest, inventory
from .prepare import TOKEN_SHA, OUTPUT, EOS, check_inputs

PREP = ROOT/'prepared'
STAGE = PREP/'web-staging-v1'
PARTS = PREP/'web-ids-v1'
TARGET = 1_000_000_000


def encode(tok, path, dest):
    stats = Counter()
    index = []
    with subprocess.Popen(['zstd', '-dcq', path], stdout=subprocess.PIPE) as reader, \
            (dest/'data.u32').open('xb') as f:
        while group := list(islice(reader.stdout, 128)):
            data = [json.loads(line) for line in group]
            texts = [row[2] for row in data]
            encs = tok.encode_batch_fast(texts, add_special_tokens=False)
            for i, ((row, source, text), enc) in enumerate(zip(data, encs, strict=True)):
                ids = enc.ids
                if not ids or EOS in ids or (not i and tok.decode(ids, skip_special_tokens=False) != text):
                    raise ValueError(f'Bad tokenization {path} {row}')
                ids.append(EOS)
                index.append(dict(row=row, source=source, offset=stats['tokens'], tokens=len(ids)))
                stats['tokens'] += len(ids)
                stats['documents'] += 1
                f.write(np.asarray(ids, dtype='<u4').tobytes())
        if reader.wait():
            raise ValueError('Broken compressed text')
    pq.write_table(pa.Table.from_pylist(index), dest/'index.parquet', compression='zstd')
    info = dict(stats=stats, revision=REV, tokenizer_sha256=TOKEN_SHA, input_sha256=digest(path),
                files={f.name:digest(f) for f in dest.iterdir()})
    (dest/'meta.json').write_text(json.dumps(info, indent=2))


def validate(path, part):
    meta = json.loads((part/'meta.json').read_text())
    if meta['input_sha256'] != digest(path) or meta['tokenizer_sha256'] != TOKEN_SHA or meta['revision'] != REV:
        raise ValueError('Stale part '+str(part))
    for name in ['index.parquet', 'data.u32']:
        if digest(part/name) != meta['files'][name]:
            raise ValueError(name)
    return meta['stats']['tokens']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    PARTS.mkdir(exist_ok=True)
    tok = check_inputs()
    wiki = json.loads((OUTPUT/'manifest.json').read_text())['splits']['train']['tokens_with_eos']
    new = 0
    for name in inventory():
        path = STAGE/name
        dest = PARTS/name[:4]
        deadline = time.monotonic()+1800
        while args.wait and not path.exists() and time.monotonic()<deadline:
            time.sleep(3)
        if not dest.exists():
            with TemporaryDirectory(dir=PARTS) as tmp:
                from pathlib import Path
                build = Path(tmp)/'encoded'
                build.mkdir()
                encode(tok, path, build)
                build.rename(dest)
        new += validate(path, dest)
        print(f'{name} web tokens={new:,} + wiki train={wiki:,}', flush=True)
        if new >= (TARGET-wiki)*1.02:
            break
    if new+wiki<TARGET:
        raise ValueError('More source data required')


if __name__ == '__main__':
    main()
