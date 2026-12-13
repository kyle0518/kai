"""Read a few complete articles from the mixed corpus or the cleaned web shards."""
import argparse
import json
from itertools import islice

from .mix import OUT, STAGE, SPLITS, TOKEN_SHA, EOS
from .prepare import TOKENIZER, checksum


def web(shard, start, count):
    import subprocess

    path = STAGE/f'{shard:04d}.jsonl.zst'
    with subprocess.Popen(['zstd', '-dcq', path], stdout=subprocess.PIPE) as proc:
        try:
            for line in islice(proc.stdout, start, start+count):
                row, source, text = json.loads(line)
                yield source, shard, row, text
            if proc.stdout.peek(1) == b'' and proc.wait():
                raise ValueError('Bad input file')
        finally:
            if proc.poll() is None:
                proc.terminate()


def mixed(split, start, count, folder=OUT):
    import numpy as np
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    if checksum(TOKENIZER) != TOKEN_SHA:
        raise ValueError('Wrong token vocabulary')
    tok = Tokenizer.from_file(str(TOKENIZER))
    ids = np.memmap(folder/(split+'.u32'), mode='r', dtype='<u4')
    for batch in pq.ParquetFile(folder/(split+'.parquet')).iter_batches(batch_size=4096):
        if start >= len(batch):
            start -= len(batch)
            continue
        for r in batch.slice(start, count).to_pylist():
            pos = r['offset']
            end = pos + r['tokens']
            if ids[end-1] != EOS:
                raise ValueError('Missing EOS')
            text = tok.decode(ids[pos:end-1].tolist(), skip_special_tokens=False)
            yield r['source'], r['shard'], r['row'], text
            count -= 1
            if not count:
                return
        start = 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--web', type=int, help='use a numbered web shard before final filtering')
    parser.add_argument('--split', choices=SPLITS, default='train')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--count', type=int, default=3)
    parser.add_argument('--chars', type=int, default=400)
    parser.add_argument('--v2', action='store_true', help='use the screened and refilled dataset')
    args = parser.parse_args()
    folder = OUT
    if args.v2:
        from .refill import DEST
        folder = DEST
    if args.start < 0 or min(args.count, args.chars) < 1:
        parser.error('check start, count and chars')
    if args.web is not None:
        records = web(args.web, args.start, args.count)
    elif folder.exists():
        records = mixed(args.split, args.start, args.count, folder)
    else:
        parser.error('Mixed dataset not built yet. Use --web 1 for cleaned text.')
    for source, shard, row, text in records:
        print(f'\n[{source} / {shard} / {row}]\n{text[:args.chars]}')
