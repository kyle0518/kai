"""Prepare the Traditional Chinese Wikipedia component for KAI's text-only mid-training."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

import numpy as np
from opencc import OpenCC
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

if __package__:
    from .stdlib_compat import file_digest
else:
    from stdlib_compat import file_digest

ROOT = Path(__file__).resolve().parents[1] / 'data/zh-tw'
OUTPUT = ROOT / 'prepared/wiki-zh-hant-v1'
SOURCE = 'bigscience-data/roots_zh-tw_wikipedia'
REVISION = '04697f12b922c328bc5ffcd88523c48771cd6fe9'
MODEL = 'Qwen/Qwen3.5-2B-Base'
MODEL_REV = 'b1485b2fa6dfa1287294f269f5fb618e03d52d7c'
TOKENIZER = ROOT / 'metadata/qwen-base/tokenizer.json'
TOKEN_SHA = 'fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927'
SHARDS = {
    'train-00000-of-00002.parquet': 'a18f651233d7707a004db99444a2ac4216a37071cd17661d79a3d7fa42138d0c',
    'train-00001-of-00002.parquet': 'fa3bb47fa387cdb984a993ca580e9a106278fab7558e3ed377211306bb210a03',
}
HAN = re.compile(r'[㐀-䶿一-鿿]+')
# Keep ambiguous forms (e.g. 台, 里, 后, 范). Never apply a blanket rewrite to proper names.
MARKERS = ('这说来们时国学发为过对后经还会书长动门话间两实电问题业应点东开'
           '见当从种万进观样现发现体车运与战区广风网爱头边变听让图乐转传场'
           '语无权质历产选团线么总节台规见议计气数关处里组织务员写马龙纪'
           '钟专业导达报认读亲论济价钱较岁县产业设欢迎办结构条单击测机'
           '录剧湾华冈铁买卖声简众汉验态习络于艺术尽确随杂园远据调满个'
           '动乱记连讲称严标际亲楼类军师吗难张属层级罗斯岛证轻带宽编种'
           '灯厂馆欢缺补压择着传际乡级资试细请领馆队环顾旧丰项话医阴阳')
AMBIGUOUS = set('后里台于着钟据尽么系余范征准斗')
NOISE = re.compile(r'\ufffd|[\x00-\x08\x0b-\x1f]|https?://|www\.|<\||\|>|\{\{|\[\[|</?[a-zA-Z][^>]*>|(.)\1{7,}', re.I)
EMAIL = re.compile(r'[\w.+-]{1,64}@[\w.-]+\.[a-zA-Z]{2,}')
MOBILE = re.compile(r'(?<!\d)(?:09|\+886[- ]?9)\d{2}[- ]?\d{3}[- ]?\d{3}(?!\d)')
EOS = 248044
# Frozen sampling domain; changing it would reorder the selected corpus rows.
CORPUS_ORDER_SEED = bytes.fromhex('6b61692d7a682d68616e742d7631')


def checksum(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def check_inputs():
    for filename, expected in SHARDS.items():
        path = ROOT / 'raw/roots-zh-tw-wikipedia/data' / filename
        if checksum(path) != expected:
            raise ValueError(f'Unexpected input: {path}')
    if checksum(TOKENIZER) != TOKEN_SHA:
        raise ValueError('Wrong Base tokenizer')
    tok = Tokenizer.from_file(str(TOKENIZER))
    tok.no_truncation()
    tok.no_padding()
    if tok.token_to_id('<|endoftext|>') != EOS:
        raise ValueError('Wrong end-of-text token')
    return tok


def markers():
    convert = OpenCC('s2t').convert
    return frozenset(c for c in set(MARKERS) - AMBIGUOUS if convert(c) != c)


def clean_line(line, simplified):
    line = unicodedata.normalize('NFC', line).strip()
    line = re.sub(r'[ \t\u3000]+', ' ', line)
    if len(line) < 45 or not re.search('[。！？]', line):
        return '', 'short_or_fragment'
    if NOISE.search(line):
        return '', 'markup_or_noise'
    if line.count('、') >= 6 and line.count('、') * 15 > len(line):
        return '', 'dense_list'
    if ('@' in line and EMAIL.search(line)) or (('09' in line or '+886' in line) and MOBILE.search(line)):
        return '', 'possible_contact'
    if len(HAN.sub("", line)) > len(line) * .35:
        return '', 'low_han_ratio'
    if not simplified.isdisjoint(line):
        return '', 'simplified_marker'
    return line, 'accepted'


def fingerprints(text):
    # Ignore whitespace, punctuation and width variants for comparison only.
    for part in text.splitlines():
        key = re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', part).casefold())
        if key:
            yield sha(key)


def clean_article(text, simplified, counters):
    title, _, body = text.partition('\n')
    parts, keys = [], set()
    for raw in body.splitlines():
        if not raw.strip():
            continue
        line, reason = clean_line(raw, simplified)
        if line:
            key = next(fingerprints(line))
            if key in keys:
                reason = 'duplicate_in_article'
            else:
                keys.add(key)
                parts.append(line)
        counters[reason] += 1
    return title.strip(), '\n\n'.join(parts)


def candidates(stats):
    simplified = markers()
    stats['markers'] = ''.join(sorted(simplified))
    docs = stats['documents']
    for shard, filename in enumerate(SHARDS):
        path = ROOT / 'raw/roots-zh-tw-wikipedia/data' / filename
        start = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=['text', 'meta']):
            docs['read'] += len(batch)
            if start % 32768 == 0:
                print(f'Screening shard {shard+1}, row {start}', flush=True)
            for i, row in enumerate(batch.to_pylist()):
                title, body = clean_article(row['text'], simplified, stats['paragraphs'])
                if len(body) < 250:
                    docs['insufficient_prose'] += 1
                    continue
                match = re.search(r'\bQ[0-9]+\b', row['meta'] or '')
                if not match:
                    docs['missing_qid'] += 1
                    continue
                qid = match.group()
                yield dict(qid=qid, title=title, text=body, shard=shard, row=start+i)
            start += len(batch)


def unique(rows, counts):
    seen_ids, seen_text = set(), set()
    for row in sorted(rows, key=lambda r: sha(CORPUS_ORDER_SEED.decode('ascii') + ':' + r['qid'])):
        if row['qid'] in seen_ids:
            counts['duplicate_qid'] += 1
            continue
        parts = row['text'].split('\n\n')
        keys = list(fingerprints(row['text']))
        if not seen_text.isdisjoint(keys):
            # Retain the rest of a useful article when only a paragraph is shared.
            parts = [part for part, key in zip(parts, keys, strict=True) if key not in seen_text]
            body = '\n\n'.join(parts)
            if len(body) < 250:
                counts['insufficient_after_dedup'] += 1
                continue
            row = dict(row, text=body)
        seen_ids.add(row['qid'])
        seen_text.update(keys)
        yield row


def split(qid):
    return 'validation' if int(sha('holdout:' + qid)[:12], 16) % 50 == 0 else 'train'


def write_split(rows, name, path, tok):
    # Keep all complete articles. A fixed-length loader can slice this flat stream.
    print(f'Encoding {name}: {len(rows)} articles', flush=True)
    if not rows:
        raise ValueError('Empty split: ' + name)
    token_path = path / (name + '.u32')
    text_path = path / (name + '.parquet')
    total = 0
    with token_path.open('xb') as out:
        for i in range(0, len(rows), 64):
            if i and i % 16384 == 0:
                print(f'{name}: {i} articles / {total} tokens', flush=True)
            group = rows[i:i+64]
            batch = tok.encode_batch_fast([r['text'] for r in group], add_special_tokens=False)
            for row, enc in zip(group, batch, strict=True):
                ids = enc.ids
                if not ids or EOS in ids or tok.decode(ids, skip_special_tokens=False) != row['text']:
                    raise ValueError('Token round trip failed: ' + row['qid'])
                row.update(offset=total, tokens=len(ids)+1)
                out.write(np.asarray(ids + [EOS], dtype='<u4').tobytes())
                total += len(ids)+1
    schema = pa.Table.from_pylist(rows[:1]).schema
    with pq.ParquetWriter(text_path, schema, compression='zstd') as writer:
        for i in range(0, len(rows), 512):
            writer.write_table(pa.Table.from_pylist(rows[i:i+512], schema=schema))
    return dict(articles=len(rows), tokens_with_eos=total, text_tokens=total-len(rows),
                full_blocks_1024=total//1024, remaining_tokens=total%1024)


def build(path):
    tok = check_inputs()
    stats = dict(documents=Counter(), paragraphs=Counter())
    groups = {'train': [], 'validation': []}
    for row in unique(candidates(stats), stats['documents']):
        groups[split(row['qid'])].append(row)
    print('Screened:', stats['documents'], flush=True)
    stats['splits'] = {name: write_split(rows, name, path, tok) for name, rows in groups.items()}
    stats['documents']['kept'] = sum(len(rows) for rows in groups.values())
    stats.update(source=SOURCE, revision=REVISION, source_hashes=SHARDS,
                 attribution='Chinese Wikipedia contributors via BigScience ROOTS. Excerpts filtered and normalized.',
                 license='CC BY-SA 3.0', license_url='https://creativecommons.org/licenses/by-sa/3.0/',
                 source_url='https://huggingface.co/datasets/' + SOURCE,
                 tokenizer=MODEL, tokenizer_revision=MODEL_REV, tokenizer_sha256=TOKEN_SHA,
                 dtype='<u4', eos=EOS, seed_hex=CORPUS_ORDER_SEED.hex(), code_sha256=checksum(Path(__file__)),
                 packages={n: version(n) for n in ('opencc','pyarrow','numpy','tokenizers')})
    stats['files'] = {p.name: checksum(p) for p in sorted(path.iterdir())}
    (path/'manifest.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False)+'\n')
    print(stats['splits'], flush=True)


def verify(path):
    manifest = json.loads((path/'manifest.json').read_text())
    expected_files = {s + ext for s in ('train','validation') for ext in ('.parquet','.u32')}
    if set(manifest['files']) != expected_files or manifest['tokenizer_sha256'] != TOKEN_SHA or manifest['eos'] != EOS:
        raise ValueError('Wrong dataset or tokenizer')
    for name, digest in manifest['files'].items():
        if checksum(path/name) != digest:
            raise ValueError('Checksum mismatch: ' + name)
    ids, keys = set(), set()
    for name in ('train', 'validation'):
        tokens = np.memmap(path/(name+'.u32'), dtype='<u4', mode='r')
        offset = count = 0
        for batch in pq.ParquetFile(path/(name+'.parquet')).iter_batches(batch_size=512):
            for row in batch.to_pylist():
                qid = row['qid']
                fingerprints_now = set(fingerprints(row['text']))
                if split(qid) != name or qid in ids or not keys.isdisjoint(fingerprints_now):
                    raise ValueError('Overlapping documents or paragraphs: ' + qid)
                ids.add(qid)
                keys.update(fingerprints_now)
                if offset != row['offset'] or row['tokens'] < 2 or tokens[offset+row['tokens']-1] != EOS:
                    raise ValueError('Broken token index: ' + qid)
                count += 1
                offset += row['tokens']
        expected = manifest['splits'][name]
        if (offset != len(tokens) or offset != expected['tokens_with_eos']
                or count != expected['articles'] or np.count_nonzero(tokens == EOS) != count):
            raise ValueError('Bad split totals: ' + name)
        print(f'OK {name}: {count} articles / {offset} tokens', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--sample', type=int, default=0, help='show N deterministic article previews per split')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.sample < 0:
        parser.error('--sample must be nonnegative')
    if args.check or args.sample:
        if args.check:
            verify(out)
        if args.sample:
            for name in ('train', 'validation'):
                source = pq.ParquetFile(out/(name+'.parquet'))
                sample = next(source.iter_batches(batch_size=args.sample, columns=['qid', 'title', 'text']))
                for row in sample.to_pylist():
                    print(name, row['qid'], row['title'], row['text'][:120].replace('\n',' '))
        return
    if out.exists() or not out.is_relative_to(ROOT/'prepared'):
        parser.error('Choose an unused directory under data/zh-tw/prepared/')
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp)/'dataset'
        path.mkdir()
        build(path)
        verify(path)
        path.rename(out)


if __name__ == '__main__':
    main()
