"""Portable, window-independent token IDs for complete CPT documents."""
from array import array
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from itertools import islice
import json
import mmap
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

from . import data_cache, prepare_sft as audit, prep_workers, qwen
from .data_progress import DataProgress

SCHEMA = 'kai-cpt-doc-tokens-v1'
SUBDIR = 'cpt-tokens'
PREFIX = 'kai-cpt-token-'
SPLITS = ('train', 'validation')
MANIFEST = 'manifest.json'
FILES = tuple(f'{s}.{x}' for s in SPLITS for x in ('u32', 'idx.u64'))


def _eod(tok):
    eod = tok.convert_tokens_to_ids('<|endoftext|>')
    if not isinstance(eod, int) or tok.convert_ids_to_tokens(eod) != '<|endoftext|>':
        raise ValueError('Missing Qwen document separator')
    return eod


def fingerprint(tok):
    backend = getattr(tok, 'backend_tokenizer', None)
    if backend is None:
        raise ValueError('Portable CPT preparation needs a fast tokenizer')
    config = json.loads(backend.to_str())
    # The encoder always disables padding, truncation and special-token insertion.
    config.pop('padding', None)
    config.pop('truncation', None)
    return audit.digest(dict(backend=config, eod=_eod(tok),
                             cls=type(tok).__module__ + '.' + type(tok).__qualname__,
                             tokenizers=version('tokenizers'), transformers=version('transformers')))


def locations(folder):
    folder = Path(folder)
    nested = folder / SUBDIR
    names = (MANIFEST, *FILES)
    if nested.exists() or nested.is_symlink():
        if not nested.is_dir() or nested.is_symlink():
            raise ValueError('Expected a regular CPT token directory')
        paths = {name: nested / name for name in names}
    else:
        paths = {name: folder / (PREFIX + name) for name in names}
        if not any(p.exists() or p.is_symlink() for p in paths.values()):
            return None
    if any(not p.is_file() or p.is_symlink() for p in paths.values()):
        raise ValueError('Prepared CPT tokens are incomplete or not regular files')
    return paths


def _u32(values):
    out = array('I', values)
    if out.itemsize != 4:
        raise RuntimeError('CPT token format requires 32-bit integers')
    if sys.byteorder != 'little':
        out.byteswap()
    return out


def _encode(source, target, index, tok, eod, meter):
    total = rows = 0
    with (source.open(encoding='utf-8') as inp, target.open('xb') as tokens,
          index.open('xb') as offsets):
        offsets.write(struct.pack('<Q', 0))
        for batch in prep_workers.chunked(inp, len, max_rows=64):
            for ids in data_cache.ids(tok, [json.loads(row)['text'] for row in batch]):
                if not ids or eod in ids:
                    raise ValueError('Empty document or unexpected document separator')
                _u32(ids).tofile(tokens)
                total += len(ids)
                rows += 1
                offsets.write(struct.pack('<Q', total))
                meter.advance()
    return dict(documents=rows, tokens=total)


def inspect(folder, *, paths=None, expected_tokenizer=None, verify_payload=True):
    paths = paths or locations(folder)
    if paths is None:
        return None
    raw = (Path(folder) / MANIFEST).read_bytes()
    dataset = json.loads(raw)
    meta = json.loads(paths[MANIFEST].read_bytes())
    if (dataset.get('schema') != 'kai-cpt-v1' or dataset.get('review_required') is not False
            or dataset.get('held_out_sha256') != audit.Holdout().sha256
            or meta.get('schema') != SCHEMA
            or meta.get('split_manifest_sha256') != sha256(raw).hexdigest()):
        raise ValueError('Prepared CPT tokens do not match this audited data split')
    if expected_tokenizer is not None and meta.get('tokenizer_sha256') != expected_tokenizer:
        raise ValueError('Prepared CPT tokens use a different tokenizer; rebuild them with the training tokenizer')
    for split in SPLITS:
        row = meta['splits'][split]
        n, total = row['documents'], row['tokens']
        if (type(n) is not int or type(total) is not int or not 0 < n <= total
                or n != dataset['files'][split]['rows']
                or paths[f'{split}.u32'].stat().st_size != 4 * total
                or paths[f'{split}.idx.u64'].stat().st_size != 8 * (n + 1)):
            raise ValueError(f'Invalid size or document count in prepared CPT {split}')
    files = meta['files']
    if set(files) != set(FILES):
        raise ValueError('Prepared CPT token manifest lists unexpected files')
    if verify_payload:
        pairs = [(Path(folder) / f'{s}.jsonl', dataset['files'][s]['sha256']) for s in SPLITS]
        pairs.extend((paths[f], files[f]) for f in FILES)
        with ThreadPoolExecutor(min(len(pairs), prep_workers.cpu_workers())) as pool:
            for want, got in zip(pairs, pool.map(audit.file_hash, (p for p, _ in pairs)), strict=True):
                if got != want[1]:
                    raise ValueError(f'Prepared CPT checksum mismatch: {want[0].name}')
    return dataset, meta


def build(folder, model, revision=None, *, verified=None, progress=False):
    """Append a new portable artifact atomically; do not modify JSONL or its manifest."""
    folder = Path(folder)
    from . import prepare_stage

    revision = qwen.training_revision(model, revision)
    data_cache.fast_threads()
    tok = qwen.load_tokenizer(model, revision)
    fp = fingerprint(tok)
    if locations(folder) is not None:
        return inspect(folder, expected_tokenizer=fp)[1]
    manifest = verified if verified is not None else prepare_stage.verify(folder, 'cpt')
    source_sha = audit.file_hash(folder / MANIFEST)
    eod = _eod(tok)
    with TemporaryDirectory(prefix='.kai-doc-tokens-', dir=folder) as tmp:
        done = Path(tmp) / SUBDIR
        done.mkdir()
        splits = {}
        for s in SPLITS:
            with DataProgress(f'CPT | Tokenizing {s}', manifest['files'][s]['rows'],
                              unit='documents', enabled=progress) as meter:
                splits[s] = _encode(folder / f'{s}.jsonl', done / f'{s}.u32', done / f'{s}.idx.u64',
                                    tok, eod, meter)
        for s in SPLITS:
            if (splits[s]['documents'] != manifest['files'][s]['rows']
                    or audit.file_hash(folder / f'{s}.jsonl') != manifest['files'][s]['sha256']):
                raise ValueError('The CPT input changed while it was being encoded')
        if audit.file_hash(folder / MANIFEST) != source_sha:
            raise ValueError('The CPT manifest changed while it was being encoded')
        files = {f: audit.file_hash(done / f) for f in FILES}
        meta = dict(schema=SCHEMA, split_manifest_sha256=source_sha,
                    model=str(model), revision=revision, tokenizer_sha256=fp,
                    splits=splits, files=files)
        (done / MANIFEST).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        done.rename(folder / SUBDIR)
    return meta


class Windows:
    """An O(documents) index over mmap'd raw IDs; allocate tokens only for a requested window."""

    def __init__(self, stack, data, index, limit, eod, *, cap=None):
        # ``cap`` remains accepted for internal compatibility; readers are complete.
        if limit < 2:
            raise ValueError('CPT needs at least two tokens per window')
        self.limit, self.eod = limit, eod
        self.data = stack.enter_context(mmap.mmap(stack.enter_context(data.open('rb')).fileno(),
                                                  0, access=mmap.ACCESS_READ))
        self.offsets = array('Q')
        with index.open('rb') as stream:
            self.offsets.fromfile(stream, index.stat().st_size // 8)
        if sys.byteorder != 'little':
            self.offsets.byteswap()
        self.ends = array('Q', [0])
        self.supervised = self.longest = 0
        stride = limit - 1
        if self.offsets[0] != 0 or self.offsets[-1] != len(self.data) // 4:
            raise ValueError('Invalid CPT document offsets')
        left = self.offsets[0]
        for right in islice(self.offsets, 1, None):
            n = right - left
            if n <= 0:
                raise ValueError('CPT document offsets are not strictly increasing')
            left = right
            planned = (n + 1 + stride - 1) // stride
            self.ends.append(self.ends[-1] + planned)
            self.supervised += min(n + 1, planned * stride)
            self.longest = max(self.longest, min(n + 2, limit))

    def __len__(self):
        return self.ends[-1]

    def example_lengths(self):
        """Window lengths from document offsets, without reading mmap'd tokens."""
        stride = self.limit - 1
        lengths = []
        for doc in range(len(self.offsets) - 1):
            n = self.offsets[doc + 1] - self.offsets[doc]
            planned = (n + 1 + stride - 1) // stride
            lengths.extend(min(self.limit, n + 2 - start)
                           for start in range(0, planned * stride, stride))
        return tuple(lengths)

    def supervised_lengths(self):
        """Supervised-target lengths from document offsets, without reading tokens."""
        return tuple(length - 1 for length in self.example_lengths())

    def __getitem__(self, i):
        from .train import Example

        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if not 0 <= i < len(self):
            raise IndexError(i)
        doc = bisect_right(self.ends, i) - 1
        origin = self.offsets[doc]
        n = self.offsets[doc + 1] - origin
        start = (i - self.ends[doc]) * (self.limit - 1)
        stop = min(start + self.limit, n + 2)
        a = (origin + max(start - 1, 0)) * 4
        b = (origin + min(stop - 1, n)) * 4
        body = array('I')
        body.frombytes(self.data[a:b])
        if sys.byteorder != 'little':
            body.byteswap()
        tokens = body.tolist()
        if start == 0:
            tokens.insert(0, self.eod)
        if stop == n + 2:
            tokens.append(self.eod)
        return Example(tokens[:1], tokens[1:])


def load(args, stack, folder, tok, *, cap=None, group=None):
    """Verify once on rank zero, then map the same immutable token files on each rank."""
    # ``cap`` remains accepted for internal compatibility; sampling is a runtime view.
    if getattr(args, 'no_data_cache', False):
        return None
    lead = group is None or group.rank == 0
    info, error = [None], None
    if lead:
        try:
            paths = locations(folder)
            if paths is not None:
                dataset, _ = inspect(folder, paths=paths, expected_tokenizer=fingerprint(tok))
                info[0] = ('ok', paths, dataset)
        except Exception as exc:
            error = exc
            info[0] = ('error', str(exc))
    if group is not None:
        from torch import distributed as dist

        dist.broadcast_object_list(info, src=0)
    if error is not None:
        raise error
    if info[0] is None:
        return None
    if info[0][0] == 'error':
        raise ValueError('Rank zero could not validate prepared CPT tokens: ' + info[0][1])
    if args.max_length > tok.model_max_length:
        raise ValueError(f'CPT window --max-length {args.max_length} exceeds the tokenizer limit {tok.model_max_length}')
    _, paths, dataset = info[0]
    eod = _eod(tok)
    return dataset, *[Windows(stack, paths[f'{s}.u32'], paths[f'{s}.idx.u64'], args.max_length, eod)
                      for s in SPLITS]


def portable_files(folder):
    paths = locations(folder)
    if paths is None:
        return []
    inspect(folder, paths=paths)
    return [(p, PREFIX + name) for name, p in paths.items()]
