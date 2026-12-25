"""Validated, content-addressed local token data shared across jobs and ranks."""
from array import array
from contextlib import closing, contextmanager
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory
from zlib import crc32

from . import prepare_sft as audit, prep_workers

SCHEMA = 'kai-token-cache-v2'
EXPECTED = {'cpt': 'kai-cpt-v1', 'rl': 'kai-rlvr-v1', 'sft': 'kai-chat-sft-v1'}
SPLITS = ('train', 'validation')
PORTABLE_PREFIX = 'kai-token-cache-'


def resume_matches(previous, current):
    if previous == current:
        return True
    from .data_cache_compat import PRE_CACHE, TESTED

    if not isinstance(previous, dict):
        return False
    src = current.get('source_sha256', {})
    relevant = {'data_cache.py', 'train.py'}
    if current.get('stage') == 'rl':
        relevant.add('rl.py')
    if any(src.get(name) != TESTED[name] for name in relevant):
        return False
    legacy = {name: PRE_CACHE.get(name, digest) for name, digest in src.items() if name != 'data_cache.py'}
    return previous == dict(current, source_sha256=legacy)


def add_options(parser):
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--data-cache-dir', type=Path, help='persistent local token cache (KAI_DATA_CACHE_DIR)')
    options.add_argument('--no-data-cache', action='store_true', help='do not read or write a persistent token cache')


def location(args):
    explicit = getattr(args, 'data_cache_dir', None)
    if getattr(args, 'no_data_cache', False):
        if explicit:
            raise ValueError('--no-data-cache cannot be combined with --data-cache-dir')
        return None
    override = os.environ.get('KAI_DATA_CACHE_DIR')
    root = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    default = root / 'kai' / 'data'
    return Path(explicit or override or default).expanduser().resolve()


def tokenizer_key(tok):
    backend = getattr(tok, 'backend_tokenizer', None)
    if backend is None:
        return None
    try:
        core = json.loads(backend.to_str())
    except (AttributeError, ValueError, TypeError):
        return None
    # All cache builders request no padding/truncation; transient Rust settings aren't identity.
    core.pop('padding', None)
    core.pop('truncation', None)
    packages = {}
    for name in ('transformers', 'tokenizers', 'jinja2'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return audit.digest(dict(core=core, cls=type(tok).__module__ + '.' + type(tok).__qualname__,
                             package_versions=packages, template=tok.chat_template,
                             special={k: ([str(x) for x in v] if isinstance(v, (list, tuple)) else str(v))
                                      for k, v in tok.special_tokens_map.items()}, eos=tok.eos_token_id,
                             pad=tok.pad_token_id, limit=tok.model_max_length))


def fast_threads():
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'true')
    os.environ.setdefault('RAYON_NUM_THREADS', str(prep_workers.cpu_workers()))


def ids(tok, texts):
    if getattr(tok, 'backend_tokenizer', None) is None:
        return [tok.encode(t, add_special_tokens=False) for t in texts]
    return tok(texts, add_special_tokens=False, padding=False, truncation=False, verbose=False)['input_ids']


def _records(path):
    with path.open(encoding='utf-8') as source:
        for n, raw in enumerate(source, 1):
            yield n, raw


def _examples(path, kind, tok, length, *, cap=None, budget=None):
    from .train import chat_parts
    from . import cpt, qwen

    # ``cap`` remains accepted for internal compatibility; cache complete splits.
    if kind == 'cpt':
        if length > getattr(tok, 'model_max_length', length):
            raise ValueError(f'CPT window --max-length {length} exceeds the tokenizer limit {tok.model_max_length}')
        eod = tok.convert_tokens_to_ids('<|endoftext|>')
        if not isinstance(eod, int) or tok.convert_ids_to_tokens(eod) != '<|endoftext|>':
            raise ValueError('Missing Qwen document separator')
        # Validation is cached in full; deterministic sampling happens at runtime.
        for group in prep_workers.chunked(_records(path), lambda r: len(r[1]), max_rows=64):
            for tokens in ids(tok, [json.loads(raw)['text'] for _, raw in group]):
                if not tokens or eod in tokens:
                    raise ValueError('Empty document or unexpected document separator')
                for block in cpt.windows([eod, *tokens, eod], length):
                    yield [block[0]], block[1:], ''
        return
    for group in prep_workers.chunked(_records(path), lambda r: len(r[1]), max_rows=64):
        pairs, answers = [], []
        for _, raw in group:
            row = json.loads(raw)
            if kind == 'rl':
                parts = (qwen.render_prompt(tok, [{'role': 'user', 'content': row['prompt']}]),
                         row['answer'])
                answers.append(row['answer'])
            else:
                parts = chat_parts(tok, audit.messages(row))
                answers.append('')
            pairs.extend(parts)
        encoded = ids(tok, pairs)
        for (n, _), prompt, target, answer in zip(group, encoded[::2], encoded[1::2], answers, strict=True):
            if kind == 'rl':
                if len(prompt) + budget > length or len(target) + 1 > budget:
                    raise ValueError(f'{path.name}:{n}: prompt + budget or answer + EOS exceeds limits')
                yield prompt, [], answer
            else:
                if not prompt or not target:
                    raise ValueError('Empty prompt or answer tokens')
                target.append(tok.eos_token_id)
                if len(prompt) + len(target) > length:
                    raise ValueError(f'{path.name}:{n} has {len(prompt)+len(target)} tokens; '
                                     'increase --max-length or re-prepare shorter conversations')
                yield prompt, target, ''


def _packed(values):
    result = array('I', values)
    if result.itemsize != 4:
        raise RuntimeError('KAI token cache needs 32-bit unsigned integers')
    if sys.byteorder != 'little':
        result.byteswap()
    return result.tobytes()


def _unpacked(blob):
    result = array('I')
    result.frombytes(blob)
    if sys.byteorder != 'little':
        result.byteswap()
    return result.tolist()


def _checksum(prompt, target, answer):
    return crc32(answer.encode('utf-8'), crc32(target, crc32(prompt)))


class CachedSplit:
    def __init__(self, db, name, stats, kind):
        self.db, self.name, self.kind = db, name, kind
        self.rows, self.supervised, self.longest = stats

    def __len__(self):
        return self.rows

    def example_lengths(self):
        """Total example lengths from SQLite BLOB sizes, without unpacking tokens."""
        itemsize = array('I').itemsize
        rows = self.db.execute(f'SELECT length(prompt)+length(target) FROM {self.name} ORDER BY id')
        return tuple(size // itemsize for (size,) in rows)

    def supervised_lengths(self):
        """Supervised-target lengths from SQLite BLOB sizes, without unpacking tokens."""
        itemsize = array('I').itemsize
        rows = self.db.execute(f'SELECT length(target) FROM {self.name} ORDER BY id')
        return tuple(size // itemsize for (size,) in rows)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.rows))]
        if index < 0:
            index += self.rows
        if not 0 <= index < self.rows:
            raise IndexError(index)
        try:
            row = self.db.execute(f'SELECT prompt,target,answer,crc FROM {self.name} WHERE id=?',
                                  (index,)).fetchone()
        except sqlite3.DatabaseError as error:
            raise ValueError('KAI token cache is damaged; run again with --no-data-cache or a new cache directory') from error
        if row is None or _checksum(*row[:3]) != row[3]:
            raise ValueError('KAI token cache has missing or damaged tokens; use a new cache directory')
        prompt, target, answer, _ = row
        if self.kind == 'rl':
            return _unpacked(prompt), answer
        from .train import Example
        return Example(_unpacked(prompt), _unpacked(target))


def _stamp(path):
    v = path.stat()
    return v.st_dev, v.st_ino, v.st_size, v.st_mtime_ns, v.st_ctime_ns


def _inputs(folder, kind):
    paths = [folder / f'{name}.jsonl' for name in SPLITS]
    record = folder / 'manifest.json'
    stamps = [_stamp(p) for p in [*paths, record]]
    raw = record.read_bytes()
    manifest = json.loads(raw)
    if manifest.get('schema') != EXPECTED[kind] or manifest.get('review_required') is not False:
        raise ValueError('Wrong data stage or unreviewed examples; use a prepared train/validation split')
    with ThreadPoolExecutor(2) as pool:
        for name, actual in zip(SPLITS, pool.map(audit.file_hash, paths), strict=True):
            if manifest['files'][name]['sha256'] != actual:
                raise ValueError(f'Checksum mismatch: {name}')
    def unchanged():
        if stamps != [_stamp(p) for p in [*paths, record]]:
            raise ValueError('Prepared dataset changed while it was being read; try again on a frozen split')
    unchanged()
    return sha256(raw).hexdigest(), manifest, paths, unchanged


def _validator_key(kind):
    from . import prepare_stage, qwen, train, cpt, zh_tw

    sources = [Path(__file__), Path(audit.__file__), Path(qwen.__file__), Path(train.__file__),
               Path(zh_tw.__file__), Path(prepare_stage.__file__) if kind in ('cpt', 'rl') else None,
               Path(cpt.__file__) if kind == 'cpt' else None]
    return {p.name: audit.file_hash(p) for p in sources if p is not None}


@contextmanager
def _lock(path):
    # KAI trains on Linux; lock by key even across independent launches and torchrun ranks.
    import fcntl

    with path.open('a+b') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _open(path, key, kind):
    if not path.is_file():
        return None
    try:
        db = sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)
        meta = db.execute('SELECT key,stats FROM metadata').fetchone()
        if meta is None or meta[0] != key:
            raise ValueError('Invalid cache key')
        stats = json.loads(meta[1])
        if set(stats) != set(SPLITS):
            raise ValueError('Missing cache splits')
        for values in stats.values():
            if (len(values) != 3 or any(type(x) is not int or x < 0 for x in values)
                    or values[0] == 0 or values[2] == 0):
                raise ValueError('Invalid cache statistics')
        return db, [CachedSplit(db, name, stats[name], kind) for name in SPLITS]
    except (sqlite3.DatabaseError, TypeError, ValueError, KeyError):
        if 'db' in locals():
            db.close()
        return None


def _build(target, key, paths, kind, tok, length, cap, budget, manifest_hash):
    with closing(sqlite3.connect(target)) as db, db:
        stats = {}
        for name, source in zip(SPLITS, paths, strict=True):
            db.execute(f'CREATE TABLE {name} (id INTEGER PRIMARY KEY,prompt BLOB,target BLOB,answer TEXT,crc INTEGER)')
            rows = supervised = longest = 0

            def records():
                nonlocal rows, supervised, longest
                for prompt, target, answer in _examples(source, kind, tok, length, budget=budget):
                    idx = rows
                    rows += 1
                    supervised += len(target)
                    longest = max(longest, len(prompt) + len(target))
                    a, b = _packed(prompt), _packed(target)
                    yield idx, a, b, answer, _checksum(a, b, answer)
            db.executemany(f'INSERT INTO {name} VALUES (?,?,?,?,?)', records())
            if not rows:
                raise ValueError(f'No usable cached rows for {name}')
            stats[name] = (rows, supervised, longest)
        db.execute('CREATE TABLE metadata (key TEXT, stats TEXT, manifest_sha256 TEXT, kind TEXT)')
        db.execute('INSERT INTO metadata VALUES (?,?,?,?)', (key, json.dumps(stats), manifest_hash, kind))


def _load(args, stack, folder, kind, tok, verify, *, cap=None, budget=None):
    """Return a verified manifest and cached splits, or None to use the reference reader."""
    # ``cap`` remains accepted for internal compatibility and is not cache identity.
    cache = location(args)
    identity = tokenizer_key(tok) if cache is not None else None
    if identity is None:
        return None
    manifest_hash, manifest, paths, unchanged = _inputs(folder, kind)
    key = audit.digest(dict(schema=SCHEMA, manifest=manifest_hash, tokenizer=identity,
                            kind=kind, length=args.max_length, budget=budget,
                            holdout=audit.Holdout().sha256, code=_validator_key(kind)))
    target = cache / (key + '.sqlite3')
    portable = folder.resolve() / 'token-cache' / target.name
    flat = folder.resolve() / (PORTABLE_PREFIX + target.name)
    hit = None
    for candidate in dict.fromkeys((target, portable, flat)):
        hit = _open(candidate, key, kind)
        if hit is not None:
            target = candidate
            break
    if hit is None:
        target = cache / (key + '.sqlite3')
        cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        with _lock(cache / (key + '.lock')):
            hit = _open(target, key, kind)
            if hit is None:
                # Interrupted builders leave at most a private staging dir. Only the next
                # lock holder for this exact key can clean it; completed names are immutable.
                prefix = '.' + key + '-'
                for stale in cache.glob(prefix + '*'):
                    if stale.is_dir() and not stale.is_symlink():
                        shutil.rmtree(stale)
                verify()  # Full content and train/validation leakage audit on cold cache only.
                fast_threads()
                with TemporaryDirectory(prefix=prefix, dir=cache) as scratch:
                    tmp = Path(scratch) / 'cache.sqlite3'
                    _build(tmp, key, paths, kind, tok, args.max_length, cap, budget, manifest_hash)
                    unchanged()
                    tmp.chmod(0o600)
                    os.replace(tmp, target)
                hit = _open(target, key, kind)
                if hit is None:
                    raise ValueError('Failed to open freshly built KAI token cache')
    db, datasets = hit
    stack.callback(db.close)
    unchanged()
    return (manifest, *datasets), target, key

def portable_files(folder, kind):
    """Export only finalized cache DBs tied to this exact, separately verified dataset."""
    import re

    root = folder.resolve() / 'token-cache'
    if not root.is_dir() or root.is_symlink():
        return []
    marker = audit.file_hash(folder / 'manifest.json')
    files = []
    for path in sorted(root.iterdir()):
        if (path.is_symlink() or not path.is_file()
                or not re.fullmatch(r'[0-9a-f]{64}\.sqlite3', path.name)):
            continue
        hit = _open(path, path.stem, kind)
        if hit is None:
            continue
        with closing(hit[0]) as db:
            try:
                metadata = db.execute('SELECT manifest_sha256,kind FROM metadata').fetchone()
            except sqlite3.DatabaseError:
                continue
            if metadata == (marker, kind):
                files.append((path, PORTABLE_PREFIX + path.name))
    return files


def load(args, stack, folder, kind, tok, verify, *, cap=None, budget=None, group=None):
    """Audit and tokenize once on rank zero; single-node peers open the same immutable file."""
    if group is None:
        result = _load(args, stack, folder, kind, tok, verify, cap=cap, budget=budget)
        return result[0] if result is not None else None
    from torch import distributed as dist

    result, failure, payload = None, None, [None]
    if group.rank == 0:
        try:
            result = _load(args, stack, folder, kind, tok, verify, cap=cap, budget=budget)
            if result is not None:
                datasets, path, key = result
                payload[0] = ('cached', str(path), key, datasets[0])
        except Exception as exc:
            failure = exc
            payload[0] = ('error', str(exc))
    dist.broadcast_object_list(payload, src=0)
    if failure is not None:
        raise failure
    if payload[0] is None:
        return None
    if payload[0][0] == 'error':
        raise ValueError('Rank 0 could not prepare training data: ' + payload[0][1])
    if group.rank == 0:
        return result[0]
    _, path, key, manifest = payload[0]
    hit = _open(Path(path), key, kind)
    if hit is None:
        raise ValueError('Rank 0 created a cache that is not visible or readable by its peers')
    db, datasets = hit
    stack.callback(db.close)
    return manifest, *datasets
