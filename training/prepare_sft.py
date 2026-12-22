"""Prepare audited, disjoint zh-TW chat splits. Offline stdlib by default; optional Qwen token check."""
import argparse
from collections import Counter, defaultdict
from functools import partial
import hashlib
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
import unicodedata

from evaluation.benchmarks.sft import reserved_turns
from . import prep_workers, prepared_output
from .data_progress import DataProgress, add_progress_option
from .data_preview import add_preview_option, show_split_preview
from .zh_tw import HAN, SIMPLIFIED

SEED = Path(__file__).with_name('sft_seed.json')
DEFAULT_OUTPUT = SEED.parents[1] / 'data/sft-v1'
TW = dict(source='lianghsun/tw-instruct-500k',
          revision='6ccf638af64dc78fb840c970f2ea9509948f1378',
          sha256='7f1150677a3556b72d3e47df8f72b3d5244945a3c8bafee4344ba3f05f316a99',
          license='CC-BY-NC-SA-4.0')
CONTROL = re.compile(r'<\||\|>|</?think>|\ufffd|[\x00-\x08\x0b-\x1f\ud800-\udfff]', re.I)
PRIVATE = re.compile(r'[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}|(?<!\d)(?:09|\+886[- ]?9)\d{2}[- ]?\d{3}[- ]?\d{3}(?!\d)'
                     r'|\b(?:sk-|gh[pousr]_|github_pat_|hf_)[a-zA-Z0-9_-]{16,}|BEGIN [^\n]*PRIVATE KEY')
ALIASES = {'human': 'user', 'gpt': 'assistant'}


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(raw.encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def key(text):
    # Compare width, whitespace and punctuation variants without rewriting the stored example.
    text = unicodedata.normalize('NFKC', text).casefold()
    return re.sub(r'[\s，。！？、；：,.!?;:「」『』"“”]+', '', text) or text


class Holdout:
    """Fast normalized match plus long, copied prompt fragments (4-gram containment)."""
    def __init__(self):
        self.prompts = {key(s) for s in reserved_turns()}
        self.sha256 = digest(sorted(self.prompts))
        self.index = defaultdict(list)
        self.length = {}
        for text in self.prompts:
            grams = self.grams(text)
            if len(grams) >= 16:
                self.length[text] = len(grams)
                for gram in grams:
                    self.index[gram].append(text)

    @staticmethod
    def grams(text):
        return {text[i:i+4] for i in range(len(text)-3)}

    def overlaps(self, prompts):
        for text in prompts:
            if text in self.prompts:
                return True
            hits, seen = Counter(), set()
            for i in range(len(text) - 3):
                gram = text[i:i + 4]
                matches = self.index.get(gram)
                if not matches or gram in seen:
                    continue
                seen.add(gram)
                for prompt in matches:
                    hits[prompt] += 1
                    if hits[prompt] >= .8 * self.length[prompt]:
                        return True
        return False


def messages(row):
    if not isinstance(row, dict):
        raise ValueError('bad_schema')
    if 'messages' in row:
        turns = row['messages']
    elif 'conversations' in row:
        turns = row['conversations']
    elif 'instruction' in row and 'output' in row:
        text, extra = row['instruction'], row.get('input') or ''
        if not isinstance(text, str) or not isinstance(extra, str):
            raise ValueError('bad_content')
        turns = [dict(role='user', content=text + ('\n' + extra if extra else '')),
                 dict(role='assistant', content=row['output'])]
    else:
        raise ValueError('bad_schema')
    if not isinstance(turns, list) or not turns:
        raise ValueError('bad_schema')
    result = []
    expected = 'user'
    for i, turn in enumerate(turns):
        if not isinstance(turn, dict):
            raise ValueError('bad_schema')
        role = turn.get('role', turn.get('from'))
        role = ALIASES.get(role, role) if isinstance(role, str) else None
        if role == 'system' and i == 0:
            pass
        elif role == expected:
            expected = 'assistant' if role == 'user' else 'user'
        else:
            raise ValueError('bad_roles')
        content = turn.get('content', turn.get('value'))
        if not isinstance(content, str) or not content.strip():
            raise ValueError('bad_content')
        content = unicodedata.normalize('NFC', content.replace('\r\n', '\n').replace('\r', '\n')).strip()
        if CONTROL.search(content):
            raise ValueError('control_token')
        if PRIVATE.search(content):
            raise ValueError('possible_private_data')
        if role == 'assistant' and not SIMPLIFIED.isdisjoint(content):
            raise ValueError('simplified_answer')
        result.append(dict(role=role, content=content))
    if result[-1]['role'] != 'assistant':
        raise ValueError('bad_roles')
    if not any(HAN.search(t['content']) for t in result if t['role'] == 'assistant'):
        raise ValueError('no_han_answer')
    return result


def read_rows(path, limit, seed, source, *, progress=False, label='Read input'):
    """Hash and stream JSONL. Reservoir sampling bounds memory for large source files."""
    h = hashlib.sha256()
    rng = random.Random(seed)
    sampled = []
    with (path.open('rb') as f,
          DataProgress(label, path.stat().st_size if progress else None,
                       unit='bytes', enabled=progress) as reading):
        if path.suffix.lower() == '.json':
            raw = f.read()
            h.update(raw)
            rows = json.loads(raw)
            if not isinstance(rows, list):
                raise ValueError('Expected a JSON array or a .jsonl file')
            reading.advance(len(raw))
        else:
            rows = f
        count = 0
        for count, raw in enumerate(rows, 1):
            if rows is f:
                h.update(raw)
                reading.advance(len(raw))
            if not limit:
                yield count, raw
            elif count <= limit:
                sampled.append((count, raw))
            else:
                pos = rng.randrange(count)
                if pos < limit:
                    sampled[pos] = count, raw
    source.update(rows=count, sha256=h.hexdigest())
    yield from sorted(sampled)


class Families:
    """Union related scenarios, including chains via shared first prompts and family IDs."""
    def __init__(self):
        self.parent = {}

    def root(self, k):
        self.parent.setdefault(k, k)
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def link(self, a, b):
        x, y = sorted((self.root(a), self.root(b)))
        self.parent[y] = x


def raw_size(item):
    raw = item[1]
    return len(raw) if isinstance(raw, bytes) else 1024


def screen_dialogue(reserved, item):
    line, raw = item
    try:
        row = json.loads(raw) if isinstance(raw, bytes) else raw
        turns = messages(row)
        label = row.get('family_id')
        if label is not None and (not isinstance(label, str) or not label.strip() or CONTROL.search(label)):
            raise ValueError('bad_family')
    except (json.JSONDecodeError, UnicodeDecodeError):
        return line, 'invalid_json', None
    except ValueError as exc:
        return line, str(exc), None
    prompts = [key(t['content']) for t in turns if t['role'] == 'user']
    origin = None
    if (isinstance(row.get('id'), str) and re.fullmatch('[a-f0-9]{64}', row['id'])
            and isinstance(row.get('source'), int) and isinstance(row.get('row'), int)):
        origin = {k: row[k] for k in ('id', 'source', 'row')}
    return line, None, (turns, label, digest(['prompt', prompts[0]]),
                        reserved.overlaps(prompts), digest(turns), origin)


def checked_lengths(results, length_batch):
    if length_batch is None:
        for line, reason, result in results:
            yield line, reason, result, True
        return
    def size(item):
        return sum(len(t['content']) for t in item[2][0]) if item[2] else 0
    for batch in prep_workers.chunked(results, size, max_rows=64):
        candidates = [r[0] for _, reason, r in batch if not reason and not r[3]]
        lengths = iter(length_batch(candidates)) if candidates else iter(())
        for line, reason, result in batch:
            valid = next(lengths) if not reason and not result[3] else True
            yield line, reason, result, valid


def collect(paths, limit, seed, *, tw=False, length_check=None, jobs=None, length_batch=None,
            progress=False):
    sources, kept, counts = [], {}, Counter()
    reserved = Holdout()
    families, blocked = Families(), set()
    for index, path in enumerate(paths):
        source = dict(file=path.name)
        sources.append(source)
        workers = prep_workers.select(jobs, min(path.stat().st_size, limit * 1024) if limit else path.stat().st_size)
        work = partial(screen_dialogue, reserved)
        raw = read_rows(path, limit, seed, source, progress=progress,
                        label=f'Data | Reading input {index + 1}/{len(paths)}')
        results = prep_workers.ordered(work, raw, workers, size_of=raw_size)
        for line, reason, result, valid_length in checked_lengths(results, length_batch):
            counts['sampled'] += 1
            if reason:
                counts[reason] += 1
                continue
            turns, label, family, is_blocked, uid, origin = result
            if label:
                families.link(family, digest(['family', label.strip()]))
            if is_blocked:
                blocked.add(family)
                counts['held_out'] += 1
                continue
            if not valid_length or (length_check and not length_check(turns)):
                counts['over_budget'] += 1
                continue
            if uid in kept:
                counts['duplicate'] += 1
                continue
            record = dict(id=uid, family_id=family, source=index, row=line, messages=turns)
            if origin is not None:
                record['origin'] = origin
            kept[uid] = record
        if tw and source['sha256'] != TW['sha256']:
            raise ValueError('Unexpected tw-instruct file; verify the version and SHA-256')
        if source['sha256'] == TW['sha256']:
            if not tw:
                raise ValueError('Use --tw-instruct with --accept-cc-by-nc-sa-4.0 for this source')
            source.update(TW)
    blocked = {families.root(family) for family in blocked}
    rows = []
    for row in kept.values():
        row['family_id'] = families.root(row['family_id'])
        if row['family_id'] in blocked:
            counts['held_out_family'] += 1
        else:
            rows.append(row)
    if not rows:
        raise ValueError('No usable dialogs: ' + str(dict(counts)))
    rows.sort(key=lambda r: digest([seed, r['id']]))
    return rows, dict(sources=sources, counts=dict(counts, accepted=len(rows)),
                      seed=seed, sample_size=limit, held_out_sha256=reserved.sha256)


def split(rows, seed, fraction):
    groups = sorted({r['family_id'] for r in rows}, key=lambda g: digest([seed, g]))
    if len(groups) < 2:
        raise ValueError('Need at least two independent families for train and validation')
    n = max(1, min(len(groups)-1, round(fraction * len(groups))))
    validation = set(groups[:n])
    result = dict(train=[], validation=[])
    for row in rows:
        result['validation' if row['family_id'] in validation else 'train'].append(row)
    return result


def verify_dialogue(reserved, line):
    row = json.loads(line)
    turns = messages(row)
    uid = digest(turns)
    prompts = [key(t['content']) for t in turns if t['role'] == 'user']
    if uid != row['id'] or reserved.overlaps(prompts):
        raise ValueError('Invalid, duplicate or held-out example')
    return uid, row['family_id'], prompts[0]


def verify(folder, *, jobs=None, progress=False):
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    reserved = Holdout()
    if reserved.sha256 != manifest['held_out_sha256']:
        raise ValueError('Held-out prompts changed; rebuild data')
    names = ['candidates'] if manifest['review_required'] else ['train', 'validation']
    ids, groups, starts = set(), set(), set()
    for name in names:
        path = folder / (name + '.jsonl')
        meta = manifest['files'][name]
        if file_hash(path) != meta['sha256']:
            raise ValueError('Checksum mismatch: ' + name)
        current_groups, current_starts = set(), set()
        total = 0
        with (path.open(encoding='utf-8') as stream,
              DataProgress(f'Data | Verifying {name}', meta['rows'], enabled=progress) as meter):
            work = partial(verify_dialogue, reserved)
            results = prep_workers.ordered(work, stream, prep_workers.select(jobs, path.stat().st_size),
                                           size_of=len)
            for total, (uid, group, first) in enumerate(meter.steps(results), 1):
                if uid in ids:
                    raise ValueError('Invalid, duplicate or held-out example')
                ids.add(uid)
                current_groups.add(group)
                current_starts.add(first)
        if total != meta['rows'] or not total:
            raise ValueError('Unexpected row count')
        if current_groups & groups or current_starts & starts:
            raise ValueError('Train/validation overlap')
        groups.update(current_groups)
        starts.update(current_starts)
    if len(ids) != manifest['counts']['accepted']:
        raise ValueError('Incorrect accepted count')
    return manifest


def prepare(args, *, progress=False):
    out = args.output
    overwrite = getattr(args, 'overwrite', False)
    schema = 'kai-chat-sft-v1'
    files = {'manifest.json', 'train.jsonl', 'validation.jsonl', 'candidates.jsonl'}
    paths = args.input or ([args.tw_instruct] if args.tw_instruct else [SEED])
    protected = [*paths]
    if args.max_length and Path(args.tokenizer).is_dir():
        protected.append(args.tokenizer)
    prepared_output.check_inputs(out, protected, directory=True)
    prepared_output.check_split(out, overwrite, schema, files, {})
    review = bool(args.tw_instruct or (args.input and not args.reviewed))
    length_batch = None
    if args.max_length:
        from . import data_cache, qwen
        from .train import chat_parts

        data_cache.fast_threads()
        tok = qwen.load_tokenizer(args.tokenizer)

        def length_batch(dialogues):
            encoded = data_cache.ids(tok, [text for turns in dialogues for text in chat_parts(tok, turns)])
            for prompt, answer in zip(encoded[::2], encoded[1::2], strict=True):
                if not prompt or not answer:
                    raise ValueError('Empty prompt or answer tokens')
                yield len(prompt) + len(answer) + 1 <= args.max_length

    rows, manifest = collect(paths, args.sample_size, args.seed,
                             tw=bool(args.tw_instruct), length_batch=length_batch,
                             jobs=getattr(args, 'jobs', None), progress=progress)
    if args.max_length:
        manifest['token_budget'] = dict(tokenizer=args.tokenizer, max_length=args.max_length,
                                        revision=qwen.revision_for(args.tokenizer),
                                        template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest())
    parts = dict(candidates=rows) if review else split(rows, args.seed, args.validation_fraction)
    manifest.update(schema=schema, review_required=review, files={},
                    validation_fraction=None if review else args.validation_fraction,
                    pipeline_sha256=file_hash(Path(__file__)), script_markers=''.join(sorted(SIMPLIFIED)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / 'prepared'
        stage.mkdir()
        for name, examples in parts.items():
            path = stage / (name + '.jsonl')
            with (path.open('w', encoding='utf-8') as dest,
                  DataProgress(f'Data | Writing {name}', len(examples), enabled=progress) as meter):
                for row in meter.steps(examples):
                    dest.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
            manifest['files'][name] = dict(rows=len(examples), sha256=file_hash(path),
                                           families=len({row['family_id'] for row in examples}))
        (stage / 'manifest.json').write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        verify(stage, jobs=getattr(args, 'jobs', None), progress=progress)
        prepared_output.publish_split(stage, out, overwrite, schema, files, {})
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--input', type=Path, nargs='+', help='one or more authorized JSON/JSONL files')
    mode.add_argument('--tw-instruct', type=Path, help='pinned sample_500k.jsonl, candidate review only')
    mode.add_argument('--check', action='store_true', help='verify an existing output')
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--overwrite', action='store_true', help='replace an existing KAI dialogue split')
    p.add_argument('--accept-cc-by-nc-sa-4.0', dest='accept_tw', action='store_true')
    p.add_argument('--reviewed', action='store_true', help='--input rows were reviewed for safety and quality')
    p.add_argument('--sample-size', type=int, help='sample this many raw rows per file before filtering')
    p.add_argument('--max-length', type=int, help='optional Qwen prompt + target token filter')
    p.add_argument('--tokenizer', default='Qwen/Qwen3.5-2B', help='local path or pinned official tokenizer')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--validation-fraction', type=float, default=.1, help='fraction of independent families')
    prep_workers.job_count(p)
    add_progress_option(p)
    add_preview_option(p, what='show split sizes and the first N samples in each split')
    args = p.parse_args(argv)
    prep_workers.check_jobs(p, args.jobs)
    if args.overwrite and args.check:
        p.error('--overwrite is for rebuilding, not --check')
    if not 0 < args.validation_fraction < 1:
        p.error('--validation-fraction must be between 0 and 1')
    if args.sample_size is not None and args.sample_size < 1:
        p.error('--sample-size must be positive')
    if args.max_length is not None and args.max_length < 2:
        p.error('--max-length must be at least two')
    if args.tw_instruct and not (args.accept_tw and args.sample_size):
        p.error('--tw-instruct requires --sample-size and --accept-cc-by-nc-sa-4.0')
    if args.reviewed and not args.input:
        p.error('--reviewed applies only to --input')
    try:
        manifest = (verify(args.output, jobs=args.jobs, progress=not args.no_progress) if args.check else
                    prepare(args, progress=not args.no_progress))
    except OSError as exc:
        p.error(str(exc))
    print(json.dumps(dict(counts=manifest['counts'], files=manifest['files']), ensure_ascii=False))
    if manifest['review_required']:
        print('Review candidates.jsonl before preparing training splits. No train files written.')
    show_split_preview(args.output, manifest, args.preview)


if __name__ == '__main__':
    main()
