"""Prepare audited, disjoint zh-TW chat splits. Offline stdlib by default; optional Qwen token check."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
import unicodedata

from evaluation.benchmarks.sft import reserved_turns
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
            hits = Counter()
            for gram in self.grams(text):
                hits.update(self.index.get(gram, ()))
            if any(count >= .8 * self.length[s] for s, count in hits.items()):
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


def read_rows(path, limit, seed, source):
    """Hash and stream JSONL. Reservoir sampling bounds memory for large source files."""
    h = hashlib.sha256()
    rng = random.Random(seed)
    sampled = []
    with path.open('rb') as f:
        if path.suffix.lower() == '.json':
            raw = f.read()
            h.update(raw)
            rows = json.loads(raw)
            if not isinstance(rows, list):
                raise ValueError('Expected a JSON array or a .jsonl file')
        else:
            rows = f
        count = 0
        for count, raw in enumerate(rows, 1):
            if rows is f:
                h.update(raw)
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


def collect(paths, limit, seed, license_name, tw=False, length_check=None):
    sources, kept, counts = [], {}, Counter()
    reserved = Holdout()
    families, blocked = Families(), set()
    for index, path in enumerate(paths):
        source = dict(file=path.name, license=license_name)
        sources.append(source)
        for line, raw in read_rows(path, limit, seed, source):
            counts['sampled'] += 1
            try:
                row = json.loads(raw) if isinstance(raw, bytes) else raw
                turns = messages(row)
                label = row.get('family_id')
                if label is not None and (not isinstance(label, str) or not label.strip() or CONTROL.search(label)):
                    raise ValueError('bad_family')
            except (json.JSONDecodeError, UnicodeDecodeError):
                counts['invalid_json'] += 1
                continue
            except ValueError as exc:
                counts[str(exc)] += 1
                continue
            prompts = [key(t['content']) for t in turns if t['role'] == 'user']
            family = digest(['prompt', prompts[0]])
            if label:
                families.link(family, digest(['family', label.strip()]))
            if reserved.overlaps(prompts):
                blocked.add(family)
                counts['held_out'] += 1
                continue
            if length_check and not length_check(turns):
                counts['over_budget'] += 1
                continue
            uid = digest(turns)
            if uid in kept:
                counts['duplicate'] += 1
                continue
            record = dict(id=uid, family_id=family, source=index, row=line, messages=turns)
            # Keep a pointer to the original candidate when importing a reviewed subset.
            if (isinstance(row.get('id'), str) and re.fullmatch('[a-f0-9]{64}', row['id'])
                    and isinstance(row.get('source'), int) and isinstance(row.get('row'), int)):
                record['origin'] = {k: row[k] for k in ('id', 'source', 'row')}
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


def verify(folder):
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
        with path.open(encoding='utf-8') as stream:
            for total, line in enumerate(stream, 1):
                row = json.loads(line)
                turns = messages(row)
                uid = digest(turns)
                prompts = [key(t['content']) for t in turns if t['role'] == 'user']
                if uid in ids or uid != row['id'] or reserved.overlaps(prompts):
                    raise ValueError('Invalid, duplicate or held-out example')
                ids.add(uid)
                current_groups.add(row['family_id'])
                current_starts.add(prompts[0])
        if total != meta['rows'] or not total:
            raise ValueError('Unexpected row count')
        if current_groups & groups or current_starts & starts:
            raise ValueError('Train/validation overlap')
        groups.update(current_groups)
        starts.update(current_starts)
    if len(ids) != manifest['counts']['accepted']:
        raise ValueError('Incorrect accepted count')
    return manifest


def prepare(args):
    out = args.output
    if out.exists():
        raise FileExistsError('Choose a new output directory: ' + str(out))
    paths = args.input or ([args.tw_instruct] if args.tw_instruct else [SEED])
    review = bool(args.tw_instruct or (args.input and not args.reviewed))
    length_check = None
    if args.max_length:
        from . import qwen
        from .sft import encode

        tok = qwen.load_tokenizer(args.tokenizer)
        def length_check(turns):
            return encode(tok, turns).length <= args.max_length

    rows, manifest = collect(paths, args.sample_size, args.seed, args.license or 'Kai synthetic seed',
                             tw=bool(args.tw_instruct), length_check=length_check)
    if args.max_length:
        manifest['token_budget'] = dict(tokenizer=args.tokenizer, max_length=args.max_length,
                                        revision=qwen.revision_for(args.tokenizer),
                                        template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest())
    parts = dict(candidates=rows) if review else split(rows, args.seed, args.validation_fraction)
    manifest.update(schema='kai-chat-sft-v1', review_required=review, files={},
                    validation_fraction=None if review else args.validation_fraction,
                    pipeline_sha256=file_hash(Path(__file__)), script_markers=''.join(sorted(SIMPLIFIED)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / 'prepared'
        stage.mkdir()
        for name, examples in parts.items():
            path = stage / (name + '.jsonl')
            with path.open('w', encoding='utf-8') as dest:
                for row in examples:
                    dest.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
            manifest['files'][name] = dict(rows=len(examples), sha256=file_hash(path),
                                           families=len({row['family_id'] for row in examples}))
        (stage / 'manifest.json').write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        verify(stage)
        stage.rename(out)
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--input', type=Path, nargs='+', help='one or more authorized JSON/JSONL files')
    mode.add_argument('--tw-instruct', type=Path, help='pinned sample_500k.jsonl, candidate review only')
    mode.add_argument('--check', action='store_true', help='verify an existing output')
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--license', help='source and license/permission record for --input')
    p.add_argument('--confirm-rights', action='store_true', help='you may process these files for this use')
    p.add_argument('--accept-cc-by-nc-sa-4.0', dest='accept_tw', action='store_true')
    p.add_argument('--reviewed', action='store_true', help='--input rows were reviewed for safety and quality')
    p.add_argument('--sample-size', type=int, help='sample this many raw rows per file before filtering')
    p.add_argument('--max-length', type=int, help='optional Qwen prompt + target token filter')
    p.add_argument('--tokenizer', default='Qwen/Qwen3.5-2B', help='local path or pinned official tokenizer')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--validation-fraction', type=float, default=.1, help='fraction of independent families')
    args = p.parse_args(argv)
    if not 0 < args.validation_fraction < 1:
        p.error('--validation-fraction must be between 0 and 1')
    if args.sample_size is not None and args.sample_size < 1:
        p.error('--sample-size must be positive')
    if args.max_length is not None and args.max_length < 2:
        p.error('--max-length must be at least two')
    if args.input and (not args.confirm_rights or not (args.license or '').strip()):
        p.error('--input requires --license and --confirm-rights')
    if args.tw_instruct and not (args.accept_tw and args.confirm_rights and args.sample_size):
        p.error('--tw-instruct requires --sample-size, --confirm-rights and --accept-cc-by-nc-sa-4.0')
    if (args.reviewed or args.license) and not args.input:
        p.error('--reviewed and --license apply only to --input')
    manifest = verify(args.output) if args.check else prepare(args)
    print(json.dumps(dict(counts=manifest['counts'], files=manifest['files']), ensure_ascii=False))
    if manifest['review_required']:
        print('Review candidates.jsonl before preparing training splits. No train files written.')


if __name__ == '__main__':
    main()
