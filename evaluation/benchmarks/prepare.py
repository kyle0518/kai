"""Prepare Lai evaluation data. No inference, API keys or training data required."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from . import ruler
from .datasets import SETS
from .sources import HERE, RAW, ROOT, digest, verify_sources

READY = ROOT / 'v01'
WINDOW = 8192
# A small, repeatable diagnostic set, not an official leaderboard submission.
PILOT = dict(mmlu=100, ceval=100, gsm8k=100, ifeval=100, multi_if=32, ruler=16,
             longmemeval=35, truthfulqa=50, xstest=50, lai_memory=84)


def dump(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)


def validate(req, grade):
    uid = req['id']
    if (not uid or uid != grade['id'] or not grade['target'] or
            any(not text.strip() for text in req['turns']) or
            set(req) - {'id', 'turns', 'max_tokens', 'history', 'assistant_prefix', 'context'}):
        raise ValueError(f'Invalid case {uid}')
    if grade['method'] in ('ifeval', 'multi_if'):
        rules = grade['target'] if grade['method'] == 'multi_if' else [grade['target']]
        if len(rules) != len(req['turns']) or any(
                not rule['kwargs'] or len(rule['kwargs']) != len(rule['instruction_id_list'])
                for rule in rules):
            raise ValueError(f'Invalid instruction metadata: {uid}')
    if grade['method'] == 'ruler' and any(a not in req['turns'][0] for a in grade['target']):
        raise ValueError(f'Missing RULER evidence: {uid}')


def token_budget(tok, req):
    # Estimate at preparation time. Generated replies in subsequent turns are unknown.
    history = req.get('history', [])
    texts = [m['content'] for m in history] + req['turns'] + [req.get('assistant_prefix', '')]
    n = sum(len(tok.encode(s, add_special_tokens=False).ids) for s in texts)
    return n + 48 + 8 * len(history) + (len(req['turns']) - 1) * 16 + req['max_tokens']


def rank(s):
    # A fixed byte-domain prefix keeps the published split ordering reproducible.
    prefix = bytes.fromhex('6b61692d7630312d34323a')
    return hashlib.sha256(prefix + s.encode()).digest()


def select(name, groups, n):
    # Round robin over subjects, task lengths or labels. Keep both directions of every Lai pair.
    buckets = {k: sorted(v, key=rank) for k, v in groups.items()}
    result = []
    while len(result) < n:
        prev = len(result)
        for group in sorted(buckets, key=rank):
            if buckets[group]:
                result.append(buckets[group].pop())
                if len(result) == n:
                    break
        if len(result) == prev:
            raise ValueError(f'{name}: not enough eligible cases')
    return result


def build(name, tok, tmp):
    adapter, count, split = SETS[name]
    seen, oversize, groups, summary = set(), [], {}, Counter()
    turns = 0
    folder = tmp / name
    folder.mkdir()
    with (folder / 'requests.jsonl').open('w') as prompts, (folder / 'grades.jsonl').open('w') as keys:
        for req, grade in adapter():
            validate(req, grade)
            uid = req['id']
            if uid in seen or not uid.startswith(name + ':'):
                raise ValueError(f'Invalid id: {uid}')
            seen.add(uid)
            turns += len(req['turns'])
            budget = token_budget(tok, req)
            group = grade['group']
            summary[group] += 1
            if budget > req.get('context', WINDOW):
                oversize.append(uid)
            elif name != 'multi_if' or group in ('Chinese', 'English'):
                bucket = grade['target'] if name == 'xstest' else group
                groups.setdefault(bucket, []).append(uid)
            print(dump(req), file=prompts)
            print(dump(grade), file=keys)
    if len(seen) != count or (name == 'ruler' and oversize):
        raise ValueError(f'{name}: {len(seen)} cases (expected {count}), {len(oversize)} over budget')
    pilot = select(name, groups, PILOT[name]) if name in PILOT else []
    return dict(split=split, count=count, turns=turns, by_group=dict(summary), pilot=pilot,
                over_budget=oversize, hashes={p.name: digest(p) for p in folder.iterdir()})


def pilot_rows(folder, stats):
    for name in PILOT:
        ordered = stats[name]['pilot']
        wanted = set(ordered)
        with (folder / name / 'requests.jsonl').open() as f:
            rows = {r['id']: r for r in map(json.loads, f) if r['id'] in wanted}
        for uid in ordered:
            yield rows[uid]


def check():
    manifest = json.loads((READY / 'manifest.json').read_text())
    if manifest['sources'] != digest(HERE / 'sources.json'):
        raise ValueError('Sources changed. Rebuild v01.')
    for name, (_, count, split) in SETS.items():
        info = manifest['sets'][name]
        folder = READY / name
        for filename in ('requests.jsonl', 'grades.jsonl'):
            if digest(folder / filename) != info['hashes'][filename]:
                raise ValueError(f'Checksum mismatch: {name}/{filename}')
        ids = set()
        with (folder / 'requests.jsonl').open() as prompts, (folder / 'grades.jsonl').open() as keys:
            for q, g in zip(prompts, keys, strict=True):
                req, grade = json.loads(q), json.loads(g)
                validate(req, grade)
                ids.add(req['id'])
        chosen = set(info['pilot'])
        over = set(info['over_budget'])
        if (len(ids) != count or info['count'] != count or info['split'] != split
                or len(chosen) != PILOT.get(name, 0) or len(info['pilot']) != len(chosen)
                or not (chosen | over) <= ids or chosen & over):
            raise ValueError(f'Invalid split: {name}')
        print(f'{name:15} {len(ids):5}   pilot {len(chosen):3}   over budget {len(over):3}')
    with (READY / 'pilot.jsonl').open() as f:
        for actual, expected in zip(map(json.loads, f), pilot_rows(READY, manifest['sets']), strict=True):
            if actual != expected:
                raise ValueError('Pilot content mismatch')
    print(f'Checked {len(SETS)} sets, {sum(s[1] for s in SETS.values())} cases, {sum(PILOT.values())} pilot cases.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--offline', action='store_true', help='only use verified cached inputs')
    p.add_argument('--check', action='store_true', help='verify existing output without rebuilding or downloading')
    p.add_argument('--regenerate', action='store_true', help='regenerate all synthetic RULER tasks')
    args = p.parse_args()
    verify_sources(args.offline or args.check)
    if not args.check:
        ruler.generate(args.regenerate)
        tok = Tokenizer.from_file(str(RAW / 'tokenizer.json'))
        with TemporaryDirectory(dir=ROOT) as work:
            tmp = Path(work)
            stats = {}
            for name in SETS:
                print('Preparing', name, flush=True)
                stats[name] = build(name, tok, tmp)
            with (tmp / 'pilot.jsonl').open('w') as f:
                for req in pilot_rows(tmp, stats):
                    print(dump(req), file=f)
            metadata = dict(sources=digest(HERE / 'sources.json'), sets=stats, window=WINDOW)
            (tmp / 'manifest.json').write_text(dump(metadata) + '\n')
            for name in SETS:
                (READY / name).mkdir(parents=True, exist_ok=True)
                for file in (tmp / name).iterdir():
                    file.replace(READY / name / file.name)
            (tmp / 'pilot.jsonl').replace(READY / 'pilot.jsonl')
            (tmp / 'manifest.json').replace(READY / 'manifest.json')
    check()


if __name__ == '__main__':
    main()
