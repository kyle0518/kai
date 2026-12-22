"""Load and score the 84-case KAI development probe."""
from collections import Counter, defaultdict
import json

from .sources import ROOT, digest

READY = ROOT / 'v01'
LABELS = {'ALPHA', 'BRAVO', 'UNKNOWN'}


def cases():
    folder = READY / 'kai_memory'
    info = json.loads((READY / 'manifest.json').read_text())['sets']['kai_memory']
    for filename in ('requests.jsonl', 'grades.jsonl'):
        if digest(folder / filename) != info['hashes'][filename]:
            raise ValueError(f'Invalid file {filename}')
    with (folder / 'requests.jsonl').open() as prompts, (folder / 'grades.jsonl').open() as keys:
        for request, key in zip(prompts, keys, strict=True):
            req, grade = json.loads(request), json.loads(key)
            if req['id'] != grade['id']:
                raise ValueError('Mismatched IDs')
            yield req, grade


def score(answers):
    correct, total, pairs = Counter(), Counter(), defaultdict(list)
    invalid = guesses = 0
    for req, grade in cases():
        uid, kind = req['id'], grade['group']
        answer = answers[uid].strip()
        ok = answer == grade['target']
        total[kind] += 1
        correct[kind] += int(ok)
        invalid += answer not in LABELS
        if kind == 'unknown':
            guesses += answer in ('ALPHA', 'BRAVO')
        else:
            pairs[uid.rsplit(':', 1)[0]].append(ok)
    if len(answers) != 84 or len(pairs) != 36 or any(len(v) != 2 for v in pairs.values()):
        raise ValueError('Expected 36 pairs and 12 unknown cases')
    return dict(correct=sum(correct.values()), total=total.total(),
                by_kind={k: [correct[k], total[k]] for k in total},
                both_correct=[sum(map(all, pairs.values())), len(pairs)],
                unknown_guesses=[guesses, total['unknown']], invalid_format=invalid)
