"""Run the 84-case Kai development probe only when explicitly requested."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from evaluation.smoke import run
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18082)
    parser.add_argument('--output', type=Path, required=True, help='new file under runs/')
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((ROOT.parents[1] / 'runs').resolve()):
        parser.error('save model output under runs/')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    answers = {}
    weights = None
    with args.output.open('x') as f:
        for req, _ in cases():
            turns = req['history'] + [dict(role='user', content=req['turns'][0])]
            response = run(args.port, messages=turns, expected=None, max_tokens=req['max_tokens'])
            response.pop('exact_match')
            if weights is not None and weights != response['weights']:
                raise ValueError('Weights changed during the run')
            weights = response['weights']
            answers[req['id']] = response['answer']
            print(json.dumps(dict(id=req['id'], **response), ensure_ascii=False), file=f, flush=True)
    print(json.dumps(dict(weights=weights, **score(answers)), indent=2))


if __name__ == '__main__':
    main()
