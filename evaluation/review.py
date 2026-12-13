"""Join local outputs with references for review, never with model inputs."""
import argparse
import json
from pathlib import Path

from .benchmarks.sources import ROOT, digest


def review_queue(folder):
    config = json.loads((folder / 'config.json').read_text())
    ready = ROOT / 'v01'
    if digest(ready / 'manifest.json') != config['manifest']:
        raise ValueError('Prepared data changed since this run')
    for name in config['sets']:
        results = {}
        for path in (folder / name).glob('*.json'):
            record = json.loads(path.read_text())
            if record.get('review'):
                results[record['id']] = record
        if not results:
            continue
        with (ready / name / 'requests.jsonl').open() as q, (ready / name / 'grades.jsonl').open() as g:
            for question, grade in zip(map(json.loads, q), map(json.loads, g), strict=True):
                uid = question['id']
                if uid in results:
                    if uid != grade['id']:
                        raise ValueError(uid)
                    yield dict(id=uid, turns=question['turns'], answers=results[uid]['answers'],
                               grading=grade, correct=None)
                    del results[uid]
        if results:
            raise ValueError('Missing references for saved results')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    with (args.folder / 'review.jsonl').open('x') as f:
        for row in review_queue(args.folder):
            print(json.dumps(row, ensure_ascii=False), file=f)


if __name__ == '__main__':
    main()
