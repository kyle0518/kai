"""Join local outputs with references for review, never with model inputs."""
import argparse
import json
from pathlib import Path

from .benchmarks.chat import DIMENSIONS
from .benchmarks.focus import LABELS, validate_labels
from .profiles import catalog
from .report import load_reviews, report
from .runner import rows


def review_queue(folder):
    config = json.loads((folder / 'config.json').read_text())
    _, checksum = catalog(config.get('suite', 'legacy'))
    if checksum != config['manifest']:
        raise ValueError('Prepared data changed since this run')
    for name in config['sets']:
        results = {}
        for path in (folder / name).glob('*.json'):
            record = json.loads(path.read_text())
            if record.get('review'):
                results[record['id']] = record
        if not results:
            continue
        for question, grade in rows(name, full=True, suite=config.get('suite', 'legacy')):
            uid = question['id']
            if uid in results:
                record = results.pop(uid)
                fields = dict(correct=None)
                if name == 'kai_chat':
                    fields = dict(scores=dict.fromkeys(DIMENSIONS), note='', style=config.get('chat_style'),
                                  stops=[call['stop'] for call in record['calls']])
                    if config['suite'] == 'focus' and grade['group'] in LABELS:
                        fields['labels'] = [None] * len(question['turns'])
                yield dict(id=uid, turns=question['turns'], answers=record['answers'],
                           grading=grade, **fields)
        if results:
            raise ValueError('Missing references for saved results')


def interactive(folder):
    """Review complete dialogues locally. Resume from the last saved score."""
    queue = list(review_queue(folder))
    if not queue or any('scores' not in row for row in queue):
        raise ValueError('Interactive review requires completed KAI Chat cases')
    existing = load_reviews(folder)
    for row in queue:
        saved = existing.pop(row['id'], None)
        if saved:
            if any(row[k] != saved[k] for k in ('turns', 'answers', 'grading', 'style')):
                raise ValueError('Review does not match ' + row['id'])
            row.update(scores=saved['scores'], note=saved.get('note', ''))
            if 'labels' in row:
                row['labels'] = saved['labels']
                validate_labels(row['grading']['group'], row['labels'])
    if existing:
        raise ValueError('Unmatched review IDs')
    path = folder / 'review.jsonl'
    print('聊天提示　' + (queue[0]['style'] or '無額外系統提示'))
    print('每項 0、1、2 分。0 為明顯失敗，1 為部分達成，2 為達成。')
    for row in queue:
        if None not in row['scores'].values() and None not in row.get('labels', []):
            continue
        print(f"\n{row['id']}　{row['grading']['group']}")
        for i, (turn, answer) in enumerate(zip(row['turns'], row['answers'], strict=True)):
            print(f"使用者　{turn}\n模型　{answer}")
            if row['stops'][i] == 'limit':
                print('（達輸出上限）')
        print('觀察重點　' + row['grading']['target'])
        while True:
            value = input('依序輸入自然度、連貫性、需求達成三個數字，q 離開 > ').strip()
            if value == 'q':
                return
            if len(value) == 3 and set(value) <= set('012'):
                break
        row['scores'] = dict(zip(DIMENSIONS, map(int, value)))
        if 'labels' in row:
            group = row['grading']['group']
            choices = dict(enumerate(LABELS[group], 1))
            print('　'.join(f'{k} {v}' for k, v in choices.items()))
            while True:
                value = input('依序輸入三輪的狀態代號，q 離開 > ').strip()
                if value == 'q':
                    return
                if len(value) != 3 or not set(value) <= set(map(str, choices)):
                    continue
                labels = [choices[int(c)] for c in value]
                try:
                    validate_labels(group, labels)
                except ValueError:
                    print('先入戲才能判為出戲。')
                    continue
                row['labels'] = labels
                break
        row['note'] = input('簡短理由（可留空）> ').strip()
        tmp = path.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in queue))
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--interactive', action='store_true', help='score KAI Chat locally and resume saved progress')
    args = parser.parse_args()
    if args.interactive:
        interactive(args.folder)
        report(args.folder)
        return
    with (args.folder / 'review.jsonl').open('x') as f:
        for row in review_queue(args.folder):
            print(json.dumps(row, ensure_ascii=False), file=f)


if __name__ == '__main__':
    main()
