"""Inspect filtering results and prepared splits without changing their artifacts."""
import argparse
from itertools import islice
import json
import sys


def preview_count(text):
    try:
        count = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError('expected a number from 1 to 10') from error
    if not 1 <= count <= 10:
        raise argparse.ArgumentTypeError('expected a number from 1 to 10')
    return count


def add_preview_option(parser, *, what):
    parser.add_argument('--preview', nargs='?', metavar='N', const=2, default=0, type=preview_count,
                        help=f'{what} (2 with bare --preview; max 10)')


def excerpt(text, limit):
    cut = text[:limit]
    escaped = ''.join(ch if ch == '\n' or ch.isprintable() else ascii(ch)[1:-1] for ch in cut)
    return escaped + ('…' if len(text) > limit else '')


def block(label, content, limit, stream):
    text = excerpt(content, limit).replace('\n', '\n    ')
    print(f'  {label}:\n    {text}', file=stream)


CLEAN_REASONS = {
    'blank': 'blank',
    'template_rule': 'boilerplate',
    'numeric': 'numeric-only',
    'url_or_contact': 'link/contact',
    'control_token': 'control token',
    'possible_private_data': 'possible private data',
    'insufficient_han': 'too few Han characters',
    'low_han_ratio': 'low Han ratio',
    'simplified_text': 'Simplified Chinese',
    'duplicate_paragraph': 'duplicate',
}
SPLITS = (
    ('train', 'Training samples'),
    ('validation', 'Validation samples (held out)'),
    ('candidates', 'Review candidates (not ready for training)'),
)


def inline(value, limit=120):
    return excerpt(str(value), limit).replace('\n', r'\n')


def rows(path, count):
    with path.open(encoding='utf-8') as stream:
        yield from (json.loads(raw) for raw in islice(stream, count))


def show_clean_preview(path, count, *, stats=()):
    if not count:
        return
    sys.stdout.flush()
    stream = sys.stderr
    print(f'\nClean preview | {inline(path.name)}', file=stream)
    shown = 0
    for shown, row in enumerate(rows(path, count), 1):
        print(f'\n  [{shown}] Source: {inline(row["source"])}', file=stream)
        if shown <= len(stats):
            reasons = stats[shown - 1]
            kept, total = row['paragraphs'], sum(reasons.values())
            print(f'  {total} input lines → {kept} kept, {total - kept} removed', file=stream)
            removed = sorted(((k, n) for k, n in reasons.items() if k != 'accepted' and n),
                             key=lambda item: (-item[1], item[0]))
            if removed:
                detail = ', '.join(f'{CLEAN_REASONS.get(key, key)}: {n}' for key, n in removed)
                print('  Removed by rule: ' + detail, file=stream)
        else:
            print(f'  Saved: {row["paragraphs"]} paragraphs, {row["chars"]} characters', file=stream)
        print('  Kept paragraphs:', file=stream)
        for index, paragraph in enumerate(row['text'].split('\n', 2)[:2], 1):
            print(f'    {index}. {excerpt(paragraph, 140)}', file=stream)
        if row['paragraphs'] > 2:
            print(f'    … {row["paragraphs"] - 2} more', file=stream)
    if not shown:
        print('  No documents passed cleaning.', file=stream)


def show_prepared_sample(row, stream):
    if 'messages' in row:
        turns = row['messages']
        first = turns if len(turns) <= 4 else turns[:2]
        for turn in first:
            block(turn['role'], turn['content'], 160, stream)
        if len(turns) > 4:
            print(f'  … {len(turns) - 4} turns omitted …', file=stream)
            for turn in turns[-2:]:
                block(turn['role'], turn['content'], 160, stream)
    elif 'prompt' in row:
        block('Prompt', row['prompt'], 240, stream)
        block('Expected answer', row['answer'], 120, stream)
    else:
        text = row['text']
        teaser = excerpt(text, 110).replace('\n', ' ')
        print(f'      Prepared document: {len(text)} characters | {teaser}', file=stream)


def show_split_preview(folder, manifest, count):
    if not count:
        return
    sys.stdout.flush()
    stream = sys.stderr
    sources = manifest.get('sources', [])
    print('\nPrepare preview | split assignments', file=stream)
    total_rows = sum(part['rows'] for part in manifest['files'].values())
    for name, label in SPLITS:
        info = manifest['files'].get(name)
        if info is None:
            continue
        path = folder / f'{name}.jsonl'
        size = info['rows']
        share = f' ({size / total_rows:.1%})' if total_rows and name != 'candidates' else ''
        print(f'\n{label} | {path.name}: {size} rows{share}, showing first {min(count, size)}', file=stream)
        for number, row in enumerate(rows(path, count), 1):
            index = row.get('source', '?')
            source = (sources[index].get('file', index) if isinstance(index, int) and 0 <= index < len(sources)
                      else index)
            print(f'  [{number}] Input: {inline(source)}:{row.get("row", "?")} · '
                  f'family {inline(row["family_id"], 12)}', file=stream)
            show_prepared_sample(row, stream)
