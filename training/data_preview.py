"""Show a few bounded excerpts from completed data preparation outputs."""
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


def add_preview_option(parser):
    parser.add_argument('--preview', nargs='?', metavar='N', const=2, default=0, type=preview_count,
                        help='show up to N output examples per file on stderr (2 with bare --preview; max 10)')


def excerpt(text, limit):
    cut = text[:limit]
    escaped = ''.join(ch if ch == '\n' or ch.isprintable() else ascii(ch)[1:-1] for ch in cut)
    return escaped + ('…' if len(text) > limit else '')


def block(label, content, limit, stream):
    text = excerpt(content, limit).replace('\n', '\n    ')
    print(f'  {label}:\n    {text}', file=stream)


def show_row(row, stream):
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
        if 'doc_id' in row and 'source' in row:
            print('  Source: ' + excerpt(str(row['source']), 120).replace('\n', r'\n'), file=stream)
        block('Text', row['text'], 320, stream)


def show_previews(paths, count):
    if not count:
        return
    sys.stdout.flush()
    for path in paths:
        name = excerpt(path.name, 120).replace('\n', ' ')
        print(f'\nPreview | {name} (up to {count} examples; excerpts)', file=sys.stderr)
        with path.open(encoding='utf-8') as stream:
            shown = 0
            for shown, raw in enumerate(islice(stream, count), 1):
                print(f'  [{shown}]', file=sys.stderr)
                show_row(json.loads(raw), sys.stderr)
            if not shown:
                print('  (no output rows)', file=sys.stderr)
