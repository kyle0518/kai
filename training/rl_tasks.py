"""Generate or audit offline zh-TW tasks about updates, distractions and undo."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
import re

from . import prepared_output, rl_rewards

PLACES = ('圖書館', '學生活動中心', '美術館', '社區大樓', '文化中心', '公園', '運動中心', '展覽館')
EVENTS = ('讀書會', '二手市集', '桌遊社', '攝影展', '成果發表會', '志工隊', '合唱團', '手作課')
CODES = tuple('松竹梅蘭菊荷桐櫻楓桃杏杉')
RULE = ('只更新本場代號。撤回只取消本場最近一次仍有效的更改，不影響初始值。'
        '只回覆一個 JSON 物件，唯一欄位「代號」的值為最後生效的單字。')
UNDO = '撤回上次更改'
HEADER = re.compile(r'(.+?)的(.+?)，本場初始代號是「(.)」。')
CHANGE = re.compile(r'(本場|隔壁場)改為「(.)」')


def _patterns():
    """Keep the operation sequence together across different labels and settings."""
    for length in range(1, 6):
        for actions in product('SUD', repeat=length):
            pattern = ''.join(actions)
            if 'S' not in pattern or 'DD' in pattern or 'SSSS' in pattern:
                continue
            if all(pattern[:i].count('S') >= pattern[:i].count('U') for i in range(1, length + 1)):
                yield pattern


def replay(prompt):
    """Solve the visible prompt backwards, independently of the forward generator."""
    header, events, rule = prompt.split('\n')
    match = HEADER.fullmatch(header)
    if not match or rule != RULE or not events.endswith('。'):
        raise ValueError('Invalid task format')
    place, event, initial = match.groups()
    if place not in PLACES or event not in EVENTS or initial not in CODES:
        raise ValueError('Invalid task context')
    pending, live, actions = 0, None, []
    for item in reversed(events[:-1].split('；')):
        if item == UNDO:
            actions.append('U')
            pending += 1
            continue
        change = CHANGE.fullmatch(item)
        if not change or change[2] not in CODES:
            raise ValueError('Unknown task event')
        if change[1] == '隔壁場':
            actions.append('D')
        else:
            actions.append('S')
            if pending:
                pending -= 1
            elif live is None:
                live = change[2]
    if pending:
        raise ValueError('Cannot undo the initial code')
    return 'code-' + ''.join(reversed(actions)), live or initial


def generate(families=40, variants=2, seed=42):
    contexts = list(product(PLACES, EVENTS))
    if not 2 <= families <= 64 or not 1 <= variants <= 8:
        raise ValueError('Use 2–64 families and 1–8 variants')
    rng = random.Random(seed)
    patterns = list(_patterns())
    rng.shuffle(patterns)
    for pattern in patterns[:families]:
        for place, event in rng.sample(contexts, variants):
            codes = iter(rng.sample(CODES, len(pattern) + 1))
            state = [next(codes)]
            changes = []
            for action in pattern:
                if action == 'U':
                    state.pop()
                    changes.append(UNDO)
                elif action == 'S':
                    state.append(next(codes))
                    changes.append(f'本場改為「{state[-1]}」')
                else:
                    changes.append(f'隔壁場改為「{next(codes)}」')
            prompt = (f'{place}的{event}，本場初始代號是「{state[0]}」。\n'
                      + '；'.join(changes) + '。\n' + RULE)
            answer = json.dumps({'代號': state[-1]}, ensure_ascii=False, separators=(',', ':'))
            yield dict(family_id=f'code-{pattern}', prompt=prompt, answer=answer)


def audit(rows):
    families = Counter()
    allowed = {'code-' + pattern for pattern in _patterns()}
    seen = set()
    for n, row in enumerate(rows, 1):
        try:
            family, solution = replay(row['prompt'])
            if (family not in allowed or row['family_id'] != family or row['prompt'] in seen
                    or rl_rewards.judge(row['answer'], json.dumps({'代號': solution}), 'json') != 'correct'):
                raise ValueError
        except (AttributeError, TypeError, KeyError, ValueError):
            raise ValueError(f'Invalid task, family, duplicate prompt or answer at row {n}') from None
        seen.add(row['prompt'])
        families[family] += 1
    if len(families) < 2:
        raise ValueError('Need at least two independent task families')
    return dict(rows=len(seen), families=len(families), largest_family=max(families.values()))


def _read(stream):
    for n, line in enumerate(stream, 1):
        try:
            yield rl_rewards.parse_object(line)
        except ValueError:
            raise ValueError(f'Invalid JSON object or duplicate field at row {n}') from None


def main(argv=None):
    parser = argparse.ArgumentParser(prog='kai rl-data', description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('generate', help='write a new JSONL file for kai prepare rl')
    build.add_argument('--output', type=Path, required=True)
    build.add_argument('--families', type=int, default=40, help='2–64 independent event sequences (default 40)')
    build.add_argument('--variants', type=int, default=2, help='1–8 settings per family (default 2)')
    build.add_argument('--seed', type=int, default=42)
    check = commands.add_parser('check', help='replay the visible events in an original generated file')
    check.add_argument('--input', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'generate':
            rows = list(generate(args.families, args.variants, args.seed))
            result = audit(rows)
            if args.output.suffix.lower() != '.jsonl':
                parser.error('--output must end in .jsonl')
            with prepared_output.staged_file(args.output, False) as path, path.open('w', encoding='utf-8') as temp:
                for row in rows:
                    temp.write(json.dumps(row, ensure_ascii=False) + '\n')
        else:
            with args.input.open(encoding='utf-8') as src:
                result = audit(_read(src))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result))
    return result


if __name__ == '__main__':
    main()
