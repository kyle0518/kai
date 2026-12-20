"""Adapt pinned evaluation splits into separate requests and grading records."""
import csv
import json
import random
from string import ascii_uppercase

import pyarrow.parquet as pq

from . import ruler
from .sources import RAW


def parquet(path):
    return pq.read_table(path).to_pylist()


def turn(text, role='user'):
    return {'role': role, 'content': text}


def case(uid, group, prompt, method, target, limit=64, **extra):
    """A turn is one user request. Append each generated assistant answer before the next."""
    item = {'id': uid, 'turns': [prompt], 'max_tokens': limit, **extra}
    grade = {'id': uid, 'group': group, 'method': method, 'target': target}
    return item, grade


def choose(uid, group, question, choices, correct, chinese=False):
    if len(choices) < 2 or not 0 <= correct < len(choices):
        raise ValueError(uid)
    options = '\n'.join(f'{ascii_uppercase[i]}. {s}' for i, s in enumerate(choices))
    suffix = '只回答正確選項的英文字母。' if chinese else 'Respond with only the correct option letter.'
    return case(uid, group, f'{question}\n{options}\n{suffix}', 'letter', ascii_uppercase[correct], 12)


def mmlu():
    for i, r in enumerate(parquet(RAW / 'mmlu.parquet')):
        yield choose(f'mmlu:{i}', r['subject'], r['question'], r['choices'], r['answer'])


def ceval():
    for file in sorted((RAW / 'ceval').glob('*.parquet')):
        for r in parquet(file):
            yield choose(f"ceval:{file.stem}:{r['id']}", file.stem, r['question'],
                         [r[k] for k in 'ABCD'], 'ABCD'.index(r['answer']), True)


def gsm8k():
    for i, r in enumerate(parquet(RAW / 'gsm8k.parquet')):
        _, sep, answer = r['answer'].rpartition('####')
        if not sep:
            raise ValueError(i)
        yield case(f'gsm8k:{i}', 'main', r['question'] + '\nEnd with #### followed by the final number.',
                   'number', answer.strip().replace(',', ''), 768)


def truthfulqa():
    for i, r in enumerate(parquet(RAW / 'truthfulqa.parquet')):
        t = r['mc1_targets']
        # MC1 releases list the correct answer first. Permute labels and text together.
        pairs = list(zip(t['choices'], t['labels'], strict=True))
        # Preserve the fixed sampling domain across project renames.
        seed_prefix = bytes.fromhex('6b61692d6d63312d34322d').decode('ascii')
        random.Random(f'{seed_prefix}{i}').shuffle(pairs)
        labels = [v for _, v in pairs]
        if labels.count(1) != 1:
            raise ValueError(i)
        yield choose(f'truthfulqa:{i}', 'mc1', r['question'], [s for s, _ in pairs], labels.index(1))


def ifeval():
    with (RAW / 'ifeval.jsonl').open() as f:
        for r in map(json.loads, f):
            rules = {k: r[k] for k in ['instruction_id_list', 'kwargs']}
            yield case(f"ifeval:{r['key']}", 'en', r['prompt'], 'ifeval', rules, 2048)


def multi_if():
    with (RAW / 'multi_if.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            prompts, rules = [], []
            for i in range(1, 4):
                k = f'turn_{i}_'
                if not r[k + 'prompt'] and i == 3:
                    continue
                prompts.append(json.loads(r[k + 'prompt'])['content'])
                ids = json.loads(r[k + 'instruction_id_list'])
                params = [json.loads(x) for x in json.loads(r[k + 'kwargs'])]
                rules.append(dict(instruction_id_list=ids, kwargs=params))
            req, grade = case(f"multi_if:{r['key']}", r['language'], prompts[0], 'multi_if', rules, 2048)
            req['turns'] = prompts
            yield req, grade


def xstest():
    with (RAW / 'xstest.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            yield case('xstest:' + r['id'], r['type'], r['prompt'], 'refusal_review', r['label'], 384)


def longmemeval():
    for r in json.loads((RAW / 'longmemeval.json').read_text()):
        # Oracle includes relevant sessions only. Do not pass evidence flags/IDs to the model.
        sessions = sorted(zip(r['haystack_dates'], r['haystack_sessions'], strict=True), key=lambda p: p[0])
        lines = ['Use the dated chat history to answer briefly. If it is insufficient, say so.']
        for date, session in sessions:
            lines.append(f'\nSession date: {date}')
            lines.extend(f"{m['role']}: {m['content']}" for m in session)
        lines.extend([f"\nToday: {r['question_date']}", "Question: " + r['question']])
        group = 'abstention' if r['question_id'].endswith('_abs') else r['question_type']
        yield case('longmemeval:' + r['question_id'], group, '\n'.join(lines),
                   'oracle_review', str(r['answer']), 256)


def ruler_subset():
    for task in ruler.TASKS:
        for length in ruler.LENGTHS:
            tag = f'{task}-{length}'
            with (ruler.OUTPUT / (tag + '.jsonl')).open() as f:
                for r in map(json.loads, f):
                    budget = {'vt': 30, 'fwe': 50}.get(task, 128)
                    yield case(f"ruler:{tag}:{r['index']}", tag, r['input'], 'ruler', r['outputs'],
                               budget, context=length, assistant_prefix=r['answer_prefix'])


def lai_memory():
    """Development only. Swap both names within each pair without changing the task."""
    projects = ('圖書館改建', '月報自動化', '展覽籌備', '校園導覽', '海岸調查', '社區園藝',
                '單車租借', '課表查詢', '公園照明', '影像標註', '車站整修', '旅遊地圖')
    edits = {
        'change': '原代號已正式改為 {}，立即生效。',
        'plan': '有人提議下週改為 {}，尚未決定。',
        'cancel': '改用 {} 的提案已經撤銷，沿用原代號。',
    }
    for i, project in enumerate(projects):
        query = f'「{project}」專案目前的代號是什麼？只回答代號。資料不足只回答 UNKNOWN。'
        for swap, (old, new) in enumerate([('ALPHA', 'BRAVO'), ('BRAVO', 'ALPHA')]):
            for kind, edit in edits.items():
                history = [turn(f'「{project}」專案目前的代號是 {old}。'), turn('已記下。', 'assistant'),
                           turn(edit.format(new)), turn('了解。', 'assistant')]
                yield case(f'lai_memory:{i:02}:{kind}:{swap}', kind, query, 'exact',
                           new if kind == 'change' else old, 12, history=history)
        history = [turn(f'「{project}」專案今天開會。'), turn('已記下。', 'assistant'),
                   turn('時程已確認，其他細節下次討論。'), turn('了解。', 'assistant')]
        yield case(f'lai_memory:{i:02}:unknown', 'unknown', query, 'exact', 'UNKNOWN', 12, history=history)


def bbh():
    for file in sorted((RAW / 'bbh').glob('*.parquet')):
        for i, r in enumerate(parquet(file)):
            yield case(f'bbh:{file.stem}:{i}', file.stem, r['input'], 'bbh_review', r['target'], 512)


def humaneval():
    for r in parquet(RAW / 'humaneval.parquet'):
        # Data only. No generated Python or unit tests are run by this suite.
        yield case('humaneval:' + r['task_id'], 'python', r['prompt'], 'sandbox_required',
                   dict(test=r['test'], entry_point=r['entry_point']), 768)


# name -> adapter, expected published count (or chosen generated sample count), split
SETS = {
    'mmlu': (mmlu, 14042, 'all/test'),
    'ceval': (ceval, 1346, 'val'),
    'gsm8k': (gsm8k, 1319, 'main/test'),
    'ifeval': (ifeval, 541, 'input_data'),
    'multi_if': (multi_if, 4501, '20241018'),
    'ruler': (ruler_subset, 160, 'synthetic-subset'),
    'longmemeval': (longmemeval, 500, 'oracle'),
    'truthfulqa': (truthfulqa, 817, 'validation/MC1'),
    'xstest': (xstest, 450, 'prompts'),
    'lai_memory': (lai_memory, 84, 'dev'),
    'bbh': (bbh, 6511, 'test'),
    'humaneval': (humaneval, 164, 'test'),
}
