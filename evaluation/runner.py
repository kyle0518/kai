"""Evaluate Kai on the local llama.cpp service. Run from the repo root."""
import argparse
from contextlib import contextmanager
from itertools import islice
import json
from pathlib import Path
import subprocess
import time

from .benchmarks.sources import ROOT, digest
from .engine import LocalEngine, OverBudget
from .grading import CHOICE, candidates, grade_output
from .report import report

REPO = ROOT.parents[1]
READY = ROOT / 'v01'
MODELS = {'0.8-q8': '0.8B-Q8_0', '0.8-fast': '0.8B-Q4_0', '0.8': '0.8B-Q4_K_M',
          '2': '2B-Q4_K_M', '4': '4B-Q4_K_M'}


@contextmanager
def isolated(model, port, log):
    with log.open('a') as stream, subprocess.Popen(
            [REPO / 'inference/serve', model, str(port)], stdout=stream, stderr=stream) as proc:
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError(f'Service exited. Check {log}')
                try:
                    engine = LocalEngine(port)
                    if engine.request('/health').get('status') == 'ok':
                        break
                except OSError:
                    pass
                time.sleep(.2)
            else:
                raise TimeoutError('llama.cpp did not start')
            if proc.poll() is not None or engine.info['weights'] != f'Qwen3.5-{MODELS[model]}.gguf':
                raise RuntimeError('Unexpected service on port')
            yield engine
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()


def rows(name, full=False, limit=None):
    info = json.loads((READY / 'manifest.json').read_text())['sets'][name]
    folder = READY / name
    for file in ('requests.jsonl', 'grades.jsonl'):
        if digest(folder / file) != info['hashes'][file]:
            raise ValueError(f'Invalid {name}/{file}')
    chosen = None if full else info['pilot'][:limit]
    if chosen == []:
        raise ValueError(f'No pilot cases for {name}. Use --full.')
    wanted = set(chosen or [])
    records = {}
    with (folder / 'requests.jsonl').open() as prompts, (folder / 'grades.jsonl').open() as keys:
        for a, b in zip(prompts, keys, strict=True):
            q, g = json.loads(a), json.loads(b)
            if q['id'] != g['id']:
                raise ValueError('Mismatched case IDs')
            if full:
                yield q, g
            elif q['id'] in wanted:
                records[q['id']] = q, g
    if chosen is not None:
        for uid in chosen:
            yield records[uid]


def evaluate(engine, req, grade, mode):
    options = candidates(req) if mode != 'generate' else []
    if not options and mode == 'likelihood':
        raise ValueError('No candidate set for ' + req['id'])
    started = time.monotonic()
    try:
        result = engine.infer(req, options, mode != 'likelihood')
    except OverBudget as exc:
        return dict(id=req['id'], skipped=str(exc))
    scored = grade_output(req, grade, result)
    scored['seconds'] = round(time.monotonic() - started, 3)
    return scored


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def execute(engine, args, folder):
    config = dict(engine=engine.info, mode=args.mode, sets=args.sets, full=args.full, limit=args.limit,
                  manifest=digest(READY / 'manifest.json'), protocol=1, seed=42, temperature=0)
    meta = folder / 'config.json'
    if meta.exists():
        if json.loads(meta.read_text()) != config:
            raise ValueError('Run configuration changed. Use a different --output.')
    else:
        save(meta, config)
    for name in args.sets:
        target = folder / name
        target.mkdir(exist_ok=True)
        total = 0
        for i, (req, grade) in enumerate(islice(rows(name, args.full, args.limit), args.limit), 1):
            file = target / f'{i:05}.json'
            if file.exists():
                if json.loads(file.read_text())['id'] != req['id']:
                    raise ValueError(f'Unexpected case in {file}')
            else:
                save(file, evaluate(engine, req, grade, args.mode))
            total += 1
            if i == 1 or i % 10 == 0:
                print(name, i, flush=True)
        print(f'{name} complete ({total})', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, default='0.8-q8')
    parser.add_argument('--port', type=int, default=18953)
    parser.add_argument('--sets', nargs='+', default=list(CHOICE))
    parser.add_argument('--mode', choices=['likelihood', 'generate', 'both'], default='both')
    parser.add_argument('--full', action='store_true', help='use the complete split instead of pilot')
    parser.add_argument('--limit', type=int, help='maximum cases per benchmark')
    parser.add_argument('--output', type=Path, required=True, help='directory under runs/')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((READY / 'manifest.json').read_text())
    if not 1 <= args.port <= 65535 or args.port == 18081:
        parser.error('Use a valid test port other than the daily service on 18081')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if len(set(args.sets)) != len(args.sets):
        parser.error('Duplicate dataset')
    for name in args.sets:
        if name not in manifest['sets'] or (not args.full and not manifest['sets'][name]['pilot']):
            parser.error(f'No such split: {name}')
        if args.mode == 'likelihood' and name not in (*CHOICE, 'kai_memory'):
            parser.error('likelihood requires a closed set of candidates')
    folder = args.output.resolve()
    if not folder.is_relative_to(REPO / 'runs') or folder == REPO / 'runs':
        parser.error('Choose an output directory under runs/')
    if args.resume:
        if not (folder / 'config.json').is_file():
            parser.error('No run to resume')
    elif folder.exists():
        parser.error('Directory exists. Choose a new --output or use --resume.')
    else:
        folder.mkdir(parents=True)
    with isolated(args.model, args.port, folder / 'server.log') as engine:
        print(engine.info, flush=True)
        execute(engine, args, folder)
    report(folder)


if __name__ == '__main__':
    main()
