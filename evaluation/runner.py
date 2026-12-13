"""Evaluate Kai on the local llama.cpp service. Run from the repo root."""
import argparse
from contextlib import contextmanager
from itertools import islice
import json
from pathlib import Path
import subprocess
import time

from .benchmarks.chat import CHAT_STYLE
from .benchmarks.sources import ROOT, digest
from .engine import LocalEngine, OverBudget
from .grading import CHOICE, candidates, grade_output
from .profiles import CHAT, SIZES, catalog, examples, selection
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


def rows(name, full=False, limit=None, *, selected=None, suite='chat'):
    if name in CHAT:
        data = {q['id']: (q, g) for q, g in examples(name, suite)}
        ids = list(data)[:limit] if selected is None else selected
        for uid in ids:
            yield data[uid]
        return
    info = json.loads((READY / 'manifest.json').read_text())['sets'][name]
    folder = READY / name
    for file in ('requests.jsonl', 'grades.jsonl'):
        if digest(folder / file) != info['hashes'][file]:
            raise ValueError(f'Invalid {name}/{file}')
    chosen = selected
    if chosen is None and not full:
        chosen = info['pilot'][:limit]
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


def configure(engine, args, folder):
    suite = getattr(args, 'suite', 'legacy')
    config = dict(engine=engine.info, mode=args.mode, sets=args.sets, full=args.full, limit=args.limit,
                  manifest=catalog(suite)[1], protocol=1, seed=42, temperature=0)
    if suite in ('focus', 'chat'):
        config.update(suite=suite, protocol=3 if suite == 'focus' else 2)
        if args.chat_style:
            config['chat_style'] = args.chat_style
    profile = getattr(args, 'profile', None)
    if profile:
        config.update(profile=profile, selected=args.selected)
    meta = folder / 'config.json'
    if meta.exists():
        if json.loads(meta.read_text()) != config:
            raise ValueError('Run configuration changed. Use a different --output.')
    else:
        save(meta, config)


def execute(engine, args, folder):
    configure(engine, args, folder)
    run_cases(engine, args, folder)


def run_cases(engine, args, folder):
    for name in args.sets:
        target = folder / name
        target.mkdir(exist_ok=True)
        total = 0
        selected = getattr(args, 'selected', {}).get(name)
        cases = rows(name, args.full, args.limit, selected=selected, suite=getattr(args, 'suite', 'legacy'))
        for i, (req, grade) in enumerate(islice(cases, args.limit), 1):
            file = target / f'{i:05}.json'
            if file.exists():
                if json.loads(file.read_text())['id'] != req['id']:
                    raise ValueError(f'Unexpected case in {file}')
            else:
                if name == 'kai_chat' and args.chat_style:
                    req = dict(req, history=[dict(role='system', content=args.chat_style)])
                save(file, evaluate(engine, req, grade, args.mode))
            total += 1
            if i == 1 or i % 10 == 0:
                print(name, i, flush=True)
        print(f'{name} complete ({total})', flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, default='0.8-q8')
    parser.add_argument('--port', type=int, default=18953)
    parser.add_argument('--suite', choices=['focus', 'chat', 'legacy'],
                        help='roleplay and discussion v0.3 (default), chat v0.2 or legacy v0.1')
    parser.add_argument('--profile', choices=SIZES, help='chat presets: quick 10, standard 30 (default), full 60')
    parser.add_argument('--raw-chat', action='store_true', help='omit the brief chat style instruction')
    parser.add_argument('--sets', nargs='+', help='custom selection within one suite')
    parser.add_argument('--mode', choices=['likelihood', 'generate', 'both'], default='both')
    parser.add_argument('--full', action='store_true', help='use the complete split instead of pilot')
    parser.add_argument('--limit', type=int, help='maximum cases per benchmark')
    parser.add_argument('--dry-run', action='store_true', help='check selection without starting inference')
    parser.add_argument('--output', type=Path, help='new directory under runs/ (required for inference)')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.suite is None:
        args.suite = 'legacy' if args.sets and not any(n in CHAT for n in args.sets) else 'focus'
    manifest, _ = catalog(args.suite)
    if args.suite != 'legacy' and not (args.sets or args.full or args.limit is not None or args.profile):
        args.profile = 'standard'
    if args.profile:
        if args.sets or args.full or args.limit is not None:
            parser.error('--profile cannot be combined with --sets, --full, or --limit')
        args.selected = selection(args.profile, manifest)
        args.sets = list(args.selected)
    elif not args.sets:
        args.sets = list(CHAT if args.suite != 'legacy' else CHOICE)
    if args.raw_chat and 'kai_chat' not in args.sets:
        parser.error('--raw-chat requires kai_chat')
    args.chat_style = CHAT_STYLE if 'kai_chat' in args.sets and not args.raw_chat else None
    if not args.dry_run and args.output is None:
        parser.error('--output is required unless using --dry-run')
    if args.dry_run and args.resume:
        parser.error('--dry-run cannot resume a run')
    if not 1 <= args.port <= 65535 or args.port == 18081:
        parser.error('Use a valid test port other than the daily service on 18081')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if len(set(args.sets)) != len(args.sets):
        parser.error('Duplicate dataset')
    for name in args.sets:
        if name not in manifest['sets'] or (not args.full and not manifest['sets'][name]['pilot']):
            parser.error(f'No such split: {name}')
        if args.mode == 'likelihood' and name not in (*CHOICE, 'kai_memory', 'kai_basic'):
            parser.error('likelihood requires a closed set of candidates')
    return args


def preview(args):
    cases = turns = 0
    for name in args.sets:
        selected = args.selected[name] if args.profile else None
        data = rows(name, args.full, args.limit, selected=selected, suite=getattr(args, 'suite', 'legacy'))
        count = 0
        for req, _ in islice(data, args.limit):
            count += 1
            turns += len(req['turns'])
        cases += count
        print(f'{name:15} {count:5}')
    print(f'{args.suite} {args.profile or "custom"}: {cases} cases, {turns} turns, no inference')


def main():
    args = parse_args()
    if args.dry_run:
        preview(args)
        return
    folder = args.output.resolve()
    if not folder.is_relative_to(REPO / 'runs') or folder == REPO / 'runs':
        raise SystemExit('Choose an output directory under runs/')
    if args.resume:
        if not (folder / 'config.json').is_file():
            raise SystemExit('No run to resume')
    elif folder.exists():
        raise SystemExit('Directory exists. Choose a new --output or use --resume.')
    else:
        folder.mkdir(parents=True)
    timing = folder / 'timing.json'
    elapsed = json.loads(timing.read_text())['elapsed_s'] if timing.exists() else 0
    accepted = False
    start = time.monotonic()
    try:
        with isolated(args.model, args.port, folder / 'server.log') as engine:
            print(engine.info, flush=True)
            configure(engine, args, folder)
            accepted = True
            run_cases(engine, args, folder)
    finally:
        if accepted:
            save(timing, dict(elapsed_s=round(elapsed + time.monotonic() - start, 3)))
    report(folder)


if __name__ == '__main__':
    main()
