"""Compare full and chunked CE on two GPUs, isolating CUDA OOMs between trials."""
import argparse
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

from training import qwen
from . import training_speed
from .benchmark_utils import positive


def worker(args, path):
    import torch

    try:
        result = training_speed.measure(torch, args, args.revision, args.architecture, args.parallelism)
        row = dict(status='ok', torch=str(torch.__version__), cuda=torch.version.cuda, **result)
    except torch.cuda.OutOfMemoryError as error:
        row = dict(status='oom', reason=str(error))
    except FloatingPointError as error:
        row = dict(status='nonfinite', reason=str(error))
    path.write_text(json.dumps(row, allow_nan=False), encoding='utf-8')


def isolated(args):
    # A failed projection may leave a large graph alive. Start each case clean.
    with TemporaryDirectory() as folder:
        output = Path(folder) / 'trial.json'
        process = multiprocessing.get_context('spawn').Process(target=worker, args=(args, output))
        process.start()
        process.join()
        if process.exitcode or not output.exists():
            raise SystemExit(f'CE trial failed (exit {process.exitcode}). See worker error above.')
        return json.loads(output.read_text(encoding='utf-8'))


def summary(row, reference):
    if row['status'] != 'ok':
        return f"{row['status']}  {row['reason'].splitlines()[0]}"
    peaks = '  '.join(f'{gpu} {amount / 2**30:.2f} GiB'
                      for gpu, amount in row['peak_allocated_bytes_by_device'].items())
    rate = row['effective_tokens_per_second']
    first = row['initial_loss']
    text = f'{peaks}  {rate:.1f} tokens/s  initial loss {first:.6f}'
    if reference and reference['status'] == 'ok':
        change = rate / reference['effective_tokens_per_second'] - 1
        text += f"  speed {change:+.1%}  loss delta {first - reference['initial_loss']:+.3g}"
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='Qwen/Qwen3.5-0.8B', help='KAI pinned model or local snapshot')
    parser.add_argument('--lengths', type=positive, nargs='+', default=[1024, 2048])
    parser.add_argument('--chunks', type=positive, nargs='+', default=[256])
    parser.add_argument('--mixed-precision', choices=['off', 'fp16', 'bf16'], default='off')
    parser.add_argument('--warmup', type=positive, default=2)
    parser.add_argument('--repeats', type=positive, default=5)
    parser.add_argument('--json', type=Path, default=Path('ce.json'))
    args = parser.parse_args(argv)
    if min(args.lengths) < 2 or max(args.chunks) > 2**31 - 1:
        parser.error('lengths must be >= 2 and chunks must fit a positive 32-bit integer')
    revision = qwen.training_revision(args.model)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    report = dict(model=args.model, revision=revision, mixed_precision=args.mixed_precision,
                  stage='cpt', optimizer='adafactor', parallelism='mp', seed=42, batch_size=1,
                  accumulation=1, warmup=args.warmup, repeats=args.repeats, runs=[])
    for length in args.lengths:
        reference = None
        for chunk in [None, *args.chunks]:
            name = f'chunked/{chunk}' if chunk else 'standard'
            print(f'\n{length} tokens  {name}', flush=True)
            flags = ['--loss-backend', 'chunked', '--logit-chunk-size', str(chunk)] if chunk else [
                '--loss-backend', 'standard']
            options = training_speed.parse_args([
                '--model', args.model, '--device', 'cuda', '--stage', 'cpt', '--parallelism', 'mp',
                '--mixed-precision', args.mixed_precision, '--optimizer', 'adafactor', '--seed', '42',
                '--max-length', str(length), '--batch-size', '1', '--gradient-accumulation', '1',
                '--warmup', str(args.warmup), '--repeats', str(args.repeats), *flags])
            options.revision = revision
            row = dict(max_length=length, case=name, **isolated(options))
            report['runs'].append(row)
            tmp = args.json.with_suffix(args.json.suffix + '.tmp')
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            tmp.replace(args.json)
            print(summary(row, reference), flush=True)
            if chunk is None:
                reference = row
    print(f'\nSaved {args.json}', flush=True)
    if not any(r['status'] == 'ok' and r['case'] != 'standard' for r in report['runs']):
        raise SystemExit('No chunked trial succeeded. Check the report before retrying.')


if __name__ == '__main__':
    main()
