"""Isolated standard vs chunked CE trials for kai bench-train."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import copy
import gc
import json
import multiprocessing
from pathlib import Path

from training import qwen
from .benchmark_utils import benchmark_revision


# Only CPU metadata is retained in the sweep's private spawned worker.
_PROBES = {}


def worker(args):
    import torch
    from .training_speed import candidate_ple_index, measure_candidate

    if args.cpu_threads:
        torch.set_num_threads(args.cpu_threads)
    args._gdn_probe_cache = _PROBES
    devices = ()
    if args.device == 'cuda':
        width = 1 if args.parallelism == 'single' else getattr(args, 'mp_size', None) or torch.cuda.device_count()
        devices = range(width)
    try:
        before = [torch.cuda.memory_allocated(i) for i in devices]
        index = candidate_ple_index(args, args.revision) if args.ple else None
        # measure_candidate creates a fresh model, optimizer, scaler and RNG seed.
        result = measure_candidate(torch, args, args.revision, index)
        del index
        gc.collect()  # Bound forward methods on the model can form cycles.
        for i in devices:
            torch.cuda.synchronize(i)
        if devices:
            torch.cuda.empty_cache()
        retained = [torch.cuda.memory_allocated(i) - before[i] for i in devices]
        return dict(status='ok', torch=str(torch.__version__), cuda=torch.version.cuda,
                    retained_bytes_by_device=retained, **result)
    except torch.cuda.OutOfMemoryError as error:
        return dict(status='oom', reason=str(error))
    except FloatingPointError as error:
        return dict(status='nonfinite', reason=str(error))


@contextmanager
def trials():
    """Keep compiled kernels across clean trials. Discard the process on failure or leaked tensors."""
    with ExitStack() as stack:
        pool = None

        def run(options):
            nonlocal pool
            if pool is None:
                pool = stack.enter_context(ProcessPoolExecutor(
                    max_workers=1, mp_context=multiprocessing.get_context('spawn')))
            result = pool.submit(worker, options).result()
            if result['status'] != 'ok' or any(n > 0 for n in result.get('retained_bytes_by_device', ())):
                stack.close()
                pool = None
                if result['status'] == 'ok':
                    print('GPU allocations remain after cleanup. Starting fresh for the next trial.', flush=True)
            return result

        yield run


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


def print_results(runs):
    """Show every case together after the individual worker logs."""
    devices = sorted({key for row in runs for key in row.get('peak_allocated_bytes_by_device', {})})
    header = ['Length', 'CE', *devices, 'tok/s', 'vs std', 'First loss', 'Loss delta']
    rows = [header]
    reference = None
    for run in runs:
        ok = run['status'] == 'ok'
        if run['case'] == 'standard':
            reference = run if ok else None
        cells = [str(run['max_length']), run['case']]
        if not ok:
            rows.append(cells + ['-'] * len(devices) + [run['status'].upper(), '-', '-', '-'])
            continue
        peaks = run['peak_allocated_bytes_by_device']
        cells.extend(f'{peaks[gpu] / 2**30:.2f}' if gpu in peaks else '-' for gpu in devices)
        rate, loss = run['effective_tokens_per_second'], run['initial_loss']
        speed = delta = '-'
        if reference is not None and run is not reference:
            speed = f"{rate / reference['effective_tokens_per_second'] - 1:+.1%}"
            delta = f"{loss - reference['initial_loss']:+.3g}"
        rows.append(cells + [f'{rate:.1f}', speed, f'{loss:.6f}', delta])
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    print('\nCE results' + (' (peak GPU memory in GiB)' if devices else ''))
    for row in rows:
        print('  '.join(cell.rjust(width) for cell, width in zip(row, widths, strict=True)), flush=True)


def configure(parser, args):
    # A sweep uses the same training settings for every case, including standard.
    if any(value for key, value in vars(args).items()
           if key.startswith('baseline_') and key != 'baseline_architecture') or args.baseline_architecture != 'dense':
        parser.error('CE sweeps share one architecture and layout. Omit --baseline-* options.')
    if (args.loss_backend is not None or args.logit_chunk_size is not None
            or getattr(args, 'liger_chunk_mem_const', None) is not None
            or getattr(args, 'liger_ce_mode', None) is not None):
        parser.error('CE sweeps choose the loss backend and chunk sizes. Use --chunks only.')
    args.lengths = args.lengths or ([args.max_length] if args.max_length else [1024, 2048])
    args.chunks = args.chunks or [256]
    if min(args.lengths) < 2 or max(args.chunks) > 2**31 - 1:
        parser.error('lengths must be >= 2 and chunks must fit a positive 32-bit integer')
    args.max_length = min(args.lengths)  # Validate MTP against the shortest supervised span.
    args.parallelism = args.parallelism or ('mp' if args.device == 'cuda' else 'single')
    args.gradient_accumulation = args.gradient_accumulation or 1
    args.mixed_precision = args.mixed_precision or 'off'


def sweep(args):
    revision = benchmark_revision(args.model, args.revision or qwen.REVISIONS.get(args.model))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
    report = dict(model=args.model, revision=revision, mixed_precision=args.mixed_precision,
                  stage=args.stage, optimizer=args.optimizer, parallelism=args.parallelism, seed=args.seed,
                  batch_size=args.batch_size, accumulation=args.gradient_accumulation,
                  warmup=args.warmup, repeats=args.repeats, runs=[])
    precision = 'FP32' if args.mixed_precision == 'off' else args.mixed_precision.upper()
    print(f'{args.model} | {args.stage.upper()} | {args.parallelism} | {precision} | {args.optimizer} | '
          f'batch {args.batch_size} × {args.gradient_accumulation} accumulation', flush=True)
    with trials() as run:
        for length in args.lengths:
            reference = None
            for chunk in [None, *args.chunks]:
                name = f'chunked/{chunk}' if chunk else 'standard'
                print(f'\n{length} tokens  {name}', flush=True)
                options = copy(args)
                options.max_length = length
                options.loss_backend = 'chunked' if chunk else 'standard'
                options.logit_chunk_size = chunk
                options.revision = revision
                row = dict(max_length=length, case=name, **run(options))
                report['runs'].append(row)
                if args.json:
                    tmp = args.json.with_suffix(args.json.suffix + '.tmp')
                    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
                    tmp.replace(args.json)
                print(summary(row, reference), flush=True)
                if chunk is None:
                    reference = row
    print_results(report['runs'])
    if args.json:
        print(f'\nSaved {args.json}', flush=True)
    if not any(r['status'] == 'ok' and r['case'] != 'standard' for r in report['runs']):
        raise SystemExit('No chunked trial succeeded. Check the errors above before retrying.')
    return report


if __name__ == '__main__':
    raise SystemExit('CE sweeps moved to ./kai bench-train --model Qwen/Qwen3.5-0.8B --lengths 1024 2048 --chunks 256')
