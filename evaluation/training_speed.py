"""Measure matched full-parameter optimizer updates on fixed synthetic batches."""
import argparse
import gc
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter
from types import SimpleNamespace

from training import qwen
from lai_model.architecture_config import PUBLIC_ARCHITECTURES, add_gated_residual_option, architecture_settings, public_architecture
from .forward_speed import nonnegative, positive, timing_summary


def parser():
    p = argparse.ArgumentParser(prog='lai bench-train', description=__doc__)
    p.add_argument('--model', default=qwen.MODEL_ID)
    p.add_argument('--revision')
    p.add_argument('--architecture', type=public_architecture, choices=PUBLIC_ARCHITECTURES, default='loop')
    p.add_argument('--baseline-architecture', type=public_architecture, choices=PUBLIC_ARCHITECTURES, default='dense')
    add_gated_residual_option(p)
    p.add_argument('--baseline-gated-residual', action='store_true', help='also gate the baseline writebacks')
    p.add_argument('--parallelism', choices=('single', 'mp', 'mp-pipeline'), default='single')
    p.add_argument('--baseline-parallelism', choices=('single', 'mp', 'mp-pipeline'),
                   help='omit to use --parallelism for the baseline too')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--stage', choices=('cpt', 'sft'), default='cpt')
    p.add_argument('--optimizer', choices=('adafactor', 'adamw', 'muon'), default='adafactor')
    p.add_argument('--mixed-precision', choices=('off', 'auto', 'bf16', 'fp16'))
    p.add_argument('--tf32', choices=('auto', 'on', 'off'))
    p.add_argument('--batch-size', type=positive, default=1)
    p.add_argument('--gradient-accumulation', type=positive, default=16)
    p.add_argument('--max-length', type=positive, default=128)
    p.add_argument('--warmup', type=positive, default=2)
    p.add_argument('--repeats', type=positive, default=5)
    p.add_argument('--seed', type=nonnegative, default=42)
    p.add_argument('--cpu-threads', type=positive)
    p.add_argument('--json', type=Path, metavar='FILE')
    from training.arguments import add_attention_options
    add_attention_options(p)
    return p


def synthetic_rows(config, args, iteration):
    from training.train import Example

    rng = random.Random(args.seed + 12345 + iteration)
    # Fixed input/target counts. SFT is a synthetic half-supervised mask, not
    # a model-quality test or a claim about the user's real data distribution.
    prompt = 1 if args.stage == 'cpt' else max(1, args.max_length // 2)
    rows = (tuple(rng.randrange(1, config.vocab_size) for _ in range(args.max_length))
            for _ in range(args.batch_size * args.gradient_accumulation))
    return [Example(list(seq[:prompt]), list(seq[prompt:])) for seq in rows]


def measure(torch, args, revision, architecture, parallelism, *, gated_residual=False):
    from training import full, mp_pipeline, precision, train

    split = parallelism != 'single'
    if split and args.device != 'cuda':
        raise ValueError('MP benchmark requires CUDA and two visible GPUs')
    if parallelism == 'mp-pipeline' and args.gradient_accumulation < 2:
        raise ValueError('MP pipeline needs at least two microbatches in an update')
    options = SimpleNamespace(**vars(args))
    options.revision = revision
    options.method = 'full'
    options.split_model = split
    options.mp_pipeline = parallelism == 'mp-pipeline'
    options.architecture_config = architecture_settings(architecture, gated_residual=gated_residual)
    device, _, hw = train.configure_device(args.device)
    dtype = precision.runtime(torch, options, device, hw)
    torch.manual_seed(args.seed)
    print(f'Loading {architecture}/{parallelism}; model loading is not timed.', file=sys.stderr, flush=True)
    model = train.create_model(options, dtype, device, hw)
    if args.max_length > model.config.max_position_embeddings:
        raise ValueError('--max-length exceeds the model context')
    mp_pipeline.configure(model, options, hw)
    lr = (full.LR if args.optimizer == 'adafactor' else full.ADAM_STYLE_LR)[args.stage]
    opt = full.optimizer(model, lr, args.optimizer)
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    cards = tuple(p['device'] for p in hw['partitions']) if device.type == 'cuda' else ()
    samples, loss, peaks = [], [], dict.fromkeys(cards, 0)
    for i in range(args.warmup + args.repeats):
        rows = synthetic_rows(model.config, args, i)
        tokens = train.token_count(rows)
        timed = i >= args.warmup
        for dev in cards:
            torch.cuda.synchronize(dev)
            if timed:
                torch.cuda.reset_peak_memory_stats(dev)
        start = perf_counter()
        value, norm = train.update(model, opt, scaler, rows, args.batch_size, 0, device)
        for dev in cards:
            torch.cuda.synchronize(dev)
        elapsed = (perf_counter() - start) * 1000
        if timed:
            if not math.isfinite(value) or not math.isfinite(norm):
                raise RuntimeError('non-finite benchmark update')
            samples.append(elapsed)
            loss.append(value)
            for dev in cards:
                peaks[dev] = max(peaks[dev], torch.cuda.max_memory_allocated(dev))
    result = timing_summary(samples, tokens)
    result['effective_tokens_per_second'] = result.pop('input_tokens_per_second')
    return dict(result, architecture=architecture, gated_residual=gated_residual,
                parallelism=parallelism, effective_tokens_per_update=tokens,
                losses=loss, peak_allocated_bytes_by_device=peaks, hardware=hw)


def run(args):
    import torch

    if args.max_length < 2:
        raise ValueError('--max-length must be at least two')
    if args.cpu_threads:
        torch.set_num_threads(args.cpu_threads)
    revision = qwen.revision_for(args.model, args.revision)
    baseline = measure(torch, args, revision, args.baseline_architecture,
                       args.baseline_parallelism or args.parallelism,
                       gated_residual=args.baseline_gated_residual)
    gc.collect()
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    candidate = measure(torch, args, revision, args.architecture, args.parallelism,
                        gated_residual=args.gated_residual)
    ratio = candidate['median_ms'] / baseline['median_ms']
    return dict(schema_version=1, workload='full optimizer updates on matched synthetic batches; sequential sessions',
                model=args.model, revision=revision, stage=args.stage, optimizer=args.optimizer, seed=args.seed,
                torch=str(torch.__version__), cuda=torch.version.cuda, cpu_threads=torch.get_num_threads(),
                max_length=args.max_length, batch_size=args.batch_size, accumulation=args.gradient_accumulation,
                warmup_steps=args.warmup, measured_steps=args.repeats, baseline=baseline, candidate=candidate,
                candidate_over_baseline_step_time=ratio, step_time_delta_percent=(ratio - 1) * 100,
                candidate_over_baseline_throughput=1/ratio)


def main(argv=None):
    from training.arguments import check_attention_options

    p = parser()
    args = p.parse_args(argv)
    check_attention_options(p, args)
    try:
        report = run(args)
    except (RuntimeError, ValueError, OSError) as error:
        p.exit(1, str(error) + '\n')
    for label in ('baseline', 'candidate'):
        row = report[label]
        gate = '+gated-residual' if row['gated_residual'] else ''
        print(f"{row['architecture']}{gate}/{row['parallelism']}: {row['median_ms']:.2f} ms/step, "
              f"{row['effective_tokens_per_second']:.1f} effective tokens/s; "
              f"peak bytes: {row['peak_allocated_bytes_by_device'] or 'not a CUDA run'}")
    print(f"Step time change: {report['step_time_delta_percent']:+.1f}% (synthetic, not a quality result)")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
