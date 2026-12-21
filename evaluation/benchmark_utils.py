"""Shared model loading, validation and timing utilities for Lai benchmarks."""
import argparse
import math
from pathlib import Path
from statistics import median
import sys

from training import qwen


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return n


def nonnegative(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError('expected a nonnegative integer')
    return n


def device_dtype(torch, requested, dtype):
    if requested == 'auto':
        requested = 'cuda' if torch.cuda.is_available() else 'cpu'
    try:
        device = torch.device(requested)
    except RuntimeError as error:
        raise ValueError('Use --device auto, cpu, cuda, or cuda:N') from error
    if device.type == 'cpu' and device.index is None:
        if dtype not in ('auto', 'fp32'):
            raise ValueError('The CPU benchmark uses FP32; omit --dtype or use fp32')
        return device, torch.float32
    if device.type != 'cuda':
        raise ValueError('Use --device auto, cpu, cuda, or cuda:N')
    index = device.index if device.index is not None else 0
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise ValueError(f'CUDA device {index} is not available; check GPU allocation and visibility')
    device = torch.device('cuda', index)
    with torch.cuda.device(device):
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if dtype == 'auto':
        dtype = 'bf16' if native_bf16 else 'fp16'
    if dtype == 'bf16' and not native_bf16:
        raise ValueError('This GPU has no native BF16; use --dtype auto, fp16, or fp32')
    return device, {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[dtype]


def timing_summary(samples, tokens):
    """Latency and throughput at the same median sample; p90 is nearest rank."""
    ordered = sorted(samples)
    p50 = median(ordered)
    return {
        'median_ms': p50,
        'p90_ms': ordered[math.ceil(.9 * len(ordered)) - 1],
        'input_tokens_per_second': tokens * 1000 / p50,
        'samples_ms': list(samples),
    }


def benchmark_revision(model, requested=None):
    """Resolve the chosen Hub ref exactly once for a comparable measured run."""
    if Path(model).is_dir():
        return qwen.revision_for(model, requested)
    if qwen.is_revision_commit(requested):
        return requested.lower()

    from huggingface_hub import HfApi
    from huggingface_hub.errors import HTTPError

    source = f'{model}@{requested}' if requested else f'{model} (latest)'
    try:
        commit = HfApi().model_info(str(model), revision=requested, timeout=15).sha
    except (HTTPError, OSError) as error:
        raise ValueError(f'Cannot resolve the Hub revision for {source}. Check Hub access, '
                         'pass --revision with a commit SHA, or use a local snapshot.') from error
    if not qwen.is_revision_commit(commit):
        raise ValueError(f'Cannot resolve the Hub revision for {source}: Hub did not return a commit SHA')
    return commit.lower()


def load_benchmark_model(torch, args, device, dtype):
    """Load the stock Qwen weights once, outside the measured workload."""
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    revision = benchmark_revision(args.model, args.revision)
    source = f'{args.model}@{revision}' if revision else args.model
    print(f'Loading {source} on {device} ({dtype}); model load is not timed.', file=sys.stderr, flush=True)
    model = qwen.load_model(args.model, revision, dtype=dtype, attention_backend=args.attention_backend)
    return model.to(device).eval(), revision
