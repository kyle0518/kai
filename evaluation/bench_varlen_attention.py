"""Benchmark packed native FlashAttention against segmented SDPA on one GPU.

Example:
    python -m evaluation.bench_varlen_attention \
        --model /path/to/Qwen3.5-snapshot --device cuda --dtype bfloat16 \
        --lengths 1,3,16,64 --warmup 3 --repeats 10

The script uses one process, fixes the model/config, total tokens, segment
lengths and dtype, excludes warmup, and times forward plus backward.  Native
execution is evidenced by a wrapped ``flash_attn_varlen_func`` call count; an
optional Chrome trace can be exported with ``--trace``.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace


class NumericalCheckError(RuntimeError):
    """Native and segmented results differ beyond the configured dtype tolerance."""


def _dtype(value):
    import torch

    choices = {'float16': torch.float16, 'bfloat16': torch.bfloat16, 'float32': torch.float32}
    try:
        return choices[value]
    except KeyError as error:
        raise argparse.ArgumentTypeError(f'unknown dtype {value!r}') from error


def _lengths(value):
    try:
        lengths = tuple(int(item) for item in value.split(','))
    except ValueError as error:
        raise argparse.ArgumentTypeError('lengths must be comma-separated integers') from error
    if not lengths or any(length < 1 for length in lengths):
        raise argparse.ArgumentTypeError('lengths must contain positive integers')
    if sum(lengths) > 2**31 - 1:
        raise argparse.ArgumentTypeError('total tokens must fit a positive 32-bit integer')
    return lengths


def _project_qkv(torch, model, module, lengths, *, dtype, device, seed):
    """Build deterministic post-normalization, per-sample-RoPE Q/K/V tensors."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as dense
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as moe

    torch.manual_seed(seed)
    total = sum(lengths)
    hidden = torch.randn(1, total, module.q_proj.in_features, dtype=dtype, device=device)
    positions = torch.cat([torch.arange(length, device=device) for length in lengths])
    positions = positions.view(1, 1, -1).expand(3, 1, -1)
    with torch.no_grad():
        cos, sin = model.model.rotary_emb(hidden, positions)
        input_shape = hidden.shape[:-1]
        hidden_shape = (*input_shape, -1, module.head_dim)
        query, _ = torch.chunk(
            module.q_proj(hidden).view(*input_shape, -1, module.head_dim * 2), 2, dim=-1)
        query = module.q_norm(query.view(hidden_shape)).transpose(1, 2)
        key = module.k_norm(module.k_proj(hidden).view(hidden_shape)).transpose(1, 2)
        value = module.v_proj(hidden).view(hidden_shape).transpose(1, 2)
        rotate = getattr(dense, 'apply_rotary_pos_emb', None)
        if rotate is None:
            rotate = moe.apply_rotary_pos_emb
        query, key = rotate(query, key, cos, sin)
    boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
    cu = torch.tensor(boundaries, dtype=torch.int64, device=device)
    return query, key, value, cu


@contextmanager
def _count_native_calls(torch, backend):
    """Wrap the exact HF varlen function without changing model configuration."""
    from transformers import modeling_flash_attention_utils as flash_utils

    flash_utils.lazy_import_flash_attention(backend)
    original = flash_utils._flash_varlen_fn
    counter = SimpleNamespace(calls=0)

    def counted(*args, **kwargs):
        counter.calls += 1
        return original(*args, **kwargs)

    flash_utils._flash_varlen_fn = counted
    try:
        yield counter
    finally:
        flash_utils._flash_varlen_fn = original


def _run_once(torch, module, base, cu, maximum, *, device):
    query, key, value = [tensor.detach().clone().requires_grad_(True) for tensor in base]
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = perf_counter()
    output = module_attention(torch, module, query, key, value, cu, maximum)
    loss = output.float().square().mean()
    loss.backward()
    torch.cuda.synchronize(device)
    elapsed = (perf_counter() - started) * 1000
    peak = torch.cuda.max_memory_allocated(device)
    return (output.detach(), loss.detach(),
            tuple(tensor.grad.detach().clone() for tensor in (query, key, value)),
            elapsed, peak)


def module_attention(torch, module, query, key, value, cu, maximum):
    from kai_model.varlen_attention import attention_packed

    return attention_packed(
        module, query, key, value, cu_seqlens=cu,
        max_seqlen=maximum, dropout=0.0)


def _measure(torch, module, base, cu, maximum, *, device, total_tokens, warmup, repeats,
             native_backend=None):
    for _ in range(warmup):
        _run_once(torch, module, base, cu, maximum, device=device)
    torch.cuda.empty_cache()
    samples = []
    peaks = []
    if native_backend is None:
        for _ in range(repeats):
            *_, elapsed, peak = _run_once(torch, module, base, cu, maximum, device=device)
            samples.append(elapsed)
            peaks.append(peak)
        calls = 0
    else:
        with _count_native_calls(torch, native_backend) as counter:
            for _ in range(repeats):
                *_, elapsed, peak = _run_once(torch, module, base, cu, maximum, device=device)
                samples.append(elapsed)
                peaks.append(peak)
        calls = counter.calls
    ordered = sorted(samples)
    p50 = median(ordered)
    return dict(
        median_ms=p50,
        p90_ms=ordered[math.ceil(.9 * len(ordered)) - 1],
        tokens_per_second=total_tokens * 1000 / p50,
        samples_ms=samples,
        peak_allocated_bytes=max(peaks),
        median_peak_allocated_bytes=median(peaks),
        native_varlen_calls=calls,
    )


def _error(torch, name, actual, expected):
    actual = actual.float()
    expected = expected.float()
    if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(expected).all()):
        raise FloatingPointError(f'{name} contains non-finite values')
    difference = (actual - expected).abs()
    scale = expected.abs().max().clamp_min(1e-12)
    return dict(max_abs=difference.max().item(),
                max_rel=(difference.max() / scale).item(), scale=scale.item())


def _check_error(name, error, atol, rtol):
    limit = atol + rtol * error['scale']
    if error['max_abs'] > limit:
        raise NumericalCheckError(
            f"{name} max_abs={error['max_abs']:.6g} exceeds {limit:.6g} "
            f"(atol={atol}, rtol={rtol})")


def _numerical(torch, module, base, cu, maximum, *, device):
    module.kai_varlen_attention_backend = 'segmented-sdpa'
    expected_output, expected_loss, expected_grads, _, _ = _run_once(
        torch, module, base, cu, maximum, device=device)
    module.kai_varlen_attention_backend = 'native'
    actual_output, actual_loss, actual_grads, _, _ = _run_once(
        torch, module, base, cu, maximum, device=device)
    if base[0].dtype == torch.float16:
        atol, rtol = 2e-3, 2e-3
    elif base[0].dtype == torch.bfloat16:
        atol, rtol = 2e-2, 2e-2
    else:
        atol, rtol = 2e-5, 2e-5
    result = dict(
        output=_error(torch, 'output', actual_output, expected_output),
        loss_abs=abs(actual_loss.item() - expected_loss.item()),
        q_grad=_error(torch, 'q gradient', actual_grads[0], expected_grads[0]),
        k_grad=_error(torch, 'k gradient', actual_grads[1], expected_grads[1]),
        v_grad=_error(torch, 'v gradient', actual_grads[2], expected_grads[2]),
        atol=atol, rtol=rtol,
    )
    for name in ('output', 'q_grad', 'k_grad', 'v_grad'):
        _check_error(name, result[name], atol, rtol)
    loss_limit = atol + rtol * max(1.0, abs(expected_loss.item()))
    if result['loss_abs'] > loss_limit:
        raise NumericalCheckError(
            f"loss abs={result['loss_abs']:.6g} exceeds {loss_limit:.6g}")
    return result


def _environment(torch, device=None):
    from importlib.metadata import PackageNotFoundError, version

    packages = {}
    for name in ('torch', 'transformers', 'flash-attn', 'flash-attn-3', 'flash-attn-4'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    target = device or torch.cuda.current_device()
    return dict(torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(target) if torch.cuda.is_available() else None,
                packages=packages)


def _print_results(report):
    probe = report['probe']
    print(f"Model: {report['model']} revision={report['revision']}")
    print(f"Device: {report['environment']['gpu']} dtype={report['dtype']} "
          f"tokens={report['total_tokens']} lengths={report['lengths']}")
    print(f"Native: {probe['native_backend']} ({probe['reason']})")
    if report.get('trace'):
        print(f"Trace: {report['trace']}")
    print('\nbackend                   median_ms      p90_ms   tokens/s   peak_GiB  native_calls')
    for row in report['runs']:
        print(f"{row['backend']:<25} {row['median_ms']:>10.3f} {row['p90_ms']:>10.3f} "
              f"{row['tokens_per_second']:>10.1f} {row['peak_allocated_bytes'] / 2**30:>10.3f} "
              f"{row['native_varlen_calls']:>13}")
    numerical = report['numerical']
    print('\nNumerical error vs segmented SDPA:')
    print(f"  output max_abs={numerical['output']['max_abs']:.6g} "
          f"max_rel={numerical['output']['max_rel']:.6g}")
    print(f"  loss abs={numerical['loss_abs']:.6g}")
    for name in ('q_grad', 'k_grad', 'v_grad'):
        print(f"  {name} max_abs={numerical[name]['max_abs']:.6g} "
              f"max_rel={numerical[name]['max_rel']:.6g}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='local Qwen3.5 snapshot or Hub model ID')
    parser.add_argument('--revision', help='immutable Hub commit; omit for a local snapshot')
    parser.add_argument('--device', default='cuda', help='CUDA device (default: cuda)')
    parser.add_argument('--dtype', type=_dtype, default=None,
                        help='float16, bfloat16 or float32 (default: bfloat16)')
    parser.add_argument('--lengths', type=_lengths, default=(1, 3, 16, 64),
                        help='comma-separated segment lengths (default: 1,3,16,64)')
    parser.add_argument('--layer', type=int, default=0, help='full-attention module index (default: 0)')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--require-native', action='store_true',
                        help='exit non-zero instead of skipping when native is unavailable')
    parser.add_argument('--trace', type=Path, help='optional Chrome trace for one native forward/backward')
    parser.add_argument('--json', type=Path, help='optional JSON report')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    import torch

    if args.dtype is None:
        args.dtype = torch.bfloat16
    if args.warmup < 0 or args.repeats < 1:
        parser.error('warmup must be >= 0 and repeats must be >= 1')
    if args.layer < 0:
        parser.error('layer must be >= 0')
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        reason = 'CUDA is unavailable' if device.type == 'cuda' else f'device is {device.type}'
        print(f'SKIP: {reason}; native packed FlashAttention requires a CUDA GPU.')
        return 1 if args.require_native else 2

    from kai_model import varlen, varlen_attention
    from training import qwen
    from .benchmark_utils import benchmark_revision

    revision = benchmark_revision(args.model, args.revision or qwen.REVISIONS.get(args.model))
    model = qwen.load_model(
        args.model, revision, dtype=args.dtype, attention_backend='eager').to(device)
    modules = [module for module in model.modules() if varlen._kind(module) == 'attention']
    if args.layer >= len(modules):
        raise ValueError(f'full-attention layer index {args.layer} is out of range; found {len(modules)}')
    module = modules[args.layer]
    module.kai_varlen_attention_backend = 'native'
    report = varlen_attention.probe(module, device, args.dtype, training=True)
    if not report.native_available:
        reason = report.reason
        print(f'SKIP: {reason}')
        return 1 if args.require_native else 2

    base = _project_qkv(
        torch, model, module, args.lengths, dtype=args.dtype, device=device, seed=args.seed)
    cu = base[3]
    maximum = max(args.lengths)
    total_tokens = sum(args.lengths)
    environment = _environment(torch, device)

    module.kai_varlen_attention_backend = 'segmented-sdpa'
    baseline = _measure(
        torch, module, base[:3], cu, maximum, device=device, total_tokens=total_tokens,
        warmup=args.warmup, repeats=args.repeats)
    module.kai_varlen_attention_backend = 'native'
    native = _measure(
        torch, module, base[:3], cu, maximum, device=device, total_tokens=total_tokens,
        warmup=args.warmup, repeats=args.repeats, native_backend=report.native_backend)
    if native['native_varlen_calls'] != args.repeats:
        raise RuntimeError(
            f"expected {args.repeats} native varlen calls, observed {native['native_varlen_calls']}")
    try:
        numerical = _numerical(torch, module, base[:3], cu, maximum, device=device)
    except (FloatingPointError, NumericalCheckError) as error:
        print(f'FAIL: {error}')
        return 1

    trace_path = None
    if args.trace:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        module.kai_varlen_attention_backend = 'native'
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True) as profiler:
            _run_once(torch, module, base[:3], cu, maximum, device=device)
        profiler.export_chrome_trace(str(args.trace))
        trace_path = str(args.trace)

    result = dict(
        status='ok', model=args.model, revision=revision,
        dtype=str(args.dtype).removeprefix('torch.'), device=str(device),
        lengths=args.lengths, total_tokens=total_tokens, layer=args.layer,
        warmup=args.warmup, repeats=args.repeats, seed=args.seed,
        environment=environment, probe=report.to_dict(),
        runs=[dict(backend=varlen_attention.SEGMENTED_BACKEND, **baseline),
              dict(backend=varlen_attention.NATIVE_BACKEND, **native)],
        numerical=numerical, trace=trace_path,
    )
    _print_results(result)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(f'\nSaved {args.json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
