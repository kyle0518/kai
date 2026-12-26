"""Benchmark segmented versus native packed GDN at a fixed decoder-token count.

This script is offline: with no ``--model`` it constructs a real tiny Qwen3.5
Gated DeltaNet module; ``--model`` accepts only a local checkpoint directory.
It never downloads weights or installs packages.  Run it in an isolated CUDA
environment, not on the shared CPU development machine.
"""
import argparse
import json
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch

import torch

from kai_model import s0, varlen, varlen_gdn


def _partition(total, count, *, long_tail=False):
    if total < count:
        raise ValueError('tokens must be at least the number of samples')
    if count == 1:
        return [total]
    if not long_tail:
        base, remainder = divmod(total, count)
        return [base + 1] * remainder + [base] * (count - remainder)
    weights = [1. / (index + 1) ** 1.35 for index in range(count)]
    available = total - count
    raw = [available * weight / sum(weights) for weight in weights]
    lengths = [1 + int(value) for value in raw]
    difference = total - sum(lengths)
    while difference > 0:
        lengths[difference % count] += 1
        difference -= 1
    while difference < 0:
        index = max(range(count), key=lengths.__getitem__)
        if lengths[index] == 1:
            raise ValueError('could not construct long-tail partition')
        lengths[index] -= 1
        difference += 1
    return lengths


def _ranges(lengths):
    boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
    return tuple(zip(boundaries[:-1], boundaries[1:])), boundaries


def _tiny_module(*, learned_s0, device, dtype):
    from transformers import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    config = Qwen3_5Config(text_config=dict(
        hidden_size=256, intermediate_size=512, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_key_head_dim=32, linear_value_head_dim=32,
        linear_num_key_heads=4, linear_num_value_heads=8,
        linear_conv_kernel_dim=4, layer_types=['linear_attention'],
        rope_parameters=dict(rope_type='default', rope_theta=10000000,
                             mrope_section=[1, 1, 0], partial_rotary_factor=.25),
    )).text_config
    module = Qwen3_5GatedDeltaNet(config, 0)
    if learned_s0:
        module.__class__ = s0.S0DeltaNet
        module.kai_s0 = torch.nn.Parameter(torch.randn(
            module.num_v_heads, module.head_k_dim, module.head_v_dim) * .1)
    return module.to(device=device, dtype=dtype)


def _local_module(path, *, device, dtype):
    if not Path(path).is_dir():
        raise ValueError('--model must be a local checkpoint directory; Hub downloads are disabled')
    from training import qwen

    model = qwen.load_model(path, dtype=dtype, attention_backend='eager')
    modules = [module for module in model.modules() if varlen._kind(module) == 'linear']
    if not modules:
        raise ValueError('local checkpoint has no Qwen3.5 Gated DeltaNet module')
    return modules[0].to(device=device, dtype=dtype)


def _zero_grad(module, hidden):
    module.zero_grad(set_to_none=True)
    hidden.grad = None


def _segmented_forward(module, hidden, ranges):
    return torch.cat([
        varlen._unwrapped_forward(module, 'linear')(
            hidden[:, start:end], cache=None, attention_mask=None)
        for start, end in ranges
    ], dim=1)


def _first_call(function, device):
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    function()
    torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 1000


def _steady(function, *, device, warmup, repeats):
    for _ in range(warmup):
        function()
    torch.cuda.synchronize(device)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000)
    return dict(first_compile_ms=None, median_ms=median(samples), samples_ms=samples,
                tokens_per_second=None)


def _call_counts(module, function):
    ops = varlen_gdn._ops(module)
    counts = dict(conv=0, gdn=0)
    original_conv = ops.causal_conv1d_forward
    original_gdn = ops.torch_chunk_gated_delta_rule

    def conv(*args, **kwargs):
        counts['conv'] += 1
        return original_conv(*args, **kwargs)

    def gdn(*args, **kwargs):
        counts['gdn'] += 1
        return original_gdn(*args, **kwargs)

    with patch.object(ops, 'causal_conv1d_forward', conv), patch.object(
            ops, 'torch_chunk_gated_delta_rule', gdn):
        function()
    torch.cuda.synchronize(next(module.parameters()).device)
    return counts


def _correctness(module, hidden, ranges, prepared, capability):
    native_hidden = hidden.detach().clone().requires_grad_()
    segmented_hidden = hidden.detach().clone().requires_grad_()
    native = varlen_gdn.forward_packed(
        module, native_hidden, cu_seqlens=prepared.cu_seqlens,
        max_seqlen=prepared.max_seqlen, ranges=ranges,
        prepared=prepared, capability=capability)
    segmented = _segmented_forward(module, segmented_hidden, ranges)
    native_loss = native.float().square().mean()
    segmented_loss = segmented.float().square().mean()
    native_loss.backward()
    segmented_loss.backward()
    if native_hidden.grad is None or segmented_hidden.grad is None:
        raise RuntimeError('packed correctness check is missing an input gradient')
    if not torch.isfinite(native_hidden.grad).all().item() or not torch.isfinite(segmented_hidden.grad).all().item():
        raise FloatingPointError('packed correctness check found a non-finite input gradient')
    output_abs = (native.float() - segmented.float()).abs().max().item()
    input_abs = (native_hidden.grad.float() - segmented_hidden.grad.float()).abs().max().item()
    atol, rtol = varlen_gdn._tolerances(hidden.dtype)
    torch.testing.assert_close(native, segmented, atol=atol, rtol=rtol)
    torch.testing.assert_close(native_hidden.grad, segmented_hidden.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(native_loss, segmented_loss, atol=atol, rtol=rtol)
    parameter_abs = 0.
    # Both backwards populated the same parameter objects; compare cloned
    # gradients by rerunning each path with autograd.grad instead.
    _zero_grad(module, native_hidden)
    _zero_grad(module, segmented_hidden)
    native_grads = torch.autograd.grad(
        varlen_gdn.forward_packed(
            module, native_hidden, cu_seqlens=prepared.cu_seqlens,
            max_seqlen=prepared.max_seqlen, ranges=ranges,
            prepared=prepared, capability=capability).float().square().mean(),
        tuple(module.parameters()))
    segmented_grads = torch.autograd.grad(
        _segmented_forward(module, segmented_hidden, ranges).float().square().mean(),
        tuple(module.parameters()))
    for left, right in zip(native_grads, segmented_grads, strict=True):
        if (left is None) != (right is None):
            raise RuntimeError('packed correctness check found a missing parameter gradient')
        if left is not None:
            if not torch.isfinite(left).all().item() or not torch.isfinite(right).all().item():
                raise FloatingPointError('packed correctness check found a non-finite parameter gradient')
            torch.testing.assert_close(left, right, atol=atol, rtol=rtol)
            parameter_abs = max(parameter_abs, (left.float() - right.float()).abs().max().item())
    nonfinite = int((~torch.isfinite(native)).sum().item())
    if nonfinite or not torch.isfinite(native_loss).item() or not torch.isfinite(segmented_loss).item():
        raise FloatingPointError('packed correctness check found a non-finite output or loss')
    _zero_grad(module, native_hidden)
    _zero_grad(module, segmented_hidden)
    return dict(output_max_abs=output_abs, input_gradient_max_abs=input_abs,
                parameter_gradient_max_abs=parameter_abs,
                loss_abs=abs(native_loss.item() - segmented_loss.item()), nonfinite=nonfinite)


def _measure(module, hidden, function, *, warmup, repeats, tokens):
    _zero_grad(module, hidden)
    torch.cuda.reset_peak_memory_stats(hidden.device)
    result = _steady(function, device=hidden.device, warmup=warmup, repeats=repeats)
    result['tokens_per_second'] = tokens * 1000 / result['median_ms']
    result['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(hidden.device)
    result['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(hidden.device)
    return result


def _mib(value):
    return value / 2**20


def run_case(module, *, name, lengths, dtype, warmup, repeats):
    device = next(module.parameters()).device
    ranges, boundaries = _ranges(lengths)
    total = sum(lengths)
    hidden = torch.linspace(-.2, .2, total * module.hidden_size, device=device, dtype=dtype)
    hidden = hidden.reshape(1, total, module.hidden_size).requires_grad_()
    cu = torch.tensor(boundaries, dtype=torch.int32, device=device)
    prepared = varlen_gdn.prepare(
        total=total, device=device, cu_seqlens=cu, max_seqlen=max(lengths), ranges=ranges)
    capability = varlen_gdn.probe(module, device, dtype, training=True, _execute=False)
    if not capability['available']:
        raise varlen_gdn.NativeGDNUnavailable(capability)

    def native():
        _zero_grad(module, hidden)
        output = varlen_gdn.forward_packed(
            module, hidden, cu_seqlens=cu, max_seqlen=max(lengths), ranges=ranges,
            prepared=prepared, capability=capability)
        output.float().square().mean().backward()

    def segmented():
        _zero_grad(module, hidden)
        _segmented_forward(module, hidden, ranges).float().square().mean().backward()

    try:
        native_first = _first_call(native, device)
        segmented_first = _first_call(segmented, device)
    except (RuntimeError, ValueError, TypeError, NotImplementedError) as error:
        reason = varlen_gdn._operator_error(error)
        failure = dict(capability, available=False, available_forward=False,
                       available_backward=False, support='none', reason=reason,
                       actual_operators=[], validated=False)
        raise varlen_gdn.NativeGDNUnavailable(failure) from error

    validated = varlen_gdn.probe(module, device, dtype, training=True)
    if not validated['available']:
        raise varlen_gdn.NativeGDNUnavailable(validated)
    correctness = _correctness(module, hidden, ranges, prepared, validated)
    native_counts = _call_counts(module, native)
    segmented_counts = _call_counts(module, segmented)
    native_timing = _measure(module, hidden, native, warmup=warmup, repeats=repeats, tokens=total)
    segmented_timing = _measure(
        module, hidden, segmented, warmup=warmup, repeats=repeats, tokens=total)
    native_timing['first_compile_ms'] = native_first
    segmented_timing['first_compile_ms'] = segmented_first
    return dict(
        case=name, lengths=lengths, samples=len(lengths), tokens=total,
        native=dict(**native_timing, calls=native_counts),
        segmented=dict(**segmented_timing, calls=segmented_counts),
        speedup=segmented_timing['median_ms'] / native_timing['median_ms'],
        correctness=correctness, probe=validated)


def _print_row(case, path, row):
    print(
        f"{case:10s} {path:9s} first={row['first_compile_ms']:9.2f} ms "
        f"median={row['median_ms']:8.3f} ms {row['tokens_per_second']:10.1f} tok/s "
        f"alloc={_mib(row['peak_allocated_bytes']):8.1f} MiB "
        f"reserved={_mib(row['peak_reserved_bytes']):8.1f} MiB "
        f"conv={row['calls']['conv']:2d} gdn={row['calls']['gdn']:2d}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', help='local Qwen3.5 checkpoint directory (no Hub access)')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dtype', default='bfloat16',
                        choices=('float32', 'float16', 'bfloat16'))
    parser.add_argument('--tokens', type=int, default=4096)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--s0', action='store_true', help='benchmark a learned nonzero S0')
    parser.add_argument('--json', type=Path, help='optional small JSON metrics file')
    args = parser.parse_args(argv)
    if args.tokens < 32 or args.warmup < 0 or args.repeats < 1:
        parser.error('tokens must be >= 32, warmup >= 0 and repeats >= 1')
    if args.model and args.s0:
        parser.error('--s0 is currently available for the tiny random module only')
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    if device.type != 'cuda' or not torch.cuda.is_available():
        print('SKIP: native packed GDN benchmarking requires an available CUDA device')
        return 2
    torch.set_num_threads(1)
    torch.manual_seed(31)
    module = (_local_module(args.model, device=device, dtype=dtype) if args.model
              else _tiny_module(learned_s0=args.s0, device=device, dtype=dtype))
    module.train()
    for parameter in module.parameters():
        parameter.requires_grad_(True)

    report = dict(tokens=args.tokens, dtype=str(dtype), device=str(device),
                  warmup=args.warmup, repeats=args.repeats, model=args.model or 'tiny-random',
                  runs=[])
    cases = [('1', _partition(args.tokens, 1)),
             ('8', _partition(args.tokens, 8)),
             ('32', _partition(args.tokens, 32)),
             ('long-tail', _partition(args.tokens, 32, long_tail=True))]
    print(f"native packed GDN benchmark | {args.tokens} tokens | {device} | {dtype} | "
          f"warmup={args.warmup} repeats={args.repeats}", flush=True)
    print(f"{'case':10s} {'path':9s} {'first compile':>13s} {'median':>13s} {'tokens/s':>11s} "
          f"{'peak alloc':>11s} {'peak reserved':>13s} {'calls':>10s}", flush=True)
    try:
        for name, lengths in cases:
            result = run_case(module, name=name, lengths=lengths, dtype=dtype,
                              warmup=args.warmup, repeats=args.repeats)
            report['runs'].append(result)
            _print_row(name, 'native', result['native'])
            _print_row(name, 'segmented', result['segmented'])
            correctness = result['correctness']
            print(f"  speedup={result['speedup']:.3f}x output_max_abs={correctness['output_max_abs']:.6g} "
                  f"input_grad_max_abs={correctness['input_gradient_max_abs']:.6g} "
                  f"param_grad_max_abs={correctness['parameter_gradient_max_abs']:.6g} "
                  f"loss_abs={correctness['loss_abs']:.6g} nonfinite={correctness['nonfinite']}", flush=True)
    except varlen_gdn.NativeGDNUnavailable as error:
        print(varlen_gdn.format_report(error.report))
        return 2
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(f'Saved {args.json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
