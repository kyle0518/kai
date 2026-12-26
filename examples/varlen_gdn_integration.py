"""Offline integration demo for the optional native packed-GDN call site.

Run from a KAI checkout with its training environment::

    .venv/bin/python -m examples.varlen_gdn_integration --device cpu --mode auto
    .venv/bin/python -m examples.varlen_gdn_integration --device cuda --mode native --s0

The script builds a real random Qwen3.5 Gated DeltaNet module.  It never loads a
Hub model or downloads weights.  ``varlen.attach`` installs the existing wrapper;
``varlen_gdn.attach`` replaces only its packed linear-attention call site.
"""
import argparse

import torch
from transformers import Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

from kai_model import s0, varlen, varlen_gdn


def tiny_module(*, learned_s0):
    config = Qwen3_5Config(text_config=dict(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_key_head_dim=8, linear_value_head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=2,
        linear_conv_kernel_dim=4, layer_types=['linear_attention'],
        rope_parameters=dict(rope_type='default', rope_theta=10000000,
                             mrope_section=[1, 1, 0], partial_rotary_factor=.25),
    )).text_config
    module = Qwen3_5GatedDeltaNet(config, 0)
    if learned_s0:
        module.__class__ = s0.S0DeltaNet
        module.kai_s0 = torch.nn.Parameter(torch.randn(
            module.num_v_heads, module.head_k_dim, module.head_v_dim) * .1)
    return module


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--dtype', default='float32', choices=('float32', 'float16', 'bfloat16'))
    parser.add_argument('--mode', default='auto', choices=('auto', 'native', 'off'))
    parser.add_argument('--s0', action='store_true', help='use a nonzero learned initial state')
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is not available; use --device cpu --mode auto')
    torch.manual_seed(31)
    module = tiny_module(learned_s0=args.s0).to(device=device, dtype=dtype).eval()
    varlen.attach(module)
    try:
        summary = varlen_gdn.attach(module, mode=args.mode)
    except varlen_gdn.NativeGDNUnavailable as error:
        print(varlen_gdn.format_report(error.report))
        return 2

    ranges = ((0, 5), (5, 8), (8, 10))
    cu = torch.tensor([0, 5, 8, 10], dtype=torch.int32, device=device)
    hidden = torch.randn(1, 10, module.hidden_size, device=device, dtype=dtype)
    prepared = varlen_gdn.prepare(
        total=10, device=device, cu_seqlens=cu, max_seqlen=5, ranges=ranges)
    with torch.no_grad(), varlen_gdn.prepared_scope(prepared):
        actual = module(hidden, cu_seqlens=cu, max_seqlen=5,
                        kai_seq_ranges=ranges, use_cache=False)
        expected = torch.cat([
            varlen._unwrapped_forward(module, 'linear')(
                hidden[:, start:end], cache=None, attention_mask=None)
            for start, end in ranges
        ], dim=1)
    difference = (actual.float() - expected.float()).abs()
    nonfinite = int((~torch.isfinite(actual)).sum().item())
    if args.mode == 'off':
        print('probe skipped (mode off)')
    else:
        print(varlen_gdn.format_report(module._kai_varlen_gdn_probes[
            (str(hidden.device), str(hidden.dtype), bool(module.training), hasattr(module, 'kai_s0'))]))
    print(f"mode={args.mode} native_layers={summary['native']} segmented_layers={summary['segmented']}")
    print(f'output={tuple(actual.shape)} max_abs={difference.max().item():.6g} '
          f'nonfinite={nonfinite}')
    atol, rtol = varlen_gdn._tolerances(dtype)
    if nonfinite or not torch.allclose(actual, expected, atol=atol, rtol=rtol):
        print('FAIL: packed output is non-finite or differs from isolated stock forwards')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
