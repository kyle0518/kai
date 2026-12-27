"""Small hybrid and MoE delta layers with common segment boundaries."""
import torch


def _config(*, moe=False):
    from transformers import Qwen3_5Config, Qwen3_5MoeTextConfig

    options = dict(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_key_head_dim=8, linear_value_head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_conv_kernel_dim=4, layer_types=['linear_attention'],
        rope_parameters=dict(rope_type='default', rope_theta=10000000,
                             mrope_section=[1, 1, 0], partial_rotary_factor=.25),
    )
    if moe:
        return Qwen3_5MoeTextConfig(
            **options, moe_intermediate_size=16, shared_expert_intermediate_size=16,
            num_experts=2, num_experts_per_tok=1)
    return Qwen3_5Config(text_config=options).text_config


def _module(*, learned_s0=False, moe=False, device='cpu', dtype=torch.float32):
    from kai_model import s0

    if moe:
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet

        module = Qwen3_5MoeGatedDeltaNet(_config(moe=True), 0)
        start_class = s0.S0MoeDeltaNet
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

        module = Qwen3_5GatedDeltaNet(_config(), 0)
        start_class = s0.S0DeltaNet
    if learned_s0:
        module.__class__ = start_class
        module.kai_s0 = torch.nn.Parameter(torch.randn(
            module.num_v_heads, module.head_k_dim, module.head_v_dim) * .1)
    return module.to(device=device, dtype=dtype)


def _ranges(lengths):
    boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
    return tuple(zip(boundaries[:-1], boundaries[1:]))


def _metrics(actual, expected):
    actual = actual.float()
    expected = expected.float()
    nonfinite = int((~torch.isfinite(actual)).sum().item() + (~torch.isfinite(expected)).sum().item())
    if nonfinite:
        raise AssertionError(f'{nonfinite} non-finite values')
    difference = (actual - expected).abs()
    max_abs = difference.max().item() if difference.numel() else 0.
    max_relative = (difference / (expected.abs() + 1e-12)).max().item() if difference.numel() else 0.
    return dict(max_abs=max_abs, max_relative=max_relative, nonfinite=nonfinite)
