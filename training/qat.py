"""Full-model QAT for a llama.cpp Q4_0 CPU target. Only active in the explicit qat stage."""
from types import MethodType

import torch
from torch.nn import functional as F

BLOCK = 32


@torch.no_grad()
def q4_0(weight):
    """Round-trip signed 32-weight blocks through the GGML Q4_0 reference grid.

    Emulate the F16 conversion boundary, first maximum by magnitude, signed scale,
    asymmetric integer range [-8, 7], truncation after adding 8.5, and stored F16 scale.
    Returns a dequantized tensor for training, NOT a serialized quantized model.
    """
    if weight.ndim != 2 or weight.shape[-1] % BLOCK:
        raise ValueError('Q4_0 requires matrices with input width divisible by 32')
    rows = weight.to(torch.float16).float().reshape(-1, BLOCK)
    signed_peak = rows.gather(1, rows.abs().argmax(dim=1, keepdim=True))
    scale = signed_peak / -8
    inverse = torch.where(scale == 0, 0., scale.reciprocal())
    codes = (rows * inverse + 8.5).trunc_().clamp_(0, 15).sub_(8)
    restored = codes * scale.half().float()
    return restored.reshape_as(weight).to(weight.dtype)


class StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight):
        return q4_0(weight)

    @staticmethod
    def backward(ctx, gradient):
        return gradient


def full_forward(layer, x):
    """Round the current trainable weight, never overwrite the FP32 master."""
    return F.linear(x, StraightThrough.apply(layer.weight), layer.bias)


def enable_full(model):
    """One hook per physical decoder projection, including shared Loop weights."""
    if not getattr(model, '_lai_full', False) or getattr(model, '_lai_qat', False):
        raise ValueError('Expected a fresh full-training model')
    host = hasattr(model, '_lai_host_weights')
    active, ignored = [], []
    for name, layer in model.model.named_modules():
        if not isinstance(layer, torch.nn.Linear):
            continue
        if layer.in_features % BLOCK:
            ignored.append(name)
            continue
        if not layer.weight.requires_grad or layer.weight.dtype != (torch.bfloat16 if host else torch.float32):
            raise ValueError(f'Unexpected full QAT weight for {name}')
        if not host:
            layer.forward = MethodType(full_forward, layer)
        active.append(name)
    if not active:
        raise ValueError('No Q4_0-compatible decoder projections')
    if host:
        from .tpu_full import record_qat
        record_qat(model)
    model._lai_qat = True
    return dict(scheme='full-q4_0-f16-grid-ste-v1', block_size=BLOCK, projections=active,
                frozen=0, non_aligned=ignored, simulation='decoder-linear-weights-only')
