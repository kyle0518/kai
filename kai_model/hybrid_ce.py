"""Experimental FP32 shared CE: public Liger token loss, one accumulated dW.

Liger's public standalone CE receives only a private logits tile, never the
head parameter. Its first derivative is consumed immediately; no tile or
local autograd graph survives this outer forward. The outer autograd function
returns a normal tied-weight gradient (including FSDP/DDP reduction).
"""
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F


@lru_cache(maxsize=1)
def token_loss():
    try:
        from liger_kernel.transformers.cross_entropy import LigerCrossEntropyLoss
        return LigerCrossEntropyLoss(ignore_index=-100, reduction='sum')
    except (ImportError, OSError, TypeError) as error:
        raise RuntimeError('Hybrid CE requires the public Liger token cross-entropy API') from error


def _require_cuda(rows):
    if not rows.is_cuda:
        raise ValueError('Hybrid CE requires CUDA')


def _validate(head, rows):
    _require_cuda(rows)
    from .efficient_ce import _compute_type
    if (head.bias is not None or head.weight.dtype != torch.float32
            or rows.dtype != torch.float32 or _compute_type(rows, head.weight) != torch.float32):
        raise ValueError('Hybrid CE requires a bias-free FP32 projection (--mixed-precision off)')


def _tile(rows, weight, targets):
    """The public CE may overwrite logits. Supply only a disposable leaf."""
    logits = F.linear(rows, weight)
    with torch.enable_grad():
        leaf = logits.detach().requires_grad_(True)
        # This nested backward is immediate and its only saved tensors are
        # ephemeral tile buffers. Do not send them through the outer trainer's
        # saved-activation offload/recompute policy.
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
            loss = token_loss()(leaf, targets.contiguous())
            (gradient,) = torch.autograd.grad(loss, leaf)
    return loss.detach(), gradient.detach()


class _Hybrid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, weight, targets, lengths, coefficient, size):
        with torch.autocast(rows.device.type, enabled=False):
            dx = torch.empty_like(rows, memory_format=torch.contiguous_format) if ctx.needs_input_grad[0] else None
            dw = torch.empty_like(weight, memory_format=torch.contiguous_format) if ctx.needs_input_grad[1] else None
            losses, offset, started = [], 0, False
            for objective, length in enumerate(lengths):
                alpha = 1. if objective == 0 else coefficient
                total = rows.new_zeros(())
                for start in range(offset, offset + length, size):
                    part = slice(start, min(start + size, offset + length))
                    x, y = rows[part], targets[part]
                    loss, grad = _tile(x, weight, y)
                    total.add_(loss)
                    if dx is not None:
                        torch.mm(grad, weight, out=dx[part])
                        if alpha != 1.:
                            dx[part].mul_(alpha)
                    if dw is not None:
                        # Native FP32 GEMM accumulates directly into ONE head
                        # gradient, including MTP horizons. No mm-sized dW
                        # product, and no second projection in backward.
                        dw.addmm_(grad.T, x, beta=int(started), alpha=alpha)
                        started = True
                    del loss, grad
                losses.append(total)
                offset += length
            if dw is not None and not started:
                dw.zero_()
            auxiliary = sum(losses[1:], rows.new_zeros(()))
            components = torch.stack((losses[0], auxiliary))
            if dx is not None:
                dx._kai_offload_owned_activation = True
            ctx.save_for_backward(dx, dw)
            ctx.mark_non_differentiable(components)
            return losses[0] + coefficient * auxiliary, components

    @staticmethod
    @once_differentiable
    def backward(ctx, scale, unused_components):
        dx, dw = ctx.saved_tensors
        # Never mutate the saved derivatives (retain_graph/accumulation).
        return (None if dx is None else dx * scale,
                None if dw is None else dw * scale, None, None, None, None)


def hybrid(head, rows, targets, lengths, coefficient, size):
    """Return weighted summed CE and detached raw (NTP, MTP) sums."""
    _validate(head, rows)
    with torch.cuda.device(rows.device):
        return _on_device(head, rows, targets, lengths, coefficient, size)


def _on_device(head, rows, targets, lengths, coefficient, size):
    if not torch.is_grad_enabled() or not (head.weight.requires_grad or rows.requires_grad):
        with torch.autocast(rows.device.type, enabled=False):
            losses, offset = [], 0
            for length in lengths:
                total = rows.new_zeros(())
                for start in range(offset, offset + length, size):
                    part = slice(start, min(start + size, offset + length))
                    total.add_(token_loss()(head(rows[part]), targets[part].contiguous()))
                losses.append(total)
                offset += length
            auxiliary = sum(losses[1:], rows.new_zeros(()))
            return losses[0] + coefficient * auxiliary, torch.stack((losses[0], auxiliary)).detach()
    return _Hybrid.apply(rows, head.weight, targets, lengths, coefficient, size)
