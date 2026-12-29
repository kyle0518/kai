"""Bounded, summed linear cross entropy with a tied, bias-free output matrix."""
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F


def _compute_type(rows, weight):
    device = rows.device.type
    return torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else weight.dtype


class _Streamed(torch.autograd.Function):
    """Compute first derivatives while each logit tile is resident.

    The loss is a sum. Its upstream gradient (including token normalization
    and any MTP coefficient) is a scalar, so it can be applied in backward.
    Only dX and dW survive the forward, regardless of the number of tiles.
    """

    @staticmethod
    def forward(ctx, rows, weight, targets, size, dtype):
        with torch.autocast(rows.device.type, enabled=False):
            matrix = weight.to(dtype)
            dx = torch.empty_like(rows, memory_format=torch.contiguous_format) if ctx.needs_input_grad[0] else None
            dw = torch.empty_like(matrix, dtype=torch.float32, memory_format=torch.contiguous_format) \
                if ctx.needs_input_grad[1] else None
            total = rows.new_zeros((), dtype=torch.float32)
            for start in range(0, len(targets), size):
                part = slice(start, start + size)
                x, y = rows[part].to(dtype), targets[part]
                logp = F.log_softmax(F.linear(x, matrix), dim=-1, dtype=torch.float32)
                total.add_(F.nll_loss(logp, y, ignore_index=-100, reduction='sum'))
                # One label per row. This also supports interior ignored labels
                # without consulting a CUDA scalar or allocating a one-hot tile.
                grad = logp.exp_()
                grad.scatter_add_(1, y.clamp_min(0)[:, None], grad.new_full((len(y), 1), -1))
                grad.masked_fill_(y.eq(-100)[:, None], 0)
                grad = grad.to(dtype)
                if dx is not None:
                    if dx.dtype == dtype:
                        torch.mm(grad, matrix, out=dx[part])
                    else:
                        dx[part].copy_(grad @ matrix)
                if dw is not None:
                    if dtype == torch.float32:
                        # GEMM directly into the running dW buffer. A separate
                        # vocabulary by hidden matrix per tile is very costly.
                        dw.addmm_(grad.T, x, beta=int(start != 0))
                    elif start:
                        dw.add_(grad.T @ x)
                    else:
                        dw.copy_(grad.T @ x)
                del logp, grad
            if dx is not None:
                dx._kai_offload_owned_activation = True
            ctx.save_for_backward(dx, dw)
            ctx.weight_dtype = weight.dtype
            return total

    @staticmethod
    @once_differentiable
    def backward(ctx, scale):
        dx, dw = ctx.saved_tensors
        # Do not mutate the saved derivatives. Retained graphs can be reused.
        return (None if dx is None else dx * scale,
                None if dw is None else (dw * scale).to(ctx.weight_dtype),
                None, None, None)


def streamed(head, rows, targets, size):
    dtype = _compute_type(rows, head.weight)
    if head.bias is not None or dtype not in (torch.float32, torch.bfloat16):
        raise ValueError('Streamed CE requires a bias-free FP32 or BF16 output projection')
    if not torch.is_grad_enabled() or not (head.weight.requires_grad or rows.requires_grad):
        return sum(F.cross_entropy(head(x).float(), y, reduction='sum', ignore_index=-100)
                   for x, y in zip(rows.split(size), targets.split(size), strict=True))
    return _Streamed.apply(rows, head.weight, targets, size, dtype)


class _SharedStreamed(torch.autograd.Function):
    """One summed, weighted LM-head derivative for all NTP/MTP objectives.

    The raw NTP and aggregate auxiliary losses remain logging-only outputs.
    Only the combined scalar participates in backward, so objective weights
    can be applied before dW accumulation (the global scaler is still applied
    by autograd). The tied parameter uses an ordinary autograd gradient, not
    a manual .grad mutation, including during distributed accumulation.
    """

    @staticmethod
    def forward(ctx, rows, weight, targets, lengths, coefficient, size, dtype):
        with torch.autocast(rows.device.type, enabled=False):
            matrix = weight.to(dtype)
            dx = torch.empty_like(rows, dtype=torch.float32, memory_format=torch.contiguous_format) if ctx.needs_input_grad[0] else None
            dw = torch.empty_like(matrix, dtype=torch.float32, memory_format=torch.contiguous_format) \
                if ctx.needs_input_grad[1] else None
            losses, offset, started = [], 0, False
            for objective, length in enumerate(lengths):
                alpha = 1. if objective == 0 else coefficient
                total = rows.new_zeros((), dtype=torch.float32)
                for start in range(offset, offset + length, size):
                    part = slice(start, min(start + size, offset + length))
                    x, y = rows[part].to(dtype), targets[part]
                    logp = F.log_softmax(F.linear(x, matrix), dim=-1, dtype=torch.float32)
                    total.add_(F.nll_loss(logp, y, ignore_index=-100, reduction='sum'))
                    grad = logp.exp_()
                    grad.scatter_add_(1, y.clamp_min(0)[:, None], grad.new_full((len(y), 1), -1))
                    grad.masked_fill_(y.eq(-100)[:, None], 0)
                    grad = grad.to(dtype)
                    if dx is not None:
                        if dx.dtype == dtype:
                            torch.mm(grad, matrix, out=dx[part])
                        else:
                            dx[part].copy_(grad @ matrix)
                        if alpha != 1.:
                            dx[part].mul_(alpha)
                    if dw is not None:
                        if dtype == torch.float32:
                            # GEMM epilogue accumulates directly into ONE FP32
                            # buffer across tiles and horizons, without an
                            # extra vocabulary-sized product or per-head dW.
                            dw.addmm_(grad.T, x, beta=int(started), alpha=alpha)
                        elif started:
                            dw.add_(grad.T @ x, alpha=alpha)
                        else:
                            dw.copy_(grad.T @ x).mul_(alpha)
                        started = True
                    del logp, grad
                losses.append(total)
                offset += length
            if dw is not None and not started:
                dw.zero_()
            auxiliary = sum(losses[1:], rows.new_zeros((), dtype=torch.float32))
            components = torch.stack((losses[0], auxiliary))
            if dx is not None:
                dx._kai_offload_owned_activation = True
            ctx.save_for_backward(dx, dw)
            ctx.weight_dtype = weight.dtype
            ctx.rows_dtype = rows.dtype
            ctx.mark_non_differentiable(components)
            return losses[0] + coefficient * auxiliary, components

    @staticmethod
    @once_differentiable
    def backward(ctx, scale, unused_components):
        dx, dw = ctx.saved_tensors
        # Preserve retained-graph semantics. Only ONE shared dW is scaled.
        return (None if dx is None else (dx * scale).to(ctx.rows_dtype),
                None if dw is None else (dw * scale).to(ctx.weight_dtype),
                None, None, None, None, None)


def shared_streamed(head, rows, targets, lengths, coefficient, size):
    dtype = _compute_type(rows, head.weight)
    if head.bias is not None or dtype not in (torch.float32, torch.bfloat16):
        raise ValueError('Streamed CE requires a bias-free FP32 or BF16 output projection')
    if not torch.is_grad_enabled() or not (head.weight.requires_grad or rows.requires_grad):
        parts = [streamed(head, x, y, size) if len(y) else
                 F.cross_entropy(head(x).float(), y, reduction='sum', ignore_index=-100)
                 for x, y in zip(rows.split(lengths), targets.split(lengths), strict=True)]
        auxiliary = sum(parts[1:], rows.new_zeros((), dtype=torch.float32))
        return parts[0] + coefficient * auxiliary, torch.stack((parts[0], auxiliary)).detach()
    return _SharedStreamed.apply(rows, head.weight, targets, lengths, coefficient, size, dtype)


@lru_cache(maxsize=1)
def cut_kernel():
    try:
        from cut_cross_entropy import linear_cross_entropy
    except (ImportError, OSError) as error:
        raise RuntimeError('Cut CE requires cut-cross-entropy with CUDA and Triton support') from error
    return linear_cross_entropy


def cut(head, rows, targets):
    """Use Apple's CCE kernels with FP32 accumulators and no gradient filtering."""
    if (not rows.is_cuda or head.bias is not None or _compute_type(rows, head.weight) != torch.bfloat16
            or torch.cuda.get_device_capability(rows.device)[0] < 8):
        raise ValueError('Cut CE requires CUDA SM80+, BF16 and a bias-free projection')
    with torch.cuda.device(rows.device), torch.autocast('cuda', enabled=False):
        return cut_kernel()(rows.bfloat16().contiguous(), head.weight.bfloat16(), targets.contiguous(),
                            impl='cce', reduction='sum', shift=0, ignore_index=-100,
                            filter_eps=None, accum_e_fp32=True, accum_c_fp32=True)
