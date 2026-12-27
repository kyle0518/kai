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
