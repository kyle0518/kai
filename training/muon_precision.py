"""FP32 Newton–Schulz fallback for the pinned PyTorch Muon implementation."""
from functools import partial

import torch
from torch.optim._muon import _adjust_lr


def fp32_newton_schulz(gradient, coefficients, steps, eps):
    if steps >= 100 or gradient.ndim != 2 or len(coefficients) != 3:
        raise ValueError('Muon Newton–Schulz requires a 2D direction, three coefficients and fewer than 100 iterations')
    a, b, c = coefficients
    transposed = gradient.size(0) > gradient.size(1)
    # The upstream BF16 cast makes a new tensor. Keep that property in FP32:
    # with Nesterov off, normalizing the input would otherwise mutate momentum.
    with torch.autocast(gradient.device.type, enabled=False):
        x = gradient.to(dtype=torch.float32, copy=True)
        if transposed:
            x = x.T
        x.div_(x.norm().clamp(min=eps))
        for _ in range(steps):
            gram = x @ x.T
            update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
            x = torch.addmm(x, update, x, beta=a)
            # The next Newton-Schulz round needs neither previous Gram.
            del gram, update
    return x.T if transposed else x


class FP32Muon(torch.optim.Muon):
    """Use the native parameter groups and momentum state with FP32 matrix math."""

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params, grads, buffers = [], [], []
            self._init_group(group, params, grads, buffers)
            lr = float(group['lr'])
            momentum = group['momentum']
            for param, grad, buf in zip(params, grads, buffers, strict=True):
                buf.lerp_(grad, 1 - momentum)
                direction = grad.lerp(buf, momentum) if group['nesterov'] else buf
                update = fp32_newton_schulz(direction, group['ns_coefficients'], group['ns_steps'], group['eps'])
                param.mul_(1 - lr * group['weight_decay'])
                param.add_(update, alpha=-_adjust_lr(lr, group['adjust_lr_fn'], param.shape))
                # Do not overlap a finished matrix with the next update.
                del direction, update
        return loss


def muon_class(*, sharded, compute_dtype):
    if compute_dtype not in ('bf16', 'fp32'):
        raise ValueError(f'Unknown Muon orthogonalization precision: {compute_dtype}')
    if sharded:
        from .fsdp_optimizers import ShardedMuon

        return partial(ShardedMuon, compute_dtype=compute_dtype)
    return FP32Muon if compute_dtype == 'fp32' else torch.optim.Muon
