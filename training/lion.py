"""Evolved Sign Momentum (Lion; Chen et al., arXiv:2302.06675, Algorithm 2)."""
from math import isfinite, prod

import torch
from torch.distributed.tensor import DTensor


CHUNK_ELEMENTS = 1 << 20


def scratch_bytes(shape):
    row = prod(shape[1:]) if shape else 1
    return 4 * min(prod(shape), max(row, CHUNK_ELEMENTS))


class Lion(torch.optim.Optimizer):
    """One momentum tensor, with a bounded temporary for large embedding tables."""

    def __init__(self, params, lr, betas=(0.9, 0.99), weight_decay=0.0):
        if not (isfinite(lr) and lr > 0 and isfinite(weight_decay) and weight_decay >= 0):
            raise ValueError('Lion requires a positive finite LR and nonnegative finite weight decay')
        if len(betas) != 2 or not all(0 <= beta < 1 for beta in betas):
            raise ValueError('Lion betas must be a pair in [0, 1)')
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, decay = group['lr'], group['weight_decay']
            beta1, beta2 = group['betas']
            for param in group['params']:
                grad = param.grad
                if grad is None:
                    continue
                state = self.state[param]
                if 'exp_avg' not in state:
                    state['exp_avg'] = torch.zeros_like(param)
                avg = state['exp_avg']
                if isinstance(param, DTensor):
                    # The rule is pointwise; no all-gather/reductions. The
                    # momentum itself stays a DTensor for FSDP checkpointing.
                    param, grad, avg = param.to_local(), grad.to_local(), avg.to_local()
                if grad.is_sparse:
                    raise RuntimeError('Lion requires dense gradients')
                if not param.numel():
                    continue
                rows = max(1, CHUNK_ELEMENTS // max(1, prod(param.shape[1:])))
                chunks = (zip(param.split(rows), grad.split(rows), avg.split(rows), strict=True)
                          if param.ndim else ((param, grad, avg),))
                for weight, gradient, momentum in chunks:
                    direction = momentum.mul(beta1).add_(gradient, alpha=1 - beta1).sign_()
                    if decay:
                        weight.mul_(1 - lr * decay)
                    weight.add_(direction, alpha=-lr)
                    momentum.mul_(beta2).add_(gradient, alpha=1 - beta2)
                    # Bound live scratch to one chunk, including allocation
                    # of the following chunk's direction.
                    del direction
        return loss
