"""Optimizer kernels for FSDP2's one-dimensional row-sharded DTensors.

Match the update rules in the pinned torch.optim, not an optimizer on each local
row block. Only tensor statistics are exchanged for Adafactor. Muon temporarily
reconstructs one direction matrix for Newton-Schulz in BF16 or FP32.
"""
from math import prod, sqrt

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz


def shard_pair(param):
    grad = param.grad
    if (not isinstance(param, DTensor) or param.placements != (Shard(0),)
            or (grad is not None and (not isinstance(grad, DTensor)
                                     or grad.placements != param.placements))):
        raise ValueError('KAI distributed optimizers require one-dimensional Shard(0) FSDP2 parameters')
    return param.to_local(), None if grad is None else grad.to_local()


def as_dtensor(local, param, *, shape=None, replicate=False):
    shape = torch.Size(param.shape if shape is None else shape)
    stride = (param.stride() if shape == param.shape
              else tuple(prod(shape[i + 1:]) for i in range(len(shape))))
    placement = (Replicate(),) if replicate else param.placements
    return DTensor.from_local(local, param.device_mesh, placement, run_check=False, shape=shape, stride=stride)


def sum_ranks(value, param):
    dist.all_reduce(value, group=param.device_mesh.get_group())
    return value


def closure_loss(closure):
    if closure is None:
        return None
    with torch.enable_grad():
        return closure()


class ShardedAdafactor(torch.optim.Adafactor):
    """Torch Adafactor with globally correct factored statistics on row shards."""

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure_loss(closure)
        for group in self.param_groups:
            for param in group['params']:
                if param.grad is None:
                    continue
                weight, grad = shard_pair(param)
                if group['maximize']:
                    grad = -grad
                state = self.state[param]
                if not state:
                    state['step'] = torch.zeros(())
                    if param.ndim > 1:
                        row_shape = (*param.shape[:-1], 1)
                        col_shape = (*param.shape[:-2], 1, param.shape[-1])
                        state['row_var'] = as_dtensor(weight.new_zeros((*weight.shape[:-1], 1)), param,
                                                      shape=row_shape)
                        state['col_var'] = as_dtensor(weight.new_zeros((*weight.shape[:-2], 1, weight.shape[-1])),
                                                      param, shape=col_shape, replicate=param.ndim == 2)
                    else:
                        state['variance'] = torch.zeros_like(param)
                state['step'].add_(1)
                step = state['step'].item()
                beta = step ** group['beta2_decay']
                # FP32 weights and grads; use tensor-wide RMS for relative LR and update clipping.
                weight_sq = weight.norm().square().reshape(1)
                eps1, eps2 = group['eps']
                eps1 = torch.finfo(weight.dtype).eps if eps1 is None else eps1
                if param.ndim > 1:
                    row = state['row_var'].to_local()
                    col = state['col_var'].to_local()
                    row.lerp_(grad.norm(dim=-1, keepdim=True).square_().div_(param.size(-1)), beta)
                    col_sums = grad.norm(dim=-2, keepdim=True).square_()
                    if param.ndim == 2:
                        # Shard(0) splits the reduced axis only for a two-dimensional matrix.
                        # Bundle the column reduction with row normalization and the weight RMS.
                        stats = torch.cat((weight_sq, row.sum().reshape(1), col_sums.reshape(-1)))
                        sum_ranks(stats, param)
                        weight_sq, row_mean = stats[0], stats[1] / param.size(-2)
                        col_sums = stats[2:].reshape_as(col)
                    else:
                        weight_sq = sum_ranks(weight_sq, param)[0]
                        row_mean = row.mean(dim=-2, keepdim=True)
                    col.lerp_(col_sums.div_(param.size(-2)), beta)
                    variance = row @ col
                    variance.div_(row_mean.clamp_(min=eps1))
                else:
                    weight_sq = sum_ranks(weight_sq, param)[0]
                    stat = state['variance'].to_local()
                    stat.lerp_(grad.square(), beta)
                    variance = stat.clone()
                lr = float(group['lr'])
                scale = max(eps2, sqrt(weight_sq.item() / param.numel())) * min(lr, 1 / sqrt(step))
                if group['weight_decay']:
                    weight.mul_(1 - lr * group['weight_decay'])
                update = variance.clamp_(min=eps1 * eps1).rsqrt_().mul_(grad)
                update_sq = sum_ranks(update.norm().square(), param)
                clip = max(1., sqrt(update_sq.item() / param.numel()) / group['d'])
                weight.add_(update, alpha=-scale / clip)
                # variance and update alias a full local scratch matrix.
                del variance, update
        return loss


class ShardedMuon(torch.optim.Muon):
    """Keep momentum sharded and temporarily gather only one update direction."""

    def __init__(self, *args, compute_dtype='bf16', **kwargs):
        super().__init__(*args, **kwargs)
        self._orthogonalize = _zeropower_via_newtonschulz
        if compute_dtype == 'fp32':
            from .muon_precision import fp32_newton_schulz

            self._orthogonalize = fp32_newton_schulz

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure_loss(closure)
        for group in self.param_groups:
            lr = float(group['lr'])
            momentum = group['momentum']
            for param in group['params']:
                if param.grad is None:
                    continue
                weight, grad = shard_pair(param)
                state = self.state[param]
                if not state:
                    state['momentum_buffer'] = torch.zeros_like(param)
                buf = state['momentum_buffer'].to_local()
                buf.lerp_(grad, 1 - momentum)
                direction = grad.lerp(buf, momentum) if group['nesterov'] else buf
                full = as_dtensor(direction, param).full_tensor()
                result = self._orthogonalize(full, group['ns_coefficients'], group['ns_steps'], group['eps'])
                mesh = param.device_mesh
                # DTensor row shards are consecutive torch.chunk slices, including empty tails.
                chunk = (param.size(0) + mesh.size() - 1) // mesh.size()
                begin = min(mesh.get_local_rank() * chunk, param.size(0))
                update = result.narrow(0, begin, weight.size(0))
                if group['weight_decay']:
                    weight.mul_(1 - lr * group['weight_decay'])
                weight.add_(update, alpha=-_adjust_lr(lr, group['adjust_lr_fn'], param.shape))
                # A narrow update still owns the whole gathered result.
                # Release all completed scratch before gathering another matrix.
                del direction, full, result, update
        return loss
