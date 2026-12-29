"""Compute a summed, full-vocabulary objective inside the model forward."""
from functools import lru_cache
from inspect import signature
from types import MethodType

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .loss_config import liger_chunk_mem_const, supports_liger_deferred


@lru_cache(maxsize=1)
def liger_loss():
    try:
        from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
        return LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction='sum', accum_dtype=torch.float32)
    except (ImportError, TypeError, OSError) as error:
        raise RuntimeError('Fused CE requires compatible liger-kernel and Triton with accum_dtype support') from error


@lru_cache(maxsize=1)
def liger_functional():
    try:
        from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
        if 'chunk_mem_const' not in signature(liger_fused_linear_cross_entropy).parameters:
            raise TypeError('missing chunk_mem_const')
        return liger_fused_linear_cross_entropy
    except (ImportError, TypeError, ValueError, OSError) as error:
        raise RuntimeError('Tuned fused CE requires Liger with public chunk_mem_const support '
                           '(use ./kai setup or --liger-chunk-mem-const 1)') from error


def _fused(head, rows, targets, policy, *, per_token=False):
    if not rows.is_cuda or head.bias is not None:
        raise ValueError('Fused CE requires a bias-free CUDA LM head')
    dtype = torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else head.weight.dtype
    if dtype not in (torch.float32, torch.bfloat16):
        raise ValueError('Fused CE requires BF16 or FP32')
    # Liger internally tiles the projection. Keep its operands in the same compute
    # dtype and let autograd return the tied weight gradient to the FP32 master.
    with torch.cuda.device(rows.device), torch.autocast('cuda', enabled=False):
        weight, inputs, labels = head.weight.to(dtype), rows.to(dtype).contiguous(), targets.contiguous()
        deferred = policy.get('liger_mode') == 'deferred'
        if deferred and not supports_liger_deferred(policy.get('liger_version')):
            raise ValueError('Deferred Liger CE requires liger-kernel >=0.8.7')
        if not deferred and policy.get('chunk_mem_const', 1) == 1:
            return liger_loss()(weight, inputs, labels)
        constant = liger_chunk_mem_const(inputs.shape[0], weight.shape[1], weight.shape[0], policy)
        result = liger_functional()(inputs, weight, labels, ignore_index=-100,
                                    reduction='none' if deferred else 'sum',
                                    accum_dtype=torch.float32, chunk_mem_const=constant)
        # Liger v0.8.7's per-token public API defers gradient computation
        # until backward; the upstream vector carries the true loss weights.
        return result if per_token or not deferred else result.sum()


def _compact(hidden, labels, lengths):
    # The packed trainer already gathers the exact supervised rows. External
    # callers may still supply flat labels containing ignored prompt positions.
    if labels.ndim == 1:
        rows = hidden.reshape(-1, hidden.size(-1))
        if lengths is not None and sum(lengths) == labels.numel():
            return rows, labels
        valid = labels.ne(-100)
        return rows[valid], labels[valid]
    # Trainer-supplied lengths are known on the host. Avoid a CUDA nonzero()
    # synchronization for the common rectangular and right-padded cases.
    width = labels.shape[1]
    if lengths is None:
        valid = labels.ne(-100)
        return hidden[valid], labels[valid]
    if all(n == width for n in lengths):
        return hidden.flatten(0, 1), labels.flatten()
    return tuple(torch.cat([row[:n] for row, n in zip(tensor, lengths, strict=True)])
                 for tensor in (hidden, labels))


def linear_ce(head, hidden, labels, policy, lengths=None, *, multiple_heads=False):
    """Sum across positions. The trainer alone applies the global token denominator."""
    def project(rows, targets):
        return F.cross_entropy(head(rows).float(), targets, ignore_index=-100, reduction='sum')

    if policy['backend'] == 'standard':
        if labels.ndim == 1:
            rows, targets = _compact(hidden, labels, lengths)
            return project(rows, targets)
        return project(hidden.flatten(0, 1), labels.flatten())
    rows, targets = _compact(hidden, labels, lengths)
    if not targets.numel():
        # An empty MTP horizon must still participate in autograd on every rank.
        return project(rows, targets)
    if policy['backend'] == 'fused':
        return _fused(head, rows, targets, policy)
    if policy['backend'] == 'fused-hybrid':
        from .hybrid_ce import hybrid
        return hybrid(head, rows, targets, (targets.numel(),), 0., policy['chunk_size'])[0]
    if policy['backend'] == 'streamed':
        from .efficient_ce import streamed
        return streamed(head, rows, targets, policy['chunk_size'])
    if policy['backend'] == 'cut':
        from .efficient_ce import cut
        return cut(head, rows, targets)
    if policy['backend'] != 'chunked':
        raise ValueError('Unknown linear CE backend')
    size = policy['chunk_size']
    recompute = torch.is_grad_enabled() and (multiple_heads or len(targets) > size)
    total = 0.
    for x, y in zip(rows.split(size), targets.split(size), strict=True):
        if recompute:
            total = total + checkpoint(project, x, y, use_reentrant=False, preserve_rng_state=False)
        else:
            total = total + project(x, y)
    return total


def grouped_cross_entropy(head, objectives, policy, coefficient):
    """Project NTP and MTP's compact targets with one tied-weight gradient.

    `objectives` contains (hidden, targets, valid_lengths) in horizon order.
    Return the weighted scalar and detached raw (NTP, sum MTP) components.
    Empty/ignored horizons stay in the graph, including on distributed ranks.
    """
    compact = [_compact(hidden, labels, lengths) for hidden, labels, lengths in objectives]
    lengths = tuple(y.numel() for _, y in compact)
    rows = torch.cat([x for x, _ in compact], dim=0)
    targets = torch.cat([y for _, y in compact], dim=0)
    if policy['backend'] == 'streamed' and policy.get('shared_mtp') == 'v1':
        from .efficient_ce import shared_streamed
        return shared_streamed(head, rows, targets, lengths, coefficient, policy['chunk_size'])
    if policy['backend'] == 'fused-hybrid':
        from .hybrid_ce import hybrid
        return hybrid(head, rows, targets, lengths, coefficient, policy['chunk_size'])
    if policy['backend'] != 'fused' or policy.get('liger_mode') != 'deferred':
        raise ValueError('Unknown grouped MTP CE policy')
    if not targets.numel():
        # An empty Liger call cannot create a zero-size CUDA launch. Keep
        # every selected horizon and tied parameter connected instead.
        zero = F.cross_entropy(head(rows).float(), targets, ignore_index=-100, reduction='sum')
        return zero, torch.stack((zero.detach(), zero.detach()))
    losses = _fused(head, rows, targets, policy, per_token=True)
    parts = [piece.sum() for piece in losses.split(lengths)]
    auxiliary = sum(parts[1:], rows.new_zeros((), dtype=torch.float32))
    return parts[0] + coefficient * auxiliary, torch.stack((parts[0], auxiliary)).detach()


def _forward(base, *args, kai_labels=None, kai_lengths=None, **kwargs):
    if kwargs.pop('_kai_full_logits', False):
        if kai_labels is not None:
            raise ValueError('Full-logit validation cannot also request compact CE labels')
        return base._kai_original_forward(*args, **kwargs)
    if kai_labels is None:
        return base._kai_original_forward(*args, **kwargs)
    if args or kwargs.get('use_cache') is not False:
        raise ValueError('Linear CE requires a cache-free supervised batch')
    positions = kwargs.pop('logits_to_keep')
    hidden = base.model(**kwargs).last_hidden_state
    batch = torch.arange(hidden.size(0), device=hidden.device)[:, None]
    return linear_ce(base.lm_head, hidden[batch, positions], kai_labels, base._kai_linear_ce, kai_lengths)


def attach(model, policy):
    """Keep DDP/FSDP hooks on the root and leave generation and state keys unchanged."""
    if policy['backend'] not in ('standard', 'chunked', 'fused', 'streamed', 'cut', 'fused-hybrid'):
        raise ValueError('Unknown linear CE backend')
    if policy['backend'] == 'fused':
        if policy.get('liger_mode') == 'deferred' and not supports_liger_deferred(policy.get('liger_version')):
            raise ValueError('Deferred Liger CE requires liger-kernel >=0.8.7')
        if policy.get('liger_mode') != 'deferred' and policy.get('chunk_mem_const', 1) == 1:
            liger_loss()
        else:
            liger_functional()
    if policy['backend'] == 'fused-hybrid':
        from .hybrid_ce import token_loss
        if not supports_liger_deferred(policy.get('liger_version')):
            raise ValueError('Hybrid CE requires liger-kernel >=0.8.7')
        token_loss()
    if policy['backend'] == 'cut':
        from .efficient_ce import cut_kernel
        cut_kernel()
    model._kai_linear_ce = policy
    if not hasattr(model, '_kai_original_forward'):
        model._kai_original_forward = model.forward
        model.forward = MethodType(_forward, model)
