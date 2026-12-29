"""Validation cadence, bad-batch policy and batch settings on resume."""
import argparse
import math

from .. import full


AUTO_VALIDATION_OVERHEAD = .05
AUTO_CALIBRATION_UPDATES = 3
DEFAULT_VALIDATION_INTERVAL = 50


def parse_eval_every(value):
    if value == 'auto':
        return value
    try:
        interval = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError('--eval-every must be a non-negative integer or auto') from error
    if interval < 0:
        raise argparse.ArgumentTypeError('--eval-every must be a non-negative integer or auto')
    return interval


def parse_eval_batch_size(value):
    if value == 'auto':
        return value
    try:
        size = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError('--eval-batch-size must be a positive integer or auto') from error
    if size < 1:
        raise argparse.ArgumentTypeError('--eval-batch-size must be a positive integer or auto')
    return size


def parse_positive_int(value):
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError('expected a positive integer') from error
    if number < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return number


def automatic_validation_interval(validation_seconds, update_seconds):
    """Budget recurring validation at about 5% of optimizer-update time."""
    if (not math.isfinite(validation_seconds) or not math.isfinite(update_seconds)
            or update_seconds <= 0):
        return DEFAULT_VALIDATION_INTERVAL
    interval = validation_seconds / (update_seconds * AUTO_VALIDATION_OVERHEAD)
    return max(1, math.ceil(interval)) if math.isfinite(interval) else DEFAULT_VALIDATION_INTERVAL


def calibration_seconds(samples, method='median'):
    """Aggregate measured update times without trusting one cold or noisy update."""
    values = [float(value) for value in samples
              if type(value) in (int, float) and math.isfinite(value) and value > 0]
    if not values:
        return 0.
    if method == 'median':
        ordered = sorted(values)
        middle = len(ordered) // 2
        return (ordered[middle] if len(ordered) % 2
                else (ordered[middle - 1] + ordered[middle]) / 2)
    if method == 'ema':
        # A short, fixed-alpha EMA keeps early calibration responsive while
        # rejecting a single unusually slow first update.
        result = values[0]
        for value in values[1:]:
            result = .5 * value + .5 * result
        return result
    raise ValueError(f'Unknown calibration method: {method}')


def smoothed_validation_score(previous, value, alpha):
    """Return the raw score when smoothing is disabled, otherwise an EMA score."""
    if not math.isfinite(value):
        raise FloatingPointError('Non-finite validation loss')
    if alpha == 0 or previous is None:
        return value
    return alpha * value + (1 - alpha) * previous


def non_finite_gradients(model, limit=20, *, group=None, device=None):
    """Bound diagnostic memory and combine DTensor shard results across ranks."""
    import torch

    parameters = dict(model.named_parameters())
    # Native TPU training clips host master gradients; a loss failure may occur
    # before those gradients have been transferred, so also inspect live gradients.
    masters = full.weights(model) if hasattr(model, '_kai_host_weights') else {}
    flags = []
    found = 0
    for index, (name, parameter) in enumerate(parameters.items()):
        if found >= limit:
            # Later local names cannot enter the first limit names of the union.
            flags.extend([False] * (len(parameters) - index))
            break
        master = masters.get(name)
        gradient = master.grad if master is not None and master.grad is not None else parameter.grad
        if gradient is not None:
            from torch.distributed.tensor import DTensor
            local = gradient.to_local() if isinstance(gradient, DTensor) else gradient
            # Scan at most one million elements at a time, even for the embedding table.
            if local.is_contiguous():
                chunks = local.detach().view(-1).split(1 << 20)
            else:
                chunks = local.detach().split(1, dim=0) if local.ndim else (local.detach(),)
            bad = any(not bool(torch.isfinite(chunk).all().item()) for chunk in chunks)
        else:
            bad = False
        flags.append(bad)
        found += int(bad)
    if group:
        import torch.distributed as dist
        reduced = torch.tensor(flags, dtype=torch.int32, device=device)
        dist.all_reduce(reduced, op=dist.ReduceOp.MAX)
        flags = reduced.tolist()
    return [name for name, bad in zip(parameters, flags) if bad][:limit]


BAD_BATCH_CONSECUTIVE_LIMIT = 3
BAD_BATCH_RATIO_LIMIT = .05
BAD_BATCH_RATIO_GRACE = 20


def bad_batch_policy(args):
    if not getattr(args, 'skip_bad_batch', False):
        return {'enabled': False}
    return dict(enabled=True,
                max_consecutive=getattr(args, 'max_consecutive_bad_batches', None) or BAD_BATCH_CONSECUTIVE_LIMIT,
                max_ratio=(getattr(args, 'max_bad_batch_ratio', None)
                           if getattr(args, 'max_bad_batch_ratio', None) is not None else BAD_BATCH_RATIO_LIMIT),
                ratio_grace_attempts=BAD_BATCH_RATIO_GRACE)


def bad_batch_stop(policy, step, next_attempt, next_streak):
    """Reject the next failed attempt without consuming it if a safety limit is reached."""
    if not policy['enabled']:
        return 'fail_fast'
    if next_streak >= policy['max_consecutive']:
        return 'consecutive_bad_batch_limit'
    # A grace denominator allows one early outlier at the default 5% cap instead
    # of immediately treating the first failed attempt as 100% of a long run.
    if (next_attempt - step) / max(next_attempt, policy['ratio_grace_attempts']) > policy['max_ratio']:
        return 'bad_batch_ratio_limit'
    return None


class NonFiniteLoss(FloatingPointError):
    """A loss or gradient that is not finite; this update must not be applied."""


def effective_validation_eval_every(scheduler):
    """Report the effective legacy-facing cadence for a validation scheduler."""
    if scheduler.explicit_full_steps == 0 or scheduler.mode == "off":
        return 0
    if scheduler.explicit_quick_steps is not None:
        return scheduler.explicit_quick_steps
    return "auto"


def resolve_batching_args(args, saved=None, *, resuming=False):
    """Fill optional batching flags, inheriting the complete policy on resume."""
    recorded = (saved or {}).get('batching') if saved else None
    if recorded is not None:
        if getattr(args, 'packing', None) is None:
            args.packing = ('bfd' if recorded.get('mode') == 'packed' else
                            'bucket' if recorded.get('grouping') == 'length-v1' else 'off')
        # A checkpoint without the new grouping marker used sum-token BFD even
        # when padded. Preserve its exact grouping and rank assignment on resume.
        args._kai_legacy_padded_bfd = (args.packing == 'off' and recorded.get('mode') == 'padded-tokens'
                                      and recorded.get('grouping') is None)
        if getattr(args, 'token_budget', None) is None:
            args.token_budget = recorded.get('requested_token_budget', recorded.get('token_budget'))
        if getattr(args, 'token_budget_scope', None) is None:
            args.token_budget_scope = recorded.get('token_budget_scope', 'rank')
        if getattr(args, 'packing_shuffle', None) is None:
            args.packing_shuffle = recorded.get('shuffle', True)
    if getattr(args, 'packing', None) is None and not resuming:
        args.packing = 'bucket' if getattr(args, 'token_budget', None) is not None else 'off'
    if getattr(args, 'token_budget_scope', None) is None and not resuming:
        args.token_budget_scope = 'rank'
    if getattr(args, 'packing_shuffle', None) is None and not resuming:
        args.packing_shuffle = True
    if getattr(args, 'packing', None) is not None and args.packing not in ('off', 'bucket', 'bfd'):
        raise ValueError('--packing must be off, bucket or bfd')
    if args.token_budget is not None and (type(args.token_budget) is not int or args.token_budget < 1):
        raise ValueError('--token-budget must be positive')
    if args.packing in ('bucket', 'bfd') and args.token_budget is None and not resuming:
        raise ValueError(f'--packing {args.packing} requires --token-budget')
    if getattr(args, 'token_budget_scope', None) is not None and args.token_budget_scope not in ('rank', 'global'):
        raise ValueError('--token-budget-scope must be rank or global')
    return args


def disable_packed_mp_pipeline(args):
    """Keep legacy --split-model on the serial path for packed batches."""
    if args.packing == 'bucket' and getattr(args, 'mp_pipeline', False):
        raise ValueError('--packing bucket requires serial MP, DDP or FSDP2')
    if args.packing in ('bucket', 'bfd') and getattr(args, 'split_model', False):
        args.mp_pipeline = False
    return args
