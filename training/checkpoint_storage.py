"""Disk capacity for portable full-training checkpoints, independent of GPU layout."""
from math import prod
from pathlib import Path
import shutil
import sys

MIB = 1 << 20
GIB = 1 << 30


def estimated_bytes(shapes, optimizer, *, methods=None, muon_masks=None, parameters=None):
    """FP32 master weights plus persistent optimizer tensors, not gradients/workspace."""
    total = counted = 0
    for index, shape in enumerate(shapes):
        n = prod(shape)
        counted += n
        method = methods[index] if methods is not None else optimizer
        if method == 'adafactor':
            moments = n if len(shape) < 2 else n // max(1, shape[-1]) + n // max(1, shape[-2])
        elif method == 'lion' or (method == 'muon' and
                (muon_masks is None or muon_masks[index])):
            moments = n
        else:
            moments = 2 * n
        total += 4 * (n + moments)
    # A shape-only caller may have only the total parameter count; conservatively
    # account for unclassified state with two moment tensors.
    total += 12 * max(0, (parameters or counted) - counted)
    return with_margin(total)


def with_margin(size):
    # Zip headers, scalar counters, config, and the PLE index/validation metadata
    # are extra. Actual payload check before writing covers larger metadata.
    return size + max(16 * MIB, (size + 19) // 20)


def model_bytes(model, args):
    from . import full, optimizer_mix
    params = tuple(full.weights(model).values())
    methods = optimizer_mix.methods_for(model, args.optimizer_mix) if args.optimizer == 'mix' else None
    masks = None
    if args.optimizer == 'muon':
        from .optimizers import hidden_matrices
        matrices = hidden_matrices(model)
        masks = tuple(id(p) in matrices for p in params)
    return estimated_bytes(tuple(tuple(p.shape) for p in params), args.optimizer,
                           methods=tuple(methods.get(id(p), 'adamw') for p in params) if methods is not None else None,
                           muon_masks=masks)


def payload_bytes(payload):
    """Estimate actual torch.save storage and metadata without copying tensor data."""
    import torch
    seen, storage = set(), set()
    size, stack = 0, [payload]
    while stack:
        value = stack.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        size += sys.getsizeof(value)
        if torch.is_tensor(value):
            data = value.untyped_storage()
            key = (str(value.device), data._cdata)
            if key not in storage:
                storage.add(key)
                size += data.nbytes()
        elif isinstance(value, dict):
            stack.extend(value.keys())
            stack.extend(value.values())
        elif isinstance(value, (tuple, list, set, frozenset)):
            stack.extend(value)
    return with_margin(size)


def destination_directory(path):
    folder = Path(path).absolute()
    # Plan and Train have not created their output directory yet. Check its
    # nearest existing ancestor (following normal OS filesystem semantics).
    while not folder.is_dir() and folder != folder.parent:
        folder = folder.parent
    return folder


def capacity(path, checkpoint_bytes, keep, *, best=False, best_previous=False,
             validation_config=False):
    """Maximum extra disk needed in a fresh output directory."""
    directory = destination_directory(path)
    # Best-checkpoint files are independent of ordinary retention. Engine
    # selection can keep the previous best and a recovery copy until ordinary
    # state has committed; conservatively reserve those plus a staging file.
    best_copies = (4 if validation_config else 3 if best_previous else 2) if best else 0
    free = shutil.disk_usage(directory).free
    required = checkpoint_bytes * (keep + 1 + best_copies)
    maximum = max(0, free // checkpoint_bytes - 1 - best_copies)
    return dict(directory=str(directory), free_bytes=free, checkpoint_bytes=checkpoint_bytes,
                required_bytes=required, keep_checkpoints=keep, ordinary_peak_copies=keep + 1,
                best_extra_copies=best_copies, max_keep_checkpoints=maximum,
                status='ok' if free >= required else 'insufficient')


def describe(report):
    return (f"Checkpoint storage | keep {report['keep_checkpoints']} ordinary + 1 staged"
            + (f" + {report['best_extra_copies']} best/recovery allowance" if report['best_extra_copies'] else '')
            + f" | estimated {report['checkpoint_bytes']/GIB:.2f} GiB/file"
            + f" | need {report['required_bytes']/GIB:.2f} GiB,"
            + f" free {report['free_bytes']/GIB:.2f} GiB on {report['directory']}")


def require_capacity(report):
    if report['status'] != 'ok':
        advice = (f"Use --keep-checkpoints {report['max_keep_checkpoints']} or free disk space."
                  if report['max_keep_checkpoints'] >= 1 else
                  "Free disk space or choose a different --output filesystem; even keeping one checkpoint needs two files.")
        raise OSError(describe(report) + '. Insufficient disk space. ' + advice)


def require_write_space(path, payload):
    # Existing checkpoints already consume filesystem capacity; here only the
    # new staged file requires additional space. Never delete the last good
    # checkpoint to make room for a write that might fail.
    estimated = payload_bytes(payload)
    free = shutil.disk_usage(destination_directory(Path(path).parent)).free
    if free < estimated:
        raise OSError(f'Insufficient disk space to stage checkpoint {path}: '
                      f'need approximately {estimated/GIB:.2f} GiB, free {free/GIB:.2f} GiB; '
                      'existing checkpoints were preserved.')
