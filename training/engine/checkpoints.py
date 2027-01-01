"""Checkpoint I/O, best-model recovery and strict resume validation."""
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

from .. import data_cache, full, prepare_sft, wsd


def previous_checkpoint(path):
    """The rotated copy kept beside a checkpoint (checkpoint.pt -> checkpoint.prev.pt)."""
    path = Path(path)
    return path.with_name(f'{path.stem}.prev{path.suffix}')


def ordinary_previous(path, index):
    if index == 1:
        return previous_checkpoint(path)
    return path.with_name(f'{path.stem}.prev.{index}{path.suffix}')


def _ordinary_history(path):
    import re

    path = Path(path)
    pattern = re.compile(re.escape(path.stem) + r'\.prev(?:\.([2-9]|[1-9][0-9]+))?' + re.escape(path.suffix) + '$')
    return sorted((int(match.group(1) or 1), item) for item in path.parent.iterdir()
                  if (match := pattern.fullmatch(item.name)) and item.is_file())


def _fsync_directory(path):
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return  # Directories that cannot be opened still keep the file-level fsync.
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _atomic_copy(source, destination):
    """Durably copy a file without exposing a truncated destination."""
    import shutil
    import tempfile

    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                            dir=destination.parent)
    try:
        with os.fdopen(descriptor, "wb") as target, source.open("rb") as origin:
            shutil.copyfileobj(origin, target)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _copy_best_checkpoint(source, destination):
    """Copy a verified best pair atomically, restoring the old pair on failure."""
    source, destination = Path(source), Path(destination)
    source_metadata = best_metadata_path(source)
    destination_metadata = best_metadata_path(destination)
    previous_metadata = _read_best_metadata(destination) if destination.exists() else None
    backup = None
    if destination.exists():
        import tempfile

        descriptor, backup_name = tempfile.mkstemp(prefix=destination.name + ".backup.",
                                                  suffix=".tmp", dir=destination.parent)
        os.close(descriptor)
        os.unlink(backup_name)
        backup = Path(backup_name)
        _atomic_copy(destination, backup)
    try:
        _atomic_copy(source, destination)
        if source_metadata.is_file():
            _atomic_copy(source_metadata, destination_metadata)
        elif destination_metadata.exists():
            destination_metadata.unlink()
            _fsync_directory(destination.parent)
    except Exception:
        if backup is not None:
            _atomic_copy(backup, destination)
        elif destination.exists():
            destination.unlink()
            _fsync_directory(destination.parent)
        _restore_best_metadata(destination, previous_metadata)
        raise
    finally:
        if backup is not None and backup.exists():
            backup.unlink()
            _fsync_directory(destination.parent)


def _synchronize_rank_error(group, device, error):
    """Make a rank-local publication failure visible before peers continue."""
    if group is None:
        if error is not None:
            raise error
        return
    import torch.distributed as dist

    message = None if error is None else f"{type(error).__name__}: {error}"
    messages = [None] * group.size
    dist.all_gather_object(messages, message)
    failure = next((item for item in messages if item), None)
    if failure is not None:
        raise RuntimeError(f"Distributed checkpoint operation failed: {failure}")


def resolve_checkpoint(path):
    """Return the newest readable checkpoint file, falling back to the rotated copy.

    rename(2) protects against a killed process, not against power loss: the directory
    entry can outlive the data. The previous good save is kept beside the primary so a
    truncated file costs one interval instead of the whole run.
    """
    import torch

    path = Path(path)
    try:
        torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        return path
    except Exception as error:  # noqa: BLE001 - a truncated archive raises many types
        for _, fallback in _ordinary_history(path) if path.parent.is_dir() else ():
            try:
                torch.load(fallback, map_location='cpu', weights_only=True, mmap=True)
            except Exception:  # A rotated archive may itself be truncated.
                continue
            print(f'KAI | {path} is unreadable ({type(error).__name__}: {error}); '
                  f'falling back to {fallback}', file=sys.stderr, flush=True)
            return fallback
        raise


BEST_CHECKPOINT_FORMAT = 'kai-best-checkpoint-v1'


def best_metadata_path(path):
    """Return the sidecar path for a best checkpoint (checkpoint.best.pt -> .json)."""
    return Path(path).with_suffix('.json')


def _validate_best_metadata(metadata):
    if not isinstance(metadata, dict) or metadata.get('format') != BEST_CHECKPOINT_FORMAT:
        raise ValueError('Invalid best checkpoint metadata format')
    if type(metadata.get('step')) is not int or metadata['step'] < 0:
        raise ValueError('Invalid best checkpoint metadata step')
    loss = metadata.get('loss')
    if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss):
        raise ValueError('Invalid best checkpoint metadata loss')
    score = metadata.get('score')
    if score is not None and (isinstance(score, bool) or not isinstance(score, (int, float))
                              or not math.isfinite(score)):
        raise ValueError('Invalid best checkpoint metadata score')
    if type(metadata.get('bytes')) is not int or metadata['bytes'] < 0:
        raise ValueError('Invalid best checkpoint metadata size')
    if not isinstance(metadata.get('phase'), str) or not metadata['phase']:
        raise ValueError('Invalid best checkpoint metadata phase')
    digest = metadata.get('sha256')
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Invalid best checkpoint metadata checksum')
    return metadata


def _read_best_metadata(path):
    path = best_metadata_path(path)
    if not path.is_file():
        return None  # Legacy best checkpoints predate the sidecar.
    try:
        metadata = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise ValueError(f'Invalid best checkpoint metadata: {path}') from error
    return _validate_best_metadata(metadata)


def verify_best_checkpoint(path, *, step=None, loss=None, phase=None, signature=None,
                           require_optimizer=False, check_sidecar=True):
    """Verify a best checkpoint's bytes and metadata without running the model.

    The sidecar is optional for compatibility with older best checkpoints. When present,
    its size and SHA-256 must match before the archive is opened. The returned state is
    memory-mapped and may contain optimizer state, but callers such as restore_best()
    below deliberately ignore it.
    """
    import torch

    path = Path(path)
    metadata = _read_best_metadata(path) if check_sidecar else None
    digest = prepare_sft.file_hash(path)
    size = path.stat().st_size
    if metadata is not None and (metadata['sha256'] != digest or metadata['bytes'] != size):
        raise ValueError(f'Best checkpoint checksum or size mismatch: {path}')
    try:
        state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    except Exception as error:  # noqa: BLE001 - corrupt archives raise several exception types
        raise ValueError(f'Unreadable best checkpoint: {path} ({type(error).__name__}: {error})') from error
    if not isinstance(state, dict) or not isinstance(state.get('full'), dict):
        raise ValueError(f'Best checkpoint has no full-parameter weights: {path}')
    if type(state.get('step')) is not int or state['step'] < 0:
        raise ValueError(f'Best checkpoint has an invalid step: {path}')
    if step is not None and state['step'] != step:
        raise ValueError(f'Best checkpoint step mismatch: {state["step"]} != {step}')
    if signature is not None and state.get('signature') != signature:
        raise ValueError('Best checkpoint signature mismatch')
    # The PLE lookup keys are non-persistent buffers. An embedding tensor's
    # shape alone cannot establish which n-gram each row represents.
    sig = state.get('signature', {})
    if not isinstance(sig, dict):
        raise ValueError('Invalid best checkpoint signature')
    if 'ple' in sig or 'ple_index' in state or any(k.startswith('model.kai_ple.') for k in state['full']):
        from kai_model import ple_config

        if not sig.get('ple') or ple_config.from_checkpoint(state) is None:
            raise ValueError('Missing PLE index or signature in best checkpoint')
    if require_optimizer and not isinstance(state.get('optimizer'), dict):
        raise ValueError('Best checkpoint has no optimizer state')
    extra = state.get('extra')
    if loss is not None or phase is not None:
        if not isinstance(extra, dict):
            raise ValueError('Best checkpoint has no validation metadata')
        if loss is not None and extra.get('best_validation_loss') != loss:
            raise ValueError('Best checkpoint validation loss mismatch')
        if step is not None and extra.get('best_step') != step:
            raise ValueError('Best checkpoint validation step mismatch')
        if phase is not None and extra.get('phase') != phase:
            raise ValueError('Best checkpoint phase mismatch')
    if metadata is not None:
        if metadata['step'] != state['step']:
            raise ValueError('Best checkpoint sidecar step mismatch')
        if (not isinstance(extra, dict) or metadata['loss'] != extra.get('best_validation_loss')
                or metadata['phase'] != extra.get('phase')):
            raise ValueError('Best checkpoint sidecar validation metadata mismatch')
        if metadata.get('score') is not None and metadata['score'] != extra.get('best_score'):
            raise ValueError('Best checkpoint sidecar score mismatch')
    return state, digest, size


def resume_signature_matches(previous, current, completed, *, versions=None):
    """Apply the ordinary resume compatibility rules to a saved signature.

    The original best may predate a WSD extension or a reviewed source-only
    change. Compare it at its own completed step, not the latest update's step.
    """
    from ..data_cache_compat import before_context_default, pre_cpt_tokens_match
    from ..mp_pipeline import serial_resume

    if not isinstance(previous, dict) or not isinstance(current, dict):
        return False
    from ..runtime_identity import normalize_signature
    current = normalize_signature(previous,current,versions)
    if current is None:
        return False
    normalized = wsd.compatible_signature(previous, current, completed)
    if normalized is None:
        prior = before_context_default(current, previous)
        if prior is not None:
            normalized = wsd.compatible_signature(previous, prior, completed)
    normalized = normalized or previous
    return (data_cache.resume_matches(normalized, current)
            or pre_cpt_tokens_match(normalized, current)
            or serial_resume(normalized, current, data_cache.resume_matches))


def _best_recovery_path(path):
    path = Path(path)
    return path.with_name(f'{path.stem}.recovery{path.suffix}')


def resolve_best_for_resume(path, *, step, loss, score, signature):
    """Find the verified best *referenced* by a resumable ordinary checkpoint.

    A newer, readable primary does not prove it belongs to an older ordinary
    checkpoint. In particular a crash between best and ordinary publication
    leaves the referenced best in the rotated slot. Never substitute a score,
    step or incompatible training signature merely because the file is readable.
    """
    path = Path(path)
    failures = []
    for candidate in (path, previous_checkpoint(path), _best_recovery_path(path)):
        if not candidate.is_file():
            failures.append(f'{candidate}: missing')
            continue
        try:
            state, digest, _ = verify_best_checkpoint(
                candidate, step=step, loss=loss, require_optimizer=True)
            from ..runtime_identity import run_versions
            if not resume_signature_matches(state.get('signature'), signature, state['step'],
                                            versions=run_versions(candidate,state.get('signature'))):
                raise ValueError('Best checkpoint signature mismatch')
            if (state.get('extra') or {}).get('best_score') != score:
                raise ValueError('Best checkpoint score does not match validation resume state')
        except Exception as error:  # noqa: BLE001 - inspect the next retained candidate
            failures.append(f'{candidate}: {error}')
            continue
        if path != candidate:
            print(f'KAI | recovering referenced best checkpoint from {candidate}',
                  file=sys.stderr, flush=True)
        return candidate, state, digest
    raise ValueError('No matching referenced best checkpoint; ' + '; '.join(failures))


def _preserve_best_previous(path):
    """Keep the older rotated best until ordinary publication commits the new best.

    At this point the current and previous ordinary checkpoints can each refer
    to a different best. The extra link survives abrupt termination during the
    next rotation; on filesystems that lack hard links, use a durable copy.
    """
    previous, recovery = previous_checkpoint(path), _best_recovery_path(path)
    if not previous.is_file():
        return
    for source, destination in ((previous, recovery),
                                (best_metadata_path(previous), best_metadata_path(recovery))):
        if destination.exists():
            destination.unlink()
        if source.is_file():
            try:
                os.link(source, destination)
            except OSError:
                _atomic_copy(source, destination)
    _fsync_directory(Path(path).parent)


def _discard_best_recovery(path):
    """Remove the temporary old generation after the new ordinary save is durable."""
    recovery = _best_recovery_path(path)
    removed = False
    for file in (recovery, best_metadata_path(recovery)):
        if file.exists():
            file.unlink()
            removed = True
    if removed:
        _fsync_directory(Path(path).parent)


def _resolve_best_checkpoint(path):
    """Verify the primary best checkpoint, falling back to its rotated copy if corrupt."""
    path = Path(path)
    failures = []
    for candidate in (path, previous_checkpoint(path)):
        if not candidate.is_file():
            failures.append(f'{candidate}: missing')
            continue
        try:
            state, digest, _ = verify_best_checkpoint(candidate)
        except Exception as error:  # noqa: BLE001 - any unreadable/corrupt best may fall back
            failures.append(f'{candidate}: {error}')
            continue
        if candidate != path:
            print(f'KAI | {path} is unreadable ({failures[0].split(": ", 1)[-1]}); '
                  f'falling back to {candidate}', file=sys.stderr, flush=True)
        return candidate, state, digest
    raise ValueError('No readable best checkpoint; ' + '; '.join(failures))


def restore_best(path, model):
    """Load only full-parameter weights from a best checkpoint into an existing model.

    Unlike resume(), this never reads or requires optimizer, scaler, cursor, or tracking
    state. A corrupt primary falls back to checkpoint.best.prev.pt when one was retained.
    """
    _, state, _ = _resolve_best_checkpoint(path)
    return _restore_best_weights(state, model)


def _restore_best_weights(state, model):
    """Copy from the same verified mapping used to construct the model."""
    import torch

    memory = getattr(getattr(model, 'model', None), 'kai_ple', None)
    if getattr(memory, 'settings', None) != state.get('signature', {}).get('ple'):
        raise ValueError('Best checkpoint PLE index does not match the model')
    params = full.weights(model)
    saved = state['full']
    if params.keys() != saved.keys():
        raise ValueError('Best checkpoint parameters do not match')
    for name, parameter in params.items():
        value = saved[name]
        if not torch.is_tensor(value) or parameter.shape != value.shape or parameter.dtype != value.dtype:
            raise ValueError(f'Best checkpoint parameters do not match: {name}')
    with torch.no_grad():
        for name, parameter in params.items():
            parameter.copy_(saved[name])
    full.refreshed(model)
    return state['step']


def _rotate_best_metadata(path):
    path = best_metadata_path(path)
    rotated = best_metadata_path(previous_checkpoint(path))
    if path.is_file():
        os.replace(path, rotated)
    elif rotated.exists():
        rotated.unlink()
    _fsync_directory(path.parent)


def _checkpoint_identity(path):
    """Identify the current primary so rollback can tell whether it was rotated."""
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return stat.st_dev, stat.st_ino


def _restore_best_metadata(path, metadata):
    """Restore a sidecar for a primary that is known not to have changed."""
    path = best_metadata_path(path)
    if metadata is None:
        if path.exists():
            path.unlink()
    else:
        write_json(path, metadata)
    _fsync_directory(path.parent)


def _restore_best_previous(path):
    path = Path(path)
    previous = previous_checkpoint(path)
    if previous.is_file():
        os.replace(previous, path)
    metadata = best_metadata_path(path)
    previous_metadata = best_metadata_path(previous)
    if previous_metadata.is_file():
        os.replace(previous_metadata, metadata)
    elif metadata.exists():
        metadata.unlink()
    _fsync_directory(path.parent)


class CheckpointWriter:
    """At most one frozen CPU snapshot. Only file I/O runs on the background thread."""

    def __init__(self, limit_mib):
        from concurrent.futures import ThreadPoolExecutor

        if type(limit_mib) is not int or limit_mib < 1:
            raise ValueError('Checkpoint staging requires a positive MiB limit')
        self.limit = limit_mib << 20
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='kai-checkpoint')
        self.pending = None
        self.completed = self.fallbacks = self.peak = 0
        self.writing = self.waiting = self.staging = 0.

    def submit(self, path, payload, rotate):
        """Return False without copying if the snapshot exceeds the host tensor budget."""
        from copy import deepcopy
        import torch

        if self.pending is not None:
            raise RuntimeError('Drain the previous checkpoint before staging a new one')
        start = perf_counter()
        tensors = {}
        stack = [payload]
        while stack:
            value = stack.pop()
            if torch.is_tensor(value):
                tensors[id(value)] = value
            elif isinstance(value, dict):
                stack.extend(value.values())
            elif isinstance(value, (list, tuple)):
                stack.extend(value)
        size = sum(t.numel() * t.element_size() for t in tensors.values())
        if size > self.limit:
            self.fallbacks += 1
            if self.fallbacks == 1:
                print(f'Checkpoint | {size / (1 << 20):.1f} MiB exceeds the staging limit. '
                      'Saving synchronously.', flush=True)
            return False
        # CPU tensors must also be copied. Optimizer counters, moments and
        # validation state are updated in place immediately after this returns.
        memo = {key: t.detach().to('cpu', copy=True, memory_format=torch.contiguous_format)
                for key, t in tensors.items()}
        snapshot = deepcopy(payload, memo)
        stage = perf_counter() - start
        self.staging += stage
        self.peak = max(self.peak, size)
        extra = snapshot.get('extra') or {}
        marker = snapshot['step'], extra.get('attempt'), extra.get('phase')
        self.pending = (self.pool.submit(self._write, path, snapshot, rotate), marker, stage)
        return True

    @staticmethod
    def _write(path, snapshot, rotate):
        start = perf_counter()
        try:
            _publish_checkpoint(path, snapshot, rotate)
        finally:
            snapshot.clear()
        return perf_counter() - start

    def drain(self, *, wait=True):
        if self.pending is None:
            return
        future, marker, stage = self.pending
        if not wait and not future.done():
            return
        start = perf_counter()
        try:
            seconds = future.result()
        finally:
            self.pending = None
        blocked = perf_counter() - start
        self.completed += 1
        self.waiting += blocked
        self.writing += seconds
        return marker, blocked, stage + seconds

    def close(self):
        try:
            self.drain()
        finally:
            self.pool.shutdown(wait=True)

    def report(self):
        return dict(completed=self.completed, synchronous_fallbacks=self.fallbacks,
                    peak_staged_tensor_bytes=self.peak, staging_seconds=self.staging,
                    background_write_seconds=self.writing, wait_seconds=self.waiting)


def _rank0_result(group, error, result):
    """All ranks call only after any state-gather collectives have finished."""
    if group is None:
        if error is not None:
            raise error
        return result
    import torch.distributed as dist

    message = None
    if error is not None:
        message = f'{type(error).__name__}: {error}'
        cause = error.__cause__ or error.__context__
        if isinstance(cause, OSError):
            message += f' (underlying {type(cause).__name__}: {cause})'
    shared = [(message, result)]
    dist.broadcast_object_list(shared, src=0)
    failure, result = shared[0]
    if failure is not None:
        raise RuntimeError(f'Distributed checkpoint operation failed: {failure}') from error
    return result


def checkpoint(path, signature, step, model, optimizer, scaler, *, extra=None, wandb=None, lead=True,
               rotate=True, writer=None, group=None):
    import torch

    if signature.get('distribution') == 'fsdp2':
        from ..fsdp2 import portable_state
        # A failed gather may leave peers in a different collective. Never
        # catch it and enter a new broadcast; torchrun tears down a failed rank.
        weights, state = portable_state(model, optimizer, lead)
    error = None
    queued = None
    if lead:
        try:
            if signature.get('distribution') != 'fsdp2':
                state = optimizer.state_dict()
                weights = {k: p.detach() for k, p in full.weights(model).items()}
            ple = getattr(getattr(model, 'model', None), 'kai_ple', None)
            if (ple is None) != (signature.get('ple') is None):
                raise ValueError('KAI PLE checkpoint signature and module disagree')
            payload = dict(signature=signature, step=step, full=weights,
                           optimizer=state, scaler=scaler.state_dict(), extra=extra,
                           **({'ple_index': ple.index} if ple is not None else {}),
                           **({'wandb': wandb} if wandb is not None else {}))
            if writer and writer.submit(path, payload, rotate):
                queued = True
            else:
                if signature.get('distribution') != 'fsdp2':
                    state['state'] = {
                        key: {k: v.cpu() if torch.is_tensor(v) else v for k, v in values.items()}
                        for key, values in state['state'].items()}
                _publish_checkpoint(path, payload, rotate)
        except Exception as failure:
            error = failure
    return _rank0_result(group, error, queued)


def _publish_checkpoint(path, payload, rotate):
    import torch
    from ..checkpoint_storage import require_write_space

    path = Path(path)
    # bool is the legacy rotate control for best checkpoints and callers of
    # the low-level API; integer N is the total ordinary retention policy.
    keep = (2 if rotate else 1) if type(rotate) is bool else rotate
    if type(keep) is not int or keep < 1:
        raise ValueError('Checkpoint retention must be positive')
    tmp = path.with_suffix('.tmp')
    require_write_space(path, payload)
    # Open exclusively: do not overwrite or clean a temp owned by another
    # publisher. The fresh-output contract normally guarantees no such file.
    handle = tmp.open('xb')
    try:
        with handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if keep > 1 and path.exists():
            for index, old in reversed(_ordinary_history(path)):
                if index < keep - 1:
                    os.replace(old, ordinary_previous(path, index + 1))
            os.replace(path, previous_checkpoint(path))
        os.replace(tmp, path)
        if type(rotate) is not bool:
            for index, old in _ordinary_history(path):
                if index >= keep:
                    old.unlink()
        _fsync_directory(path.parent)
    finally:
        # This invocation successfully opened the temp itself. On ENOSPC it
        # can safely remove the incomplete file, not any previous checkpoint.
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                print(f'KAI | Could not remove incomplete checkpoint {tmp}', file=sys.stderr, flush=True)


def resume(path, signature, model, optimizer, scaler, *, extra=None, tracking=None, lead=True):
    import torch

    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    from ..model_flags import check_resume_switches

    previous = state['signature']
    from ..runtime_identity import FIELD, require_resume_profile, run_versions
    versions = run_versions(path,previous)
    if FIELD in signature:
        require_resume_profile(previous,signature[FIELD],versions)
    check_resume_switches(previous, signature)
    if not resume_signature_matches(previous, signature, state['step'], versions=versions):
        raise ValueError('Resume mismatch: model, data or training settings changed')
    if wsd.compatible_signature(previous, signature, state['step']) is not None:
        print(f'KAI | resuming with a re-planned WSD horizon: '
              f'{previous["lr_schedule"]["planned_updates"]} -> '
              f'{signature["lr_schedule"]["planned_updates"]} updates', file=sys.stderr, flush=True)
    if signature.get('ple'):
        from kai_model.ple_config import from_checkpoint

        from_checkpoint(state)
    if signature.get('distribution') == 'fsdp2':
        from ..fsdp2 import restore_state
        restore_state(model, optimizer, state, lead)
    else:
        params = {k: p for k, p in full.weights(model).items() if p.requires_grad}
        weights = state['full']
        if params.keys() != weights.keys():
            raise ValueError('Resume parameters do not match')
        with torch.no_grad():
            for k, p in params.items():
                if p.shape != weights[k].shape or p.dtype != weights[k].dtype:
                    raise ValueError(f'Resume parameter mismatch: {k}')
                p.copy_(weights[k])
        full.refreshed(model)
        optimizer.load_state_dict(state['optimizer'])
    scaler.load_state_dict(state['scaler'])
    if extra is not None:
        extra.update(state.get('extra') or {})
    if tracking is not None and 'wandb' in state:
        tracking['wandb'] = state['wandb']
    return state['step']


def write_json(path, obj):
    from ..timebox import atomic_json
    atomic_json(path, obj, allow_nan=False)
