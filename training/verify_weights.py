"""One private, unlinked FP32 snapshot per verify run. Never reuse training state."""
from contextlib import contextmanager
import os
import pickle
from pathlib import Path
import shutil
import tempfile


@contextmanager
def snapshot():
    # Keep the file open only in the coordinator. Linux releases its storage
    # even on notebook SIGKILL, once the final worker mapping is gone.
    try:
        file = tempfile.TemporaryFile(dir=Path.cwd()) if Path('/proc/self/fd').is_dir() else None
    except OSError:
        file = None
    if file is None:
        yield None
    else:
        with file:
            yield f'/proc/{os.getpid()}/fd/{file.fileno()}'


def _save(torch, model, path):
    # Refuse to truncate an existing file. Only a single control can publish.
    with open(path, 'r+b') as stream:
        info = os.fstat(stream.fileno())
        if info.st_nlink or info.st_size:
            return False
        required = sum(t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers()))
        if shutil.disk_usage(path).free < required + max(required // 10, 1 << 30):
            return False
        torch.save(dict(state=model.state_dict(), buffers=dict(model.named_buffers()),
                        rng=torch.get_rng_state()), stream)
    return True


def _restore(torch, build, path):
    # Each worker gets a private copy-on-write mapping. Optimizer updates
    # cannot reach the file, even in CPU-only verification.
    state = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
    with torch.device('meta'):
        model = build()
    model.load_state_dict(state['state'], strict=True, assign=True)
    # RoPE and other nonpersistent buffers are absent from state_dict.
    for name, tensor in state['buffers'].items():
        parent, _, field = name.rpartition('.')
        setattr(model.get_submodule(parent), field, tensor)
    model.tie_weights()
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError('Incomplete verification snapshot')
    torch.set_rng_state(state['rng'])
    return model


def initialize(torch, build, payload, phase):
    """Always recover the same initial tensors, with seeded construction as fallback."""
    torch.manual_seed(319)  # Reset CUDA RNG too, even when restoring CPU state.
    path = payload.get('snapshot_path')
    if path and payload.get('reuse_snapshot'):
        phase('Mapping shared initial weights')
        try:
            return _restore(torch, build, path), 'reused'
        except (OSError, RuntimeError, ValueError, KeyError, EOFError, pickle.UnpicklingError) as error:
            phase(f'Snapshot unavailable ({type(error).__name__}), rebuilding from seed')
            torch.manual_seed(319)
    phase('Initializing synthetic weights on CPU')
    model = build()
    if path and not payload.get('reuse_snapshot') and payload['mode'] in ('single', 'split'):
        phase('Saving initial weights for this run')
        try:
            if _save(torch, model, path):
                return model, 'saved'
        except (OSError, RuntimeError):
            pass
    return model, 'seeded'
