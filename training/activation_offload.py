"""Bounded saved-activation transport. Never move model state or parameter storage."""
from contextlib import nullcontext
from functools import wraps
from weakref import ref, WeakValueDictionary


class CUDATransport:
    def eligible(self, tensor):
        return tensor.is_cuda

    def save(self, tensor):
        import torch

        # This allocation is the only fallible host allocation. A failed copy
        # may indicate a CUDA fault and must not be silently recovered.
        try:
            host = torch.empty_like(tensor, device='cpu', pin_memory=True)
        except (RuntimeError, MemoryError):
            return None
        stream = torch.cuda.current_stream(tensor.device)
        host.copy_(tensor.detach(), non_blocking=True)
        tensor.record_stream(stream)
        return host, stream.record_event()

    def restore(self, host, device, ready):
        import torch

        torch.cuda.current_stream(device).wait_event(ready)
        return host.to(device, non_blocking=True)


def storage_key(tensor):
    try:
        storage = tensor.untyped_storage()
        return tensor.device, storage.data_ptr(), storage.nbytes()
    except (RuntimeError, NotImplementedError, AttributeError):
        return None


def parameter_alias(tensor):
    """Reject casts/views of leaf weights even if they acquired new storage."""
    node = tensor.grad_fn
    while node is not None:
        name = type(node).__name__
        if name == 'AccumulateGrad':
            return True
        if not name.startswith(('ToCopyBackward', 'TBackward', 'TransposeBackward',
                                'ViewBackward', 'AsStridedBackward', 'CloneBackward',
                                'PermuteBackward', 'ReshapeAliasBackward')):
            return False
        parents = [parent for parent, _ in node.next_functions if parent is not None]
        if len(parents) != 1:
            return False
        node = parents[0]
    return False


class Resident:
    """Usual saved-tensor storage; maintain in-place version checking."""
    __slots__ = ('value', 'version')

    def __init__(self, tensor):
        self.value, self.version = tensor.detach(), tensor._version

    def unpack(self):
        if self.value._version != self.version:
            raise RuntimeError('A tensor needed for backward was modified in place')
        return self.value


class Stored:
    def __init__(self, pool, source, saved, size):
        self.pool, self.source = pool, ref(source)
        self.version, self.device = source._version, source.device
        self.host, self.ready = saved
        self.size = size
        self.key = id(source)

    def unpack(self):
        source = self.source()
        if source is not None and source._version != self.version:
            raise RuntimeError('An offloaded activation needed for backward was modified in place')
        self.pool.restored_bytes += self.size
        return self.pool.transport.restore(self.host, self.device, self.ready)

    def __del__(self):
        self.pool.live -= self.size


class SavedActivationOffload:
    """One bounded pool per training process, shared across forwarded graphs.

    Only independent, dense, contiguous, non-leaf activation allocations are
    candidates. Parameter/storage aliases and views stay resident. The hook
    does not hold a GPU tensor alive; exact repeat saves of the same live
    tensor share one host copy. The limit is live pinned payload, not the
    pinned allocator's cached blocks or total process RSS.
    """
    def __init__(self, limit, *, min_bytes=64 << 10, transport=None):
        if limit < 1 or min_bytes < 1:
            raise ValueError('Activation offload budgets must be positive')
        self.limit, self.min_bytes = limit, min_bytes
        self.transport = transport or CUDATransport()
        self.live = self.peak = self.moved_bytes = self.restored_bytes = 0
        self.moves = self.reused = self.eligible_bytes = 0
        self.budget_fallback_bytes = self.allocation_fallback_bytes = 0
        self.excluded_parameter = self.excluded_shared = self.excluded_other = 0
        self._copies = WeakValueDictionary()

    def context(self, model):
        import torch

        if not model.training or not torch.is_grad_enabled():
            return nullcontext()
        protected = {storage_key(t) for t in (*model.parameters(), *model.buffers())}
        protected.discard(None)

        def pack(tensor):
            return self.pack(tensor, protected)

        return torch.autograd.graph.saved_tensors_hooks(pack, lambda saved: saved.unpack())

    def pack(self, tensor, protected):
        import torch

        size = tensor.numel() * tensor.element_size()
        key = storage_key(tensor)
        if key in protected or parameter_alias(tensor):
            self.excluded_parameter += 1
            return Resident(tensor)
        if (not self.transport.eligible(tensor) or tensor.layout != torch.strided
                or not tensor.is_floating_point() or tensor.is_leaf or size < self.min_bytes):
            self.excluded_other += 1
            return Resident(tensor)
        # Moving one view cannot free its base. Avoid reconstructing aliases,
        # odd strides, or the remapping of a shared/oversized storage.
        if (key is None or tensor._base is not None or not tensor.is_contiguous()
                or tensor.storage_offset() or key[2] != size):
            self.excluded_shared += 1
            return Resident(tensor)
        prior = self._copies.get(id(tensor))
        if prior is not None and prior.source() is tensor and prior.version == tensor._version:
            self.reused += 1
            return prior
        self.eligible_bytes += size
        if self.live + size > self.limit:
            self.budget_fallback_bytes += size
            return Resident(tensor)
        saved = self.transport.save(tensor)
        if saved is None:
            self.allocation_fallback_bytes += size
            return Resident(tensor)
        entry = Stored(self, tensor, saved, size)
        self.live += size
        self.peak = max(self.peak, self.live)
        self.moves += 1
        self.moved_bytes += size
        self._copies[id(tensor)] = entry
        return entry

    def report(self):
        return dict(limit_bytes=self.limit, peak_bytes=self.peak, live_bytes=self.live,
                    moved_bytes=self.moved_bytes, restored_bytes=self.restored_bytes,
                    moved_tensors=self.moves, reused_saves=self.reused, eligible_bytes=self.eligible_bytes,
                    budget_fallback_bytes=self.budget_fallback_bytes,
                    allocation_fallback_bytes=self.allocation_fallback_bytes,
                    excluded_parameter_saves=self.excluded_parameter, excluded_shared_saves=self.excluded_shared,
                    excluded_other_saves=self.excluded_other)


def attach(model, limit):
    """Wrap the normal root forward, including MTP, PLE and depth readers.

    The non-reentrant checkpoint's internal hooks suppress intermediate saves
    within a recomputed block, but outer hooks capture boundary saves and any
    non-recomputed activations. DDP and serial MP both use this root forward.
    """
    pool = model._kai_offload = SavedActivationOffload(limit)
    forward = model.forward

    @wraps(forward)
    def run(*args, **kwargs):
        with pool.context(model):
            return forward(*args, **kwargs)

    model.forward = run
    return pool
