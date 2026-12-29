"""Bounded saved-activation transport. Never move model state or parameter storage."""
from collections import Counter, defaultdict
from contextlib import nullcontext
from functools import wraps
from threading import RLock
from weakref import ref, WeakValueDictionary


class CUDATransport:
    def __init__(self):
        self._streams = {}

    def eligible(self, tensor):
        return tensor.is_cuda

    def save(self, tensor):
        import torch

        # D2H stays ordered on the producer stream: generic saved tensor
        # hooks cannot prove that a future CUDA operation will not write a
        # storage alias. A copy on a different stream would race that write.
        # A failed copy may indicate a CUDA fault, not a host-budget fallback.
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

        stream = self._streams.get(device)
        if stream is None:
            stream = self._streams[device] = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            stream.wait_event(ready)
            value = host.to(device, non_blocking=True)
            done = stream.record_event()
        return value, done

    def consume(self, value, done):
        import torch

        # Restore is demand-driven, not lookahead: only the consuming stream
        # waits, and the allocator must retain storage through that stream's
        # work. No speculative device-resident cache or overlap guarantee.
        stream = torch.cuda.current_stream(value.device)
        stream.wait_event(done)
        value.record_stream(stream)

    @staticmethod
    def complete(event):
        return event.query()


def storage_key(tensor):
    try:
        storage = tensor.untyped_storage()
        return tensor.device, storage.data_ptr(), storage.nbytes()
    except (RuntimeError, NotImplementedError, AttributeError):
        return None


def parameter_alias(tensor, protected):
    """Reject casts/views of actual protected leaves, not every input leaf."""
    node = tensor.grad_fn
    while node is not None:
        name = type(node).__name__
        if name == 'AccumulateGrad':
            leaf = getattr(node, 'variable', None)
            return leaf is None or storage_key(leaf) in protected
        if not name.startswith(('ToCopyBackward', 'TBackward', 'TransposeBackward', 'AliasBackward',
                                'ViewBackward', 'UnsafeViewBackward', 'AsStridedBackward', 'CloneBackward',
                                'PermuteBackward', 'ReshapeAliasBackward', 'ExpandBackward', 'SliceBackward',
                                'SelectBackward', 'SqueezeBackward', 'UnsqueezeBackward')):
            return False
        parents = [parent for parent, _ in node.next_functions if parent is not None]
        if len(parents) != 1:
            return False
        node = parents[0]
    return False


class Versions:
    """Keep a shared version counter, without retaining the activation storage.

    detach() gets an independent TensorImpl with the original version counter.
    Replacing *that detached object's* data with a zero-sized buffer preserves
    its counter in supported PyTorch builds. Never replace the source's data
    or change its version. Probe this contract before using it on real saves;
    unsupported tensor types/backends stay resident.
    """
    def __init__(self):
        self._empty = {}
        self._supported = {}

    @staticmethod
    def _anchor(tensor, empty):
        # set_ would increment the shared version counter. .data assignment
        # is intentional here, solely on our fresh detached TensorImpl.
        anchor = tensor.detach()
        anchor.data = empty
        return anchor

    @staticmethod
    def _valid(anchor, tensor):
        return (anchor._version == tensor._version and anchor.numel() == 0
                and anchor.untyped_storage().nbytes() == 0)

    def _probe(self, tensor, empty):
        import torch

        fixture = torch.empty(3, device=tensor.device, dtype=tensor.dtype)
        alias = fixture.detach()
        old = fixture._version
        key = storage_key(fixture)
        shape, stride = fixture.shape, fixture.stride()
        anchor = self._anchor(fixture, empty)
        if not (self._valid(anchor, fixture) and fixture._version == old
                and storage_key(fixture) == key and fixture.shape == shape
                and fixture.stride() == stride):
            return False
        restored = self._anchor(anchor, torch.empty_like(fixture))
        if not (self._valid(anchor, fixture) and restored.shape == shape
                and restored._version == old and storage_key(restored) != key):
            return False
        # Metadata-only version bump, including after the original wrapper
        # is gone. In particular, test sharing, not merely equal counters.
        del fixture
        torch.autograd.graph.increment_version(alias)
        if anchor._version != old + 1 or restored._version != old + 1:
            return False
        torch.autograd.graph.increment_version(restored)
        return anchor._version == old + 2 and alias._version == old + 2

    def supports(self, tensor):
        import torch

        if type(tensor) is not torch.Tensor:
            return False
        key = tensor.device, tensor.dtype
        if key not in self._supported:
            try:
                empty = torch.empty(0, device=tensor.device, dtype=tensor.dtype)
                self._supported[key] = self._probe(tensor, empty)
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, AttributeError, TypeError, NotImplementedError):
                self._supported[key] = False
            if self._supported[key]:
                self._empty[key] = empty
        return self._supported[key]

    def anchor(self, tensor):
        if not self.supports(tensor):
            return None
        key = tensor.device, tensor.dtype
        version = tensor._version
        try:
            anchor = self._anchor(tensor, self._empty[key])
        except (RuntimeError, AttributeError, TypeError, NotImplementedError):
            if tensor._version != version:
                raise RuntimeError('Activation version anchor changed the source version')
            self._supported[key] = False
            return None
        if tensor._version != version:
            raise RuntimeError('Activation version anchor changed the source version')
        return anchor if self._valid(anchor, tensor) else None

    def restored(self, anchor, payload):
        # Every restored copy uses the original counter, too. An in-place
        # write through a restored alias must invalidate a later unpack even
        # if the Python wrappers and earlier restored copies have died.
        version = anchor._version
        value = self._anchor(anchor, payload)
        if (value._version != version or anchor._version != version
                or anchor.untyped_storage().nbytes() != 0
                or storage_key(value) != storage_key(payload)
                or value.shape != payload.shape or value.stride() != payload.stride()):
            raise RuntimeError('Activation restore could not preserve the source version counter')
        return value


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
    def __init__(self, pool, source, anchor, saved, size):
        self.pool, self.source = pool, ref(source)
        self.anchor, self.version, self.device = anchor, source._version, source.device
        self.host, self.ready = saved
        self.last_copy = self.ready
        self.size, self.saves = size, 1
        self._restored = None

    def unpack(self):
        with self.pool._lock:
            return self._unpack()

    def _unpack(self):
        pool = self.pool
        if self.anchor._version != self.version:
            pool._clear_cache()
            raise RuntimeError('An offloaded activation needed for backward was modified in place')
        pool._record(self.device, 'restore_calls')
        node, node_key = (pool._current_node() if self.saves > 1 or pool._cache_entry is not None
                          else (None, None))
        value = self._restored() if self._restored is not None else None
        if value is None:
            value = pool._cached(self, node_key)
        if value is not None:
            pool._record(self.device, 'reused_restores')
            pool._record(self.device, 'avoided_restore_bytes', self.size)
        else:
            payload, self.last_copy = pool.transport.restore(self.host, self.device, self.ready)
            value = pool._versions.restored(self.anchor, payload)
            pool._record(self.device, 'restored_bytes', self.size)
            pool._record(self.device, 'restore_copies')
            self._restored = ref(value)
        pool.transport.consume(value, self.last_copy)
        if self.saves > 1:
            pool._cache(self, node, node_key, value)
        return value

    def __del__(self):
        if hasattr(self, 'size'):
            self.pool._retire(self.device, self.host, self.last_copy, self.size, self)


_COUNTERS = ('moved_bytes', 'restored_bytes', 'moved_tensors', 'reused_saves', 'eligible_bytes',
             'budget_fallback_bytes', 'inflight_fallback_bytes', 'allocation_fallback_bytes',
             'restore_calls', 'restore_copies', 'reused_restores', 'avoided_restore_bytes',
             'live_bytes', 'peak_bytes', 'pending_bytes', 'pending_peak_bytes',
             'restore_cache_live_bytes', 'restore_cache_peak_bytes', 'marked_activation_saves')
_EXCLUDED = ('parameter', 'shared', 'other', 'device', 'layout', 'nonfloating', 'leaf', 'small', 'version')
_FIELDS = (*_COUNTERS, *(f'excluded_{reason}_{unit}' for reason in _EXCLUDED for unit in ('saves', 'bytes')))


class SavedActivationOffload:
    """A bounded per-process pinned-payload pool, shared across local devices.

    The cap includes retired host buffers whose transfer is still in flight,
    not the allocator's freed/cached blocks or total process RSS. No strong
    reference to original CUDA storage is kept by a successfully moved entry.
    Like native autograd, the mutation guard relies on version-tracked writes;
    unsafe .data/raw-storage writes that bypass the counter are unsupported.
    """
    def __init__(self, limit, *, min_bytes=64 << 10, transport=None):
        if limit < 1 or min_bytes < 1:
            raise ValueError('Activation offload budgets must be positive')
        self.limit, self.min_bytes = limit, min_bytes
        self.transport = transport or CUDATransport()
        self._stats = Counter()
        self._devices = defaultdict(Counter)
        self._copies = WeakValueDictionary()
        self._versions = Versions()
        self._pending = []
        self._lock = RLock()
        # Only repeated saves, at most one restore, only within its current
        # backward node. This bounded GPU retention is measured independently.
        self.cache_limit = min(limit, 16 << 20)
        self._cache_entry = None
        self._cache_handle = None
        self._cache_token = None
        self._node_api = True

    @property
    def live(self):
        with self._lock:
            self._collect()
            return self._stats['live_bytes']

    @property
    def peak(self):
        return self._stats['peak_bytes']

    @property
    def moves(self):
        return self._stats['moved_tensors']

    @property
    def reused(self):
        return self._stats['reused_saves']

    @property
    def excluded_shared(self):
        return self._stats['excluded_shared_saves']

    def _record(self, device, key, amount=1):
        self._stats[key] += amount
        self._devices[str(device)][key] += amount

    def _gauge(self, device, name, amount):
        self._record(device, name + '_bytes', amount)
        # live_bytes -> peak_bytes, pending_bytes -> pending_peak_bytes.
        peak = 'peak_bytes' if name == 'live' else name.removesuffix('_live') + '_peak_bytes'
        for stats in (self._stats, self._devices[str(device)]):
            stats[peak] = max(stats[peak], stats[name + '_bytes'])

    def _retire(self, device, host, event, size, entry):
        with self._lock:
            if self._cache_entry is not None and self._cache_entry[1]() is entry:
                self._clear_cache()
            if event is None:
                self._gauge(device, 'live', -size)
            else:
                # Keep the pinned payload charged until the latest H2D/D2H
                # finishes. The last H2D event depends on D2H and all earlier
                # H2D on this device's single copy stream.
                self._pending.append((device, host, event, size))
                self._gauge(device, 'pending', size)

    def _collect(self):
        waiting = []
        for device, host, event, size in self._pending:
            if self.transport.complete(event):
                self._gauge(device, 'pending', -size)
                self._gauge(device, 'live', -size)
            else:
                waiting.append((device, host, event, size))
        self._pending = waiting

    def _current_node(self):
        if not self._node_api:
            return None, None
        import torch

        # PyTorch has a public Node post-hook, but fetching the executing node
        # is private. Feature-detect and fall back to weak reuse if unavailable.
        try:
            node = torch._C._current_autograd_node()
            task = torch._C._current_graph_task_id()
            key = None if node is None or task < 0 else (task, id(node), node._sequence_nr(), node.name())
        except (RuntimeError, AttributeError, TypeError):
            self._node_api = False
            self._clear_cache()
            return None, None
        if self._cache_entry is not None and self._cache_entry[0] != key:
            self._clear_cache()
        return node, key

    def _cached(self, entry, key):
        current = self._cache_entry
        return current[3] if current is not None and current[0] == key and current[1]() is entry else None

    def _clear_cache(self):
        if self._cache_entry is not None:
            _, _, device, value, size = self._cache_entry
            self._cache_entry = None
            self._gauge(device, 'restore_cache_live', -size)
        handle, self._cache_handle = self._cache_handle, None
        self._cache_token = None
        if handle is not None:
            handle.remove()

    def _cache(self, entry, node, key, value):
        if key is None or entry.size > self.cache_limit:
            return
        if self._cached(entry, key) is value:
            return
        self._clear_cache()
        token, owner = object(), ref(self)

        def finished(*_):
            pool = owner()
            if pool is not None:
                with pool._lock:
                    if pool._cache_token is token:
                        pool._clear_cache()

        try:
            handle = node.register_hook(finished)
        except (AttributeError, RuntimeError, TypeError):
            self._node_api = False
            return
        self._cache_token, self._cache_handle = token, handle
        # Keep only identity metadata, not a Node wrapper: on an exceptional
        # backward it must not retain that node or its original saved graph.
        self._cache_entry = (key, ref(entry), entry.device, value, entry.size)
        self._gauge(entry.device, 'restore_cache_live', entry.size)

    def context(self, model):
        import torch

        if not model.training or not torch.is_grad_enabled():
            return nullcontext()
        with self._lock:
            # Also clean a scoped restore if backward failed before its
            # post-hook could run; never carry it into the next forward.
            self._clear_cache()
            self._collect()
        protected = {storage_key(t) for t in (*model.parameters(), *model.buffers())}
        protected.discard(None)

        def pack(tensor):
            return self.pack(tensor, protected)

        return torch.autograd.graph.saved_tensors_hooks(pack, lambda saved: saved.unpack())

    def _exclude(self, tensor, size, reason, *, other=False):
        for kind in (reason, 'other') if other else (reason,):
            self._record(tensor.device, f'excluded_{kind}_saves')
            self._record(tensor.device, f'excluded_{kind}_bytes', size)
        return Resident(tensor)

    def pack(self, tensor, protected):
        with self._lock:
            return self._pack(tensor, protected)

    def _pack(self, tensor, protected):
        import torch

        size = tensor.numel() * tensor.element_size()
        key = storage_key(tensor)
        if key in protected or parameter_alias(tensor, protected):
            return self._exclude(tensor, size, 'parameter')
        if not self.transport.eligible(tensor):
            return self._exclude(tensor, size, 'device', other=True)
        if tensor.layout != torch.strided:
            return self._exclude(tensor, size, 'layout', other=True)
        if not tensor.is_floating_point():
            return self._exclude(tensor, size, 'nonfloating', other=True)
        # Leaf storage is ambiguous under custom autograd.Function.forward
        # (no grad tracking). Only a known, newly allocated KAI kernel
        # intermediate may opt in; e.g. streamed CE's dX but never its dW.
        marked = tensor.is_leaf and not tensor.requires_grad and getattr(tensor, '_kai_offload_owned_activation', False) is True
        if tensor.is_leaf and not marked:
            return self._exclude(tensor, size, 'leaf', other=True)
        if size < self.min_bytes:
            return self._exclude(tensor, size, 'small', other=True)
        if (key is None or tensor._base is not None or not tensor.is_contiguous()
                or tensor.storage_offset() or key[2] != size):
            return self._exclude(tensor, size, 'shared')
        prior = self._copies.get(id(tensor))
        if prior is not None and prior.source() is tensor and prior.version == tensor._version:
            prior.saves += 1
            self._record(tensor.device, 'reused_saves')
            return prior
        if not self._versions.supports(tensor):
            return self._exclude(tensor, size, 'version', other=True)
        if marked:
            self._record(tensor.device, 'marked_activation_saves')
        if self._stats['live_bytes'] + size > self.limit:
            self._collect()
        if self._stats['live_bytes'] + size > self.limit:
            self._record(tensor.device, 'eligible_bytes', size)
            self._record(tensor.device, 'budget_fallback_bytes', size)
            if self._stats['live_bytes'] - self._stats['pending_bytes'] + size <= self.limit:
                self._record(tensor.device, 'inflight_fallback_bytes', size)
            return Resident(tensor)
        anchor = self._versions.anchor(tensor)
        if anchor is None:
            return self._exclude(tensor, size, 'version', other=True)
        self._record(tensor.device, 'eligible_bytes', size)
        saved = self.transport.save(tensor)
        if saved is None:
            self._record(tensor.device, 'allocation_fallback_bytes', size)
            return Resident(tensor)
        entry = Stored(self, tensor, anchor, saved, size)
        self._gauge(tensor.device, 'live', size)
        self._record(tensor.device, 'moved_tensors')
        self._record(tensor.device, 'moved_bytes', size)
        self._copies[id(tensor)] = entry
        return entry

    def report(self):
        with self._lock:
            self._clear_cache()
            self._collect()
            return dict(limit_bytes=self.limit, restore_cache_limit_bytes=self.cache_limit,
                        **{key: self._stats[key] for key in _FIELDS})

    def device_report(self):
        with self._lock:
            self._collect()
            return {device: {key: stats[key] for key in _FIELDS}
                    for device, stats in self._devices.items()}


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
