"""Bounded saved-activation transport. Never move model state or parameter storage."""
from collections import Counter, defaultdict, OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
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
    __slots__ = ('value', 'version', '__weakref__')

    def __init__(self, tensor):
        self.value, self.version = tensor.detach(), tensor._version

    def unpack(self):
        if self.value._version != self.version:
            raise RuntimeError('A tensor needed for backward was modified in place')
        return self.value


@dataclass
class Cached:
    entry: object
    value: object
    ready: object
    device: object
    size: int
    ordinal: int
    node: object
    prefetched: bool = False


class ForwardTrace:
    """Only weak saved-entry references and bounded metadata, never a GPU graph."""
    def __init__(self):
        self.entries = []
        self.signature = None
        self.task = None
        self.observed = []
        self.expected = None
        self.disabled_task = None

    def append(self, entry):
        index = len(self.entries)
        self.entries.append(ref(entry))
        return index

    def seal(self, maximum):
        if not self.entries or len(self.entries) > maximum:
            return
        entries = [r() for r in self.entries]
        if all(e is not None for e in entries):
            self.signature = tuple((str(e.device), str(e.dtype), e.shape, e.size, e.saves) for e in entries)

    def observe(self, task, entry, expected, maximum):
        if self.signature is None:
            return None
        if self.task != task:
            self.task, self.observed, self.expected = task, [], expected
        if len(self.observed) >= maximum:
            self.expected = None
            return None
        position = len(self.observed)
        self.observed.append(entry.index)
        if self.expected is None:
            return None
        if position >= len(self.expected) or self.expected[position] != entry.index:
            self.expected = None
            return None
        if position + 1 < len(self.expected):
            return self.entries[self.expected[position + 1]]()
        return None


class Stored:
    def __init__(self, pool, source, anchor, saved, size, trace=None):
        self.pool, self.source = pool, ref(source)
        self.anchor, self.version, self.device = anchor, source._version, source.device
        self.source_key, self.shape, self.stride, self.dtype = storage_key(source), tuple(source.shape), source.stride(), source.dtype
        self.host, self.ready = saved
        self.last_copy = self.ready
        self.size, self.saves = size, 1
        self.trace, self.index = trace, trace.append(self) if trace is not None else None
        self.aliases = []
        self._restored = None
        self._restored_event = None
        self._task = None
        self._accesses = 0

    def resident_payload(self):
        # A live exact source, or a known true view of that source, already
        # owns the original allocation. Never keep it alive just to reuse it.
        source = self.source()
        if (source is not None and storage_key(source) == self.source_key
                and tuple(source.shape) == self.shape and source.stride() == self.stride
                and source.dtype == self.dtype and source._version == self.version):
            return source.detach()
        for weak in self.aliases:
            resident = weak()
            if resident is not None:
                value = resident.value
                if (storage_key(value) == self.source_key and value.dtype == self.dtype
                        and not value.is_neg() and not value.is_conj()
                        and value._version == self.version):
                    # Only registered genuine _base views of this source,
                    # never an unrelated matching pointer or a parameter.
                    return value.as_strided(self.shape, self.stride, 0)
        return None

    def copy(self):
        pool = self.pool
        payload, self.last_copy = pool.transport.restore(self.host, self.device, self.ready)
        value = pool._versions.restored(self.anchor, payload)
        pool._record(self.device, 'restored_bytes', self.size)
        pool._record(self.device, 'restore_copies')
        self._restored, self._restored_event = ref(value), self.last_copy
        return value, self.last_copy

    def unpack(self):
        with self.pool._lock:
            return self._unpack()

    def _unpack(self):
        pool = self.pool
        if self.anchor._version != self.version:
            pool._abort_task()
            raise RuntimeError('An offloaded activation needed for backward was modified in place')
        pool._record(self.device, 'restore_calls')
        task, node = (pool._current_task() if self.saves > 1 or pool._cache_entries
                      or (pool.prefetch_limit and self.trace is not None) else (None, None))
        if task != self._task:
            self._task, self._accesses = task, 0
        self._accesses += 1
        pool._advance(self.device)
        cached = pool._take_cached(self)
        if cached is not None:
            value, event = cached.value, cached.ready
            if cached.prefetched:
                pool._record(self.device, 'prefetch_hits')
                pool._record(self.device, 'prefetch_hit_bytes', self.size)
            else:
                pool._reuse(self, 'cache')
                if cached.node != node:
                    pool._record(self.device, 'cross_node_reuses')
        else:
            value = self._restored() if self._restored is not None else None
            if value is not None:
                event = self._restored_event
                pool._reuse(self, 'weak')
            else:
                resident = self.resident_payload()
                if resident is not None:
                    # A live native storage needs no H2D copy, but it still
                    # needs the producer event and consumer record_stream.
                    value = pool._versions.restored(self.anchor, resident)
                    pool._reuse(self, 'resident')
                    pool.transport.consume(value, self.ready)
                    pool._observe(self, task, node)
                    return value
                value, event = self.copy()
        pool.transport.consume(value, event)
        if task is not None and self.saves > self._accesses:
            pool._cache(self, value, event, node)
        pool._observe(self, task, node)
        return value

    def __del__(self):
        if hasattr(self, 'size'):
            self.pool._retire(self.device, self.host, self.last_copy, self.size, self)


_COUNTERS = ('moved_bytes', 'restored_bytes', 'moved_tensors', 'reused_saves', 'eligible_bytes',
             'budget_fallback_bytes', 'inflight_fallback_bytes', 'allocation_fallback_bytes',
             'restore_calls', 'restore_copies', 'reused_restores', 'avoided_restore_bytes',
             'live_bytes', 'peak_bytes', 'pending_bytes', 'pending_peak_bytes',
             'restore_cache_live_bytes', 'restore_cache_peak_bytes', 'marked_activation_saves',
             'cache_reuses', 'cross_node_reuses', 'weak_reuses', 'resident_reuses',
             'resident_avoided_restore_bytes', 'resident_alias_skipped_bytes',
             'resident_alias_skips', 'cache_evictions', 'prefetch_copies', 'prefetched_bytes',
             'prefetch_hits', 'prefetch_hit_bytes', 'prefetch_wasted_bytes')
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
    def __init__(self, limit, *, min_bytes=64 << 10, transport=None, prefetch=False):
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
        # Short-distance, graph-task-scoped retention. The process total AND
        # each device are capped; no GPU graph or original storage is retained.
        self.cache_limit = min(limit, 16 << 20)
        self.cache_distance = 8
        self.prefetch_limit = min(self.cache_limit, 4 << 20) if prefetch else 0
        self._cache_entries = OrderedDict()
        self._retired_gpu = []
        self._ordinals = Counter()
        self._task_api = True
        self._task = None
        self._task_traces = {}
        # Two identical complete observed backwards required for lookahead.
        self._plans = OrderedDict()
        self._trace_limit = 8192
        self._plan_limit = 8
        self._lookahead_frozen = False
        self._resident_bases = {}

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
            self._drop_cached(id(entry), evicted=False)
            if event is None:
                self._gauge(device, 'live', -size)
            else:
                # A retired buffer is charged until its last event is
                # observed complete. Some may already be complete before
                # polling, hence this is event-held, not measured DMA overlap.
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

    def _reuse(self, entry, kind):
        self._record(entry.device, 'reused_restores')
        self._record(entry.device, 'avoided_restore_bytes', entry.size)
        self._record(entry.device, kind + '_reuses')
        if kind == 'resident':
            self._record(entry.device, 'resident_avoided_restore_bytes', entry.size)

    def _current_task(self):
        if not self._task_api:
            return None, None
        import torch

        # Private graph-task/callback API is feature-gated. If unavailable,
        # use only weak and confirmed resident storage reuse, never keep a
        # strong cross-node restore without a reliable task boundary.
        try:
            task = torch._C._current_graph_task_id()
        except (RuntimeError, AttributeError, TypeError):
            self._task_api = False
            self._abort_task()
            return None, None
        if task < 0:
            return None, None
        if task != self._task:
            self._abort_task()
            owner = ref(self)

            def finished():
                pool = owner()
                if pool is not None:
                    with pool._lock:
                        if pool._task == task:
                            pool._finish_task()

            try:
                torch.autograd.Variable._execution_engine.queue_callback(finished)
            except (RuntimeError, AttributeError, TypeError):
                self._task_api = False
                return None, None
            self._task = task
        try:
            node = torch._C._current_autograd_node()
            key = None if node is None else (node._sequence_nr(), node.name())
        except (RuntimeError, AttributeError, TypeError):
            key = None
        return task, key

    def _collect_gpu(self):
        waiting = []
        for cached in self._retired_gpu:
            if cached.ready is None or self.transport.complete(cached.ready):
                self._gauge(cached.device, 'restore_cache_live', -cached.size)
            else:
                waiting.append(cached)
        self._retired_gpu = waiting

    def _drop_cached(self, key, *, evicted=True):
        cached = self._cache_entries.pop(key, None)
        if cached is None:
            return
        if evicted:
            self._record(cached.device, 'cache_evictions')
        if cached.prefetched:
            self._record(cached.device, 'prefetch_wasted_bytes', cached.size)
            entry = cached.entry()
            if entry is not None and entry._restored is not None and entry._restored() is cached.value:
                # An abandoned speculative copy is not a subsequent weak
                # cache hit even if its event-held destination still exists.
                entry._restored = entry._restored_event = None
            # Don't uncharge a speculative GPU buffer while its actual copy
            # is outstanding. It owns no original source/GPU graph.
            if cached.ready is not None:
                # Never query CUDA from Stored.__del__; defer polling to a
                # normal cache admission/task boundary/report.
                self._retired_gpu.append(cached)
                return
        self._gauge(cached.device, 'restore_cache_live', -cached.size)

    def _take_cached(self, entry):
        cached = self._cache_entries.pop(id(entry), None)
        if cached is None:
            return None
        if cached.entry() is not entry:
            raise RuntimeError('Activation restore cache identity mismatch')
        self._gauge(cached.device, 'restore_cache_live', -cached.size)
        return cached

    def _advance(self, device):
        self._ordinals[str(device)] += 1
        ordinal = self._ordinals[str(device)]
        expired = []
        for key, cached in self._cache_entries.items():
            if cached.device != device:
                continue
            if ordinal - cached.ordinal <= self.cache_distance:
                break  # remaining entries on this device are newer
            expired.append(key)
        for key in expired:
            self._drop_cached(key)

    def _room(self, entry, *, evict):
        if entry.size > self.cache_limit:
            return False
        if self._stats['restore_cache_live_bytes'] + entry.size > self.cache_limit:
            self._collect_gpu()
        while self._stats['restore_cache_live_bytes'] + entry.size > self.cache_limit:
            if not evict or not self._cache_entries:
                return False
            self._drop_cached(next(iter(self._cache_entries)))
            if self._retired_gpu:
                self._collect_gpu()
        return self._devices[str(entry.device)]['restore_cache_live_bytes'] + entry.size <= self.cache_limit

    def _cache(self, entry, value, event, node, *, prefetched=False):
        if not self._room(entry, evict=not prefetched):
            return False
        key = id(entry)
        self._cache_entries[key] = Cached(ref(entry), value, event, entry.device, entry.size,
                                          self._ordinals[str(entry.device)], node, prefetched)
        self._gauge(entry.device, 'restore_cache_live', entry.size)
        return True

    def _abort_task(self):
        for key in tuple(self._cache_entries):
            self._drop_cached(key, evicted=False)
        self._collect_gpu()
        self._ordinals.clear()
        self._task_traces.clear()
        self._task = None

    def _finish_task(self):
        for trace in (() if self._lookahead_frozen else self._task_traces.values()):
            if (trace.signature is None or not trace.observed or
                    len(trace.observed) >= self._trace_limit):
                continue
            sequence = tuple(trace.observed)
            prior, count = self._plans.get(trace.signature, (None, 0))
            self._plans[trace.signature] = (sequence, min(2, count + 1) if prior == sequence else 1)
            self._plans.move_to_end(trace.signature)
            while len(self._plans) > self._plan_limit:
                self._plans.popitem(last=False)
        self._abort_task()

    def freeze_lookahead(self):
        """Finish learning before timed updates; never change the tested policy mid-arm."""
        with self._lock:
            self._abort_task()
            self._lookahead_frozen = True
            self._plans = OrderedDict((signature, value) for signature, value in self._plans.items()
                                      if value[1] >= 2)

    def _observe(self, entry, task, node):
        trace = entry.trace
        if task is None or trace is None or not self.prefetch_limit or trace.signature is None:
            return
        if trace.disabled_task == task:
            return
        prior = None
        if trace.task != task:
            prior, count = self._plans.get(trace.signature, (None, 0))
            if self._lookahead_frozen and count < 2:
                trace.disabled_task = task
                return
            self._task_traces[id(trace)] = trace
            prior = prior if count >= 2 else None
        next_entry = trace.observe(task, entry, prior, self._trace_limit)
        if (next_entry is None or next_entry is entry or next_entry.device != entry.device
                or next_entry.size > self.prefetch_limit or next_entry.anchor._version != next_entry.version
                or id(next_entry) in self._cache_entries
                or (next_entry._restored is not None and next_entry._restored() is not None)
                or next_entry.resident_payload() is not None):
            return
        # One speculative buffer per device, no useful-cache eviction; its
        # destination is allocated on the H2D stream, and demand consumption
        # later waits its own event. Wrong predictions are bounded and counted.
        if (any(c.prefetched and c.device == entry.device for c in self._cache_entries.values())
                or any(c.device == entry.device for c in self._retired_gpu)
                or not self._room(next_entry, evict=False)):
            return
        value, event = next_entry.copy()
        self._record(next_entry.device, 'prefetch_copies')
        self._record(next_entry.device, 'prefetched_bytes', next_entry.size)
        if not self._cache(next_entry, value, event, node, prefetched=True):
            # Both admissions are under the same lock; fail closed rather
            # than leave a speculative allocation outside the budget.
            raise RuntimeError('Activation lookahead exceeded its checked restore budget')

    @contextmanager
    def context(self, model):
        import torch

        if not model.training or not torch.is_grad_enabled():
            yield
            return
        with self._lock:
            # A failed backward might not reach its graph callback. Never
            # carry its retained restores or alias registry into a new forward.
            self._abort_task()
            self._collect()
            self._resident_bases.clear()
        protected = {storage_key(t) for t in (*model.parameters(), *model.buffers())}
        protected.discard(None)
        trace = ForwardTrace() if self.prefetch_limit and (not self._lookahead_frozen or self._plans) else None

        def pack(tensor):
            return self.pack(tensor, protected, trace)

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda saved: saved.unpack()):
            yield
        if trace is not None:
            trace.seal(self._trace_limit)

    def _remember_resident(self, tensor, entry):
        # Track only a proven contiguous, whole-storage base of a same-dtype
        # view, or an exact non-leaf base itself. No pointer-only alias match.
        base = tensor._base if tensor._base is not None else tensor
        key = storage_key(base)
        if (base.is_leaf or key is None or key != storage_key(tensor) or base.dtype != tensor.dtype
                or tensor.is_neg() or tensor.is_conj() or base.is_neg() or base.is_conj()
                or base.storage_offset() or not base.is_contiguous()
                or key[2] != base.numel() * base.element_size()):
            return
        record = self._resident_bases.get(id(base))
        if record is None or record[0]() is not base:
            record = self._resident_bases[id(base)] = (ref(base), [])
        record[1].append(ref(entry))
        prior = self._copies.get(id(base))
        if prior is not None and prior.source() is base:
            prior.aliases.append(ref(entry))

    def _resident(self, tensor, *, track=False):
        entry = Resident(tensor)
        if track:
            self._remember_resident(tensor, entry)
        return entry

    def _exclude(self, tensor, size, reason, *, other=False):
        for kind in (reason, 'other') if other else (reason,):
            self._record(tensor.device, f'excluded_{kind}_saves')
            self._record(tensor.device, f'excluded_{kind}_bytes', size)
        return self._resident(tensor, track=reason == 'shared')

    def pack(self, tensor, protected, trace=None):
        with self._lock:
            return self._pack(tensor, protected, trace)

    def _pack(self, tensor, protected, trace=None):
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
        known = self._resident_bases.get(id(tensor))
        if (known is not None and known[0]() is tensor and
                any((candidate := weak()) is not None and storage_key(candidate.value) == key
                    and candidate.value.dtype == tensor.dtype and candidate.version == tensor._version
                    for weak in known[1])):
            # The same original allocation is already held by a saved view.
            # Avoid an extra D2H snapshot and spend the host cap elsewhere.
            self._record(tensor.device, 'resident_alias_skips')
            self._record(tensor.device, 'resident_alias_skipped_bytes', size)
            return self._exclude(tensor, size, 'shared')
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
            return self._resident(tensor, track=True)
        anchor = self._versions.anchor(tensor)
        if anchor is None:
            return self._exclude(tensor, size, 'version', other=True)
        self._record(tensor.device, 'eligible_bytes', size)
        saved = self.transport.save(tensor)
        if saved is None:
            self._record(tensor.device, 'allocation_fallback_bytes', size)
            return self._resident(tensor, track=True)
        entry = Stored(self, tensor, anchor, saved, size, trace)
        self._gauge(tensor.device, 'live', size)
        self._record(tensor.device, 'moved_tensors')
        self._record(tensor.device, 'moved_bytes', size)
        self._copies[id(tensor)] = entry
        return entry

    def report(self):
        with self._lock:
            self._abort_task()
            self._collect()
            return dict(limit_bytes=self.limit, restore_cache_limit_bytes=self.cache_limit,
                        restore_cache_device_limit_bytes=self.cache_limit,
                        activation_lookahead_limit_bytes=self.prefetch_limit,
                        activation_lookahead_learned_plans=sum(count >= 2 for _, count in self._plans.values()),
                        activation_lookahead_frozen=int(self._lookahead_frozen),
                        **self._metrics(self._stats))

    @staticmethod
    def _metrics(stats):
        # Preserve historical JSON keys while exposing their exact meaning.
        return dict(**{key: stats[key] for key in _FIELDS},
                    retired_event_held_bytes=stats['pending_bytes'],
                    retired_event_held_peak_bytes=stats['pending_peak_bytes'],
                    retired_budget_fallback_bytes=stats['inflight_fallback_bytes'])

    def device_report(self):
        with self._lock:
            self._collect()
            self._collect_gpu()
            return {device: self._metrics(stats) for device, stats in self._devices.items()}


def attach(model, limit, *, prefetch=None):
    """Wrap the normal root forward, including MTP, PLE and depth readers.

    The non-reentrant checkpoint's internal hooks suppress intermediate saves
    within a recomputed block, but outer hooks capture boundary saves and any
    non-recomputed activations. DDP and serial MP both use this root forward.
    """
    if prefetch is None:
        # Experiment only: keep default training/Verify demand-driven until a
        # physical GPU run validates the lookahead ordering and tradeoff.
        import os
        prefetch = os.environ.get('KAI_EXPERIMENTAL_OFFLOAD_LOOKAHEAD') == '1'
    pool = model._kai_offload = SavedActivationOffload(limit, prefetch=prefetch)
    forward = model.forward

    @wraps(forward)
    def run(*args, **kwargs):
        with pool.context(model):
            return forward(*args, **kwargs)

    model.forward = run
    return pool
