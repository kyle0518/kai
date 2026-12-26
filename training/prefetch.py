"""Bounded, ordered, cancelable CPU prefetching for training microbatches.

The prefetcher owns one worker thread and never advances a training cursor.  A
request becomes *consumed* only when :meth:`Prefetcher.take` returns it (or
raises :class:`PrefetchError` for that request).  Callers therefore checkpoint
the main loop's attempt counter, not the worker's read-ahead position.

``depth`` bounds read-ahead requests, including the in-flight fetch.  ``max_bytes``
bounds retained raw/tensor payloads plus the declared in-flight reservation.  A
single request larger than the budget is allowed to run alone; it never waits
for memory that only its own consumer could release.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
import queue
import sys
import threading
from time import perf_counter
from types import ModuleType
from typing import Any, Callable, Iterable, Iterator


def _index(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f'{name} must be a non-negative integer')
    return value


def _indices(values: Iterable[int], name: str) -> tuple[int, ...]:
    result = tuple(_index(value, name) for value in values)
    return result


@dataclass(frozen=True)
class PrefetchRequest:
    """One main-loop attempt with an immutable description of its batches.

    ``batches`` contains non-empty index tuples for real microbatches.  ``None``
    preserves the token-planned empty-tail contract and ``()`` preserves the
    legacy empty-list contract; both have zero token weight.  ``indices`` is the
    flattened real-sample order and must equal the non-empty batch contents.
    ``fallback_indices`` is read only when a ``None``/empty tail needs the
    deterministic real fallback microbatch.
    """

    epoch: int
    group: int
    rank: int
    indices: tuple[int, ...]
    batches: tuple[tuple[int, ...] | None, ...]
    fallback_indices: tuple[int, ...] = ()
    reserve_bytes: int = 0

    def __post_init__(self):
        _index(self.epoch, 'epoch')
        _index(self.group, 'group')
        _index(self.rank, 'rank')
        _index(self.reserve_bytes, 'reserve_bytes')
        indices = _indices(self.indices, 'indices')
        batches = tuple(
            None if batch is None else _indices(batch, 'batch indices')
            for batch in self.batches
        )
        fallback = _indices(self.fallback_indices, 'fallback_indices')
        flattened = tuple(index for batch in batches if batch for index in batch)
        if flattened != indices:
            raise ValueError('indices must be the flattened non-empty batches, in order')
        object.__setattr__(self, 'indices', indices)
        object.__setattr__(self, 'batches', batches)
        object.__setattr__(self, 'fallback_indices', fallback)


@dataclass(frozen=True)
class PayloadBytes:
    """Approximate retained payload size, split into raw and tensor storage."""

    raw_bytes: int
    tensor_bytes: int
    pinned_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.raw_bytes + self.tensor_bytes


@dataclass(frozen=True)
class Prefetched:
    request: PrefetchRequest
    value: Any
    wait_seconds: float
    queue_depth_before: int


@dataclass(frozen=True)
class PrefetchStats:
    depth: int
    max_bytes: int
    produced: int
    consumed: int
    queued: int
    in_flight: int
    outstanding: int
    queued_raw_bytes: int
    queued_tensor_bytes: int
    queued_pinned_bytes: int
    in_flight_reserved_bytes: int
    accounted_bytes: int
    peak_accounted_bytes: int
    peak_raw_bytes: int
    peak_tensor_bytes: int
    peak_pinned_bytes: int
    max_queue_depth: int
    peak_outstanding: int
    wait_seconds_total: float
    wait_seconds_max: float
    synchronous_fetches: int
    background_fetches: int
    oversized_fetches: int
    errors: int
    thread_alive: bool
    closed: bool


class PrefetchError(RuntimeError):
    """A fetch failure tied to its source request and original exception."""

    def __init__(self, request: PrefetchRequest, cause: BaseException):
        self.request = request
        self.cause = cause
        super().__init__(
            f'prefetch failed at epoch={request.epoch} group={request.group} '
            f'rank={request.rank} indices={request.indices}: '
            f'{type(cause).__name__}: {cause}')


@dataclass(frozen=True)
class _Outcome:
    sequence: int
    request: PrefetchRequest
    value: Any
    size: PayloadBytes
    error: BaseException | None


def _tensor_module() -> ModuleType | None:
    return sys.modules.get('torch')


def _measure(value: Any, seen: set[int], storages: set[tuple[Any, ...]],
             devices: set[str]) -> PayloadBytes:
    """Measure common training payloads without importing torch.

    Tensor storage is counted once even when several views share it.  Python
    containers and sample objects are counted once by identity.  This is a
    conservative accounting mechanism for prefetch ownership, not a substitute
    for allocator/RSS measurements in the benchmark.
    """
    torch = _tensor_module()
    if torch is not None and isinstance(value, torch.Tensor):
        storage = value.untyped_storage()
        key = (str(value.device), storage.data_ptr(), storage.nbytes())
        tensor_bytes = 0
        if key not in storages:
            storages.add(key)
            tensor_bytes = storage.nbytes()
        devices.add(str(value.device))
        pinned = tensor_bytes if value.device.type == 'cpu' and value.is_pinned() else 0
        return PayloadBytes(0, tensor_bytes, pinned)

    identity = id(value)
    if identity in seen:
        return PayloadBytes(0, 0, 0)
    seen.add(identity)
    size = sys.getsizeof(value)

    if isinstance(value, Mapping):
        raw, tensor, pinned = size, 0, 0
        for key, item in value.items():
            part = _measure(key, seen, storages, devices)
            raw += part.raw_bytes
            tensor += part.tensor_bytes
            pinned += part.pinned_bytes
            part = _measure(item, seen, storages, devices)
            raw += part.raw_bytes
            tensor += part.tensor_bytes
            pinned += part.pinned_bytes
        return PayloadBytes(raw, tensor, pinned)

    if isinstance(value, (list, tuple, set, frozenset)):
        raw, tensor, pinned = size, 0, 0
        for item in value:
            part = _measure(item, seen, storages, devices)
            raw += part.raw_bytes
            tensor += part.tensor_bytes
            pinned += part.pinned_bytes
        return PayloadBytes(raw, tensor, pinned)

    if is_dataclass(value) and not isinstance(value, type):
        raw, tensor, pinned = size, 0, 0
        for field in fields(value):
            part = _measure(getattr(value, field.name), seen, storages, devices)
            raw += part.raw_bytes
            tensor += part.tensor_bytes
            pinned += part.pinned_bytes
        return PayloadBytes(raw, tensor, pinned)

    if hasattr(value, '__dict__') and not isinstance(value, (ModuleType, type)):
        raw, tensor, pinned = size, 0, 0
        for item in vars(value).values():
            part = _measure(item, seen, storages, devices)
            raw += part.raw_bytes
            tensor += part.tensor_bytes
            pinned += part.pinned_bytes
        return PayloadBytes(raw, tensor, pinned)

    slots = getattr(type(value), '__slots__', ())
    if slots:
        raw, tensor, pinned = size, 0, 0
        for name in slots if isinstance(slots, tuple) else (slots,):
            if hasattr(value, name):
                part = _measure(getattr(value, name), seen, storages, devices)
                raw += part.raw_bytes
                tensor += part.tensor_bytes
                pinned += part.pinned_bytes
        return PayloadBytes(raw, tensor, pinned)

    # NumPy arrays and similar buffer objects expose nbytes.  getsizeof already
    # includes owning contiguous storage on common implementations, so avoid
    # adding it twice.
    nbytes = getattr(value, 'nbytes', None)
    if type(nbytes) is int and nbytes > size:
        size = nbytes
    return PayloadBytes(size, 0, 0)


def measure_payload(value: Any) -> PayloadBytes:
    """Return approximate raw/tensor/pinned bytes retained by ``value``."""
    return _measure(value, set(), set(), set())


def _non_cpu_tensors(value: Any) -> tuple[str, ...]:
    torch = _tensor_module()
    if torch is None:
        return ()
    found: set[str] = set()
    seen: set[int] = set()

    def visit(item: Any):
        if id(item) in seen:
            return
        seen.add(id(item))
        if isinstance(item, torch.Tensor):
            if item.device.type != 'cpu':
                found.add(str(item.device))
            return
        if isinstance(item, Mapping):
            for key, child in item.items():
                visit(key)
                visit(child)
        elif isinstance(item, (list, tuple, set, frozenset)):
            for child in item:
                visit(child)
        elif is_dataclass(item) and not isinstance(item, type):
            for field in fields(item):
                visit(getattr(item, field.name))
        elif hasattr(item, '__dict__') and not isinstance(item, (ModuleType, type)):
            for child in vars(item).values():
                visit(child)
        else:
            slots = getattr(type(item), '__slots__', ())
            for name in slots if isinstance(slots, tuple) else (slots,):
                if name not in ('__dict__', '__weakref__') and hasattr(item, name):
                    visit(getattr(item, name))

    visit(value)
    return tuple(sorted(found))


class Prefetcher:
    """A single-worker, bounded, ordered CPU prefetcher.

    Parameters
    ----------
    requests:
        Finite request iterable.  Request metadata is copied into a tuple; use a
        per-epoch prefetcher for long runs so the metadata itself stays bounded.
    fetch:
        Called in the worker for positive depth and in the caller thread for
        depth zero.  It must be safe for one background thread and must not use
        global RNG, optimizers, distributed collectives, or training cursors.
    depth:
        Maximum read-ahead requests, including the in-flight fetch.  Zero is
        synchronous and starts no thread.
    max_bytes:
        Budget for queued payloads plus in-flight reservations.  ``reserve_bytes``
        should upper-bound one fetch's temporary raw/tensor working set.  A
        request larger than the budget runs alone and is never deadlocked.
    """

    def __init__(self, requests: Iterable[PrefetchRequest],
                 fetch: Callable[[PrefetchRequest], Any], *, depth: int,
                 max_bytes: int):
        if type(depth) is not int or depth < 0:
            raise ValueError('depth must be a non-negative integer')
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError('max_bytes must be a positive integer')
        if not callable(fetch):
            raise TypeError('fetch must be callable')
        self._requests = tuple(requests)
        if any(not isinstance(request, PrefetchRequest) for request in self._requests):
            raise TypeError('requests must contain PrefetchRequest instances')
        self._fetch = fetch
        self.depth = depth
        self.max_bytes = max_bytes

        self._condition = threading.Condition()
        self._cancel = threading.Event()
        self._queue: queue.Queue[_Outcome] = queue.Queue(maxsize=max(1, depth))
        self._thread: threading.Thread | None = None
        self._worker_done = threading.Event()
        self._closed = False
        self._started = False

        self._next_schedule = 0
        self._next_take = 0
        self._in_flight_reserved = 0
        self._accounted_bytes = 0
        self._queued_raw = 0
        self._queued_tensor = 0
        self._queued_pinned = 0
        self._peak_accounted = 0
        self._peak_raw = 0
        self._peak_tensor = 0
        self._peak_pinned = 0
        self._max_queue_depth = 0
        self._peak_outstanding = 0
        self._wait_seconds_total = 0.0
        self._wait_seconds_max = 0.0
        self._synchronous_fetches = 0
        self._background_fetches = 0
        self._oversized_fetches = 0
        self._errors = 0
        self._terminal_error: PrefetchError | None = None
        self._background_error: PrefetchError | None = None

    def __enter__(self):
        self._ensure_started()
        return self

    def __exit__(self, exc_type, exc, traceback):
        # Unconsumed outcomes, including a completed background error, are
        # discarded on early stop/pause.  Errors already delivered by take()
        # have propagated to the caller and must not be raised a second time.
        self.close()
        return False

    def __iter__(self) -> Iterator[Prefetched]:
        return self

    def __next__(self) -> Prefetched:
        return self.take()

    @property
    def consumed(self) -> int:
        """Diagnostic handoff count; checkpoint the main loop's attempt instead."""
        with self._condition:
            return self._next_take

    @property
    def error(self) -> PrefetchError | None:
        """First completed fetch error, including one discarded by early close."""
        return self._terminal_error or self._background_error

    @property
    def closed(self) -> bool:
        return self._closed

    def stats(self) -> PrefetchStats:
        with self._condition:
            produced = self._next_schedule
            consumed = self._next_take
            return PrefetchStats(
                depth=self.depth,
                max_bytes=self.max_bytes,
                produced=produced,
                consumed=consumed,
                queued=self._queue.qsize(),
                in_flight=int(self._in_flight_reserved > 0),
                outstanding=max(0, produced - consumed),
                queued_raw_bytes=self._queued_raw,
                queued_tensor_bytes=self._queued_tensor,
                queued_pinned_bytes=self._queued_pinned,
                in_flight_reserved_bytes=self._in_flight_reserved,
                accounted_bytes=self._accounted_bytes,
                peak_accounted_bytes=self._peak_accounted,
                peak_raw_bytes=self._peak_raw,
                peak_tensor_bytes=self._peak_tensor,
                peak_pinned_bytes=self._peak_pinned,
                max_queue_depth=self._max_queue_depth,
                peak_outstanding=self._peak_outstanding,
                wait_seconds_total=self._wait_seconds_total,
                wait_seconds_max=self._wait_seconds_max,
                synchronous_fetches=self._synchronous_fetches,
                background_fetches=self._background_fetches,
                oversized_fetches=self._oversized_fetches,
                errors=self._errors,
                thread_alive=self._thread.is_alive() if self._thread is not None else False,
                closed=self._closed,
            )

    def take(self) -> Prefetched:
        """Return the next request/value pair or raise its ordered fetch error."""
        if self._closed:
            raise RuntimeError('prefetcher is closed')
        if self._terminal_error is not None:
            raise self._terminal_error from self._terminal_error.cause
        if self._next_take >= len(self._requests):
            raise StopIteration
        self._ensure_started()
        if self.depth == 0:
            return self._take_synchronous()

        started = perf_counter()
        while True:
            try:
                outcome = self._queue.get(timeout=0.05)
                break
            except queue.Empty:
                if self._closed:
                    raise RuntimeError('prefetcher is closed')
                if self._worker_done.is_set() and self._queue.empty():
                    error = RuntimeError('prefetch worker stopped before delivering all requests')
                    self._terminal_error = PrefetchError(self._requests[self._next_take], error)
                    raise self._terminal_error from error
        wait_seconds = perf_counter() - started
        with self._condition:
            expected = self._next_take
            if outcome.sequence != expected:
                error = RuntimeError(
                    f'prefetch order violation: expected request {expected}, got {outcome.sequence}')
                self._terminal_error = PrefetchError(outcome.request, error)
                raise self._terminal_error from error
            self._next_take += 1
            self._accounted_bytes -= outcome.size.total_bytes
            self._queued_raw -= outcome.size.raw_bytes
            self._queued_tensor -= outcome.size.tensor_bytes
            self._queued_pinned -= outcome.size.pinned_bytes
            self._wait_seconds_total += wait_seconds
            self._wait_seconds_max = max(self._wait_seconds_max, wait_seconds)
            queue_depth = self._queue.qsize()
            self._condition.notify_all()
        if outcome.error is not None:
            self._terminal_error = PrefetchError(outcome.request, outcome.error)
            raise self._terminal_error from outcome.error
        return Prefetched(outcome.request, outcome.value, wait_seconds, queue_depth)

    def close(self):
        """Cancel read-ahead and join the worker; safe to call repeatedly."""
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._cancel.set()
            self._condition.notify_all()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        self._worker_done.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        with self._condition:
            self._queued_raw = self._queued_tensor = self._queued_pinned = 0
            self._in_flight_reserved = 0
            self._accounted_bytes = 0
            self._condition.notify_all()

    def _ensure_started(self):
        with self._condition:
            if self._started or self._closed:
                return
            self._started = True
            if self.depth == 0:
                return
            self._thread = threading.Thread(
                target=self._run, name=f'kai-prefetch-{id(self)}', daemon=False)
            self._thread.start()

    def _reservation(self, request: PrefetchRequest) -> int:
        # An unspecified reservation is conservative: only one request can be
        # in flight.  Callers that want depth > 1 should declare an upper bound.
        return request.reserve_bytes or self.max_bytes

    def _take_synchronous(self) -> Prefetched:
        request = self._requests[self._next_take]
        reservation = self._reservation(request)
        with self._condition:
            self._next_schedule += 1
            self._peak_outstanding = max(
                self._peak_outstanding, self._next_schedule - self._next_take)
        started = perf_counter()
        try:
            value = self._fetch(request)
            devices = _non_cpu_tensors(value)
            if devices:
                raise ValueError(f'CPU prefetch received non-CPU tensors on {devices}')
            size = measure_payload(value)
            if size.total_bytes > reservation:
                raise MemoryError(
                    f'payload uses {size.total_bytes} bytes, exceeding '
                    f'reserve_bytes={reservation}')
        except BaseException as cause:
            with self._condition:
                self._next_take += 1
                self._synchronous_fetches += 1
                self._errors += 1
                error = PrefetchError(request, cause)
                self._terminal_error = error
            raise error from cause
        with self._condition:
            self._next_take += 1
            self._synchronous_fetches += 1
            self._peak_accounted = max(self._peak_accounted, size.total_bytes)
            self._peak_raw = max(self._peak_raw, size.raw_bytes)
            self._peak_tensor = max(self._peak_tensor, size.tensor_bytes)
            self._peak_pinned = max(self._peak_pinned, size.pinned_bytes)
            if reservation > self.max_bytes:
                self._oversized_fetches += 1
        return Prefetched(request, value, perf_counter() - started, 0)

    def _run(self):
        active_sequence = None
        try:
            while True:
                with self._condition:
                    while not self._cancel.is_set():
                        if self._next_schedule >= len(self._requests):
                            return
                        if self._next_schedule - self._next_take >= self.depth:
                            self._condition.wait()
                            continue
                        request = self._requests[self._next_schedule]
                        reservation = self._reservation(request)
                        oversized = reservation > self.max_bytes
                        if oversized:
                            if self._accounted_bytes:
                                self._condition.wait()
                                continue
                        elif self._accounted_bytes + reservation > self.max_bytes:
                            self._condition.wait()
                            continue
                        break
                    if self._cancel.is_set():
                        return
                    sequence = self._next_schedule
                    active_sequence = sequence
                    request = self._requests[sequence]
                    reservation = self._reservation(request)
                    oversized = reservation > self.max_bytes
                    self._next_schedule += 1
                    self._peak_outstanding = max(
                        self._peak_outstanding, self._next_schedule - self._next_take)
                    self._in_flight_reserved = reservation
                    self._accounted_bytes += reservation
                    self._peak_accounted = max(self._peak_accounted, self._accounted_bytes)
                    if oversized:
                        self._oversized_fetches += 1
                    self._background_fetches += 1

                value = None
                size = PayloadBytes(0, 0, 0)
                error = None
                try:
                    value = self._fetch(request)
                    devices = _non_cpu_tensors(value)
                    if devices:
                        raise ValueError(f'CPU prefetch received non-CPU tensors on {devices}')
                    size = measure_payload(value)
                    if size.total_bytes > reservation:
                        raise MemoryError(
                            f'payload uses {size.total_bytes} bytes, exceeding '
                            f'reserve_bytes={reservation}')
                except BaseException as cause:
                    error = cause
                    value = None
                    size = PayloadBytes(0, 0, 0)

                with self._condition:
                    self._in_flight_reserved = 0
                    self._accounted_bytes += size.total_bytes - reservation
                    self._peak_accounted = max(self._peak_accounted, self._accounted_bytes)
                    if error is not None:
                        self._errors += 1
                        if not self._cancel.is_set() and self._background_error is None:
                            failed = PrefetchError(request, error)
                            failed.__cause__ = error
                            self._background_error = failed
                    self._condition.notify_all()

                if self._cancel.is_set():
                    return
                outcome = _Outcome(sequence, request, value, size, error)
                with self._condition:
                    # Publish accounting before the queue item so an immediate
                    # consumer cannot decrement bytes that were never added.
                    self._queued_raw += size.raw_bytes
                    self._queued_tensor += size.tensor_bytes
                    self._queued_pinned += size.pinned_bytes
                    self._peak_raw = max(self._peak_raw, self._queued_raw)
                    self._peak_tensor = max(self._peak_tensor, self._queued_tensor)
                    self._peak_pinned = max(self._peak_pinned, self._queued_pinned)
                while not self._cancel.is_set():
                    try:
                        self._queue.put(outcome, timeout=0.05)
                        break
                    except queue.Full:
                        continue
                if self._cancel.is_set():
                    return
                active_sequence = None
                with self._condition:
                    self._max_queue_depth = max(self._max_queue_depth, self._queue.qsize())
                    self._condition.notify_all()
                if error is not None:
                    return
        except BaseException as cause:
            # Defensive: an internal worker failure still reaches the main
            # thread instead of leaving it blocked forever.
            with self._condition:
                sequence = (active_sequence if active_sequence is not None
                            else min(self._next_schedule, len(self._requests) - 1))
                request = self._requests[sequence] if self._requests else None
                self._errors += 1
            if request is not None and not self._cancel.is_set():
                failed = PrefetchError(request, cause)
                failed.__cause__ = cause
                if self._background_error is None:
                    self._background_error = failed
                outcome = _Outcome(sequence, request, None, PayloadBytes(0, 0, 0), cause)
                while not self._cancel.is_set():
                    try:
                        self._queue.put(outcome, timeout=0.05)
                        break
                    except queue.Full:
                        continue
        finally:
            self._worker_done.set()
            with self._condition:
                self._condition.notify_all()


def coordinate_prefetch_error(error: BaseException | None, *, group=None, device=None):
    """Main-thread-only cross-rank exit hook for prefetch failures.

    All ranks must call this hook when any rank fails.  The failing rank keeps
    its original exception; peers receive a consistent controlled exit.  This
    function is never called by the prefetch worker.
    """
    if group is None:
        if error is not None:
            raise error
        return
    healthy = group.all_finite(error is None, device)
    if error is not None:
        raise error
    if not healthy:
        raise RuntimeError('another rank failed during data prefetch')


__all__ = [
    'PayloadBytes', 'PrefetchError', 'PrefetchRequest', 'PrefetchStats',
    'Prefetched', 'Prefetcher', 'coordinate_prefetch_error', 'measure_payload',
]
