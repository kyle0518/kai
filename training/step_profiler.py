"""Low-overhead, bounded instrumentation for training update steps.

The profiler is deliberately inert unless ``mode`` is ``"summary"`` or
``"trace"``.  It never stores tensors, resets CUDA peak-memory counters, or
synchronizes the device.  GPU span durations are read with non-blocking CUDA
event queries; a span remains explicitly unmeasured until both events are
ready.

Distributed aggregation is opt-in through ``summary(distributed=True)``.  The
caller must invoke it at the same completed-step barrier on every rank.
"""

from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Sequence


DATA_WAIT = "data_wait"
CPU_COLLATE = "cpu_collate"
H2D = "h2d"
MODEL_FORWARD = "model_forward"
PROJECTION_CE = "projection_ce"
BACKWARD = "backward"
GRADIENT_PROCESSING = "gradient_processing"
OPTIMIZER = "optimizer"
VALIDATION = "validation"
CHECKPOINT = "checkpoint"
COMMUNICATION = "communication"
EXPLICIT_WAIT = "explicit_wait"

SPAN_ORDER = (
    DATA_WAIT,
    CPU_COLLATE,
    H2D,
    MODEL_FORWARD,
    PROJECTION_CE,
    BACKWARD,
    GRADIENT_PROCESSING,
    OPTIMIZER,
    COMMUNICATION,
    EXPLICIT_WAIT,
    VALIDATION,
    CHECKPOINT,
)

_VALID_STATUSES = {"ok", "skipped", "failed"}


@dataclass(frozen=True)
class StepProfilerConfig:
    """Bounded sampling policy.

    ``step`` numbers are zero-based.  A step is selected when it is at least
    ``warmup_steps`` and ``(step - warmup_steps) % sample_interval == 0``.
    ``max_steps`` bounds selected records, including skipped/failed updates.
    ``max_events`` bounds CUDA event objects created for the profiler's entire
    lifetime.  ``max_spans`` bounds all retained CPU/GPU span records, including
    spans that are still open.  Later spans still execute, but are not recorded.
    Trace mode only keeps aggregated top operators, never a raw Chrome trace or
    tensor data.
    """

    mode: str = "off"
    warmup_steps: int = 5
    sample_interval: int = 10
    max_steps: int = 100
    max_events: int = 4096
    max_spans: int = 65536
    trace_steps: int = 3
    trace_topk: int = 20

    def __post_init__(self) -> None:
        if self.mode not in {"off", "summary", "trace"}:
            raise ValueError("mode must be 'off', 'summary', or 'trace'")
        for name in (
            "warmup_steps",
            "sample_interval",
            "max_steps",
            "max_events",
            "max_spans",
            "trace_steps",
            "trace_topk",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.sample_interval == 0:
            raise ValueError("sample_interval must be at least 1")
        if self.trace_topk == 0:
            raise ValueError("trace_topk must be at least 1")

    @property
    def enabled(self) -> bool:
        return self.mode != "off"


@dataclass(frozen=True)
class TokenCounts:
    """Python integer token counts; tensors are intentionally not accepted.

    ``padded`` and ``effective`` may be ``None`` when the data pipeline cannot
    observe them reliably.  Unknown values stay unknown in summaries instead
    of being inferred from padding ratios or residual time.
    """

    padded: int | None = None
    effective: int | None = None
    supervised: int = 0

    def __post_init__(self) -> None:
        for name in ("padded", "effective", "supervised"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
                raise ValueError(f"{name} must be a non-negative integer or None")
        if self.supervised is None:
            raise ValueError("supervised must be a non-negative integer")
        if self.effective is not None and self.supervised > self.effective:
            raise ValueError("supervised cannot exceed effective")
        if self.padded is not None:
            if self.supervised > self.padded:
                raise ValueError("supervised cannot exceed padded")
            if self.effective is not None and self.effective > self.padded:
                raise ValueError("effective cannot exceed padded")

    def to_dict(self) -> dict[str, int | None]:
        return {
            "padded": self.padded,
            "effective": self.effective,
            "supervised": self.supervised,
        }


@dataclass
class _SpanRecord:
    span_id: int
    step: int
    name: str
    category: str
    start_wall_ms: float
    device: int | None
    stream: Any
    parent_id: int | None
    depth: int
    nested: bool
    start_event: Any = None
    end_event: Any = None
    end_wall_ms: float | None = None
    gpu_ms: float | None = None
    gpu_unmeasured_reason: str | None = None
    error: str | None = None
    unclosed: bool = False
    finished: bool = False

    @property
    def wall_ms(self) -> float:
        if self.end_wall_ms is None:
            return 0.0
        return max(0.0, self.end_wall_ms - self.start_wall_ms)


@dataclass
class _StepRecord:
    step: int
    status: str
    wall_ms: float
    tokens: TokenCounts
    global_tokens: TokenCounts | None
    skip_reason: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "status": self.status,
            "wall_ms": self.wall_ms,
            "tokens": self.tokens.to_dict(),
            "global_tokens": self.global_tokens.to_dict() if self.global_tokens else None,
            "skip_reason": self.skip_reason,
            "error": self.error,
        }


@dataclass
class _ActiveStep:
    step: int
    sampled: bool
    start_wall_ms: float | None
    had_error: bool = False
    stack: list[_SpanRecord] = field(default_factory=list)
    span_ids: list[int] = field(default_factory=list)


class _SafeRecordFunction:
    """Make optional trace annotation fail-open without altering body errors."""

    def __init__(self, context: Any, name: str, warn: Callable[[str], None]) -> None:
        self._context = context
        self._name = name
        self._warn = warn
        self._entered = False

    def __enter__(self) -> Any:
        try:
            value = self._context.__enter__()
            self._entered = True
            return value
        except Exception as exc:
            self._warn(f"record_function enter failed for {self._name}: {type(exc).__name__}")
            return None

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        if not self._entered:
            return False
        try:
            self._context.__exit__(exc_type, exc, traceback)
        except Exception as context_exc:
            self._warn(f"record_function exit failed for {self._name}: {type(context_exc).__name__}")
        # Instrumentation must never suppress an exception from training.
        return False


def _quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


def _distribution(values: Sequence[float]) -> dict[str, Any]:
    return {
        "samples": len(values),
        "p50_ms": _quantile(values, 0.50),
        "p95_ms": _quantile(values, 0.95),
        "max_ms": max(values) if values else None,
    }


def _empty_token_totals() -> dict[str, int | None]:
    return {"padded": 0, "effective": 0, "supervised": 0}


def _add_tokens(target: dict[str, int | None], tokens: TokenCounts) -> None:
    for key, value in tokens.to_dict().items():
        current = target[key]
        target[key] = None if current is None or value is None else current + value


def _wall_overlap_counts(records: Sequence[_SpanRecord]) -> dict[int, int]:
    """Count strict wall-interval overlaps in O(n log n), including nesting."""

    intervals = [
        (record.span_id, record.start_wall_ms, float(record.end_wall_ms))
        for record in records
        if record.end_wall_ms is not None and record.end_wall_ms > record.start_wall_ms
    ]
    if len(intervals) < 2:
        return {}
    coordinates = sorted({point for _, start, end in intervals for point in (start, end)})
    positions = {point: index for index, point in enumerate(coordinates)}
    differences = [0] * (len(coordinates) + 1)
    for _, start, end in intervals:
        differences[positions[start]] += 1
        differences[positions[end]] -= 1
    active_counts: list[int] = []
    active = 0
    for index in range(len(coordinates) - 1):
        active += differences[index]
        active_counts.append(active)
    prefix = [0]
    for count in active_counts:
        prefix.append(prefix[-1] + count)

    overlaps: dict[int, int] = {}
    for span_id, start, end in intervals:
        left = positions[start]
        right = positions[end]
        # The running active count includes this interval on each covered
        # segment, so subtract one for every segment in its half-open range.
        overlaps[span_id] = prefix[right] - prefix[left] - (right - left)
    return overlaps


class _DeviceProbeError(RuntimeError):
    """A CUDA runtime probe failed for an otherwise valid device request."""


def _current_device_index(cuda: Any) -> int:
    try:
        return int(cuda.current_device())
    except Exception as exc:
        raise _DeviceProbeError(str(exc)) from exc


def _parse_device(device: Any, cuda: Any = None, *, cuda_available: bool = False) -> int | None:
    if device is None:
        return None
    if isinstance(device, int) and not isinstance(device, bool):
        if device < 0:
            raise ValueError("CUDA device index must be non-negative")
        return device
    if isinstance(device, str):
        text = device.strip().lower()
        if text in {"cpu", "none"}:
            return None
        if text == "cuda":
            if cuda is None or not cuda_available:
                # Preserve the requested accelerator scope without probing a
                # CPU-only runtime.  The span will be marked unmeasured.
                return 0
            return _current_device_index(cuda)
        if text.startswith("cuda:"):
            try:
                index = int(text.split(":", 1)[1])
            except ValueError as exc:
                raise ValueError(f"invalid device: {device!r}") from exc
            if index < 0:
                raise ValueError("CUDA device index must be non-negative")
            return index
        raise ValueError(f"invalid device: {device!r}")
    device_type = getattr(device, "type", None)
    if device_type == "cpu":
        return None
    if device_type == "cuda":
        index = getattr(device, "index", None)
        if index is not None:
            return int(index)
        if cuda is None or not cuda_available:
            return 0
        return _current_device_index(cuda)
    raise TypeError("device must be None, 'cpu', a CUDA index, or a torch.device")


class StepProfiler:
    """Bounded step/span profiler with no implicit distributed collectives."""

    def __init__(
        self,
        config: StepProfilerConfig | None = None,
        *,
        rank: int = 0,
        world_size: int = 1,
        clock: Callable[[], float] | None = None,
        cuda: Any = None,
        profiler_factory: Callable[..., Any] | None = None,
        record_function_factory: Callable[[str], Any] | None = None,
        gather: Callable[[dict[str, Any], Any], list[dict[str, Any]]] | None = None,
    ) -> None:
        if not isinstance(rank, int) or rank < 0:
            raise ValueError("rank must be a non-negative integer")
        if not isinstance(world_size, int) or world_size < 1 or rank >= world_size:
            raise ValueError("world_size must be >= 1 and rank must be < world_size")
        self.config = config or StepProfilerConfig()
        self.rank = rank
        self.world_size = world_size
        self._clock = clock or time.monotonic
        self._cuda = cuda
        self._torch: Any = None
        self._cuda_available = False
        self._profiler_factory = profiler_factory
        self._record_function_factory = record_function_factory
        self._gather = gather

        self._active: _ActiveStep | None = None
        self._closed = False
        self._last_step = -1
        self._observed_steps = 0
        self._sampled_steps = 0
        self._next_span_id = 0
        self._steps: list[_StepRecord] = []
        self._spans: list[_SpanRecord] = []
        self._span_records_dropped = 0
        self._span_limit_warned = False
        self._pending_events: list[_SpanRecord] = []
        self._event_objects = 0
        self._status_counts = {status: 0 for status in _VALID_STATUSES}
        self._status_tokens = {status: _empty_token_totals() for status in _VALID_STATUSES}
        self._warnings: list[str] = []
        self._peak_memory: dict[str, dict[str, int]] = {}
        self._memory_captured = False

        self._trace: Any = None
        self._trace_steps_remaining = self.config.trace_steps if self.config.mode == "trace" else 0
        self._trace_steps_completed = 0
        self._trace_aggregates: dict[str, dict[str, Any]] = {}
        self._trace_top_operators: list[dict[str, Any]] = []
        self._trace_warnings: list[str] = []

        if self.config.enabled:
            self._initialize_runtime()

    def _initialize_runtime(self) -> None:
        if self._cuda is None:
            try:
                import torch

                self._torch = torch
                self._cuda = torch.cuda
            except Exception as exc:  # pragma: no cover - torch is optional for CPU use
                self._warn(f"torch unavailable; using CPU wall clock: {type(exc).__name__}")
        if self._cuda is not None:
            try:
                self._cuda_available = bool(self._cuda.is_available())
            except Exception as exc:
                self._warn(f"CUDA availability check failed: {type(exc).__name__}")

    def _warn(self, message: str) -> None:
        if len(self._warnings) < 32:
            self._warnings.append(message)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def active(self) -> bool:
        return self._active is not None

    def _should_sample(self, step: int) -> bool:
        if not self.config.enabled or step < self.config.warmup_steps:
            return False
        if self._sampled_steps >= self.config.max_steps:
            return False
        return (step - self.config.warmup_steps) % self.config.sample_interval == 0

    def begin_step(self, step: int | None = None) -> bool:
        """Begin a step and return whether this step is selected for sampling."""

        if self._closed:
            raise RuntimeError("profiler is closed")
        if self._active is not None:
            raise RuntimeError("previous step is still active; call end_step first")
        if step is None:
            step = self._last_step + 1
        if not isinstance(step, int) or isinstance(step, bool) or step <= self._last_step:
            raise ValueError("step must be a strictly increasing integer")

        self._last_step = step
        self._observed_steps += 1
        sampled = self._should_sample(step)
        start_ms = self._clock() * 1000.0 if sampled else None
        self._active = _ActiveStep(step=step, sampled=sampled, start_wall_ms=start_ms)
        if sampled and self.config.mode == "trace" and self._trace_steps_remaining > 0:
            self._start_trace()
        return sampled

    def _new_event(self) -> Any:
        event = self._cuda.Event(enable_timing=True)
        self._event_objects += 1
        return event

    @contextmanager
    def span(
        self,
        name: str,
        device: Any = None,
        *,
        category: str | None = None,
        stream: Any = None,
        nested: bool | None = None,
    ) -> Iterator[None]:
        """Time one span.

        ``device=None`` means CPU wall time.  Pass a CUDA device for event
        timing.  Events are recorded on ``stream`` (the current device stream
        when omitted) at both boundaries.  ``nested=False`` suppresses the
        automatic parent relation for semantically overlapping top-level work.
        """

        active = self._active
        if not self.config.enabled or self._closed or active is None:
            yield
            return
        if not active.sampled:
            try:
                yield
            except BaseException:
                active.had_error = True
                raise
            return

        if not isinstance(name, str) or not name:
            raise ValueError("span name must be a non-empty string")
        if self._next_span_id >= self.config.max_spans:
            self._span_records_dropped += 1
            if not self._span_limit_warned:
                self._warn("span record limit reached; later spans are unmeasured")
                self._span_limit_warned = True
            try:
                yield
            except BaseException:
                active.had_error = True
                raise
            return
        unmeasured_reason = None
        try:
            parsed_device = _parse_device(device, self._cuda, cuda_available=self._cuda_available)
        except _DeviceProbeError as exc:
            # A broken runtime device probe must not prevent training from
            # running.  Keep a GPU-scoped, explicitly unmeasured span.
            parsed_device = 0
            unmeasured_reason = f"device_error:{type(exc.__cause__).__name__}"
            self._warn(f"GPU device probe failed for {name}: {type(exc.__cause__).__name__}")
        parent = active.stack[-1] if active.stack and nested is not False else None
        parent_id = parent.span_id if parent is not None else None
        depth = parent.depth + 1 if parent is not None else 0
        span_id = self._next_span_id
        self._next_span_id += 1

        start_event = None
        end_event = None
        event_stream = None
        if parsed_device is not None and unmeasured_reason is None:
            if not self._cuda_available:
                unmeasured_reason = "cuda_unavailable"
            elif self._event_objects + 2 > self.config.max_events:
                unmeasured_reason = "event_queue_limit"
            else:
                try:
                    event_stream = stream if stream is not None else self._cuda.current_stream(parsed_device)
                    start_event = self._new_event()
                    end_event = self._new_event()
                    start_event.record(event_stream)
                except Exception as exc:
                    start_event = None
                    end_event = None
                    event_stream = None
                    unmeasured_reason = f"event_error:{type(exc).__name__}"
                    self._warn(f"GPU event creation failed for {name}: {type(exc).__name__}")

        record = _SpanRecord(
            span_id=span_id,
            step=active.step,
            name=name,
            category=category or name,
            start_wall_ms=0.0,
            device=parsed_device,
            stream=event_stream,
            parent_id=parent_id,
            depth=depth,
            nested=parent is not None,
            start_event=start_event,
            end_event=end_event,
            gpu_unmeasured_reason=unmeasured_reason,
        )
        record.start_wall_ms = self._clock() * 1000.0
        active.stack.append(record)

        trace_context: Any = nullcontext()
        if self._trace is not None:
            factory = self._record_function_factory
            if factory is None and self._torch is not None:
                factory = getattr(getattr(self._torch, "profiler", None), "record_function", None)
            if factory is not None:
                try:
                    trace_context = _SafeRecordFunction(factory(name), name, self._warn)
                except Exception as exc:
                    self._warn(f"record_function failed for {name}: {type(exc).__name__}")

        try:
            with trace_context:
                yield
        except BaseException as exc:
            record.error = type(exc).__name__
            raise
        finally:
            if not record.finished:
                end_ms = self._clock() * 1000.0
                self._finish_span(record, end_ms)
                if active.stack and active.stack[-1] is record:
                    active.stack.pop()
                else:
                    try:
                        active.stack.remove(record)
                    except ValueError:
                        pass
                active.span_ids.append(record.span_id)
                self._spans.append(record)
                if record.start_event is not None and record.end_event is not None:
                    self._pending_events.append(record)

    def _finish_span(self, record: _SpanRecord, end_ms: float) -> None:
        if record.finished:
            return
        record.end_wall_ms = max(record.start_wall_ms, end_ms)
        if record.end_event is not None:
            try:
                record.end_event.record(record.stream)
            except Exception as exc:
                record.gpu_unmeasured_reason = f"event_record_error:{type(exc).__name__}"
                self._warn(f"GPU end event failed for {record.name}: {type(exc).__name__}")
        record.stream = None
        record.finished = True

    def end_step(
        self,
        *,
        status: str | None = None,
        tokens: TokenCounts | None = None,
        global_tokens: TokenCounts | None = None,
        skip_reason: str | None = None,
        error: str | None = None,
    ) -> None:
        """End the current step.

        ``status`` defaults to ``"failed"`` when a span raised, else ``"ok"``.
        ``global_tokens`` is the already-deduplicated workload for this step on
        every rank.  When omitted, distributed aggregation sums local counts
        once per rank; callers must ensure those local counts are disjoint.
        """

        active = self._active
        if active is None:
            return
        if status is None:
            status = (
                "failed"
                if active.had_error or any(self._spans[s].error for s in active.span_ids)
                else "ok"
            )
        if status not in _VALID_STATUSES:
            raise ValueError(f"status must be one of {sorted(_VALID_STATUSES)}")
        tokens = TokenCounts() if tokens is None else tokens
        if not isinstance(tokens, TokenCounts):
            raise TypeError("tokens must be TokenCounts or None")
        if global_tokens is not None and not isinstance(global_tokens, TokenCounts):
            raise TypeError("global_tokens must be TokenCounts or None")

        end_ms = self._clock() * 1000.0 if active.sampled else None
        if active.sampled:
            trace_was_active = self._trace is not None
            for record in reversed(active.stack):
                record.unclosed = True
                if record.error is None:
                    record.error = error or "unclosed_span"
                self._finish_span(record, end_ms)
                active.span_ids.append(record.span_id)
                self._spans.append(record)
                if record.start_event is not None and record.end_event is not None:
                    self._pending_events.append(record)
            active.stack.clear()
            self._stop_trace_if_needed()
            if trace_was_active:
                # Span durations end with the training body; step wall also
                # includes potentially synchronizing trace finalization.
                end_ms = self._clock() * 1000.0
            wall_ms = max(0.0, end_ms - float(active.start_wall_ms))
            self._steps.append(
                _StepRecord(
                    step=active.step,
                    status=status,
                    wall_ms=wall_ms,
                    tokens=tokens,
                    global_tokens=global_tokens,
                    skip_reason=str(skip_reason) if skip_reason is not None else None,
                    error=str(error) if error is not None else None,
                )
            )
            self._sampled_steps += 1

        self._status_counts[status] += 1
        _add_tokens(self._status_tokens[status], tokens)
        self._active = None

    def abort_step(self, error: BaseException | type[BaseException] | str) -> None:
        """Convenience wrapper for ``end_step(status='failed')``."""

        if isinstance(error, BaseException):
            message = type(error).__name__
        elif isinstance(error, type) and issubclass(error, BaseException):
            message = error.__name__
        else:
            message = str(error)
        self.end_step(status="failed", error=message)

    def _poll_events(self) -> None:
        if not self._pending_events:
            return
        pending: list[_SpanRecord] = []
        for record in self._pending_events:
            if record.gpu_ms is not None:
                continue
            try:
                ready = bool(record.start_event.query() and record.end_event.query())
            except Exception as exc:
                record.gpu_unmeasured_reason = f"event_query_error:{type(exc).__name__}"
                self._warn(f"GPU event query failed for {record.name}: {type(exc).__name__}")
                ready = True
            if ready:
                try:
                    record.gpu_ms = max(0.0, float(record.end_event.elapsed_time(record.start_event)))
                except Exception as exc:
                    record.gpu_unmeasured_reason = f"event_elapsed_error:{type(exc).__name__}"
                    self._warn(f"GPU elapsed time failed for {record.name}: {type(exc).__name__}")
                record.start_event = None
                record.end_event = None
            else:
                pending.append(record)
        self._pending_events = pending

    def _capture_memory(self) -> None:
        if not self._cuda_available or self._cuda is None:
            return
        try:
            count = int(self._cuda.device_count())
            for index in range(count):
                self._peak_memory[f"cuda:{index}"] = {
                    "allocated_bytes": int(self._cuda.max_memory_allocated(index)),
                    "reserved_bytes": int(self._cuda.max_memory_reserved(index)),
                }
            self._memory_captured = True
        except Exception as exc:
            self._warn(f"peak-memory read failed: {type(exc).__name__}")

    def _start_trace(self) -> None:
        try:
            if self._profiler_factory is None:
                if self._torch is None:
                    raise RuntimeError("torch profiler unavailable")
                self._profiler_factory = self._torch.profiler.profile
            activities: list[Any] = []
            if self._torch is not None:
                activities.append(self._torch.profiler.ProfilerActivity.CPU)
                if self._cuda_available:
                    activities.append(self._torch.profiler.ProfilerActivity.CUDA)
            profiler = self._profiler_factory(
                activities=activities,
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
                with_flops=False,
                with_modules=False,
            )
            profiler.__enter__()
            self._trace = profiler
        except Exception as exc:
            self._trace_steps_remaining = 0
            message = f"trace unavailable: {type(exc).__name__}"
            self._trace_warnings.append(message)
            self._warn(message)

    def _stop_trace_if_needed(self) -> None:
        if self._trace is None:
            return
        profiler = self._trace
        self._trace = None
        try:
            profiler.__exit__(None, None, None)
        except Exception as exc:
            self._trace_warnings.append(f"trace stop failed: {type(exc).__name__}")
        try:
            averages = profiler.key_averages()
            rows = []
            for row in averages:
                rows.append(
                    {
                        "operator": str(row.key),
                        "count": int(row.count),
                        "self_cpu_ms": float(getattr(row, "self_cpu_time_total", 0.0)) / 1000.0,
                        "self_device_ms": float(getattr(row, "self_device_time_total", 0.0)) / 1000.0,
                    }
                )
            for row in rows:
                key = row["operator"]
                if key not in self._trace_aggregates:
                    self._trace_aggregates[key] = dict(row)
                else:
                    self._trace_aggregates[key]["count"] += row["count"]
                    self._trace_aggregates[key]["self_cpu_ms"] += row["self_cpu_ms"]
                    self._trace_aggregates[key]["self_device_ms"] += row["self_device_ms"]
            # Keep every operator until all requested trace windows finish;
            # truncating early would lose contributions from later windows.
        except Exception as exc:
            self._trace_warnings.append(f"trace aggregation failed: {type(exc).__name__}")
        self._trace_steps_completed += 1
        self._trace_steps_remaining = max(0, self._trace_steps_remaining - 1)
        # The full aggregate remains intact; only the rendered top-k is
        # replaced, so early windows cannot lose later contributions.
        combined = list(self._trace_aggregates.values())
        combined.sort(
            key=lambda row: row["self_device_ms"] if self._cuda_available else row["self_cpu_ms"],
            reverse=True,
        )
        self._trace_top_operators = combined[: self.config.trace_topk]

    def _span_summaries(self) -> dict[str, Any]:
        by_name: dict[str, list[_SpanRecord]] = {}
        for record in self._spans:
            by_name.setdefault(record.name, []).append(record)

        overlap_counts: dict[int, int] = {}
        by_step: dict[int, list[_SpanRecord]] = {}
        for record in self._spans:
            by_step.setdefault(record.step, []).append(record)
        for records in by_step.values():
            overlap_counts.update(_wall_overlap_counts(records))

        summaries: dict[str, Any] = {}
        for name, records in by_name.items():
            wall_values = [record.wall_ms for record in records]
            gpu_values = [record.gpu_ms for record in records if record.gpu_ms is not None]
            has_gpu = any(record.device is not None for record in records)
            has_cpu = any(record.device is None for record in records)
            scope = "mixed" if has_gpu and has_cpu else ("gpu" if has_gpu else "cpu_wall")
            reasons: dict[str, int] = {}
            for record in records:
                if record.device is not None and record.gpu_ms is None:
                    reason = record.gpu_unmeasured_reason or "pending"
                    reasons[reason] = reasons.get(reason, 0) + 1
            summaries[name] = {
                "scope": scope,
                "wall": _distribution(wall_values),
                "gpu": _distribution(gpu_values),
                "gpu_pending_or_unmeasured": sum(reasons.values()),
                "gpu_unmeasured_reasons": reasons,
                "nested": any(record.nested for record in records),
                "wall_overlap_count": sum(overlap_counts.get(record.span_id, 0) for record in records),
                "errors": sum(record.error is not None for record in records),
                "unclosed": sum(record.unclosed for record in records),
            }
        return summaries

    def _throughput(self) -> dict[str, Any]:
        valid = [record for record in self._steps if record.status == "ok"]
        wall_seconds = sum(record.wall_ms for record in valid) / 1000.0
        totals = _empty_token_totals()
        methods: set[str] = set()
        for record in valid:
            if record.global_tokens is not None:
                _add_tokens(totals, record.global_tokens)
                methods.add("reported_global")
            else:
                _add_tokens(totals, record.tokens)
                methods.add("sum_local")
        method = "none"
        if methods == {"reported_global"}:
            method = "reported_global"
        elif methods == {"sum_local"}:
            method = "sum_local"
        elif methods:
            method = "mixed"
        reliable = len(methods) <= 1
        if reliable:
            wall_seconds = sum(record.wall_ms for record in valid) / 1000.0
        else:
            wall_seconds = None
            totals = {"padded": None, "effective": None, "supervised": None}
        denominator = wall_seconds if wall_seconds is not None and wall_seconds > 0.0 else None
        return {
            "valid_steps": len(valid),
            "wall_seconds": wall_seconds,
            "token_count_method": method if reliable else "unmeasured",
            "padded_tokens": totals["padded"],
            "effective_tokens": totals["effective"],
            "supervised_tokens": totals["supervised"],
            "effective_tokens_per_s": totals["effective"] / denominator
            if reliable and denominator and totals["effective"] is not None
            else None,
            "supervised_tokens_per_s": totals["supervised"] / denominator
            if reliable and denominator
            else None,
        }

    def _local_summary(self) -> dict[str, Any]:
        self._poll_events()
        self._capture_memory()
        step_values = [record.wall_ms for record in self._steps]
        valid_values = [record.wall_ms for record in self._steps if record.status == "ok"]
        span_summaries = self._span_summaries()
        return {
            "enabled": True,
            "mode": self.config.mode,
            "closed": self._closed,
            "rank": self.rank,
            "world_size": self.world_size,
            "window": {
                "warmup_steps": self.config.warmup_steps,
                "sample_interval": self.config.sample_interval,
                "max_steps": self.config.max_steps,
                "max_events": self.config.max_events,
                "max_spans": self.config.max_spans,
                "trace_steps": self.config.trace_steps,
            },
            "counts": {
                "observed_steps": self._observed_steps,
                "sampled_steps": self._sampled_steps,
                **self._status_counts,
                "pending_gpu_events": len(self._pending_events),
                "gpu_event_objects": self._event_objects,
                "span_records": len(self._spans),
                "span_records_dropped": self._span_records_dropped,
            },
            "step_ms": _distribution(step_values),
            "valid_step_ms": _distribution(valid_values),
            "throughput": self._throughput(),
            "tokens_by_status": {status: dict(values) for status, values in self._status_tokens.items()},
            "spans": span_summaries,
            "coverage": {
                "observed_spans": sorted(span_summaries),
                "communication_measured": COMMUNICATION in span_summaries,
                "explicit_wait_measured": EXPLICIT_WAIT in span_summaries,
                "missing_standard_spans": [
                    name for name in SPAN_ORDER if name not in span_summaries and name != PROJECTION_CE
                ],
            },
            "peak_memory": {key: dict(value) for key, value in self._peak_memory.items()},
            "trace": {
                "requested": self.config.mode == "trace",
                "steps_completed": self._trace_steps_completed,
                "steps_remaining": self._trace_steps_remaining,
                "active": self._trace is not None,
                "top_operators": [dict(row) for row in self._trace_top_operators],
                "warnings": list(self._trace_warnings),
            },
            "warnings": list(self._warnings),
            "steps": [record.to_dict() for record in self._steps],
        }

    def summary(
        self,
        *,
        distributed: bool = False,
        process_group: Any = None,
    ) -> dict[str, Any]:
        """Return a JSON-serializable summary.

        Distributed aggregation is never implicit.  When ``distributed`` is
        true, every rank must call this method at the same completed-step
        barrier with the same sampling configuration.  With the built-in
        ``torch.distributed`` gather, a ``process_group`` is reported using
        group-local ranks; ``global_rank`` preserves the constructor rank.
        Custom ``gather`` callables are responsible for their own rank mapping.
        """

        if not self.config.enabled:
            return {"enabled": False, "mode": "off", "rank": self.rank, "world_size": self.world_size}
        local = self._local_summary()
        if not distributed:
            return local

        gathered: list[dict[str, Any]] | None = None
        if self._gather is not None:
            gathered = self._gather(local, process_group)
        else:
            try:
                import torch.distributed as dist

                if dist.is_available() and dist.is_initialized():
                    group_rank = int(dist.get_rank(process_group))
                    group_world_size = int(dist.get_world_size(process_group))
                    gather_local = dict(local)
                    gather_local["rank"] = group_rank
                    gather_local["world_size"] = group_world_size
                    gather_local["global_rank"] = self.rank
                    gathered = [None] * group_world_size
                    dist.all_gather_object(gathered, gather_local, group=process_group)
            except Exception as exc:
                self._warn(f"distributed summary failed: {type(exc).__name__}")
        if gathered is None:
            local["distributed"] = {
                "aggregated": False,
                "reason": "distributed_not_initialized",
                "window_consistent": None,
            }
            return local
        return aggregate_summaries(gathered)

    def close(self) -> None:
        """Stop tracing, release event references, and retain numeric summaries."""

        if self._closed:
            return
        if self._active is not None:
            if self._active.sampled:
                end_ms = self._clock() * 1000.0
                for record in reversed(self._active.stack):
                    record.unclosed = True
                    if record.error is None:
                        record.error = "closed_with_active_step"
                    self._finish_span(record, end_ms)
                    self._active.span_ids.append(record.span_id)
                    self._spans.append(record)
                    if record.start_event is not None and record.end_event is not None:
                        self._pending_events.append(record)
                self._active.stack.clear()
                trace_was_active = self._trace is not None
                self._stop_trace_if_needed()
                if trace_was_active:
                    end_ms = self._clock() * 1000.0
                self._steps.append(
                    _StepRecord(
                        step=self._active.step,
                        status="failed",
                        wall_ms=max(0.0, end_ms - float(self._active.start_wall_ms)),
                        tokens=TokenCounts(),
                        global_tokens=None,
                        error="closed_with_active_step",
                    )
                )
                self._sampled_steps += 1
                self._status_counts["failed"] += 1
            else:
                self._status_counts["failed"] += 1
            self._active = None
        elif self._trace is not None:
            self._stop_trace_if_needed()
        self._poll_events()
        for record in self._pending_events:
            if record.gpu_ms is None and record.gpu_unmeasured_reason is None:
                record.gpu_unmeasured_reason = "closed_pending"
            record.start_event = None
            record.end_event = None
        self._pending_events.clear()
        self._capture_memory()
        self._closed = True

    def format_terminal(self, summary: Mapping[str, Any] | None = None) -> str:
        """Format the default concise terminal report."""

        return format_terminal(self.summary() if summary is None else summary)


def _rank_step_map(summary: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    return {int(step["step"]): step for step in summary.get("steps", [])}


def aggregate_summaries(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate rank summaries without collectives or cross-device subtraction."""

    if not summaries:
        raise ValueError("at least one rank summary is required")
    ordered = sorted((dict(summary) for summary in summaries), key=lambda item: int(item["rank"]))
    ranks = [int(summary["rank"]) for summary in ordered]
    if len(set(ranks)) != len(ranks):
        raise ValueError("duplicate rank in summaries")
    world_sizes = {int(summary.get("world_size", len(ordered))) for summary in ordered}
    if len(world_sizes) != 1:
        raise ValueError("rank summaries disagree on world_size")
    expected_world_size = world_sizes.pop()
    if expected_world_size != len(ordered) or set(ranks) != set(range(expected_world_size)):
        raise ValueError("aggregate_summaries requires a complete contiguous rank set")
    if len({str(summary.get("mode", "summary")) for summary in ordered}) != 1:
        raise ValueError("rank summaries disagree on profiler mode")

    counts = {
        key: sum(int(summary.get("counts", {}).get(key, 0)) for summary in ordered)
        for key in (
            "observed_steps",
            "sampled_steps",
            "ok",
            "skipped",
            "failed",
            "pending_gpu_events",
            "gpu_event_objects",
            "span_records",
            "span_records_dropped",
        )
    }
    rank_maps = [_rank_step_map(summary) for summary in ordered]
    step_ids = [set(mapping) for mapping in rank_maps]
    windows = [json.dumps(summary.get("window", {}), sort_keys=True) for summary in ordered]
    config_consistent = all(window == windows[0] for window in windows[1:])
    consistent = config_consistent and all(ids == step_ids[0] for ids in step_ids[1:]) and all(
        len(summary.get("steps", [])) == len(mapping) for summary, mapping in zip(ordered, rank_maps)
    )
    common_ids = sorted(set.intersection(*step_ids)) if step_ids else []

    global_steps: list[dict[str, Any]] = []
    slow_counts = {rank: 0 for rank in ranks}
    sole_slow_counts = {rank: 0 for rank in ranks}
    token_errors = 0
    for step_id in common_ids:
        records = [mapping[step_id] for mapping in rank_maps]
        walls = [max(0.0, float(record["wall_ms"])) for record in records]
        max_wall = max(walls)
        slow_ranks = [rank for rank, wall in zip(ranks, walls) if wall == max_wall]
        for rank in slow_ranks:
            slow_counts[rank] += 1
        if len(slow_ranks) == 1:
            sole_slow_counts[slow_ranks[0]] += 1

        statuses = {str(record["status"]) for record in records}
        status = "failed" if "failed" in statuses else ("skipped" if "skipped" in statuses else "ok")
        local_tokens = [TokenCounts(**record["tokens"]) for record in records]
        reported = [record.get("global_tokens") for record in records]
        token_method = "unmeasured"
        tokens = TokenCounts()
        if all(value is not None for value in reported):
            parsed = [TokenCounts(**value) for value in reported]
            if all(value == parsed[0] for value in parsed[1:]):
                tokens = parsed[0]
                token_method = "reported_global"
            else:
                token_errors += 1
        elif all(value is None for value in reported):
            summed = _empty_token_totals()
            for value in local_tokens:
                _add_tokens(summed, value)
            tokens = TokenCounts(**summed)
            token_method = "sum_local"
        else:
            token_errors += 1
        global_steps.append(
            {
                "step": step_id,
                "status": status,
                "wall_ms": max_wall,
                "tokens": tokens.to_dict() if token_method != "unmeasured" else None,
                "token_count_method": token_method,
                "slow_ranks": slow_ranks,
            }
        )

    valid = [step for step in global_steps if step["status"] == "ok" and step["token_count_method"] != "unmeasured"]
    methods = {step["token_count_method"] for step in valid}
    if not methods:
        method = "none"
    elif methods == {"reported_global"}:
        method = "reported_global"
    elif methods == {"sum_local"}:
        method = "sum_local"
    else:
        method = "mixed"
    reliable = consistent and token_errors == 0 and len(methods) <= 1
    if reliable:
        wall_seconds = sum(float(step["wall_ms"]) for step in valid) / 1000.0
        totals = _empty_token_totals()
        for step in valid:
            _add_tokens(totals, TokenCounts(**step["tokens"]))
    else:
        wall_seconds = None
        totals = {"padded": None, "effective": None, "supervised": None}
    denominator = wall_seconds if wall_seconds is not None and wall_seconds > 0.0 else None
    slow_ranks = sorted(
        (rank for rank in ranks if slow_counts[rank] > 0),
        key=lambda rank: (-slow_counts[rank], -sole_slow_counts[rank], rank),
    )

    rank_reports = []
    for summary in ordered:
        rank_reports.append(
            {
                "rank": int(summary["rank"]),
                "global_rank": summary.get("global_rank"),
                "counts": summary.get("counts", {}),
                "step_ms": summary.get("step_ms"),
                "throughput": summary.get("throughput"),
                "peak_memory": summary.get("peak_memory", {}),
                "spans": summary.get("spans", {}),
                "trace": summary.get("trace", {}),
                "warnings": summary.get("warnings", []),
            }
        )

    return {
        "enabled": True,
        "mode": str(ordered[0].get("mode", "summary")),
        "rank": None,
        "world_size": len(ordered),
        "window": ordered[0].get("window", {}),
        "counts": counts,
        "step_ms": _distribution([float(step["wall_ms"]) for step in global_steps]) if consistent else None,
        "valid_step_ms": _distribution(
            [float(step["wall_ms"]) for step in global_steps if step["status"] == "ok"]
        )
        if consistent
        else None,
        "throughput": {
            "valid_steps": len(valid),
            "wall_seconds": wall_seconds,
            "token_count_method": method if reliable else "unmeasured",
            "padded_tokens": totals["padded"],
            "effective_tokens": totals["effective"],
            "supervised_tokens": totals["supervised"],
            "effective_tokens_per_s": totals["effective"] / denominator
            if reliable and denominator and totals["effective"] is not None
            else None,
            "supervised_tokens_per_s": totals["supervised"] / denominator
            if reliable and denominator
            else None,
        },
        "spans": {},
        "ranks": rank_reports,
        "peak_memory": {
            f"rank{summary['rank']}": summary.get("peak_memory", {}) for summary in ordered
        },
        "trace": {
            "requested": any(summary.get("trace", {}).get("requested", False) for summary in ordered),
            "steps_completed": max(
                (int(summary.get("trace", {}).get("steps_completed", 0)) for summary in ordered),
                default=0,
            ),
            "steps_remaining": max(
                (int(summary.get("trace", {}).get("steps_remaining", 0)) for summary in ordered),
                default=0,
            ),
            "rank_steps_completed": {
                str(summary["rank"]): int(summary.get("trace", {}).get("steps_completed", 0))
                for summary in ordered
            },
            "rank_top_operator_counts": {
                str(summary["rank"]): len(summary.get("trace", {}).get("top_operators", []))
                for summary in ordered
            },
            "warnings": [
                warning for summary in ordered for warning in summary.get("trace", {}).get("warnings", [])
            ],
            "note": "Per-rank trace summaries are retained in ranks[].trace.",
        },
        "distributed": {
            "aggregated": True,
            "window_consistent": consistent,
            "config_consistent": config_consistent,
            "token_window_errors": token_errors,
            "token_method_consistent": len(methods) <= 1,
            "throughput_reliable": reliable,
            "slow_ranks": slow_ranks,
            "slow_rank_counts": slow_counts,
            "sole_slow_rank_counts": sole_slow_counts,
            "steps": global_steps,
        },
        "warnings": [warning for summary in ordered for warning in summary.get("warnings", [])],
    }


def _format_ms(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.2f}ms"


def _format_rate(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):,.1f} tok/s"


def _format_count(value: Any) -> str:
    return "n/a" if value is None else f"{int(value):,}"


def format_terminal(summary: Mapping[str, Any]) -> str:
    """Render a compact, human-readable report from ``summary()``."""

    if not summary.get("enabled", False):
        return "[step-profiler off]"
    distributed = summary.get("distributed", {}).get("aggregated", False)
    counts = summary.get("counts", {})
    step_stats = summary.get("step_ms") or {}
    throughput = summary.get("throughput", {})
    mode = summary.get("mode", "summary")
    global_steps = summary.get("distributed", {}).get("steps", [])
    if distributed:
        header = (
            f"[step-profiler mode={mode} ranks={summary.get('world_size', '?')} "
            f"distributed sampled={len(global_steps)}]"
        )
        status_counts = {
            status: sum(step.get("status") == status for step in global_steps)
            for status in ("ok", "skipped", "failed")
        }
    else:
        header = (
            f"[step-profiler mode={mode} rank={summary.get('rank', 0)}/{summary.get('world_size', 1)} "
            f"observed={counts.get('observed_steps', 0)} sampled={counts.get('sampled_steps', 0)}]"
        )
        status_counts = counts
    lines = [
        header,
        (
            f"step wall p50={_format_ms(step_stats.get('p50_ms'))} "
            f"p95={_format_ms(step_stats.get('p95_ms'))} | "
            f"ok={status_counts.get('ok', 0)} skipped={status_counts.get('skipped', 0)} "
            f"failed={status_counts.get('failed', 0)}"
        ),
        (
            f"throughput effective={_format_rate(throughput.get('effective_tokens_per_s'))} "
            f"supervised={_format_rate(throughput.get('supervised_tokens_per_s'))} | "
            f"padded={_format_count(throughput.get('padded_tokens'))} "
            f"effective={_format_count(throughput.get('effective_tokens'))} "
            f"supervised={_format_count(throughput.get('supervised_tokens'))} tokens"
        ),
    ]

    if (
        not distributed
        and throughput.get("token_count_method") == "unmeasured"
        and throughput.get("valid_steps", 0)
    ):
        lines.append("token count methods mixed; throughput not measured")

    if distributed:
        rank_reports = summary.get("ranks", [])
        data_waits = []
        for rank_report in rank_reports:
            span = rank_report.get("spans", {}).get(DATA_WAIT)
            if span:
                data_waits.append((int(rank_report["rank"]), span))
        if data_waits:
            wait_text = ", ".join(
                f"r{rank} p50={_format_ms((span.get('wall') or {}).get('p50_ms'))}" for rank, span in data_waits
            )
            lines.append(f"data wait (rank wall): {wait_text}")
        slow = summary.get("distributed", {}).get("slow_ranks", [])
        if slow:
            lines.append("slow ranks: " + ", ".join(f"r{rank}" for rank in slow))
        if not summary.get("distributed", {}).get("window_consistent", False):
            lines.append("distributed window inconsistent; global step/throughput not measured")
        elif not summary.get("distributed", {}).get("throughput_reliable", False):
            if summary.get("distributed", {}).get("token_window_errors", 0):
                lines.append("distributed token windows inconsistent; global throughput not measured")
            else:
                lines.append("distributed token count methods mixed; global throughput not measured")
        if counts.get("pending_gpu_events", 0):
            lines.append(f"GPU events pending: {counts['pending_gpu_events']} (re-call summary later)")
    else:
        spans = summary.get("spans", {})
        for name in SPAN_ORDER:
            span = spans.get(name)
            if span is None:
                continue
            scope = span.get("scope", "cpu_wall")
            if scope == "cpu_wall":
                stats = span.get("wall") or {}
                label = "wall"
            else:
                stats = span.get("gpu") or {}
                label = "gpu"
            pending = int(span.get("gpu_pending_or_unmeasured", 0))
            suffix = " nested" if span.get("nested") else ""
            if span.get("wall_overlap_count"):
                suffix += " overlap(wall)"
            if pending:
                suffix += f" pending/unmeasured={pending}"
            lines.append(
                f"{name}: {label} p50={_format_ms(stats.get('p50_ms'))} "
                f"p95={_format_ms(stats.get('p95_ms'))} n={stats.get('samples', 0)}{suffix}"
            )
        if summary.get("world_size", 1) > 1 and not summary.get("coverage", {}).get("communication_measured"):
            lines.append("communication: not measured (no instrumentation/trace span)")

    peak_memory = summary.get("peak_memory", {})
    if distributed:
        peak_parts = []
        for rank, devices in peak_memory.items():
            for device, values in devices.items():
                peak_parts.append(
                    f"{rank}/{device} alloc={int(values['allocated_bytes']) / 2**20:.1f}MiB "
                    f"reserved={int(values['reserved_bytes']) / 2**20:.1f}MiB"
                )
        if peak_parts:
            lines.append("peak memory (existing counters, not reset): " + ", ".join(peak_parts))
    elif peak_memory:
        parts = [
            f"{device} alloc={int(values['allocated_bytes']) / 2**20:.1f}MiB "
            f"reserved={int(values['reserved_bytes']) / 2**20:.1f}MiB"
            for device, values in peak_memory.items()
        ]
        lines.append("peak memory (existing counters, not reset): " + ", ".join(parts))

    trace = summary.get("trace", {})
    if trace.get("requested"):
        if distributed:
            rank_traces = ", ".join(
                f"r{rank}:{steps}" for rank, steps in trace.get("rank_steps_completed", {}).items()
            )
            operator_counts = ", ".join(
                f"r{rank}:{count}" for rank, count in trace.get("rank_top_operator_counts", {}).items()
            )
            lines.append(
                f"trace: steps={trace.get('steps_completed', 0)} per-rank({rank_traces}) "
                f"top_operators per-rank({operator_counts}) "
                "(aggregated only; no raw trace saved)"
            )
        else:
            lines.append(
                f"trace: steps={trace.get('steps_completed', 0)} top_operators={len(trace.get('top_operators', []))} "
                "(aggregated only; no raw trace saved)"
            )
        if trace.get("warnings"):
            lines.append("trace warnings: " + "; ".join(trace["warnings"]))
    if counts.get("span_records_dropped", 0):
        lines.append(f"span records dropped at limit: {counts['span_records_dropped']}")
    warnings = summary.get("warnings", [])
    if warnings:
        lines.append("warnings: " + "; ".join(warnings))
    return "\n".join(lines)


__all__ = [
    "BACKWARD",
    "CHECKPOINT",
    "COMMUNICATION",
    "CPU_COLLATE",
    "DATA_WAIT",
    "EXPLICIT_WAIT",
    "GRADIENT_PROCESSING",
    "H2D",
    "MODEL_FORWARD",
    "OPTIMIZER",
    "PROJECTION_CE",
    "SPAN_ORDER",
    "StepProfiler",
    "StepProfilerConfig",
    "TokenCounts",
    "VALIDATION",
    "aggregate_summaries",
    "format_terminal",
]
