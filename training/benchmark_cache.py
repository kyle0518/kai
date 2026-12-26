"""Atomic, process-local-safe storage for reusable synthetic benchmark trials.

This module stores measurements, never planner recommendations.  A caller must
still run its current eligibility/VRAM/kernel checks before using a hit.
Only the Python standard library is needed; importing this module never imports
PyTorch or touches a CUDA device.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Callable, Mapping

SCHEMA_VERSION = 1
KEY_VERSION = 'kai-benchmark-context-v1'
FORMAT = 'kai-benchmark-trial'
DEFAULT_TTL_SECONDS = 7 * 24 * 60 * 60
MAX_RECORD_BYTES = 1024 * 1024
_NAME = re.compile(r'^[0-9a-f]{64}\.json$')
_TEMP = re.compile(r'^\.benchmark-cache-[A-Za-z0-9_-]+\.tmp$')
_SENSITIVE_KEY = re.compile(
    r'(?:password|passwd|secret|credential|api[_-]?key|access[_-]?token|raw[_-]?text|'
    r'raw[_-]?tokens|data[_-]?(?:path|dir|file)|dataset[_-]?(?:path|dir|file)|'
    r'user[_-]?(?:path|data|id)|prompt[_-]?text|example[_-]?text)', re.I)


class InvalidMeasurement(ValueError):
    """A trial cannot be represented as a valid, reusable measurement."""


@dataclass(frozen=True)
class LookupResult:
    status: str
    reason: str
    measurement: Mapping[str, Any] | None = None
    record: Mapping[str, Any] | None = None
    path: Path | None = None

    @property
    def hit(self) -> bool:
        return self.status == 'hit'


@dataclass(frozen=True)
class StoreResult:
    status: str
    reason: str
    path: Path | None = None


@dataclass(frozen=True)
class PruneResult:
    removed: int
    expired: int
    over_capacity: int
    errors: int
    remaining: int


def utc_now() -> float:
    return time.time()


def _json_bytes(value: Any) -> bytes:
    # allow_nan=False is deliberately repeated at every serialization boundary.
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def canonical_digest(value: Any) -> str:
    """Stable SHA-256 of JSON, independent of mapping insertion order."""
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _walk(value: Any, path: tuple[str, ...] = ()):
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise InvalidMeasurement(f'non-string key at {".".join(path)}')
            if _SENSITIVE_KEY.search(key):
                raise InvalidMeasurement(f'private field is not cacheable: {".".join((*path, key))}')
            yield from _walk(item, (*path, key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _walk(item, (*path, str(index)))
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidMeasurement(f'non-finite number at {".".join(path)}')
    elif value is None or isinstance(value, (str, int, bool)):
        return
    else:
        raise InvalidMeasurement(f'unsupported JSON type at {".".join(path)}: {type(value).__name__}')


def _normalize(value: Any):
    """Round-trip through stable JSON: rejects NaN, private fields and odd types."""
    try:
        list(_walk(value))
        return json.loads(_json_bytes(value))
    except (TypeError, ValueError, OverflowError) as error:
        if isinstance(error, InvalidMeasurement):
            raise
        raise InvalidMeasurement(str(error)) from error


# Dotted context paths. Every field is required even when a value is "unknown":
# an explicitly unknown execution path must not silently match a known one.
REQUIRED_FIELDS = (
    'hardware.gpu_name', 'hardware.architecture', 'hardware.total_memory_bytes',
    'hardware.selected_gpus', 'hardware.topology', 'hardware.driver_version',
    'hardware.cuda_version', 'software.python_version', 'software.pytorch',
    'software.transformers', 'software.triton', 'software.kernel_versions',
    'software.execution_version', 'model.revision_or_digest', 'model.config_digest',
    'workload.stage', 'workload.model_options', 'workload.precision', 'workload.tf32',
    'workload.optimizer', 'workload.parallel_mode', 'workload.rank_count',
    'workload.sharding', 'workload.gradient_accumulation', 'workload.microbatch',
    'execution.ce_backend', 'execution.ce_chunk', 'execution.gdn_path',
    'execution.attention_path', 'workload.length_summary', 'workload.supervision_summary',
    'workload.packing', 'workload.token_budget', 'workload.data_distribution',
    'method.kind', 'method.warmup_steps', 'method.samples',
)

_POSITIVE_INTS = {
    'hardware.total_memory_bytes', 'hardware.rank_count',
    'workload.gradient_accumulation', 'method.samples',
}
_NONNEGATIVE_INTS = {'workload.token_budget', 'execution.ce_chunk', 'method.warmup_steps'}
_NONEMPTY = {
    'hardware.gpu_name', 'hardware.architecture', 'hardware.driver_version',
    'hardware.cuda_version', 'software.python_version', 'software.pytorch',
    'software.transformers', 'software.triton', 'software.kernel_versions',
    'software.execution_version', 'model.revision_or_digest', 'model.config_digest',
    'workload.stage', 'workload.model_options', 'workload.precision', 'workload.optimizer',
    'workload.parallel_mode', 'workload.sharding', 'workload.data_distribution',
    'execution.ce_backend', 'execution.gdn_path', 'execution.attention_path', 'method.kind',
}
_MISSING = object()


def _field(context: Mapping[str, Any], path: str) -> Any:
    value: Any = context
    for part in path.split('.'):
        if not isinstance(value, Mapping) or part not in value:
            return _MISSING
        value = value[part]
    return value


def _check_nonnegative(value: Any, path: str = 'context'):
    if type(value) in (int, float) and value < 0:
        raise InvalidMeasurement(f'negative context value: {path}')
    if isinstance(value, Mapping):
        for key, item in value.items():
            _check_nonnegative(item, f'{path}.{key}')
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_nonnegative(item, f'{path}[{index}]')


def validate_context(context: Mapping[str, Any]) -> dict[str, Any]:
    """Return normalized context or raise InvalidMeasurement (lookup treats as miss)."""
    if not isinstance(context, Mapping):
        raise InvalidMeasurement('context must be a mapping')
    value = _normalize(context)
    # Available VRAM changes between processes and is checked afresh at lookup.
    for transient in ('free_memory_bytes', 'free_bytes', 'available_memory_bytes'):
        value.get('hardware', {}).pop(transient, None)
    _check_nonnegative(value)
    for path in REQUIRED_FIELDS:
        item = _field(value, path)
        if item is _MISSING:
            raise InvalidMeasurement(f'missing required context field: {path}')
        if path in _POSITIVE_INTS:
            valid = type(item) is int and item > 0
        elif path in _NONNEGATIVE_INTS:
            valid = (item is None or type(item) is int and item >= 0)
        elif path in _NONEMPTY:
            valid = bool(item) and item not in ('unknown', 'unavailable', 'n/a')
        else:
            valid = item is not None and item != ''
        if not valid:
            raise InvalidMeasurement(f'invalid required context field: {path}')
    # GPU identity is not free memory. Extra fields are allowed but must not use
    # names that suggest transient VRAM is part of identity.
    for path in ('workload.microbatch',):
        item = _field(value, path)
        if isinstance(item, Mapping):
            item = item.get('batch_size')
        if type(item) is not int or item <= 0:
            raise InvalidMeasurement(f'{path} must contain a positive batch_size')
    for path in ('hardware.topology', 'software.kernel_versions', 'workload.length_summary',
                 'workload.supervision_summary', 'workload.data_distribution'):
        if not isinstance(_field(value, path), Mapping):
            raise InvalidMeasurement(f'{path} must be a summary mapping')
    for path in ('model.revision_or_digest', 'model.config_digest'):
        if not isinstance(value['model'][path.rsplit('.', 1)[1]], str):
            raise InvalidMeasurement(f'{path} must be an identifier or digest')
        if value['model'][path.rsplit('.', 1)[1]].startswith(('/', '~')):
            raise InvalidMeasurement(f'{path} must not be a local path')
    if isinstance(value['hardware']['selected_gpus'], list):
        gpus = value['hardware']['selected_gpus']
        if not gpus or not all(type(gpu) is int and gpu >= 0 for gpu in gpus):
            raise InvalidMeasurement('hardware.selected_gpus must be a nonempty list of nonnegative integers')
    return value


class CacheKey(str):
    """A SHA-256 string carrying its validated context in this process.

    This keeps ``cache.store(make_key(context), measurement)`` convenient while
    still allowing plain digest strings when reopening records. The serialized
    record always contains a separate, validated context object.
    """

    def __new__(cls, digest: str, context: Mapping[str, Any]):
        result = super().__new__(cls, digest)
        result.context = context
        return result


def make_key(context: Mapping[str, Any]) -> CacheKey:
    """Hash the complete validated context. Missing critical data raises ValueError."""
    try:
        normalized = validate_context(context)
    except InvalidMeasurement as error:
        raise ValueError(str(error)) from error
    return CacheKey(canonical_digest({'key_version': KEY_VERSION, 'context': normalized}), normalized)


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float):
        raise InvalidMeasurement(f'{name} must be finite')
    try:
        number = float(value)
    except OverflowError:
        raise InvalidMeasurement(f'{name} must be finite') from None
    if not math.isfinite(number):
        raise InvalidMeasurement(f'{name} must be finite')
    if number < 0 or positive and number == 0:
        raise InvalidMeasurement(f'{name} must be {"positive" if positive else "nonnegative"}')
    return number


def _check_peak_count(context: Mapping[str, Any], measurement: Mapping[str, Any]):
    count = len(context['hardware']['selected_gpus'])
    if len(measurement['measured_peak_bytes']) != count:
        raise InvalidMeasurement('measured peak count does not match selected GPU count')


def validate_measurement(measurement: Mapping[str, Any], *, now: float | None = None) -> dict[str, Any]:
    """Only passed, finite, complete measurements are reusable.

    Required numeric fields must be finite and nonnegative (timings/counts positive).
    OOM/timeout/nonfinite/unsupported/skipped records are rejected before writing
    and can never become hits or successful store results.
    """
    if not isinstance(measurement, Mapping):
        raise InvalidMeasurement('measurement must be a mapping')
    value = _normalize(measurement)
    if value.get('status') != 'passed':
        raise InvalidMeasurement(f'trial status is not passed: {value.get("status")!r}')
    required = ('measured_at', 'step_seconds', 'effective_tokens', 'supervised_tokens',
                'measured_peak_bytes', 'peak_method', 'peak_estimated_bytes')
    for name in required:
        if name not in value:
            raise InvalidMeasurement(f'missing measurement field: {name}')
    stamp = _number(value['measured_at'], 'measured_at', positive=True)
    steps = value['step_seconds']
    if not isinstance(steps, list) or not steps:
        raise InvalidMeasurement('step_seconds must be a nonempty list')
    for index, item in enumerate(steps):
        _number(item, f'step_seconds[{index}]', positive=True)
    effective = _number(value['effective_tokens'], 'effective_tokens', positive=True)
    supervised = _number(value['supervised_tokens'], 'supervised_tokens', positive=True)
    if supervised > effective:
        raise InvalidMeasurement('supervised_tokens exceeds effective_tokens')
    peaks = value['measured_peak_bytes']
    if not isinstance(peaks, list) or not peaks:
        raise InvalidMeasurement('measured_peak_bytes must be a nonempty list')
    for index, item in enumerate(peaks):
        _number(item, f'measured_peak_bytes[{index}]', positive=True)
    estimated = value['peak_estimated_bytes']
    if not isinstance(estimated, list) or len(estimated) != len(peaks):
        raise InvalidMeasurement('peak_estimated_bytes must align with measured_peak_bytes')
    for index, item in enumerate(estimated):
        _number(item, f'peak_estimated_bytes[{index}]')
    if not isinstance(value['peak_method'], str) or not value['peak_method'].strip():
        raise InvalidMeasurement('peak_method is required')
    # Effective/supervised counts are per optimizer step, as in plan_benchmark.
    # The aggregate throughput is always derived, never trusted from a caller.
    step = sorted(steps)[len(steps) // 2] / 2 if len(steps) % 2 == 0 else sorted(steps)[len(steps) // 2]
    if not math.isfinite(step) or step <= 0:
        raise InvalidMeasurement('invalid median step time')
    value['median_step_seconds'] = step
    value['effective_tokens_per_second'] = effective / step
    value['supervised_tokens_per_second'] = supervised / step
    if not all(math.isfinite(value[name]) for name in (
            'effective_tokens_per_second', 'supervised_tokens_per_second')):
        raise InvalidMeasurement('derived throughput is not finite')
    # Bound timestamps to a plausible epoch; arbitrary huge future values must
    # not defeat TTL. Allow one day of clock skew.
    if stamp > (utc_now() if now is None else now) + 86400:
        raise InvalidMeasurement('measured_at is implausibly in the future')
    return value


def _read_record(path: Path) -> Mapping[str, Any]:
    try:
        if path.is_symlink():
            raise ValueError('not a regular cache record')
        stat = path.stat()
        if not path.is_file() or stat.st_size > MAX_RECORD_BYTES:
            raise ValueError('not a regular cache record or record too large')
        with path.open('r', encoding='utf-8') as handle:
            # A corrupt file may be truncated; JSON decoding catches this.
            text = handle.read(MAX_RECORD_BYTES + 1)
        if len(text.encode('utf-8')) > MAX_RECORD_BYTES:
            raise ValueError('record too large')
        record = json.loads(text)
        if not isinstance(record, dict):
            raise ValueError('record is not an object')
        return record
    except FileNotFoundError:
        raise
    except (OSError, ValueError, UnicodeError, RecursionError):
        raise ValueError('unreadable or corrupt cache record') from None


def check_eligibility(context: Mapping[str, Any], *, hardware_matches: bool | None,
                      free_memory_bytes: list[int] | float, safety_margin_bytes: int | float,
                      kernels_available: bool | None, compatibility_checks_passed: bool | None,
                      measurement: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Fail closed on a cache hit; never infer feasibility from cached timing.

    The caller supplies *current* observations, not values from the record.
    ``None`` means it could not confirm that check and is therefore ineligible.
    Free VRAM is checked against measured per-card peaks plus a fresh margin.
    """
    reasons = []
    if hardware_matches is not True:
        reasons.append('current hardware/source identity not confirmed')
    free = free_memory_bytes if isinstance(free_memory_bytes, list) else []
    if not free:
        reasons.append('current per-card free VRAM unavailable')
    elif any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
             for value in free):
        reasons.append('invalid current per-card free VRAM')
    if type(safety_margin_bytes) not in (int, float) or not math.isfinite(safety_margin_bytes) or safety_margin_bytes < 0:
        reasons.append('invalid current safety margin')
    if kernels_available is not True:
        reasons.append('current CE/GDN/attention kernels not confirmed available')
    if compatibility_checks_passed is not True:
        reasons.append('current compatibility checks not confirmed passed')
    selected = context['hardware']['selected_gpus']
    if len(selected) != len(free):
        reasons.append('current per-card observations do not match selected GPU count')
    if measurement is not None:
        peaks = measurement.get('measured_peak_bytes', [])
        if len(peaks) != len(free):
            reasons.append('measured peak count does not match current GPU count')
        elif free and all(
                type(value) in (int, float) and math.isfinite(value) and value >= 0
                for value in free) and type(safety_margin_bytes) in (int, float) and math.isfinite(safety_margin_bytes):
            for index, (available, peak) in enumerate(zip(free, peaks, strict=True)):
                if available < peak + safety_margin_bytes:
                    reasons.append(f'GPU slot {index}: current free VRAM is below measured peak plus safety margin')
    return {'eligible': not reasons, 'reasons': reasons}


class BenchmarkCache:
    """One JSON file per candidate key; all I/O failures are non-fatal.

    ``ttl_seconds=None`` disables age expiry, ``max_entries=0`` disables entry
    capacity, and ``max_bytes=0`` disables byte capacity. The clock returns a
    Unix timestamp in seconds and is injectable for deterministic tests.
    """

    def __init__(self, directory: str | os.PathLike[str], *, ttl_seconds: float | None = DEFAULT_TTL_SECONDS,
                 max_entries: int = 256, max_bytes: int = 64 * 1024 * 1024,
                 clock: Callable[[], float] = utc_now):
        self.directory = Path(directory)
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.clock = clock
        for name, value in (('ttl_seconds', ttl_seconds), ('max_entries', max_entries), ('max_bytes', max_bytes)):
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
                raise ValueError(f'{name} must be finite and nonnegative')
        self.directory.mkdir(parents=True, exist_ok=True)

    def measure(self, context: Mapping[str, Any], worker: Callable[[], Mapping[str, Any]], *,
                force: bool = False, eligibility: Callable[..., dict[str, Any]] | None = None) -> dict[str, Any]:
        """Reuse one passed trial or run ``worker``; failures are never cached.

        ``eligibility`` is called with the cached context and measurement and
        must return ``check_eligibility(...)``'s mapping. It is mandatory for
        hits: without it a hit is blocked rather than recommended. A worker
        returning skipped/oom/timeout/nonfinite/unsupported is reported without
        writing a successful record. The caller retains all Plan decisions.
        """
        key = make_key(context)
        found = self.lookup(key)
        wall_start = datetime.now(timezone.utc)
        started = time.perf_counter()
        if found.hit and not force:
            if eligibility is None:
                return dict(status='blocked', source='cache', cache_status='hit',
                            reason='no current eligibility check supplied', lookup=found)
            gate = eligibility(found.record['context'], found.measurement)
            elapsed = time.perf_counter() - started
            if not gate.get('eligible'):
                return dict(status='blocked', source='cache', cache_status='hit',
                            reason='current eligibility failed', eligibility=gate,
                            elapsed_seconds=elapsed, lookup=found)
            return dict(status='hit', source='cache', cache_status='hit', reason=found.reason,
                        measurement=found.measurement, eligibility=gate,
                        elapsed_seconds=elapsed, lookup=found)
        before = 'forced' if force and found.hit else found.status
        measurement = worker()
        elapsed = time.perf_counter() - started
        if not isinstance(measurement, Mapping) or measurement.get('status') != 'passed':
            status = measurement.get('status', 'failed') if isinstance(measurement, Mapping) else 'failed'
            return dict(status=status, source='worker', cache_status=before,
                        reason='worker trial was not passed; not cached', measurement=measurement,
                        elapsed_seconds=elapsed)
        try:
            measurement = validate_measurement(measurement, now=self.clock())
            _check_peak_count(validate_context(context), measurement)
        except InvalidMeasurement as error:
            return dict(status='skipped', source='worker', cache_status=before,
                        reason=f'worker trial is not reusable: {error}', elapsed_seconds=elapsed)
        stored = self.store_context(context, measurement)
        return dict(status='measured' if not force else 'remeasured', source='worker',
                    cache_status=before, store=stored, measurement=measurement,
                    elapsed_seconds=elapsed, started_at=wall_start.isoformat())

    def path_for(self, key: str) -> Path:
        if not isinstance(key, str) or not re.fullmatch(r'[0-9a-f]{64}', key):
            raise ValueError('cache key must be a lowercase SHA-256 hex digest')
        return self.directory / f'{key}.json'

    def lookup(self, key: str, now: float | None = None) -> LookupResult:
        path = self.path_for(key)
        now = self.clock() if now is None else _number(now, 'now')
        try:
            record = _read_record(path)
        except FileNotFoundError:
            return LookupResult('miss', 'no cached trial', path=path)
        except ValueError:
            return LookupResult('corrupt', 'unreadable, oversized or invalid JSON record', path=path)
        if record.get('schema_version') != SCHEMA_VERSION or type(record.get('schema_version')) is not int or record.get('format') != FORMAT:
            return LookupResult('version_mismatch', 'unsupported record schema or format', record=record, path=path)
        if record.get('key') != key:
            return LookupResult('corrupt', 'record key does not match its filename', record=record, path=path)
        if record.get('key_version') != KEY_VERSION:
            return LookupResult('version_mismatch', 'unsupported context key version', record=record, path=path)
        try:
            context = validate_context(record['context'])
            _check_peak_count(context, record['measurement'])
            if canonical_digest({'key_version': KEY_VERSION, 'context': context}) != key:
                raise ValueError('context digest mismatch')
            if context != record['context']:
                raise ValueError('context was not stored in canonical form')
            measurement = validate_measurement(record['measurement'], now=now)
        except (KeyError, ValueError, TypeError, InvalidMeasurement) as error:
            return LookupResult('corrupt', f'invalid cached measurement: {error}', record=record, path=path)
        age = now - measurement['measured_at']
        if age < -86400:
            return LookupResult('corrupt', 'measurement timestamp is in the future', record=record, path=path)
        if self.ttl_seconds is not None and age >= self.ttl_seconds:
            return LookupResult('expired', f'age {age:g}s >= TTL {self.ttl_seconds:g}s', record=record, path=path)
        return LookupResult('hit', f'fresh passed measurement, age {age:g}s', measurement=measurement,
                            record=record, path=path)

    def store(self, key: str, measurement: Mapping[str, Any]) -> StoreResult:
        """Atomically replace one candidate. Never overwrite a good record with invalid data."""
        path = self.path_for(key)
        try:
            value = validate_measurement(measurement, now=self.clock())
        except InvalidMeasurement as error:
            return StoreResult('skipped', f'not reusable: {error}', path)
        context = getattr(key, 'context', None)
        if context is not None:
            try:
                _check_peak_count(context, value)
            except InvalidMeasurement as error:
                return StoreResult('skipped', f'not reusable: {error}', path)
        else:
            hit = self.lookup(key)
            if hit.status in ('hit', 'expired'):
                context = hit.record['context']
            else:
                # Plain digest strings are sufficient for lookup, but storing a
                # new file requires a context so future readers can verify it.
                return StoreResult('invalid_context', 'store requires context; use store_context', path)
        return self._write(key, context, value, path)

    def store_context(self, context: Mapping[str, Any], measurement: Mapping[str, Any]) -> StoreResult:
        try:
            key = make_key(context)
            value = validate_measurement(measurement, now=self.clock())
            _check_peak_count(key.context, value)
        except (ValueError, InvalidMeasurement) as error:
            return StoreResult('skipped', f'not reusable: {error}', self.directory)
        return self._write(key, validate_context(context), value, self.path_for(key))

    def _write(self, key: str, context: Mapping[str, Any], measurement: Mapping[str, Any], path: Path) -> StoreResult:
        record = dict(schema_version=SCHEMA_VERSION, format=FORMAT, key_version=KEY_VERSION,
                      key=key, context=context, measurement=measurement,
                      stored_at=self.clock())
        try:
            encoded = _json_bytes(record)
            if len(encoded) > MAX_RECORD_BYTES:
                return StoreResult('skipped', 'record exceeds size limit', path)
        except (TypeError, ValueError) as error:
            return StoreResult('skipped', f'serialization failed: {error}', path)
        temporary = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix='.benchmark-cache-', suffix='.tmp', dir=self.directory)
            with os.fdopen(fd, 'wb') as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            temporary = None
            # Persist the directory entry where supported. Failure here does not
            # undo the already complete replacement.
            try:
                directory_fd = os.open(self.directory, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                pass
            return StoreResult('stored', 'atomic replacement complete', path)
        except OSError as error:
            return StoreResult('io_error', f'{type(error).__name__}: {error}', path)
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass

    def _managed_files(self) -> list[Path]:
        try:
            entries = list(self.directory.iterdir())
        except OSError:
            return []
        return [path for path in entries if _NAME.fullmatch(path.name) or _TEMP.fullmatch(path.name)]

    def prune(self, now: float | None = None) -> PruneResult:
        """Expire old records, then enforce entry/byte limits, oldest first.

        Only exact filenames owned by this module are considered. Corruption,
        permissions and races are counted and ignored, never propagated.
        """
        now = self.clock() if now is None else _number(now, 'now')
        errors = removed = expired = over = 0
        rows = []
        for path in self._managed_files():
            try:
                stat = path.lstat()
                age = now - stat.st_mtime
                temporary = bool(_TEMP.fullmatch(path.name))
                if temporary and age < max(self.ttl_seconds or 0, 86400):
                    continue
                expired_row = temporary
                if temporary:
                    stamp = stat.st_mtime
                else:
                    try:
                        record = _read_record(path)
                        measurement = record['measurement']
                        stamp = _number(measurement['measured_at'], 'measured_at', positive=True)
                        expired_row = self.ttl_seconds is not None and now - stamp >= self.ttl_seconds
                    except (KeyError, ValueError, TypeError):
                        stamp = stat.st_mtime
                        expired_row = self.ttl_seconds is not None and age >= self.ttl_seconds
                rows.append([path, stamp, stat.st_size, expired_row])
            except OSError:
                errors += 1
        rows.sort(key=lambda row: (row[1], row[0].name))
        remaining = len(rows)
        total = sum(row[2] for row in rows)

        def remove(row):
            nonlocal errors, removed, remaining, total
            try:
                row[0].unlink()
            except OSError:
                errors += 1
                return False
            row[3] = False
            removed += 1
            remaining -= 1
            total -= row[2]
            return True

        for row in rows:
            if row[3]:
                expired += 1
                remove(row)
        for row in rows:
            if row[3]:  # already removed or failed removal
                continue
            if self.max_entries and remaining > self.max_entries:
                over += 1
                remove(row)
            elif self.max_bytes and total > self.max_bytes:
                over += 1
                remove(row)
        return PruneResult(removed, expired, over, errors, remaining)
