"""Bounded, deterministic process parallelism for CPU-oriented data preparation."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from multiprocessing import get_context
import os
from pathlib import Path
import re


def _read_text(path):
    try:
        return Path(path).read_text(encoding='utf-8')
    except (OSError, UnicodeError):
        return ''


def _mount_path(value):
    # Linux mountinfo octal-escapes whitespace and backslashes in paths.
    return Path(re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), value))


def _cpu_quotas():
    memberships = {}
    for line in _read_text('/proc/self/cgroup').splitlines():
        fields = line.split(':', 2)
        if len(fields) == 3 and fields[2].startswith('/'):
            if not fields[1]:
                memberships['cgroup2'] = Path(fields[2])
            elif 'cpu' in fields[1].split(','):
                memberships['cgroup'] = Path(fields[2])

    if not memberships:
        return
    for line in _read_text('/proc/self/mountinfo').splitlines():
        left, sep, right = line.partition(' - ')
        mount, fs = left.split(), right.split()
        if not sep or len(mount) < 5 or len(fs) < 3:
            continue
        group = memberships.get(fs[0])
        if group is None or '..' in group.parts or (fs[0] == 'cgroup' and 'cpu' not in fs[2].split(',')):
            continue
        root, point = _mount_path(mount[3]), _mount_path(mount[4])
        try:
            relative = group.relative_to(root)
        except ValueError:
            if group != Path('/'):  # The container can mount its own namespace root.
                continue
            relative = Path('.')
        directory = point / relative
        # A parent quota can be stricter than a child's, even if the child says "max".
        while True:
            try:
                if fs[0] == 'cgroup2':
                    quota, period = map(int, _read_text(directory / 'cpu.max').split())
                else:
                    quota = int(_read_text(directory / 'cpu.cfs_quota_us'))
                    period = int(_read_text(directory / 'cpu.cfs_period_us'))
                if quota > 0 and period > 0:
                    yield quota, period
            except ValueError:
                pass  # No limit, controller unavailable, or a disappearing cgroup.
            if directory == point:
                break
            directory = directory.parent


def cpu_workers(*, round_up_quota=False):
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = getattr(os, 'process_cpu_count', os.cpu_count)() or os.cpu_count() or 1
    # Affinity includes cpusets. CFS bandwidth can impose a separate, smaller quota.
    for quota, period in _cpu_quotas():
        # Doctor can use the fractional remainder by starting one more worker;
        # long-lived data-preparation pools retain their conservative rounding.
        slots = (quota + (period - 1 if round_up_quota else 0)) // period
        count = min(count, max(1, slots))
    return max(1, count)


def job_count(parser):
    parser.add_argument('--jobs', type=int, metavar='N',
                        help='CPU workers; default: auto uses available CPUs for larger inputs, 1 disables multiprocessing')


def check_jobs(parser, jobs):
    if jobs is not None and not 1 <= jobs <= 64:
        parser.error('--jobs must be between 1 and 64')


def select(jobs, byte_size):
    return jobs if jobs is not None else (min(cpu_workers(), max(1, byte_size // (512 * 1024))))


def chunked(items, size_of, *, max_rows=128, max_bytes=512 * 1024):
    """Keep parallel work in small batches without reading the full input at once."""
    batch, size = [], 0
    for item in items:
        n = size_of(item)
        if batch and (len(batch) == max_rows or size + n > max_bytes):
            yield batch
            batch, size = [], 0
        batch.append(item)
        size += n
    if batch:
        yield batch


def _init(work):
    global _work
    _work = work


def _batch(items):
    return [_work(item) for item in items]


def ordered(work, items, jobs, *, size_of=lambda _: 1, rows=128):
    if jobs == 1:
        yield from map(work, items)
        return
    chunks = iter(chunked(items, size_of, max_rows=rows))
    # Spawn avoids forking initialized GPU/Rayon state. Keep outstanding batches bounded.
    with ProcessPoolExecutor(jobs, mp_context=get_context('spawn'), initializer=_init, initargs=(work,)) as pool:
        pending = deque(pool.submit(_batch, chunk)
                        for chunk in islice(chunks, 2 * jobs))
        while pending:
            yield from pending.popleft().result()
            chunk = next(chunks, None)
            if chunk is not None:
                pending.append(pool.submit(_batch, chunk))
