"""Bounded, deterministic process parallelism for CPU-oriented data preparation."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from multiprocessing import get_context
import os


def cpu_workers():
    try:
        count = len(os.sched_getaffinity(0))
    except AttributeError:
        count = os.cpu_count() or 1
    # Some containers expose all host cores but impose a much smaller CPU quota.
    for path, legacy in (('/sys/fs/cgroup/cpu.max', False),
                         ('/sys/fs/cgroup/cpu/cpu.cfs_quota_us', True)):
        try:
            with open(path) as stream:
                quota = stream.read().split()
            if legacy:
                with open('/sys/fs/cgroup/cpu/cpu.cfs_period_us') as stream:
                    quota.append(stream.read().strip())
            if quota[0] != 'max' and int(quota[0]) > 0:
                count = min(count, max(1, int(quota[0]) // int(quota[1])))
            break
        except (OSError, ValueError, IndexError):
            continue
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
