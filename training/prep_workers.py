"""Bounded, deterministic process parallelism for CPU-oriented data preparation."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from multiprocessing import get_context
import os


# Keep the existing test seams while using one cgroup implementation for
# preparation, Triton, Inductor and native builds.
from . import cpu_resources


_read_text = cpu_resources.read_text
_mount_path = cpu_resources.mount_path


def _cpu_quotas():
    return cpu_resources.cpu_quotas(read=_read_text)


def cpu_workers(*, round_up_quota=False, local_share=True):
    count = cpu_resources.effective_cpus(round_up_quota=round_up_quota, quotas=_cpu_quotas())
    return cpu_resources.cpu_share(count) if local_share else count


def job_count(parser):
    parser.add_argument('--jobs', type=int, metavar='N',
                        help='CPU workers; default: auto uses available CPU/RAM and useful input batches, 1 disables multiprocessing')


def check_jobs(parser, jobs):
    if jobs is not None and jobs < 1:
        parser.error('--jobs must be a positive integer')


def select(jobs, byte_size):
    if jobs is not None:
        return jobs
    # Do not spawn more processes than the useful input batches, and
    # leave room for each worker's interpreter and document buffers.
    resources = cpu_resources.budget(cpu_total=cpu_workers(local_share=False))
    return min(resources.workers(cpu_resources.PREP_RAM_PER_WORKER), max(1, byte_size // (512 * 1024)))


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
