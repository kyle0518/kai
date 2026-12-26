"""Bounded, ordered CPU reads. Only the training loop owns the attempt cursor."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from itertools import islice

from . import token_batching
from .prefetch import Prefetcher, PrefetchRequest, coordinate_prefetch_error
from .step_profiler import StepProfiler, StepProfilerConfig, TokenCounts


def requests(prepared, *, start, epoch, plan, rank, world, batch_size, max_length):
    for index, indices in prepared:
        if index < start:
            continue
        if plan is None:
            offset = rank * batch_size
            bins = tuple(indices[pos + offset:pos + offset + batch_size]
                         for pos in range(0, len(indices), batch_size * world))
            reserve = len(indices) * max_length
        else:
            bins = plan.rank_bins(index, rank)
            reserve = sum(plan.bin_tokens(b) for b in bins)
        local = tuple(i for batch in bins for i in batch)
        request = PrefetchRequest(epoch, index, rank, local, tuple(bins),
                                  reserve_bytes=8192 + reserve * 256)
        yield indices, request


def updates(prepared, dataset, *, args, epoch, start, plan, group, device):
    rank, world = (group.rank, group.size) if group else (0, 1)
    depth = getattr(args, 'prefetch_depth', 0)

    if not depth:
        # Keep the synchronous path free of queue metadata and extra collectives.
        size = args.batch_size
        for index, indices in prepared:
            if index < start:
                continue
            def synchronous(index=index, indices=indices):
                if plan is None:
                    if not group:
                        return [dataset[i] for i in indices], None
                    bins = [indices[pos + rank * size:pos + (rank + 1) * size]
                            for pos in range(0, len(indices), world * size)]
                    return [[dataset[i] for i in b] for b in bins], dataset[indices[0]]
                rows = token_batching.materialize_group(plan, dataset, index, rank)
                if group:
                    count = max(len(plan.rank_bins(index, r)) for r in range(world))
                    if len(rows) < count:
                        rows.extend([None] * (count - len(rows)))
                        return rows, token_batching.fallback_batch(plan, dataset)
                return rows, None
            yield index, indices, synchronous
        return
    source = requests(prepared, start=start, epoch=epoch, plan=plan, rank=rank,
                      world=world, batch_size=args.batch_size, max_length=args.max_length)

    def fetch(req):
        if plan is not None:
            return token_batching.materialize(dataset, req.batches, packing=plan.packing)
        if group:
            return [[dataset[i] for i in batch] for batch in req.batches]
        return [dataset[i] for i in req.indices]

    # Prefetcher snapshots its request list. Bound that list independently of
    # epoch size. The caller consumes one lazy read after checking its deadline.
    while window := list(islice(source, 64)):
        queue = Prefetcher((r for _, r in window), fetch, depth=depth,
                            max_bytes=args.prefetch_mib << 20)
        try:
            for indices, req in window:
                def read(req=req, indices=indices):
                    error = None
                    try:
                        rows = queue.take().value
                        fallback = None
                        if group:
                            if plan is None:
                                fallback = dataset[indices[0]]
                            else:
                                count = max(len(plan.rank_bins(req.group, r)) for r in range(world))
                                if len(rows) < count:
                                    rows.extend([None] * (count - len(rows)))
                                    fallback = token_batching.fallback_batch(plan, dataset)
                    except Exception as exc:
                        error = exc
                    coordinate_prefetch_error(error, group=group, device=device)
                    return rows, fallback
                yield req.group, indices, read
        finally:
            queue.close()


_inactive = nullcontext()
_current = ContextVar('kai_step_profiler', default=None)


def span(name, device=None):
    profiler = _current.get()
    if profiler is None or not profiler.active:
        return _inactive
    return profiler.span(name, device if getattr(device, 'type', None) == 'cuda' else None)


@contextmanager
def profiling(args, group=None):
    config = StepProfilerConfig(mode=getattr(args, 'profile', 'off'), warmup_steps=0,
                                sample_interval=getattr(args, 'profile_interval', 10))
    if not config.enabled:
        yield None
        return
    profiler = StepProfiler(config, rank=group.rank if group else 0, world_size=group.size if group else 1)
    token = _current.set(profiler)
    try:
        yield profiler
        summary = profiler.summary(distributed=group is not None)
        if not group or group.rank == 0:
            print(profiler.format_terminal(summary), flush=True)
    except BaseException as error:
        if profiler.active:
            profiler.abort_step(error)
        raise
    finally:
        _current.reset(token)
        profiler.close()


def finish(profiler, n, metrics=None, *, skipped=False):
    valid = metrics['valid_tokens'] if metrics else None
    tokens = TokenCounts(supervised=n, effective=valid)
    profiler.end_step(status='skipped' if skipped else 'ok', global_tokens=tokens,
                      tokens=tokens if profiler.world_size == 1 else None)
