"""Untimed verification witness for the trainer's actual asynchronous H2D copies."""
from contextlib import contextmanager


def _union(intervals):
    result = []
    for left, right in sorted(intervals):
        if right < left:
            raise RuntimeError('CUDA event intervals are out of order')
        if result and left <= result[-1][1]:
            result[-1] = (result[-1][0], max(right, result[-1][1]))
        else:
            result.append((left, right))
    return result


def summarize(copies, compute):
    """Intersect CUDA stream windows on one device's event timeline."""
    copies = tuple(copies)
    copy_windows = _union((a, b) for a, b, _ in copies)
    compute_windows = _union(compute)
    copy_ms = sum(b - a for a, b in copy_windows)
    compute_ms = sum(b - a for a, b in compute_windows)
    overlap = sum(max(0., min(b, d) - max(a, c))
                  for a, b in copy_windows for c, d in compute_windows)
    return dict(bytes=sum(n for _, _, n in copies), tensors=len(copies),
                copy_stream_ms=copy_ms, compute_window_ms=compute_ms,
                overlap_window_ms=overlap, overlap_fraction=overlap / copy_ms if copy_ms else 0.,
                overlap_observed=overlap > 0.)


class H2DWitness:
    """Observe one existing warmup update; never instrument measured updates.

    Copy events bracket each real pinned-host-to-device transfer, and compute
    events bracket microbatch execution after its wait. Their intersection is
    evidence of overlapping stream windows, not a kernel-level DMA profiler.
    """
    def __init__(self):
        self.origin = None
        self.copies = []
        self.compute = []

    @staticmethod
    def event(stream):
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record(stream)
        return event

    def begin(self, copy_stream, compute_stream):
        if self.origin is None:
            self.origin = self.event(compute_stream)
            # Both event timelines share a completed origin on this device.
            copy_stream.wait_event(self.origin)

    def copy(self, host, stream):
        size = host.numel() * host.element_size()
        if not size:
            return host.to(stream.device, non_blocking=True)
        begin = self.event(stream)
        value = host.to(stream.device, non_blocking=True)
        self.copies.append((begin, self.event(stream), size))
        return value

    @contextmanager
    def computation(self, stream):
        begin = self.event(stream)
        try:
            yield
        finally:
            self.compute.append((begin, self.event(stream)))

    def report(self, *, rank):
        # Caller synchronizes the local CUDA device before this report.
        if self.origin is None or not self.copies or not self.compute:
            raise RuntimeError('H2D prefetch requested but no asynchronous input copy was observed')
        elapsed = self.origin.elapsed_time
        copies = [(elapsed(a), elapsed(b), n) for a, b, n in self.copies]
        compute = [(elapsed(a), elapsed(b)) for a, b in self.compute]
        return dict(summarize(copies, compute), scope='first untimed warmup update',
                    rank=rank, microbatches=len(compute))


def describe(stats):
    return (f"H2D witness | {stats['scope']} rank {stats['rank']} | "
            f"{stats['bytes']/1024:.1f} KiB in {stats['tensors']} tensor copies | "
            f"copy windows {stats['copy_stream_ms']:.3f} ms | "
            f"overlap windows {stats['overlap_window_ms']:.3f} ms "
            f"({stats['overlap_fraction']:.1%}, not timed throughput)")
