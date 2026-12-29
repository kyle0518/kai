"""Cold-start limits and progress markers outside Verify's measured steps."""
from contextlib import contextmanager, nullcontext


def limit(args, remaining):
    """A CUDA worker that reached warmup may borrow part of its own trial window."""
    if not getattr(args, '_auto_timeout', False) or args.device != 'cuda':
        return None
    # Leave 30% for measured updates and another worker. Existing reservations
    # for repeat pairs have already been subtracted from remaining.
    seconds = min(240, int(remaining * 7 / 10))
    return seconds if seconds > args.timeout else None


class _Progress:
    active = True

    def __init__(self, phase, payload, hw, completed):
        self.phase = phase
        self.completed = completed
        self.total = payload['microbatches']
        self.index = 0
        self.recipe = (f"CE {payload['linear_ce']['backend']} | ops {payload.get('fused_ops', 'torch')}"
                       f" | compile {payload.get('compile_mode', 'off')}")
        backends = sorted({r['backend'] for r in hw.get('gdn_kernel_dispatch', ())})
        if backends:
            self.recipe += ' | GDN ' + ', '.join(backends)

    def span(self, name, device):
        label = {'forward_loss': 'forward + loss', 'backward': 'backward',
                 'distributed_forward_backward': 'distributed forward + backward',
                 'gradient_processing': 'gradient processing', 'optimizer': 'optimizer step'}.get(name)
        if name == 'forward_loss':
            self.index += 1
        if label:
            if name in ('forward_loss', 'backward'):
                label += f' | microbatch {self.index}/{self.total}'
            self.phase(f'Warmup | {label} | {self.recipe}', completed=self.completed)
        return nullcontext()


@contextmanager
def progress(phase, payload, hw, *, completed=0):
    """Observe the trainer's existing spans without hooks, synchronizations or timing a profiler."""
    from .. import update_stream

    observer = _Progress(phase, payload, hw, completed)
    if payload.get('mp_pipeline'):
        phase('Warmup | MP pipeline | ' + observer.recipe, completed=completed)
    token = update_stream._current.set(observer)
    try:
        yield
    finally:
        update_stream._current.reset(token)
