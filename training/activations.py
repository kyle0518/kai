"""Runtime-only activation storage policies and one-microbatch CUDA input lookahead."""
from dataclasses import dataclass


def add_options(parser, *, planner=False):
    parser.add_argument('--activation-checkpointing', choices=(('auto',) if planner else ()) +
                        ('full', 'alternate', 'off', 'offload'), default='auto' if planner else None,
                        help='recompute every layer, every other layer, none, or store checkpoint inputs on CPU')
    parser.add_argument('--activation-offload-mib', type=int, default=1024,
                        help='maximum live pinned checkpoint input payload per process (default 1024 MiB)')
    parser.add_argument('--h2d-prefetch', choices=(('auto',) if planner else ()) + ('on', 'off'),
                        default='auto' if planner else 'off', help='stage one CUDA microbatch ahead on a copy stream')


def check(parser, args):
    if getattr(args, 'activation_offload_mib', 1) < 1:
        parser.error('--activation-offload-mib must be positive')
    mode = getattr(args, 'activation_checkpointing', None)
    h2d = getattr(args, 'h2d_prefetch', 'off')
    if getattr(args, 'device', 'cuda') != 'cuda' and (mode == 'offload' or h2d == 'on'):
        parser.error('Activation offload and H2D prefetch require CUDA')
    if getattr(args, 'device', None) == 'tpu' and mode not in (None, 'full'):
        parser.error('TPU requires full activation checkpointing')
    if h2d == 'on' and (getattr(args, 'parallelism', None) == 'mp-pipeline' or getattr(args, 'mp_pipeline', False)):
        parser.error('MP pipeline manages its own input streams')


def flags(args):
    mode = getattr(args, 'activation_checkpointing', None)
    if mode in ('alternate', 'off', 'offload'):
        yield from ('--activation-checkpointing', mode)
    if mode == 'offload':
        yield from ('--activation-offload-mib', str(args.activation_offload_mib))
    if getattr(args, 'h2d_prefetch', None) == 'on':
        yield from ('--h2d-prefetch', 'on')


class Offload:
    """Store only positional decoder checkpoint inputs, never parameters or CE."""
    def __init__(self, limit):
        self.limit = limit
        self.live = 0
        self.peak = 0

    def wrap(self, checkpoint):
        import torch

        def run(function, hidden, *args, **kwargs):
            size = hidden.numel() * hidden.element_size()
            if not hidden.is_cuda or self.live + size > self.limit:
                return checkpoint(function, hidden, *args, **kwargs)

            hidden_id = id(hidden)

            def pack(tensor):
                if id(tensor) != hidden_id:
                    return tensor.detach()
                host = torch.empty_like(tensor, device='cpu', pin_memory=True)
                host.copy_(tensor.detach(), non_blocking=True)
                ready = torch.cuda.current_stream(tensor.device).record_event()
                self.live += size
                self.peak = max(self.peak, self.live)
                return Stored(self, host, tensor.device, ready, size)

            def unpack(value):
                if isinstance(value, Stored):
                    torch.cuda.current_stream(value.device).wait_event(value.ready)
                    return value.host.to(value.device, non_blocking=True)
                return value

            # The non-reentrant checkpoint installs its own inner hooks during
            # the layer body. Only the boundary save goes through this context.
            with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                return checkpoint(function, hidden, *args, **kwargs)
        return run


@dataclass
class Stored:
    budget: Offload
    host: object
    device: object
    ready: object
    size: int

    def __del__(self):
        self.budget.live -= self.size


def configure(model, args, hardware):
    mode = getattr(args, 'activation_checkpointing', None) or 'full'
    hardware['activation_checkpointing'] = mode
    if mode != 'full':
        if mode == 'offload':
            pool = model._kai_offload = Offload(args.activation_offload_mib << 20)
        for i, layer in enumerate(model.model.layers):
            if mode == 'offload':
                layer._gradient_checkpointing_func = pool.wrap(layer._gradient_checkpointing_func)
            elif mode == 'off' or (mode == 'alternate' and i % 2):
                layer.gradient_checkpointing = False
    if getattr(args, 'h2d_prefetch', 'off') == 'on':
        import torch
        if getattr(args, 'mp_pipeline', False):
            raise ValueError('MP pipeline manages its own input streams')
        model._kai_copy_stream = torch.cuda.Stream(device=torch.cuda.current_device())
        hardware['h2d_prefetch'] = True


@dataclass
class Prepared:
    inputs: dict
    labels: object
    lengths: tuple | None
    packed: bool


def collate(batch, pad, device, selective_logits=True):
    from .engine.examples import collate as padded
    from .variable import VariableLengthBatch, packed_collate

    if isinstance(batch, VariableLengthBatch):
        inputs, labels = packed_collate(batch, pad, device)
        return Prepared(inputs, labels, None, True)
    inputs, labels = padded(batch, pad, device, selective_logits=selective_logits)
    lengths = tuple(len(row.target) for row in batch) if selective_logits else None
    return Prepared(inputs, labels, lengths, False)


def prefetch(model, batches, pad):
    """Copy on a dedicated stream. Preserve None and [] distributed tails."""
    import torch

    stream = model._kai_copy_stream
    compute = torch.cuda.current_stream(stream.device)

    def stage(rows):
        if not rows:
            return rows, None
        batch = collate(rows, pad, torch.device('cpu'))
        with torch.cuda.stream(stream):
            def upload(x):
                if torch.is_tensor(x):
                    return x.pin_memory().to(stream.device, non_blocking=True)
                return x
            batch.inputs = {k: upload(v) for k, v in batch.inputs.items()}
            batch.labels = upload(batch.labels)
            return batch, stream.record_event()

    source = iter(batches)
    pending = None
    for rows in source:
        ready = stage(rows)
        if pending is not None:
            yield consume(pending, compute)
        pending = ready
    if pending is not None:
        yield consume(pending, compute)


def consume(pending, compute):
    import torch
    batch, event = pending
    if event is not None:
        compute.wait_event(event)
        for value in (*batch.inputs.values(), batch.labels):
            if torch.is_tensor(value):
                value.record_stream(compute)
    return batch
