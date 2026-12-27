"""Runtime-only activation storage policies and one-microbatch CUDA input lookahead."""
from dataclasses import dataclass


SELECTIVE = ('mixer', 'mlp')


def add_options(parser, *, planner=False):
    parser.add_argument('--activation-checkpointing', choices=(('auto',) if planner else ()) +
                        ('full', 'alternate', *SELECTIVE, 'off', 'offload'), default='auto' if planner else None,
                        help='recompute every layer, every other layer, only attention and Gated DeltaNet '
                             '(mixer), only MLPs (mlp), none, or store checkpoint inputs on CPU')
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
    if mode in ('alternate', *SELECTIVE, 'off', 'offload'):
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


def _selective_forward(self, *args, **kwargs):
    """Checkpoint the child body only. Leave module hooks outside replay."""
    import torch
    from torch.utils.checkpoint import checkpoint

    body = self._kai_plain_forward
    if not self.training or not torch.is_grad_enabled():
        return body(*args, **kwargs)
    if not args and 'hidden_states' in kwargs:
        # Checkpoint uses positional tensors to discover devices for RNG replay.
        args = (kwargs.pop('hidden_states'),)
    cache = kwargs.pop('cache', None)
    if cache is not None:
        from kai_model.lastkv import _LayerCache

        if not isinstance(cache, _LayerCache):
            raise ValueError('Selective recomputation requires cache-free training or LastKV')
        # LastKV normally constructs this adapter *inside* the full-layer
        # checkpoint. Give each mixer invocation its own immutable inputs and
        # publish the first result once, so backward cannot rewrite the seam.
        past = cache.previous, cache.history, cache.gate, cache.partial

        def body(*inputs, **options):
            local = _LayerCache(*past)
            result = self._kai_plain_forward(*inputs, cache=local, **options)
            return result, local.present

    if self._kai_loop_visit:
        from contextvars import copy_context
        from functools import partial

        # Loop LoRA's visit ContextVar is restored before backward reaches
        # this submodule. Each call needs the context of its own forward.
        body = partial(copy_context().run, body)
    result = checkpoint(body, *args, use_reentrant=False, **kwargs)
    if cache is not None:
        result, cache.present = result
    return result


def _selective(layers, mode):
    from types import MethodType

    modules = []
    for layer in layers:
        name = ('mlp' if mode == 'mlp' else
                'linear_attn' if getattr(layer, 'block_type', None) == 'linear_attention' else 'self_attn')
        target = getattr(layer, name, None)
        if target is None:
            raise ValueError(f'--activation-checkpointing {mode} requires {name} on every matching decoder layer')
        modules.append((layer, target))
    for layer, target in modules:
        layer.gradient_checkpointing = False
        if not hasattr(target, '_kai_plain_forward'):
            target._kai_loop_visit = hasattr(layer, 'kai_layer_key')
            target._kai_plain_forward = target.forward
            target.forward = MethodType(_selective_forward, target)


def configure(model, args, hardware):
    mode = getattr(args, 'activation_checkpointing', None) or 'full'
    hardware['activation_checkpointing'] = mode
    if mode in SELECTIVE:
        _selective(model.model.layers, mode)
    elif mode != 'full':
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
    supervised: object = None


def collate(batch, pad, device, selective_logits=True):
    from .engine.examples import collate as padded
    from .variable import VariableLengthBatch, packed_collate

    if isinstance(batch, VariableLengthBatch):
        inputs, labels = packed_collate(batch, pad, device)
        if not selective_logits:
            return Prepared(inputs, labels, None, True)
        # packed_collate validated that each example has one nonempty target
        # suffix. Keep the original physical labels for validation and MTP.
        lengths = tuple(s.num_tokens - s.loss_mask.index(True) for s in batch.samples)
        supervised = None
        if sum(lengths) != batch.num_tokens:
            import torch

            # Resolve the exact gather shape before H2D. Never discover it
            # with a CUDA mask scan in the training stream.
            indices = [i for end, n in zip(batch.cu_seqlens[1:], lengths, strict=True)
                       for i in range(end - n, end)]
            supervised = torch.tensor(indices, dtype=torch.long, device=device)
        return Prepared(inputs, labels, lengths, True, supervised)
    inputs, labels = padded(batch, pad, device, selective_logits=selective_logits)
    lengths = tuple(len(row.target) for row in batch) if selective_logits else None
    return Prepared(inputs, labels, lengths, False)


def packed_selection(prepared):
    """Global logit positions, compact targets and their per-sample counts."""
    if not prepared.packed or prepared.lengths is None:
        raise ValueError('Expected a packed batch prepared for selective logits')
    positions = prepared.supervised
    if positions is None:
        # CPT already scores every physical row. Reuse both tensors directly.
        return prepared.inputs['logits_to_keep'], prepared.labels, prepared.lengths
    return positions, prepared.labels.index_select(0, positions), prepared.lengths


def packed_mtp(positions, labels, lengths, depth):
    """Shift within each compact target suffix while keeping physical decoder anchors."""
    import torch

    anchors, targets = [], []
    for hop in range(1, depth + 1):
        offset = 0
        left, right = [], []
        for length in lengths:
            end = offset + length
            if length > hop:
                left.append(positions[offset:end - hop])
                right.append(labels[offset + hop:end])
            offset = end
        # Empty horizons retain their autograd edge through the empty selection.
        anchors.append(torch.cat(left) if left else positions[:0])
        targets.append(torch.cat(right) if right else labels[:0])
    return tuple(anchors), tuple(targets)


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
            batch.supervised = upload(batch.supervised)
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
        for value in (*batch.inputs.values(), batch.labels, batch.supervised):
            if torch.is_tensor(value):
                value.record_stream(compute)
    return batch
