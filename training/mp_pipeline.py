"""Pipeline dispatch and bounded two-flight, full-graph trainer.

A microbatch's decoder crosses the devices and returns to cuda:0. The two
slots share one compute stream per device, including the tied projection on
cuda:0. The lookahead and globally normalized backward order stay unchanged.
"""
from collections import deque
from contextlib import ExitStack, contextmanager

GIB = 2**30
VERSION = 'two-slot-decoder-shared-head-v1'


def add_option(parser, argparse):
    parser.add_argument('--mp-pipeline', action=argparse.BooleanOptionalAction, default=None,
                        help=argparse.SUPPRESS)


def compatible(args):
    return (args.device == 'cuda' and args.split_model and args.method == 'full'
            and args.stage in ('cpt', 'sft') and not getattr(args, 'mtp', False))


def serial_resume(previous, current, matches):
    """Use the same reviewed legacy fingerprint mapping as other resume paths."""
    from .data_cache_compat import before_mp_pipeline
    legacy = before_mp_pipeline(current)
    return legacy is not None and not previous.get('mp_pipeline') and matches(previous, legacy)


def configure(model, args, hardware):
    from .plan_memory import Shape, estimate
    import torch

    if not compatible(args):
        return
    requested = getattr(args, 'mp_pipeline', None)
    if requested is None and getattr(args, 'resume', None):
        state = torch.load(args.resume, map_location='cpu', weights_only=True, mmap=True)
        requested = bool(state.get('signature', {}).get('mp_pipeline'))
        del state
    cards = hardware['partitions']
    cuts = tuple(part['end_layer'] for part in cards[:-1])
    cut = cuts[0] if len(cards) == 2 else cuts
    standard = [tuple(part[key] for key in ('parameters_gradients_state_bytes', 'largest_update_bytes'))
                for part in cards]
    if getattr(args, 'gradient_accumulation', 2) < 2:
        if requested:
            raise ValueError('--mp-pipeline needs at least two microbatches; use --gradient-accumulation 2 or more.')
        hardware['mp_pipeline'] = 'off (one microbatch per update)'
        return
    if requested is False:
        hardware['mp_pipeline'] = 'off'
        return
    lastkv = hasattr(model.model, 'kai_lastkv_chunk_size')
    window = 2 if lastkv else min(len(cards), getattr(args, 'gradient_accumulation', 2))
    peaks = estimate(Shape.from_model(model, model.config), standard, mode='split', cut=cut,
                     batch_size=args.batch_size, max_length=args.max_length,
                     mixed_precision=hardware['mixed_precision'], mp_pipeline=True, pipeline_window=window,
                     activation_checkpointing=hardware.get('activation_checkpointing', 'full'),
                     tiled_fused=args.stage == 'cpt',
                     gradient_accumulation=getattr(args, 'gradient_accumulation', 2),
                     linear_ce=getattr(model, '_kai_linear_ce', None))
    too_tight = [(i, p.required, part['free_bytes']) for i, (p, part) in enumerate(zip(peaks, cards, strict=True))
                 if p.required > part['free_bytes']]
    if too_tight:
        if requested:
            i, need, free = too_tight[0]
            raise RuntimeError(f'MP pipeline needs an estimated {need/GIB:.2f} GiB on cuda:{i}; '
                               f'{free/GIB:.2f} GiB was free. Use --no-mp-pipeline or run plan again.')
        hardware['mp_pipeline'] = 'off (insufficient headroom)'
        return
    if lastkv:
        # A chunk's last stage feeds the next chunk's first stage. Keep the
        # entire decoder graph in one slot instead of detaching stage outputs.
        pipeline, version = Pipeline(torch, len(cards)), 'lastkv-two-slot-v1'
    elif len(cards) > 2:
        from . import mp_dual

        pipeline, version = mp_dual.Pipeline(torch, cuts, window), mp_dual.MULTI_VERSION
    elif getattr(model, '_kai_architecture', {}).get('architecture') == 'dualloop':
        from . import mp_dual

        pipeline, version = mp_dual.Pipeline(torch, cut), mp_dual.VERSION
    else:
        pipeline, version = Pipeline(torch), VERSION
    model._kai_mp_pipeline = pipeline
    hardware['mp_pipeline'] = version
    hardware['pipeline_window'] = window


def decoder_batch(model, rows, pad, device):
    """Match Qwen CausalLM.forward before its supervised logits gather."""
    from . import full, train

    inputs, labels = train.collate(rows, pad, device)
    positions = inputs.pop('logits_to_keep')
    # An all-ones mask is equivalent to no padding. Avoid a device-to-host
    # decision in the attention mask helpers for equal-length CPT batches.
    if len({x.length for x in rows}) == 1:
        inputs['attention_mask'] = None
    with full.precision(model):
        h = model.model(**inputs).last_hidden_state
    return h, positions, labels


def projection_loss(model, decoded, lengths=None):
    from . import full, train

    h, positions, labels = decoded
    with full.precision(model):
        from kai_model.hf_compat import slice_logits
        selected = slice_logits(h, positions)
        policy = getattr(model, '_kai_linear_ce', None)
        if policy is not None:
            from kai_model.projection import linear_ce
            return linear_ce(model.lm_head, selected, labels, policy, lengths)
        logits = model.lm_head(selected)
        return train.cross_entropy_sum(logits, labels)


def schedule(groups, stage, finish):
    """Use at most one lookahead microbatch, preserving backward/CE order."""
    remaining = iter(groups)
    queued = deque()
    for slot in range(2):
        if (group := next(remaining, None)) is not None:
            queued.append((slot, stage(slot, group)))
    while queued:
        slot, hidden = queued.popleft()
        finish(slot, hidden)
        del hidden
        if (group := next(remaining, None)) is not None:
            queued.append((slot, stage(slot, group)))


class Pipeline:
    def __init__(self, torch, count=2):
        self.torch = torch
        self.devices = tuple(torch.device(f'cuda:{i}') for i in range(count))
        # A parameter's AccumulateGrad is shared while multiple forward graphs
        # are live. A different stream for each slot (or for the tied head)
        # makes that node consume gradients from another stream. Waiting on
        # events cannot change the node's stream identity. Keep all uses of
        # a parameter on one owning stream for the lifetime of the pipeline.
        self.compute = tuple(torch.cuda.Stream(device=d) for d in self.devices)

    @contextmanager
    def compute_context(self):
        with ExitStack() as stack:
            for stream in self.compute:
                stack.enter_context(self.torch.cuda.stream(stream))
            stack.enter_context(self.torch.cuda.device(self.devices[0]))
            yield

    def backward(self, model, groups, pad, count, scaler):
        torch = self.torch
        caller = tuple(torch.cuda.current_stream(d) for d in self.devices)
        for stream, main in zip(self.compute, caller, strict=True):
            stream.wait_stream(main)
        total = 0.

        def launch(_slot, rows):
            with self.compute_context():
                decoded = decoder_batch(model, rows, pad, self.devices[0])
            return decoded, tuple(len(row.target) for row in rows)

        def finish(_slot, flight):
            nonlocal total
            decoded, lengths = flight
            # Forward, tied head and backward have the same current stream on
            # every participating device. Autograd and cross-device copies
            # order their respective dependencies. No shared parameter writes
            # occur on a second compute stream, even for the next live graph.
            with self.compute_context():
                ce = projection_loss(model, decoded, lengths) / count
                scaler.scale(ce).backward()
                total = total + ce.detach()

        try:
            schedule(groups, launch, finish)
        finally:
            # Clip/step/validation run on caller streams. Join each device's
            # actual compute stream even when a microbatch fails.
            for main, stream in zip(caller, self.compute, strict=True):
                main.wait_stream(stream)
        if torch.is_tensor(total):
            total.record_stream(caller[0])
        return total
