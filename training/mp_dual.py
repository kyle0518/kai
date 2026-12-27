"""Explicit pipeline stages for Loop and N-way dense decoders.

A single compute stream per device orders parameter gradient writes. Copies
use per-link streams. The tied embedding, last norm and CE live on stage 0.
"""
from collections import deque
from dataclasses import dataclass
from .mp_pipeline import projection_loss
from .mp_layout import intervals

VERSION = 'dualloop-two-slot-stage-v1'
MULTI_VERSION = 'multi-stage-tied-head-v1'


@dataclass
class Forward:
    outputs: list
    inputs: list
    head_inputs: tuple
    to_head: object


def schedule_stages(groups, forward, head_backward, decoder_backward, front_backward, window=2):
    """Keep a bounded set of flights. Drain each stage in microbatch order."""
    remaining = iter(groups)
    live = deque()
    for _ in range(window):
        if (group := next(remaining, None)) is not None:
            live.append(forward(group))
    while live:
        for flight in live:
            head_backward(flight)
            decoder_backward(flight)
        for _ in range(len(live)):
            flight = live.popleft()
            front_backward(flight)
            if (group := next(remaining, None)) is not None:
                live.append(forward(group))


def collate(rows, pad, device):
    from . import train

    inputs, labels = train.collate(rows, pad, device)
    mask = inputs['attention_mask'] if len({x.length for x in rows}) > 1 else None
    return inputs['input_ids'], mask, inputs['logits_to_keep'], labels


def backward_stages(torch, runtime, cut, model, groups, pad, count, scaler):
    """Same globally normalized loss and one optimizer step as serial MP."""
    from . import full

    backbone = model.model
    from kai_model.forward import LayerVisits

    ranges = intervals(len(backbone.layers), (cut,) if isinstance(cut, int) else cut)
    last = len(ranges) - 1
    total = 0.

    def stage(x, i, state):
        start, end = ranges[i]
        if hasattr(backbone, 'pipeline_stage'):
            return backbone.pipeline_stage(x, start, end, state)
        return LayerVisits(backbone, state, {}, None, x)(x, start, end, None)

    def forward(rows):
        outputs, inputs = [], []
        with runtime.compute_on(0), full.precision(model):
            ids, mask, positions, labels = runtime.inputs(rows, pad)
            x, rotary, masks, text_pos = backbone.prepare_decoder(ids, mask)
            x = stage(x, 0, (rotary, masks, text_pos))
            outputs.append(x)
            message = runtime.send(0, 1, (x, *rotary, mask, text_pos))
        for i in range(1, last + 1):
            with runtime.compute_on(i), full.precision(model):
                x, cos, sin, mask, ids = runtime.receive(i, message)
                inputs.append(x.requires_grad_())
                # Send compact padding only. Build causal masks locally.
                x = stage(x, i, ((cos, sin), backbone.decoder_masks(x, mask, ids), ids))
                outputs.append(x)
                if i != last:
                    message = runtime.send(i, i + 1, (x, cos, sin, mask, ids))
                else:
                    message = runtime.send(i, 0, (x,))
        return Forward(outputs, inputs, (positions, labels, tuple(len(r.target) for r in rows)), message)

    def head_backward(flight):
        nonlocal total
        with runtime.compute_on(0):
            (tail,) = runtime.receive(0, flight.to_head)
            tail.requires_grad_()
            with full.precision(model):
                hidden = backbone.norm(tail)
            positions, labels, lengths = flight.head_inputs
            ce = projection_loss(model, (hidden, positions, labels), lengths) / count
            scaler.scale(ce).backward()
            total = total + ce.detach()
            flight.head_inputs = ()
            flight.to_head = runtime.send(0, last, (tail.grad,))

    def decoder_backward(flight):
        for i in range(last, 0, -1):
            with runtime.compute_on(i):
                (dy,) = runtime.receive(i, flight.to_head)
                torch.autograd.backward(flight.outputs.pop(), dy)
                grad = flight.inputs.pop().grad
                if grad is None:
                    raise RuntimeError('MP pipeline disconnected a stage input')
                flight.to_head = runtime.send(i, i - 1, (grad,))

    def front_backward(flight):
        with runtime.compute_on(0):
            (grad,) = runtime.receive(0, flight.to_head)
            torch.autograd.backward(flight.outputs.pop(), grad)
            flight.to_head = None

    window = getattr(runtime, 'window', len(ranges))
    schedule_stages(groups, forward, head_backward, decoder_backward, front_backward, window)
    return total


class Pipeline:
    def __init__(self, torch, cut, window=2):
        self.torch = torch
        self.cut = cut
        self.window = window
        size = 2 if isinstance(cut, int) else len(cut) + 1
        self.devices = tuple(torch.device('cuda', i) for i in range(size))
        self.compute = tuple(torch.cuda.Stream(device=d) for d in self.devices)
        self.input_stream = torch.cuda.Stream(device=self.devices[0])
        # Allocate O(N) streams on the ring, never an N x N matrix.
        edges = {(i, (i + direction) % size) for i in range(size) for direction in (-1, 1)}
        self.transfer = {(i, j): (torch.cuda.Stream(device=self.devices[i]), torch.cuda.Stream(device=self.devices[j]))
                         for i, j in edges}

    def compute_on(self, device):
        return self.torch.cuda.stream(self.compute[device])

    def inputs(self, rows, pad):
        torch = self.torch
        batch = collate(rows, pad, torch.device('cpu'))
        with torch.cuda.stream(self.input_stream):
            result = tuple(t.pin_memory().to(self.devices[0], non_blocking=True)
                           if t is not None else None for t in batch)
            ready = self.input_stream.record_event()
        return self.receive(0, (ready, result))

    def send(self, source, dest, tensors):
        torch = self.torch
        left, right = self.transfer[source, dest]
        left.wait_stream(self.compute[source])
        with torch.cuda.stream(left), torch.cuda.stream(right):
            copies = tuple(t.detach().to(self.devices[dest], non_blocking=True)
                           if t is not None else None for t in tensors)
            for t in tensors:
                if t is not None:
                    t.record_stream(left)
            ready = right.record_event()
        return ready, copies

    def receive(self, device, message):
        ready, tensors = message
        self.compute[device].wait_event(ready)
        for t in tensors:
            if t is not None:
                t.record_stream(self.compute[device])
        return tensors

    def backward(self, model, groups, pad, count, scaler):
        caller = tuple(self.torch.cuda.current_stream(d) for d in self.devices)
        for compute, main in zip(self.compute, caller, strict=True):
            compute.wait_stream(main)
        try:
            total = backward_stages(self.torch, self, self.cut, model, groups, pad, count, scaler)
        finally:
            # Preserve the optimizer/clip/validation contract, including errors.
            for i, main in enumerate(caller):
                main.wait_stream(self.compute[i])
            for (source, dest), (left, right) in self.transfer.items():
                caller[source].wait_stream(left)
                caller[dest].wait_stream(right)
            caller[0].wait_stream(self.input_stream)
        if self.torch.is_tensor(total):
            total.record_stream(caller[0])
        return total
