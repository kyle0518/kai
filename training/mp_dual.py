"""DualLoop's split pipeline: independently schedule prefix, suffix and tied head.

Each core and its two-pass gate stay on one CUDA device. Only the normal split
activations and gradients cross the link; the Dense pipeline is
unchanged. The two-flight window never retains a second vocabulary loss graph.
"""
from collections import deque
from dataclasses import dataclass
from .mp_pipeline import projection_loss

VERSION = 'dualloop-two-slot-stage-v1'

@dataclass
class Forward:
    output: object
    head_inputs: tuple
    middle_input: object = None
    middle_output: object = None
    to_head: object = None
    to_middle_grad: object = None
    to_front_grad: object = None


def schedule_stages(groups, forward, head_backward, middle_backward, front_backward):
    """GPU0: front + tied head; GPU1: middle. At most two live graphs per stage.

    After scheduling the first head/backward, issue the next head before
    waiting for the first front-backward. Refill a slot after scheduling its
    front-backward rather than draining the entire window before issuing work.
    CUDA events carry producer dependencies; each GPU's own compute stream
    serializes writes to its parameter gradients.
    """
    remaining = iter(groups)
    live = deque()
    for _ in range(2):
        if (group := next(remaining, None)) is not None:
            live.append(forward(group))
    while live:
        for flight in live:
            head_backward(flight)
            middle_backward(flight)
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
    end = len(backbone.layers)
    total = 0.

    def forward(rows):
        with torch.profiler.record_function('KAI Loop MP: prefix F'), runtime.compute_on(0), full.precision(model):
            ids, mask, positions, labels = runtime.inputs(rows, pad)
            x, rotary, masks, text_pos = backbone.prepare_decoder(ids, mask)
            state = rotary, masks, text_pos
            x = backbone.pipeline_stage(x, 0, cut, state)
            # Transfer only the compact batch padding mask, never a dense
            # [B, 1, L, L] causal mask. Build each device's masks locally.
            left = runtime.send(0, 1, (x, *rotary, mask, text_pos))
            flight = Forward(x, (positions, labels, tuple(len(row.target) for row in rows)))
        with torch.profiler.record_function('KAI Loop MP: suffix F'), runtime.compute_on(1), full.precision(model):
            x, cos, sin, mask, ids = runtime.receive(1, left)
            flight.middle_input = x.requires_grad_()
            state = (cos, sin), backbone.decoder_masks(x, mask, ids), ids
            flight.middle_output = backbone.pipeline_stage(x, cut, end, state)
            flight.to_head = runtime.send(1, 0, (flight.middle_output,))
        return flight

    def head_backward(flight):
        nonlocal total
        with torch.profiler.record_function('KAI Loop MP: tied head F+B'), runtime.compute_on(0):
            (tail,) = runtime.receive(0, flight.to_head)
            flight.to_head = None
            tail.requires_grad_()
            with full.precision(model):
                hidden = backbone.norm(tail)
            positions, labels, lengths = flight.head_inputs
            ce = projection_loss(model, (hidden, positions, labels), lengths) / count
            scaler.scale(ce).backward()
            total = total + ce.detach()
            flight.to_middle_grad = runtime.send(0, 1, (tail.grad,))

    def middle_backward(flight):
        with torch.profiler.record_function('KAI Loop MP: suffix B'), runtime.compute_on(1):
            (dy,) = runtime.receive(1, flight.to_middle_grad)
            torch.autograd.backward(flight.middle_output, dy)
            grad = flight.middle_input.grad
            if grad is None:
                raise RuntimeError('MP pipeline disconnected a CUDA stage input')
            flight.middle_output = flight.middle_input = flight.to_middle_grad = None
            flight.to_front_grad = runtime.send(1, 0, (grad,))

    def front_backward(flight):
        with torch.profiler.record_function('KAI Loop MP: prefix B'), runtime.compute_on(0):
            (grad,) = runtime.receive(0, flight.to_front_grad)
            torch.autograd.backward(flight.output, grad)
            flight.output = flight.to_front_grad = None
            flight.head_inputs = ()

    schedule_stages(groups, forward, head_backward, middle_backward, front_backward)
    return total


class Pipeline:
    def __init__(self, torch, cut):
        self.torch = torch
        self.cut = cut
        self.devices = (torch.device('cuda:0'), torch.device('cuda:1'))
        self.compute = tuple(torch.cuda.Stream(device=d) for d in self.devices)
        self.input_stream = torch.cuda.Stream(device=self.devices[0])
        # One source/destination stream per direction. torch.to() puts events
        # on both current streams; keep those events off the compute streams.
        self.transfer = tuple(tuple(torch.cuda.Stream(device=d) for d in self.devices) for _ in range(2))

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
        left, right = self.transfer[source][source], self.transfer[source][dest]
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
                for direction in self.transfer:
                    main.wait_stream(direction[i])
            caller[0].wait_stream(self.input_stream)
        if self.torch.is_tensor(total):
            total.record_stream(caller[0])
        return total
