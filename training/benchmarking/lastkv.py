"""Worker-side LastKV gradient and evaluation-cache observations."""
import math


def cache_bytes(cache):
    """Count actual live KV storage once, excluding unrelated recurrent state."""
    if hasattr(cache, 'kv_tensors'):
        tensors = cache.kv_tensors()
    else:
        tensors = (x for layer in cache.layers if hasattr(layer, 'keys') for x in (layer.keys, layer.values))
    allocated = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        allocated[tensor.device, storage.data_ptr()] = storage.nbytes()
    if not allocated:
        raise ValueError('No Full Attention cache tensors were found')
    return sum(allocated.values())


def measure_cache(model, device, length):
    import torch
    from .. import full

    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad(), full.precision(model):
        ids = torch.arange(length, device=device)[None] % model.config.vocab_size
        out = model.model(input_ids=ids, use_cache=True)
        if out.cache.get_seq_length() != length:
            raise ValueError('The evaluation cache did not retain the requested context')
        return dict(tokens=length, kv_bytes=cache_bytes(out.cache))


class HistoryGradients:
    """Tap outgoing edges, excluding any loss already computed inside the first chunk."""

    def __init__(self, model):
        self.norms = {}
        self.handles = []
        self.expected = set()
        layers = model.model.layers
        self._watch(layers[-1], ('key', 'value'))
        first = next((layer for layer in layers if layer.block_type == 'linear_attention'), None)
        if first is not None:
            self._watch(first, ('conv_tail', 'recurrent_state'))

    def _watch(self, layer, names):
        def observe(_, args, output):
            handle.remove()
            if not isinstance(output, tuple) or len(output) != 3:
                raise ValueError('LastKV did not produce a cross-chunk state')
            edges = []
            for name, tensor in zip(names, output[1:], strict=True):
                # Only the next chunk uses this view. A same-chunk loss on the
                # original tensor cannot inadvertently satisfy the check.
                edge = tensor.view_as(tensor)
                if not edge.requires_grad:
                    raise ValueError(f'LastKV detached {name} at the first boundary')
                self.expected.add(name)
                edge.register_hook(lambda grad, key=name: self._collect(key, grad))
                edges.append(edge)
            return output[0], *edges

        handle = layer.register_forward_hook(observe)
        self.handles.append(handle)

    def _collect(self, name, grad):
        import torch

        self.norms[name] = torch.linalg.vector_norm(grad.detach(), dtype=torch.float32)

    def finish(self):
        for handle in self.handles:
            handle.remove()
        values = {k: v.item() for k, v in self.norms.items()}
        missing = self.expected - {k for k, v in values.items() if math.isfinite(v) and v > 0}
        if missing or not self.expected:
            raise ValueError('Missing LastKV history gradient through ' + ', '.join(sorted(missing)))
        return values


def gate_gradients(model):
    """Run once after the warmup backward, outside all timed updates."""
    import torch

    gates = [p for name, p in model.named_parameters() if name.endswith('.kai_lastkv_gate')]
    if not gates or any(p.grad is None for p in gates):
        raise ValueError('LastKV blending gates are missing or disconnected')
    # Serial MP can place blending layers on several GPUs. Transfer one
    # short vector per device outside of timed updates.
    per_device = {}
    for g in gates:
        per_device.setdefault(g.grad.device, []).append(g.grad.detach().float().norm())
    norms = torch.cat([torch.stack(values).cpu() for values in per_device.values()])
    if not bool((torch.isfinite(norms) & (norms > 0)).all()):
        raise ValueError('LastKV needs finite, nonzero blending gradients on every gated layer')
    return dict(gated_layers=len(gates), gate_grad_norm=norms.norm().item())
