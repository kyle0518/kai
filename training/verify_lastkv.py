"""Matched training cost of two architectures. Their loss functions have different inputs."""
import math
from time import perf_counter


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
    from . import full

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


def record(row):
    gradients = row.pop('gradients', [])
    if (not gradients or not all(map(math.isfinite, gradients))
            or not math.isfinite(row['first_loss']) or not math.isfinite(row['first_grad_norm'])
            or row['first_grad_norm'] <= 0):
        return 'Missing, zero or non-finite warmup gradients or non-finite loss'
    gate = ''
    if row['name'] == 'lastkv':
        norm = row.get('gate_grad_norm', 0)
        if not row.get('gated_layers') or not math.isfinite(norm) or norm <= 0:
            return 'No measured LastKV blending gradient'
        gate = f" | gate grad norm {norm:.3g} ({row['gated_layers']} layers)"
        norms = row.get('history_grad_norms', {})
        if not {'key', 'value'} <= norms.keys() or not all(math.isfinite(v) and v > 0 for v in norms.values()):
            return 'Missing or non-finite cross-chunk gradients'
        print('  First boundary gradients | ' + ' | '.join(f'{k} {v:.3g}' for k, v in sorted(norms.items())))

    def gib(field):
        peak = max(row.get(field, ()), default=0)
        return f'{peak / 2**30:.2f} GiB' if peak else 'n/a'

    print(f"  {row['name']} | {row['tokens_per_second']:.1f} supervised tok/s | "
          f"training peak {gib('measured_peak_bytes')} | startup peak {gib('startup_peak_bytes')} | "
          f"first loss {row['first_loss']:.5f} | grad norm {row['first_grad_norm']:.3g}{gate}", flush=True)
    if cache := row.get('eval_cache'):
        print(f"  Eval Full Attention KV | {cache['tokens']:,} tokens | {cache['kv_bytes']:,} bytes")
    elif error := row.get('eval_cache_error'):
        print('  Eval cache unavailable | ' + error)


def finish(report, results, failures, started, gdn_mode):
    from .planning.timing import compare_speed

    control_name = report.get('lastkv_control', 'dense')
    control, candidate = results.get(control_name), results.get('lastkv')
    reason = None
    if not control or not candidate:
        reason = 'incomplete pair'
    elif set(control.get('gdn_dispatch', ())) != set(candidate.get('gdn_dispatch', ())):
        reason = 'different GDN backends'
    elif any(control[k] != candidate[k] for k in ('effective_tokens', 'supervised_tokens', 'policy', 'cuda_indices')):
        reason = 'different workload or CE'
    elif report['cuda_indices'] and not all(r['measured_peak_bytes'] for r in (control, candidate)):
        reason = 'missing training peak'
    if reason:
        print(f'No LastKV cost comparison | {reason}')
        report['inconclusive'] = reason
    else:
        timing = report['cost_comparison'] = compare_speed(control, candidate)
        saving = timing['peak_saving']
        memory = f'{saving:+.1%}' if saving is not None else 'n/a'
        print(f"LastKV vs {control_name} | speed {timing['speed_delta']:+.1%} ({timing['verdict']}) | "
              f"training peak saved {memory} | {candidate['supervised_tokens']:,} supervised tokens/update")
        base_kv, new_kv = control.get('eval_cache'), candidate.get('eval_cache')
        if base_kv and new_kv and base_kv['tokens'] == new_kv['tokens']:
            saving = report['eval_kv_saving'] = 1 - new_kv['kv_bytes'] / base_kv['kv_bytes']
            print(f"Eval Full Attention KV saved {saving:+.1%} at {base_kv['tokens']:,} tokens "
                  "(chunk boundary, excludes GDN, model weights and training activations)")
    report.update(ok=not failures and not reason, failed=failures, gdn_kernels=gdn_mode,
                  elapsed_seconds=perf_counter() - started)
    print(f"Elapsed {report['elapsed_seconds']:.1f}s | cost only. Compare trained checkpoints on held-out long text "
          "to assess quality.")
    return report
