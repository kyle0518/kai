"""Inspect installed policies, warmup gradients and OOM evidence outside training timings."""


def audit_worker(payload, model, hw):
    """Check actual paths on every participating rank, outside the timed region."""
    requested = payload.get('architecture_config') or {}
    decoder = getattr(model, 'model', None)
    if requested.get('lastkv_chunk_size') != getattr(decoder, 'kai_lastkv_chunk_size', None):
        raise RuntimeError('Combined trial did not install the selected LastKV architecture')
    if requested.get('architecture') == 'dualloop':
        installed = getattr(model, '_kai_architecture', {})
        # JSON converts the saved interval to a list. The model resolves it to
        # canonical layer indices before construction.
        if (tuple(installed.get('layers', ())) != tuple(requested['layers'])
                or any(installed.get(k) != v for k, v in requested.items() if k != 'layers')):
            raise RuntimeError('Trial backbone differs from the requested Loop architecture')
    groups = getattr(getattr(decoder, 'kai_ple', None), 'settings', {}).get('groups')
    if tuple(groups or ()) != tuple(payload.get('ple_groups') or ()):
        raise RuntimeError('Trial PLE groups differ from the requested model')
    if (payload.get('mtp_depth') != getattr(model, '_kai_mtp_depth', None)
            or payload.get('mtp_weight') != getattr(model, '_kai_mtp_weight', None)):
        raise RuntimeError('Trial MTP head differs from the requested model')
    if getattr(model, '_kai_linear_ce', None) != payload['linear_ce']:
        raise RuntimeError('Combined trial did not install the requested CE policy')
    from ..activations import policy_key, offload_enabled
    activation = policy_key(payload['activation_checkpointing'], payload.get('activation_offload'))
    if hw.get('activation_checkpointing') != activation:
        raise RuntimeError('Combined trial did not apply the requested activation policy')
    if offload_enabled(activation) != hasattr(model, '_kai_offload'):
        raise RuntimeError('Combined trial did not apply the requested activation offload')
    if (payload['h2d_prefetch'] == 'on') != hasattr(model, '_kai_copy_stream'):
        raise RuntimeError('Combined trial H2D prefetch differs from the requested recipe')
    if bool(payload.get('mp_pipeline')) != bool(getattr(model, '_kai_mp_pipeline', None)):
        raise RuntimeError('Combined trial MP pipeline differs from the requested recipe')
    if payload.get('fsdp_policy') and payload['fsdp_policy'] != hw.get('fsdp_policy'):
        raise RuntimeError('Combined trial FSDP communication policy differs from the request')
    if (hw.get('compile') or {}).get('mode', 'off') != payload['compile_mode']:
        raise RuntimeError('Combined trial compilation differs from the requested scope')


def sample_gradients(model, *, allow_empty=False):
    """Sample post-clipping gradients on warmup only. Report full pre-clip norm separately."""
    import torch

    pieces = {}
    for param in model.parameters():
        if param.grad is None or not param.numel():
            continue
        grad = param.grad.detach()
        if hasattr(grad, 'to_local'):
            grad = grad.to_local()
        if grad.numel():
            stride = max(1, grad.numel() // 16)
            if grad.is_contiguous():
                sample = grad.view(-1)[::stride][:16].float()
            else:
                # Flattening a non-contiguous training gradient can allocate
                # a full extra matrix just to collect sixteen values.
                flat_indices = torch.arange(0, min(grad.numel(), stride * 16), stride, device=grad.device)
                indices = []
                for length in reversed(grad.shape):
                    indices.append(flat_indices.remainder(length))
                    flat_indices = flat_indices.div(length, rounding_mode='floor')
                sample = grad[tuple(reversed(indices))].float()
            pieces.setdefault(sample.device, []).append(sample)
    if not pieces and allow_empty:
        return []
    if not pieces:
        raise RuntimeError('Missing gradients after the verification update')
    # Layer-split trials span devices. Copy once per device, outside timing.
    return torch.cat([torch.cat(parts).cpu() for parts in pieces.values()]).tolist()


def collect_gradients(local, group, device):
    """Concatenate small per-shard samples in rank order, including uneven shards."""
    import torch
    import torch.distributed as dist

    lengths = group.numbers(len(local), device)
    width = max(lengths)
    if not width:
        raise RuntimeError('Missing gradients after the FSDP2 verification update')
    piece = torch.zeros(width, device=device, dtype=torch.float32)
    piece[:len(local)] = torch.as_tensor(local, device=device, dtype=piece.dtype)
    output = torch.empty(group.size * width, device=device, dtype=piece.dtype)
    dist.all_gather_into_tensor(output, piece)
    parts = output.view(group.size, width).cpu()
    return [value for part, n in zip(parts, lengths, strict=True) for value in part[:n].tolist()]


def oom_note(config, checks, update, depth):
    """Report only pre-collected values. Never issue collectives after an OOM."""
    def gib(field):
        return ', '.join(f'{x / 2**30:.2f}' for x in checks[field])

    matrix = config.hidden_size * config.vocab_size * 4 / 2**20
    return (f"Timed update {update} | MTP depth {depth or 'off'} | "
            f"warmup peak [{gib('startup_peak_bytes')}] GiB | "
            f"after warmup including gradients [{gib('post_warmup_allocated_bytes')}] GiB | "
            f"one FP32 vocabulary matrix {matrix:.2f} MiB")
