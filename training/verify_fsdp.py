"""FSDP2-only verification helpers. Never gather parameters for gradient checks."""


def setup(args, torch, count, revision, model):
    from . import precision
    from .plan_memory import fsdp_state

    world = args.nproc or 2
    if world > count or world < 2:
        raise ValueError('FSDP2 verification requires at least two visible CUDA GPUs')
    if args.mixed_precision == 'fp16':
        raise ValueError(precision.FSDP_FP16)
    inventory = []
    for i in range(count):
        free, total = torch.cuda.mem_get_info(i)
        inventory.append(dict(index=i, free_bytes=free, total_bytes=total))
    selected = ([inventory[i] for i in args._combo_indices] if getattr(args, '_combo_indices', None)
                else sorted(inventory, key=lambda r: -r['free_bytes'])[:world])
    indices = [r['index'] for r in selected]
    native = all(precision.capable(torch, i).bf16 for i in indices)
    if not native and args.mixed_precision == 'bf16':
        raise ValueError(precision.BF16_WARNING)
    required = sum(fsdp_state(model['shapes'], world, args.optimizer, muon_masks=model.get('muon_masks'),
                              optimizer_methods=model.get('optimizer_methods'),
                              muon_compute_dtype='bf16' if native else 'fp32'))
    for gpu in inventory:
        gpu.update(eligible=gpu['free_bytes'] > required, required_bytes=required)
        print(f"  cuda:{gpu['index']} {gpu['free_bytes']/2**30:.2f}/{gpu['total_bytes']/2**30:.2f} GiB free | "
              f"sharded state needs > {required/2**30:.2f} GiB before activations", flush=True)
    if not all(r['eligible'] for r in selected):
        raise ValueError('FSDP2 state exceeds free memory on a selected GPU')
    return revision, model['config'], indices, inventory, None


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
