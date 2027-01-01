"""Host-RAM prerequisite for the real FSDP2 loader and checkpoint gather."""
from pathlib import Path

GIB = 1 << 30


def available_bytes():
    """Linux's available RAM, additionally bounded by a known cgroup limit."""
    try:
        available = next(int(line.split()[1]) << 10 for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))
    except (OSError, ValueError, StopIteration):
        return None
    # Include nested cgroups, not just the mount root. Docker/Kaggle may
    # expose the mount root as the actual per-session cgroup.
    try:
        cgroups = Path('/proc/self/cgroup').read_text().splitlines()
    except OSError:
        cgroups = []
    for root, maximum, current, prefix in (
        ('/sys/fs/cgroup', 'memory.max', 'memory.current', '0::'),
        ('/sys/fs/cgroup/memory', 'memory.limit_in_bytes', 'memory.usage_in_bytes', ':memory:'),
    ):
        base = Path(root)
        paths = {base}
        for row in cgroups:
            if prefix in row:
                relative = row.split(prefix, 1)[1].lstrip('/')
                paths.add(base / relative)
        for path in paths:
            while path == base or base in path.parents:
                try:
                    limit = (path / maximum).read_text().strip()
                    if limit != 'max':
                        available = min(available, int(limit) - int((path / current).read_text().strip()))
                except (OSError, ValueError):
                    pass
                if path == base:
                    break
                path = path.parent
    return max(0, available)


def required_bytes(parameters, world, *, checkpoint_bytes=0, cpu_offload=False):
    """Account for full per-rank FP32 loading and one portable CPU gather.

    The lower bound is not a proof of peak resident RAM: model loading,
    serialization, caches and driver allocations may need additional space.
    """
    initial = 4 * parameters * world
    gather = checkpoint_bytes + (16 * parameters if cpu_offload else 0)
    base = max(initial, gather)
    return base + max(512 * (1 << 20), (base + 9) // 10)


def report(parameters, world, *, available=None, checkpoint_bytes=0, cpu_offload=False):
    needed = required_bytes(parameters, world, checkpoint_bytes=checkpoint_bytes, cpu_offload=cpu_offload)
    return dict(available_bytes=available, required_bytes=needed, world_size=world,
                status='unknown' if available is None else 'ok' if available >= needed else 'insufficient')


def describe(info):
    available = info['available_bytes']
    return (f"FSDP2 host RAM | {info['world_size']} ranks | need at least "
            f"{info['required_bytes']/GIB:.2f} GiB for loading/checkpointing | "
            + ("available RAM unavailable" if available is None else f"{available/GIB:.2f} GiB available"))


def check_training(args, world):
    """Inspect allocation-free parameter shapes before any rank loads real weights."""
    from . import qwen, checkpoint_storage, optimizer_mix
    from kai_model.architecture import compose_model
    import torch

    config = qwen.config_for_model(args.model, args.revision)
    _, model_class = qwen.text_classes(config.model_type)
    with torch.device('meta'):
        model = model_class(config)
        model.tie_weights()
        if getattr(args, 'mtp', False):
            from kai_model.mtp import Predictor
            model.mtp = Predictor(model.config)
        compose_model(model, args.architecture_config, ple_index=getattr(args, '_kai_ple_index', None))
    params = tuple(model.parameters())
    if not all(p.is_meta for p in params):
        raise RuntimeError('FSDP2 host memory sizing unexpectedly allocated weights')
    methods = optimizer_mix.methods_for(model, args.optimizer_mix) if args.optimizer == 'mix' else None
    masks = None
    if args.optimizer == 'muon':
        from .optimizers import hidden_matrices
        matrices = hidden_matrices(model)
        masks = tuple(id(p) in matrices for p in params)
    count = sum(p.numel() for p in params)
    bytes_per_checkpoint = checkpoint_storage.estimated_bytes(
        tuple(tuple(p.shape) for p in params), args.optimizer,
        methods=tuple(methods[id(p)] for p in params) if methods else None, muon_masks=masks)
    info = report(count, world, available=available_bytes(), checkpoint_bytes=bytes_per_checkpoint,
                  cpu_offload=getattr(args, 'fsdp_cpu_offload', False))
    print(describe(info), flush=True)
    if info['status'] == 'insufficient':
        raise OSError(describe(info) + '. Use fewer ranks/a smaller model or a host with more RAM.')
    return info
