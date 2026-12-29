"""Probe device inventory, choose a layout and enforce the training-state floor."""
from types import SimpleNamespace

from ..planning import hardware
from . import recipe


def default_precision(torch, indices):
    """Match Plan's native BF16 check on every participating GPU."""
    from ..precision import capable

    return 'bf16' if all(capable(torch, index).bf16 for index in indices) else 'off'


def fsdp_setup(args, torch, count, revision, model):
    from .. import precision
    from ..plan_memory import fsdp_state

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


def mp_setup(args, torch, count, revision, model):
    from .. import precision

    width = args.mp_size or min(count, len(model['mp_costs'].boundaries) - 1)
    if not 2 <= width <= count:
        raise ValueError('MP verification needs the requested number of visible CUDA GPUs (at least two)')
    indices = list(getattr(args, '_combo_indices', range(width)))
    profile = model
    if model.get('fp32_muon') and not all(precision.capable(torch, i).bf16 for i in indices):
        profile = model['fp32_muon']
    costs = profile['mp_costs']
    cuts = args.mp_cuts or costs.partition(width)
    states = costs.layout(cuts)
    inventory = []
    for i, state in zip(indices, states, strict=True):
        free, total = torch.cuda.mem_get_info(i)
        required = sum(state)
        print(f'  cuda:{i} {free / 2**30:.2f}/{total / 2**30:.2f} GiB free | '
              f'stage needs > {required / 2**30:.2f} GiB before activations', flush=True)
        if free <= required:
            raise ValueError(f'Insufficient free memory on MP stage {i}')
        inventory.append(dict(index=i, free_bytes=free, total_bytes=total, eligible=True, required_bytes=required))
    args.mp_size, args.mp_cuts = width, cuts
    return revision, model['config'], indices, inventory, None


def cuda_setup(args, torch, count):
    """Reuse Plan's allocation-free model inspection and the trainer's hard VRAM floor."""
    from .. import precision

    print('Checking per-GPU memory before allocating synthetic weights', flush=True)
    options = SimpleNamespace(**{'architecture': 'dense', **vars(args)})
    if getattr(args, 'focus', 'all') != 'combo':
        # A requested Liger comparison is not the control's CE policy.
        options.liger_chunk_mem_const = None
    cached = getattr(args, '_verify_model_budget', None)
    revision, model = cached if cached is not None else hardware.model_budget(options, torch)
    if getattr(args, 'sweep', False) and getattr(args, '_combo_auto', False):
        # The allocation-free shape inventory is independent of test group and
        # reused when the automatic scheduler fits each group's placement.
        args._verify_model_budget = revision, model
    if recipe.fixed_layout(args):
        from . import fit as fitting
        if fit := fitting.choose(args, torch, count, model):
            fitting.apply(args, fit)
    if recipe.layout(args) in ('fsdp2', 'cp-fsdp2'):
        return fsdp_setup(args, torch, count, revision, model)
    if recipe.layout(args) == 'mp':
        return mp_setup(args, torch, count, revision, model)
    minimum = sum(model['single'])
    fp32 = sum(model['fp32_muon']['single']) if model.get('fp32_muon') else minimum
    inventory = []
    print(f'Per replica > {minimum / 2**30:.2f} GiB before activations '
          f'(FP32 training state and largest {args.optimizer} update)', flush=True)
    for index in range(count):
        try:
            free, total = torch.cuda.mem_get_info(index)
        except RuntimeError as error:
            print(f'  cuda:{index} unavailable | {error}', flush=True)
            continue
        required = fp32 if fp32 != minimum and not precision.capable(torch, index).bf16 else minimum
        fits = free > required
        inventory.append(dict(index=index, free_bytes=free, total_bytes=total, eligible=fits, required_bytes=required))
        reason = '' if fits else ' | insufficient free memory for one replica'
        if required != minimum:
            reason += f' | FP32 Muon needs > {required / 2**30:.2f} GiB'
        print(f'  cuda:{index} {free / 2**30:.2f}/{total / 2**30:.2f} GiB free{reason}', flush=True)
    eligible = sorted((r for r in inventory if r['eligible']), key=lambda r: -r['free_bytes'])
    if requested_devices := getattr(args, '_combo_indices', None):
        by_index = {r['index']: r for r in eligible}
        eligible = [by_index[i] for i in requested_devices if i in by_index]
    if getattr(args, 'focus', None) == 'float8':
        from .. import float8_training
        eligible = [r for r in eligible if float8_training.supported(torch, r['index'])]
        if not eligible:
            raise ValueError('Float8 requires free memory on a compatible NVIDIA SM90+ GPU')
    requested = 1 if args.parallelism == 'single' else min(args.nproc or 2, count)
    explicit = args.parallelism == 'ddp' or args.nproc is not None
    # Every rank in a heterogeneous group uses the same Muon precision.
    if any(r['required_bytes'] == fp32 for r in eligible[:requested]) and fp32 > minimum:
        joint = [r for r in eligible if r['free_bytes'] > fp32]
        native = [r for r in eligible if r['required_bytes'] == minimum]
        if len(joint) >= requested or len(native) <= len(joint):
            minimum, eligible = fp32, joint
        else:
            eligible = native
    if not eligible or (explicit and len(eligible) < requested):
        raise ValueError(f'{len(eligible)} of {count} GPUs have enough free memory. '
                         'Check nvidia-smi for other GPU processes. Each DDP rank needs a full replica. '
                         'Reducing the CE chunk size cannot shrink the training state.')
    indices = [r['index'] for r in eligible[:requested]]
    return revision, model['config'], indices, inventory, minimum
