"""Choose one layout for all fixed-shape ablations using Plan's VRAM model."""
from copy import copy
from dataclasses import dataclass

from . import kernels, mp_layout, plan_memory, precision, verify_combo


def oom_note(config, checks, update, depth):
    """Report only pre-collected values. Never issue collectives after an OOM."""
    def gib(field):
        return ', '.join(f'{x / 2**30:.2f}' for x in checks[field])

    matrix = config.hidden_size * config.vocab_size * 4 / 2**20
    return (f"Timed update {update} | MTP depth {depth or 'off'} | "
            f"warmup peak [{gib('startup_peak_bytes')}] GiB | "
            f"after warmup including gradients [{gib('post_warmup_allocated_bytes')}] GiB | "
            f"one FP32 vocabulary matrix {matrix:.2f} MiB")


@dataclass(frozen=True)
class Fit:
    mode: str
    devices: tuple
    length: int
    cuts: tuple
    memory: dict
    free: tuple

    @property
    def margins(self):
        return {name: min(f - r for f, r in zip(self.free, required, strict=True))
                for name, required in self.memory.items()}

    @property
    def complete(self):
        return min(self.margins.values()) >= 0

    def score(self):
        margins = self.margins
        # An anchor with no feasible control still beats a rollout that
        # cannot exercise the requested combination at all.
        anchor = margins['combined'] >= 0
        return (anchor, sum(m >= 0 for m in margins.values()) if anchor else 0, self.length,
                min(margins.values()), margins['combined'])


def _estimate(args, model, mode, devices, free, native, length):
    opts = copy(args)
    opts.parallelism, opts.max_length = mode, length
    mixed = ('bf16' if native else 'off') if opts.mixed_precision == 'auto' else opts.mixed_precision
    profile = (model.get('fp32_muon') or model) if not native else model
    recipe, controls = verify_combo.recipes(opts, devices, model['config'], mixed)
    arms = {'combined': recipe, **{('all-off' if name == 'overall' else 'without-' + name): arm
                                   for name, arm in controls.items()}}
    split = mode in verify_combo.MP
    kind = 'split' if split else mode
    shape = model['shape']
    estimators = {
        name: plan_memory.stage_estimator(
            shape, mode=kind, batch_size=opts.batch_size, max_length=length, mixed_precision=mixed,
            mtp_depth=model['mtp_depth'], linear_ce=arm['policy'], tiled_fused=True,
            activation_checkpointing=arm['checkpointing'], activation_offload_mib=opts.activation_offload_mib,
            mp_pipeline=arm['pipeline'], pipeline_window=2 if shape.lastkv_chunk_size else len(devices))
        for name, arm in arms.items()}
    cuts = ()
    if split:
        costs = profile['mp_costs']

        def fits(i, start, end):
            state = costs.memory(start, end)
            return all(stage(i, start, end, state).required <= free[i] for stage in estimators.values())

        cuts = opts.mp_cuts or costs.partition(len(devices), fits=fits)
        if not cuts:
            # An explicitly pinned length can exceed a conservative estimate.
            # Prefer cuts that still fit the anchor and as many controls as possible.
            def anchor_fits(i, start, end):
                return estimators['combined'](i, start, end, costs.memory(start, end)).required <= free[i]

            cuts = costs.partition(len(devices), fits=anchor_fits) or costs.partition(len(devices))
        states = costs.layout(cuts)
        ranges = mp_layout.intervals(len(shape.layer_types), cuts)
    else:
        state = profile['single']
        if mode == 'fsdp2':
            state = plan_memory.fsdp_state(
                model['shapes'], len(devices), opts.optimizer, muon_masks=model.get('muon_masks'),
                optimizer_methods=model.get('optimizer_methods'), muon_compute_dtype='bf16' if native else 'fp32')
        states = (state,) * len(devices)
        ranges = ((0, len(shape.layer_types)),) * len(devices)
    memory = {}
    for name, stage in estimators.items():
        peaks = tuple(stage(i, start, end, states[i]) for i, (start, end) in enumerate(ranges))
        if mode == 'fsdp2':
            arm = arms[name]
            if depth := arm['fsdp_depth']:
                from .fsdp2 import workspace_bytes
                peaks = plan_memory.add_workspace(peaks, workspace_bytes(shape, depth, mixed))
            peaks = plan_memory.fsdp_peaks(peaks, arm['fsdp_policy'], model['parameters'], mixed)
        memory[name] = [p.required for p in peaks]
    return Fit(mode, devices, length, cuts, memory, free)


def _layouts(args, model, devices, nccl):
    if not args._combo_auto:
        if args.parallelism in verify_combo.MP:
            width = args.mp_size or min(len(devices), len(model['mp_costs'].boundaries) - 1)
            if 2 <= width <= len(devices):
                yield args.parallelism, tuple(range(width))
        else:
            width = 1 if args.parallelism == 'single' else args.nproc or 2
            if width <= len(devices):
                yield args.parallelism, devices[:width]
        return
    yield 'single', devices[:1]
    for width in range(2, len(devices) + 1):
        # DDP does not shard state. Keep it an explicit choice in combo.
        needed = ((2 if args.h2d_prefetch == 'on' else 1) * width - 1) * args.batch_size + 1
        if (nccl and args.mixed_precision != 'fp16' and (args.examples is None or args.examples >= needed)):
            yield 'fsdp2', devices[:width]
        if width < len(model['mp_costs'].boundaries):
            yield 'mp', devices[:width]


def choose(args, torch, count, model):
    """Keep explicit sizes and hardware choices. Never shrink a supplied workload."""
    if (args.data or args.packing == 'bfd' or not model.get('shape')
            or args.max_length > model['config']['max_position_embeddings']):
        return
    free, native = {}, {}
    for i in range(count):
        try:
            free[i] = torch.cuda.mem_get_info(i)[0]
            native[i] = precision.capable(torch, i).bf16
        except RuntimeError:
            free.pop(i, None)
    if not free or (args.parallelism in verify_combo.MP and len(free) != count):
        return
    devices = tuple(sorted(free, key=lambda i: -free[i]))
    if args._combo_auto and (args.mixed_precision == 'bf16' or args.loss_backend == 'cut'
                             or args.attention_backend in kernels.FLASH and args.mixed_precision == 'auto'):
        devices = tuple(i for i in devices if native[i])
        if not devices:
            raise ValueError('The requested combination needs a native BF16 device.')
    nccl = getattr(getattr(torch, 'distributed', None), 'is_nccl_available', lambda: False)()
    choices = list(_layouts(args, model, devices, nccl))
    lengths = [args.max_length]
    if args._auto_length and args._combo_auto:
        minimum = max(128, 2 * (args.lastkv_chunk_size or 0) + 2)
        lengths.extend(range((args.max_length - 1) // 64 * 64, minimum - 1, -64))
        if minimum < lengths[-1]:
            lengths.append(minimum)
    best = None
    for length in lengths:
        for mode, indices in choices:
            bf16 = all(native[i] for i in indices)
            if args.mixed_precision == 'bf16' and not bf16:
                continue
            plan = _estimate(args, model, mode, indices, tuple(free[i] for i in indices), bf16, length)
            if plan.complete:
                return plan
            if best is None or plan.score() > best.score():
                best = plan
    return best


def apply(args, plan):
    """Pin placement before shape generation and keep the same cuts in every arm."""
    original = args.max_length
    args.parallelism = plan.mode
    args.max_length = plan.length
    args._combo_indices = plan.devices
    if plan.mode in verify_combo.MP:
        args.mp_size, args.mp_cuts = len(plan.devices), plan.cuts
    elif plan.mode == 'fsdp2':
        args.nproc = len(plan.devices)
    args._memory_fit = dict(mode=plan.mode, devices=plan.devices, max_length=plan.length,
                            requested_length=None if args._auto_length else original,
                            required_bytes=plan.memory, free_bytes=plan.free, fits_all=plan.complete)
    label = 'Auto layout' if args._combo_auto else 'Layout'
    print(f'{label} | {plan.mode} | devices {list(plan.devices)} | length {plan.length} | '
          'estimated VRAM including activations and margin', flush=True)
    if original != plan.length:
        print(f'  Shortened default length {original} to {plan.length} for all arms. '
              'Set --max-length to pin the test length.', flush=True)
    elif not plan.complete and not args._auto_length:
        print('  Keeping the requested length. Omit --max-length and --parallelism to fit all arms.', flush=True)
    for arm, required in plan.memory.items():
        sizes = ', '.join(f'{n / 2**30:.2f}' for n in required)
        risk = ' | OOM risk' if plan.margins[arm] < 0 else ''
        print(f'  {arm:<18} [{sizes}] GiB{risk}', flush=True)
