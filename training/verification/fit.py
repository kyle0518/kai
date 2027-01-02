"""Choose one layout for all fixed-shape ablations using Plan's VRAM model."""
from copy import copy
from math import ceil
from dataclasses import dataclass, replace

from .. import kernels, mp_layout, plan_memory, precision
from .recipe import DEFAULT_CHECKS, MP, recipes


@dataclass(frozen=True)
class Fit:
    mode: str
    devices: tuple
    length: int
    cuts: tuple
    memory: dict
    free: tuple
    runnable: int | None = None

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
    if getattr(args, 'sweep', False):
        opts.liger_chunk_mem_const = None  # Fit the unchanged PyTorch control.
    recipe, controls = recipes(opts, devices, model['config'], mixed)
    narrowed = getattr(args, '_trial_selection', None)
    if narrowed:
        from .selection import fit_arms
        arms = fit_arms(args, opts, model, mode, devices, mixed)
    elif getattr(args, 'sweep', False):
        arms = {'combined': controls['checkpoint']}
        if not args.checks or 'ce' in args.checks:
            arms['standard'] = controls['overall']
            from kai_model import ce, loss_config

            if mixed != 'fp16':
                arms['streamed'] = dict(arms['combined'], policy=loss_config.streamed_policy(opts.chunk_size, mtp=opts.mtp))
            liger = ce.fused_availability()
            if liger['installed'] and mixed != 'fp16':
                arms['fused'] = dict(arms['combined'], policy=loss_config.liger_policy(liger['version']))
                if loss_config.supports_liger_deferred(liger['version']):
                    arms['fused-deferred'] = dict(arms['combined'], policy=loss_config.liger_policy(
                        liger['version'], mode='deferred'))
                    if mixed == 'off':
                        arms['fused-hybrid'] = dict(arms['combined'], policy=loss_config.hybrid_policy(
                            liger['version'], opts.chunk_size))
                constant = getattr(args, 'liger_chunk_mem_const', None)
                if constant not in (None, 'auto'):
                    arms[f'fused-{constant}'] = dict(arms['combined'],
                                                    policy=loss_config.liger_policy(liger['version'], constant))
        if not args.checks or 'checkpoint' in args.checks:
            arms['alternate'] = recipe
        if not args.checks or 'packing' in args.checks:
            base = arms['combined']
            arms.update(bucket=dict(base, bucket=True), **{
                'bfd-padded': dict(base, grouped=True),
                'padding-free': dict(base, packed=True),
                'padding-free-matched': dict(base, packed=True, grouped=True),
            })
    else:
        arms = {'combined': recipe, **{('all-off' if name == 'overall' else 'without-' + name): arm
                                       for name, arm in controls.items()}}
    split = mode in MP
    kind = 'split' if split else mode
    shape = model['shape']
    def estimate_shapes(arm):
        from .workload import batch_shapes, configure_combo_workload, fixed_workload, shapes, spec_for

        budget = opts.token_budget or length * 5 // 4
        # Resolve the same default workload before estimating physical shape
        # and per-rank accumulation, even for ordinary fixed-size batches.
        world = len(devices) if mode in ('ddp', 'fsdp2') else 1
        shape_options = copy(opts)
        from .selection import workload_groups
        selected = workload_groups(opts)
        varied = getattr(opts, 'sweep', False) and ('packing' in selected or getattr(opts, 'synthetic_shapes', None) == 'mixed')
        configure_combo_workload(shape_options, world=world, layout=mode, varied=varied, selected=selected)
        samples = shape_options.examples
        if not (arm.get('packed') or arm.get('grouped') or arm.get('bucket')):
            return {(opts.batch_size, length, None, None, max(1, ceil(samples/(opts.batch_size*world))))}
        # Prepared data are read after placement, so use the maximum number
        # of bins (one complete example each). Synthetic bins are known exactly.
        if opts.data:
            return {(1, max(length, budget + 1), min(samples, budget),
                     length if arm.get('packed') else None, max(1, ceil(samples/world)))}
        rows = shapes(shape_options, None, fixed=fixed_workload(shape_options, combo=True, varied=varied))
        spec = spec_for(rows, world, arm.get('packed', False), budget, False,
                        grouped=arm.get('grouped', False), bucket=arm.get('bucket', False),
                        batch_size=opts.batch_size)
        accumulation = max(map(len, spec['ranks']))
        return {(b, n + 1, len(batch) if arm.get('packed') else None,
                 max(source_length for _, source_length, _ in batch) if arm.get('packed') else None,
                 accumulation)
                for rank, sizes in zip(spec['ranks'], batch_shapes(spec), strict=True)
                for batch, (b, n) in zip(rank, sizes, strict=True)}

    def estimator(arm):
        functions = [
            plan_memory.stage_estimator(
                shape, mode=kind, batch_size=batch, max_length=seq_length, mixed_precision=mixed,
                mtp_depth=model['mtp_depth'], linear_ce=arm['policy'], tiled_fused=True, padded_rows=rows,
                attention_max_length=attention_length,
                activation_checkpointing=arm['checkpointing'], activation_offload_mib=opts.activation_offload_mib,
                mp_pipeline=arm['pipeline'], pipeline_window=2 if shape.lastkv_chunk_size else len(devices),
                flash=bool(narrowed and arm.get('dense_attention', '').startswith('flash_attention_')),
                gradient_accumulation=accumulation)
            for batch, seq_length, rows, attention_length, accumulation in estimate_shapes(arm)]
        return lambda *a: max((stage(*a) for stage in functions), key=lambda peak: peak.required)

    estimators = {name: estimator(arm) for name, arm in arms.items()}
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
                from ..fsdp2 import workspace_bytes
                peaks = plan_memory.add_workspace(peaks, workspace_bytes(replace(shape, layer_elements=shape.fsdp_ownership[1]), depth, mixed))
            peaks = plan_memory.fsdp_peaks(peaks, arm['fsdp_policy'], model['parameters'], mixed)
        memory[name] = [p.required for p in peaks]
    return Fit(mode, devices, length, cuts, memory, free, len(arms)-1 if narrowed else None)


def _layouts(args, model, devices, nccl):
    if not args._combo_auto:
        if args.parallelism in MP:
            width = args.mp_size or min(len(devices), len(model['mp_costs'].boundaries) - 1)
            if 2 <= width <= len(devices):
                yield args.parallelism, tuple(range(width))
        else:
            width = 1 if args.parallelism == 'single' else args.nproc or 2
            if width <= len(devices):
                yield args.parallelism, devices[:width]
        return
    prefer_parallel = getattr(args, '_prefer_parallel', False)
    if not prefer_parallel:
        yield 'single', devices[:1]
    for width in range(2, len(devices) + 1):
        # DDP does not shard state. Keep it an explicit choice in combo.
        needed = ((2 if args.h2d_prefetch == 'on' else 1) * width - 1) * args.batch_size + 1
        if (nccl and args.mixed_precision != 'fp16' and (args.examples is None or args.examples >= needed)):
            yield 'fsdp2', devices[:width]
        if width < len(model['mp_costs'].boundaries):
            yield 'mp', devices[:width]
    if prefer_parallel:
        yield 'single', devices[:1]


def choose(args, torch, count, model):
    """Keep explicit sizes and hardware choices. Never shrink a supplied workload."""
    if (args.data and not getattr(args, 'sweep', False) or not model.get('shape')
            or args.max_length > model['config']['max_position_embeddings']):
        return
    free, native = {}, {}
    for i in range(count):
        try:
            free[i] = torch.cuda.mem_get_info(i)[0]
            native[i] = precision.capable(torch, i).bf16
        except RuntimeError:
            free.pop(i, None)
    if not free or (args.parallelism in MP and len(free) != count):
        return
    devices = tuple(sorted(free, key=lambda i: -free[i]))
    if args._combo_auto and (args.mixed_precision == 'bf16' or args.loss_backend == 'cut'
                             or args.attention_backend in kernels.FLASH and args.mixed_precision == 'auto'):
        devices = tuple(i for i in devices if native[i])
        if not devices:
            raise ValueError('The requested combination needs a native BF16 device.')
    nccl = getattr(getattr(torch, 'distributed', None), 'is_nccl_available', lambda: False)()
    choices = list(_layouts(args, model, devices, nccl))
    narrowed = getattr(args, '_trial_selection', None)
    if narrowed and args._combo_auto:
        # A requested capability may only exist on a smaller visible card.
        # Check other single-card placements before requiring a wider layout.
        choices = [(mode, indices) for mode, indices in choices if mode != 'single']
        singles = [('single', (i,)) for i in devices]
        choices = choices + singles if getattr(args, '_prefer_parallel', False) else singles + choices
    lengths = [args.max_length]
    if args._auto_length and args._combo_auto:
        minimum = max(128, 2 * (args.lastkv_chunk_size or 0) + 2)
        lengths.extend(range((args.max_length - 1) // 64 * 64, minimum - 1, -64))
        if minimum < lengths[-1]:
            lengths.append(minimum)
    best = None
    for length in lengths:
        attempts = []
        for mode, indices in choices:
            bf16 = all(native[i] for i in indices)
            if args.mixed_precision == 'bf16' and not bf16:
                continue
            plan = _estimate(args, model, mode, indices, tuple(free[i] for i in indices), bf16, length)
            if plan.complete and not narrowed:
                return plan
            attempts.append(plan)
            if narrowed:
                def score(candidate):
                    margins = candidate.margins
                    anchor = margins['combined'] >= 0
                    return (anchor, sum(v >= 0 for k, v in margins.items() if k != 'combined') if anchor else 0,
                            candidate.complete, candidate.length, -len(candidate.devices), candidate.score())
                if best is None or score(plan) > score(best):
                    best = plan
            elif best is None or plan.score() > best.score():
                best = plan
        if narrowed and attempts:
            # At the current length prefer a layout which exercises the most
            # *selected* arms, not a base-only fit on an incompatible device.
            # Only shorten an automatic length if doing so can rescue an
            # otherwise runnable selected arm (not an unsupported backend).
            ready = [p for p in attempts if p.complete]
            most = max(p.runnable for p in attempts)
            matching = [p for p in ready if p.runnable == most]
            if matching:
                return matching[0]
    return best


def apply(args, plan):
    """Pin placement before shape generation and keep the same cuts in every arm."""
    original = args.max_length
    args.parallelism = plan.mode
    args.max_length = plan.length
    args._combo_indices = plan.devices
    if plan.mode in MP:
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
