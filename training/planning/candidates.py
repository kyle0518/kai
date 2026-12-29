"""Enumerate allowed single-host GPU layouts and evaluate per-device memory envelopes."""
from .. import float8_training, precision
from ..arguments import CONTEXT_MODES, PARALLEL_LAYOUTS
from ..plan_memory import estimate, fsdp_state, stage_estimator
from .layouts import Layout


def mp_groups(cards, width):
    """Shortlist capacity-first and P2P-friendly orders without factorial search."""
    if width == 2 and len(cards) <= 4:
        from itertools import permutations
        yield from permutations(cards, 2)
        return
    ordered = tuple(cards[:width])
    yield ordered
    if width == 2:
        yield ordered[::-1]
    if not any(card.peers for card in cards):
        return
    # Include a peer-connected path even if it uses a lower-capacity card.
    path = [cards[0]]
    while len(path) < width:
        choices = (g for g in cards if g not in path)
        path.append(max(choices, key=lambda g: (g.index in path[-1].peers,
                                               path[0].index in g.peers if len(path) == width - 1 else False,
                                               g.free)))
    if tuple(path) != ordered:
        yield tuple(path)


def layouts(cards, budget, *, goal, optimizer, batch_size, max_length, nccl,
            stage='cpt', mixed_precision='auto', tf32='auto', pipeline=None, parallelism=None, nproc=None,
            token_batching=False, token_memory_shape=None, mp_size=None, accumulation=None,
            activation_checkpointing='full', activation_offload_mib=0, auto_activations=False, measure=True,
            fsdp_policy=None, modes=None, context=False, flash=False, fsdp_prefetch_depth=None, flash_rescue=None,
            forecast_memory=None, fsdp_state_fn=None, stage_estimator_fn=None, mp_groups_fn=None):
    shape = budget['shape']
    requested = PARALLEL_LAYOUTS.get(parallelism)
    mtp_depth = budget.get('mtp_depth', 0)

    uses_muon = budget.get('requires_muon', optimizer == 'muon')

    def make(mode, cards):
        cpu_offload = bool(budget.get('fsdp_cpu_offload'))
        if cpu_offload and mode != 'fsdp2':
            return
        if budget.get('float8') and mode not in ('single', 'ddp'):
            return
        if modes is not None and mode not in modes:
            return
        if (requested is not None and requested[0] != mode) or (pipeline is True and mode != 'split'):
            return
        caps = precision.merge([gpu.capabilities() for gpu in cards])
        try:
            enabled = precision.resolve_tf32(caps, tf32)
        except ValueError:
            return
        muon_compute_dtype = ('bf16' if caps.bf16 else 'fp32') if uses_muon else None
        profile = (budget.get('fp32_muon') or budget) if muon_compute_dtype == 'fp32' else budget
        layout_batch_size, layout_max_length = batch_size, max_length
        envelope = {}
        if token_memory_shape is not None:
            layout_batch_size, layout_max_length, *rows = token_memory_shape(mode, cards)
            if rows:
                envelope['padded_rows'] = rows[0]
        sharded = mode in ('fsdp2', 'cp-fsdp2')
        if sharded:
            state = (fsdp_state if fsdp_state_fn is None else fsdp_state_fn)(
                budget['shapes'], len(cards), optimizer, muon_masks=budget.get('muon_masks'),
                optimizer_methods=budget.get('optimizer_methods'), muon_compute_dtype=muon_compute_dtype)
            if cpu_offload:
                # Sharded master parameters, gradients and AdamW moments stay
                # on CPU. Keep one largest FP32 shard transfer allowance on
                # GPU in addition to estimate()'s gathered weights/grad buffers.
                state = (4 * max(shape.shared_elements, max(shape.layer_elements)), 0)
            states = (state,) * len(cards)
        elif mode == 'split':
            states = profile['split']
        else:
            states = (profile['single'],) * len(cards)
        for mixed in precision.plan_modes(caps, mixed_precision, stage, sharded=sharded):
            if budget.get('float8') and mixed != 'bf16':
                continue
            backend = (budget.get('linear_ce') or {}).get('backend')
            if (mixed == 'fp16' and backend in ('fused', 'streamed')) or (backend == 'cut' and mixed != 'bf16'):
                continue
            split_variants = ((requested[1],) if requested is not None and mode == 'split' else
                              (False, True) if pipeline is None else (pipeline,))
            for pipelined in (split_variants if mode == 'split' else (False,)):
                if pipelined and (token_batching or mtp_depth or shape.ple_layers or shape.esc or shape.block_attnres):
                    continue
                options = dict(batch_size=layout_batch_size, max_length=layout_max_length, mixed_precision=mixed,
                               flash=flash and measure,
                               mp_pipeline=pipelined, mtp_depth=mtp_depth, linear_ce=budget.get('linear_ce'),
                               tiled_fused=measure and goal == 'throughput' and stage == 'cpt',
                               pipeline_window=(2 if shape.lastkv_chunk_size else
                                                min(len(cards), accumulation or len(cards))),
                               activation_checkpointing=activation_checkpointing,
                               activation_offload_mib=activation_offload_mib, **envelope)
                cuts = ()
                if mode == 'split':
                    costs = profile.get('mp_costs')
                    if costs is None or (len(cards) == 2 and not measure):
                        cuts = (profile['cut'],)
                    else:
                        peak_for = (stage_estimator if stage_estimator_fn is None else stage_estimator_fn)(
                            shape, mode=mode, **options)

                        def fits(i, start, end):
                            return peak_for(i, start, end, costs.memory(start, end)).required <= cards[i].free

                        # A P2P path and SM count guide the shortlist. Timings decide.
                        cuts = costs.partition(len(cards), fits=fits, speeds=[g.sms for g in cards])
                        if cuts is None:
                            cuts = costs.partition(len(cards))
                        states = costs.layout(cuts)
                sharding = (fsdp_policy or 'full') if mode == 'fsdp2' else 'full'

                from ..fsdp2 import workspace_bytes
                depth = (fsdp_prefetch_depth or 0) if mode == 'fsdp2' else 0
                prefetch_slot = (workspace_bytes(shape, 1, mixed) if mode == 'fsdp2' and not cpu_offload and
                                 not shape.dual_cores and not shape.lastkv_chunk_size else 0)

                def forecast(name):
                    values = (estimate if forecast_memory is None else forecast_memory)(
                        shape, states, mode=mode, cut=cuts, **dict(options, activation_checkpointing=name))
                    if budget.get('float8'):
                        from ..plan_memory import add_workspace
                        scratch = float8_training.workspace_bytes(shape, layout_batch_size * layout_max_length)
                        values = add_workspace(values, scratch)
                    if depth:
                        from ..plan_memory import add_workspace
                        values = add_workspace(values, depth * prefetch_slot)
                    if sharding == 'full':
                        return values
                    from ..plan_memory import fsdp_peaks
                    return fsdp_peaks(values, sharding, budget['parameters'], mixed)

                def safe(estimates):
                    return all(p.required <= g.free for p, g in zip(estimates, cards, strict=True))

                peaks = forecast(activation_checkpointing)
                policy, alternatives, required_attention = activation_checkpointing, (), None
                if (not safe(peaks) and not flash and flash_rescue and measure and goal == 'throughput'
                        and not shape.lastkv_chunk_size and mixed in ('bf16', 'fp16')):
                    # Credit a linear attention workspace only for a pinned,
                    # locally available implementation that must pass a live trial.
                    choices = flash_rescue(mixed, tuple(g.index for g in cards))
                    if choices:
                        options['flash'] = True
                        compact = forecast(activation_checkpointing)
                        if safe(compact):
                            peaks, required_attention = compact, choices[0]
                        else:
                            options['flash'] = False
                if auto_activations:
                    if safe(peaks) and goal == 'throughput':
                        alternatives = tuple((name, trial) for name in ('off', 'mixer', 'alternate', 'mlp')
                                             if safe(trial := forecast(name)))
                    elif not safe(peaks) and mode != 'split':
                        # Only give host memory credit when a live trial can prove it fits.
                        host = forecast('offload')
                        if safe(host):
                            policy, peaks = 'offload', host
                recipes = (budget.get('float8_recipes', ()) if mode in ('single', 'ddp')
                           and mixed == 'bf16' and all(g.float8 for g in cards) else ())
                fp8_workspace = (float8_training.workspace_bytes(shape, layout_batch_size * layout_max_length)
                                 if recipes else 0)
                yield Layout(mode, cards, peaks, mixed, enabled, pipelined, muon_compute_dtype,
                             budget.get('linear_ce'), cuts=cuts, activation_checkpointing=policy,
                             activation_options=alternatives, fsdp_policy=sharding,
                             fsdp_prefetch_depth=depth, fsdp_prefetch_slot=prefetch_slot,
                             required_attention=required_attention, float8_recipes=recipes, float8_workspace=fp8_workspace,
                             fsdp_cpu_offload=cpu_offload)

    def usable(card):
        if budget.get('float8') and not card.float8:
            return False
        return ((mixed_precision != 'bf16' or card.bf16)
                and (mixed_precision != 'fp16' or card.fp16)
                and (tf32 != 'on' or card.tf32))

    cards = tuple(sorted(filter(usable, cards), key=lambda g: (-g.free, g.index)))
    for gpu in cards:
        yield from make('single', (gpu,))
    # Avoid letting a non-BF16 card pull down a native BF16 group in auto mode.
    # Explicit precision is synchronized across all cards that support it.
    groups = ((tuple(g for g in cards if g.bf16), tuple(g for g in cards if not g.bf16))
              if mixed_precision == 'auto' else (cards,))
    for compatible in groups:
        # CP shards a single logical batch over ranks, independent of its
        # divisibility. Avoid all-to-all on short contexts in auto mode.
        if (nccl and stage == 'cpt' and not token_batching and not mtp_depth
                and (parallelism in CONTEXT_MODES or (not requested and context))):
            from kai_model.context_parallel import validate_config
            counts = (nproc,) if nproc else range(2, len(compatible) + 1)
            for count in counts:
                if count > len(compatible) or (parallelism not in CONTEXT_MODES and max_length < 512 * count):
                    continue
                try:
                    validate_config(budget.get('config', {}), count)
                except ValueError:
                    continue
                yield from make('cp', compatible[:count])
                yield from make('cp-fsdp2', compatible[:count])
        if nccl and (goal == 'throughput' or parallelism == 'ddp') and len(compatible) >= (nproc or 2):
            replicas = compatible[:nproc] if nproc is not None else compatible
            for template in make('ddp', replicas):
                enough = tuple(g for g in replicas if g.free >= template.peaks[0].required)
                # An explicit world size is fixed even when one replica fails.
                selected = replicas if nproc is not None else (enough if len(enough) >= 2 else replicas[:2])
                units = budget.get('global_units')
                if units and nproc is None:
                    size = next((n for n in range(len(selected), 1, -1) if units % n == 0), None)
                    if size is None:
                        continue
                    selected = selected[:size]
                if selected == replicas:
                    yield template
                else:
                    yield from (layout for layout in make('ddp', selected)
                                if layout.mixed_precision == template.mixed_precision)
                if units and nproc is None and len(selected) >= 4:
                    # A slower link or straggler can make fewer replicas faster.
                    # Only compare groups with exactly the same global work.
                    width = 2
                    while width < len(selected):
                        if units % width == 0:
                            yield from (layout for layout in make('ddp', selected[:width])
                                        if layout.mixed_precision == template.mixed_precision)
                        width *= 2
        if budget.get('split') and (not requested or requested[0] == 'split'):
            costs = budget.get('mp_costs')
            maximum = min(len(compatible), len(costs.boundaries) - 1 if costs else 2)
            widths = (mp_size,) if mp_size else range(2, maximum + 1)
            for width in widths:
                if width > maximum:
                    continue
                for group in (mp_groups if mp_groups_fn is None else mp_groups_fn)(compatible, width):
                    yield from make('split', group)
        if nccl and mixed_precision != 'fp16':
            counts = (nproc,) if nproc is not None else range(2, len(compatible) + 1)
            for count in counts:
                if count > len(compatible):
                    continue
                yield from make('fsdp2', compatible[:count])
