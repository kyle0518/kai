"""Enumerate allowed single-host GPU layouts and evaluate per-device memory envelopes."""
from .. import activations, float8_training, precision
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
            activation_checkpointing='full', activation_offload_mib=0, auto_activations=False, auto_offload=None, measure=True,
            fsdp_policy=None, modes=None, context=False, flash=False, fsdp_prefetch_depth=None, flash_rescue=None,
            forecast_memory=None, fsdp_state_fn=None, stage_estimator_fn=None, mp_groups_fn=None):
    shape = budget['shape']
    checkpoint, pinned_offload = activations.split_policy(activation_checkpointing)
    auto_offload = auto_activations if auto_offload is None else auto_offload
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
            from .. import host_memory, checkpoint_storage
            available = budget.get('host_available_bytes')
            if available is not None:
                checkpoint_bytes = checkpoint_storage.estimated_bytes(
                    budget['shapes'], optimizer, methods=budget.get('optimizer_methods'),
                    muon_masks=budget.get('muon_masks'), parameters=budget['parameters'])
                if host_memory.required_bytes(budget['parameters'], len(cards), checkpoint_bytes=checkpoint_bytes,
                                              cpu_offload=cpu_offload) > available:
                    return
            state = (fsdp_state if fsdp_state_fn is None else fsdp_state_fn)(
                budget['shapes'], len(cards), optimizer, muon_masks=budget.get('muon_masks'),
                optimizer_methods=budget.get('optimizer_methods'), muon_compute_dtype=muon_compute_dtype)
            if cpu_offload:
                # Sharded master parameters, gradients and AdamW moments stay
                # on CPU. Keep one largest FP32 shard transfer allowance on
                # GPU in addition to estimate()'s gathered weights/grad buffers.
                root, layers = shape.fsdp_ownership
                state = (4 * max(root, max(layers)), 0)
            states = (state,) * len(cards)
        elif mode == 'split':
            states = profile['split']
        else:
            states = (profile['single'],) * len(cards)
        for mixed in precision.plan_modes(caps, mixed_precision, stage, sharded=sharded):
            if budget.get('float8') and mixed != 'bf16':
                continue
            backend = (budget.get('linear_ce') or {}).get('backend')
            if ((mixed == 'fp16' and backend in ('fused', 'streamed')) or (backend == 'cut' and mixed != 'bf16')
                    or (backend == 'fused-hybrid' and mixed != 'off')):
                continue
            split_variants = ((requested[1],) if requested is not None and mode == 'split' else
                              (False, True) if pipeline is None else (pipeline,))
            for pipelined in (split_variants if mode == 'split' else (False,)):
                can_offload = (activations.offload_supported(mode, pipeline=pipelined)
                               and not budget.get('float8') and activation_offload_mib > 0)
                if pinned_offload and not can_offload:
                    continue
                if pipelined and (token_batching or mtp_depth or shape.ple_layers or shape.esc or shape.block_attnres):
                    continue
                replicas = len(cards) if mode in ('ddp', 'fsdp2') else 1
                units = budget.get('global_units')
                local_accumulation = max(1, units // replicas) if units is not None else (accumulation or 1)
                options = dict(batch_size=layout_batch_size, max_length=layout_max_length, mixed_precision=mixed,
                               mp_pipeline=pipelined, mtp_depth=mtp_depth, linear_ce=budget.get('linear_ce'),
                               tiled_fused=measure and goal == 'throughput' and stage == 'cpt',
                               pipeline_window=(2 if shape.lastkv_chunk_size else
                                                min(len(cards), accumulation or len(cards))),
                               activation_offload_mib=activation_offload_mib if measure else 0,
                               gradient_accumulation=local_accumulation, **envelope)
                packed = budget.get('packed_attention')
                if packed and not shape.lastkv_chunk_size:
                    # A packed row cannot attend across document boundaries.
                    # Even segmented SDPA only materializes each segment's
                    # attention; use a conservative sum-of-squares bound.
                    options['attention_max_length'] = max_length

                # Treat every locally plausible attention memory policy as a
                # separate candidate *before* fit, including native varlen.
                # Pin the actual worker path whenever taking memory credit.
                available = (flash_rescue(mixed, tuple(g.index for g in cards))
                             if flash_rescue and (measure and goal == 'throughput' or packed == 'native')
                             and not shape.lastkv_chunk_size and 'full_attention' in shape.layer_types
                             and mixed in ('bf16', 'fp16') else ())
                if packed:
                    attention_cases = [] if packed == 'native' else [(False, None, 'segmented')]
                    if packed in ('auto', 'native') and available:
                        attention_cases.append((bool(measure), None, 'native'))
                else:
                    attention_cases = [(bool(flash and measure), None, None)]
                    if not flash:
                        attention_cases.extend((True, name, None) for name in available)

                sharding = (fsdp_policy or 'full') if mode == 'fsdp2' else 'full'
                from ..fsdp2 import workspace_bytes
                depth = (fsdp_prefetch_depth or 0) if mode == 'fsdp2' else 0
                prefetch_slot = 0
                if mode == 'fsdp2' and not cpu_offload and not shape.dual_cores and not shape.lastkv_chunk_size:
                    from dataclasses import replace
                    prefetch_slot = workspace_bytes(replace(shape, layer_elements=shape.fsdp_ownership[1]), 1, mixed)

                def safe(estimates):
                    return all(p.required <= g.free for p, g in zip(estimates, cards, strict=True))

                # Repartition MP under *each* memory-saving combination,
                # rather than fixing cuts from the unoptimized baseline.
                for compact, required_attention, required_varlen in attention_cases:
                    scores = {}
                    mp_offload_rescues = []

                    def forecast(name):
                        opts = dict(options, flash=compact, activation_checkpointing=name)
                        cuts, local_states = (), states
                        if mode == 'split':
                            costs = profile.get('mp_costs')
                            if costs is None or (len(cards) == 2 and not measure):
                                cuts = (profile['cut'],)
                            else:
                                peak_for = (stage_estimator if stage_estimator_fn is None else stage_estimator_fn)(
                                    shape, mode=mode, **opts)

                                def fits(i, start, end):
                                    return (peak_for(i, start, end, costs.memory(start, end)).required
                                            <= cards[i].free)

                                cuts = costs.partition(len(cards), fits=fits, speeds=[g.sms for g in cards])
                                if cuts is None:
                                    cuts = costs.partition(len(cards))
                                local_states = costs.layout(cuts)
                        values = (estimate if forecast_memory is None else forecast_memory)(
                            shape, local_states, mode=mode, cut=cuts, **opts)
                        if budget.get('float8'):
                            from ..plan_memory import add_workspace
                            values = add_workspace(values, float8_training.workspace_bytes(
                                shape, layout_batch_size * layout_max_length))
                        if depth:
                            from ..plan_memory import add_workspace
                            values = add_workspace(values, depth * prefetch_slot)
                        if sharding != 'full':
                            from ..plan_memory import fsdp_peaks
                            values = fsdp_peaks(values, sharding, budget['parameters'], mixed)
                        return cuts, values

                    modes_to_try = [checkpoint]
                    if auto_activations and goal == 'throughput':
                        modes_to_try.extend(name for name in ('off', 'mixer', 'alternate', 'mlp')
                                            if name not in modes_to_try)
                    base_policy = activations.policy_key(checkpoint, 'on' if pinned_offload else 'off')
                    for name in modes_to_try:
                        plain = activations.policy_key(name, 'on' if pinned_offload else 'off')
                        cuts, peaks = forecast(plain)
                        if safe(peaks) or plain == base_policy:
                            scores.setdefault(cuts, []).append((plain, peaks))
                        # Auto offload is a rescue for a larger otherwise
                        # infeasible saved-activation policy. Keep the existing
                        # full+offload comparison as a small-memory control.
                        if (not pinned_offload and auto_offload and can_offload and measure
                                and (name == 'full' or not safe(peaks))):
                            policy = activations.policy_key(name, 'on')
                            moved_cuts, moved_peaks = forecast(policy)
                            if safe(moved_peaks):
                                scores.setdefault(moved_cuts, []).append((policy, moved_peaks))
                            elif mode == 'split' and not pipelined:
                                # The stage estimator deliberately credits no
                                # saved-activation offload on a multi-device
                                # process. Preserve near-fit options for a
                                # bounded empirical probe, not estimated fit.
                                cap = activation_offload_mib << 20
                                if sum(max(0, p.required - g.free) for p, g in
                                       zip(moved_peaks, cards, strict=True)) <= cap:
                                    mp_offload_rescues.append((moved_cuts, policy, moved_peaks))
                    recipes = (budget.get('float8_recipes', ()) if mode in ('single', 'ddp')
                               and mixed == 'bf16' and all(g.float8 for g in cards) else ())
                    fp8_workspace = (float8_training.workspace_bytes(shape, layout_batch_size * layout_max_length)
                                     if recipes else 0)
                    def concrete(cuts, policy, peaks, alternatives=()):
                        return Layout(mode, cards, peaks, mixed, enabled, pipelined, muon_compute_dtype,
                                      budget.get('linear_ce'), cuts=cuts, activation_checkpointing=policy,
                                      activation_options=alternatives, fsdp_policy=sharding,
                                      fsdp_prefetch_depth=depth, fsdp_prefetch_slot=prefetch_slot,
                                      required_attention=required_attention, required_varlen_attention=required_varlen,
                                      float8_recipes=recipes, float8_workspace=fp8_workspace,
                                      fsdp_cpu_offload=cpu_offload)

                    for cuts, combinations in scores.items():
                        # Keep a conservative base and every feasible storage
                        # alternative for its exact cuts. If the baseline does
                        # not fit, a joint Flash/native+offload can be the base.
                        fitting = [(name, peak) for name, peak in combinations if safe(peak)]
                        policy, peaks = (fitting or combinations)[0]
                        alternatives = tuple((name, peak) for name, peak in fitting if name != policy)
                        yield concrete(cuts, policy, peaks, alternatives)
                    for cuts, policy, peaks in mp_offload_rescues:
                        yield concrete(cuts, policy, peaks)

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
                if count > len(compatible):
                    continue
                try:
                    validate_config(budget.get('config', {}), count)
                except ValueError:
                    continue
                yield from make('cp', compatible[:count])
                yield from make('cp-fsdp2', compatible[:count])
        if nccl and (goal == 'throughput' or parallelism == 'ddp'):
            # Keep every legal replica width, including currently infeasible
            # ones. Narrower CE/Flash/offload may unlock additional devices.
            # Capacity-first ordering maximizes feasible memory for each width.
            counts = (nproc,) if nproc else range(2, len(compatible) + 1)
            units = budget.get('global_units')
            for width in counts:
                if width <= len(compatible) and (not units or units % width == 0):
                    yield from make('ddp', compatible[:width])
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
