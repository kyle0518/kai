"""Recommend one CUDA layout for a fresh full CPT/SFT run."""
import argparse
from copy import copy
from dataclasses import asdict, replace
from functools import lru_cache
import gc
import json
import os
from pathlib import Path

from . import execution, float8_training, kernels, mp_layout, mp_pipeline, plan_eta, plan_search, precision, qwen
from kai_model import ce, loss_config, mtp_config, ple_config
from .arguments import (CONTEXT_MODES, PROCESS_MODES, PARALLEL_LAYOUTS, add_compile_workers, add_parallelism_option,
                        check_compile_workers)
from kai_model.architecture_config import public_architecture
from .model_flags import add_loop_option, add_loop_layers_option, check_loop_layers
from .plan_memory import GIB, Shape, estimate, fsdp_state, stage_estimator
from .progress_style import CommandProgress
from .planning import batch_search, choices as plan_choices
from .planning.batching import (
    batching_lengths, batching_metrics, batching_policy, batching_update_budget, bucket_row_limit,
)
from .planning.commands import command, next_child, unused_output
from .planning.display import gib, print_details, print_other_options, print_report, print_training_time
from .planning.hardware import (
    GPU, detect, model_budget, model_revision, pinned_text_config, reclaim_unused_memory, selected_visibility,
)
from .planning.layouts import MODES, Layout, choose, layout_options, layout_report, option_name
from .planning.trials import compare_layouts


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
            fsdp_policy=None, modes=None, context=False, flash=False, fsdp_prefetch_depth=None, flash_rescue=None):
    shape = budget['shape']
    requested = PARALLEL_LAYOUTS.get(parallelism)
    mtp_depth = budget.get('mtp_depth', 0)

    uses_muon = budget.get('requires_muon', optimizer == 'muon')

    def make(mode, cards):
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
            state = fsdp_state(budget['shapes'], len(cards), optimizer, muon_masks=budget.get('muon_masks'),
                               optimizer_methods=budget.get('optimizer_methods'), muon_compute_dtype=muon_compute_dtype)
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
                        peak_for = stage_estimator(shape, mode=mode, **options)

                        def fits(i, start, end):
                            return peak_for(i, start, end, costs.memory(start, end)).required <= cards[i].free

                        # A P2P path and SM count guide the shortlist. Timings decide.
                        cuts = costs.partition(len(cards), fits=fits, speeds=[g.sms for g in cards])
                        if cuts is None:
                            cuts = costs.partition(len(cards))
                        states = costs.layout(cuts)
                sharding = (fsdp_policy or 'full') if mode == 'fsdp2' else 'full'

                from .fsdp2 import workspace_bytes
                depth = (fsdp_prefetch_depth or 0) if mode == 'fsdp2' else 0
                prefetch_slot = (workspace_bytes(shape, 1, mixed) if mode == 'fsdp2' and
                                 not shape.dual_cores and not shape.lastkv_chunk_size else 0)

                def forecast(name):
                    values = estimate(shape, states, mode=mode, cut=cuts,
                                      **dict(options, activation_checkpointing=name))
                    if budget.get('float8'):
                        from .plan_memory import add_workspace
                        scratch = float8_training.workspace_bytes(shape, layout_batch_size * layout_max_length)
                        values = add_workspace(values, scratch)
                    if depth:
                        from .plan_memory import add_workspace
                        values = add_workspace(values, depth * prefetch_slot)
                    if sharding == 'full':
                        return values
                    from .plan_memory import fsdp_peaks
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
                yield Layout(mode, cards, peaks, mixed, enabled, pipelined, muon_compute_dtype,
                             budget.get('linear_ce'), cuts=cuts, activation_checkpointing=policy,
                             activation_options=alternatives, fsdp_policy=sharding,
                             fsdp_prefetch_depth=depth, fsdp_prefetch_slot=prefetch_slot,
                             required_attention=required_attention)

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
                and (parallelism in CONTEXT_MODES or (not requested and context and max_length >= 4096))):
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
                for group in mp_groups(compatible, width):
                    yield from make('split', group)
        if nccl and mixed_precision != 'fp16':
            counts = (nproc,) if nproc is not None else range(2, len(compatible) + 1)
            for count in counts:
                if count > len(compatible):
                    continue
                yield from make('fsdp2', compatible[:count])


def recommend(cards, budget, *, goal, optimizer, batch_size, max_length, nccl,
              stage='cpt', mixed_precision='auto', tf32='auto', pipeline=None, parallelism=None, nproc=None):
    goal = 'throughput' if parallelism == 'ddp' else goal
    return choose(layouts(cards, budget, goal=goal, optimizer=optimizer, batch_size=batch_size,
                          max_length=max_length, nccl=nccl, stage=stage, mixed_precision=mixed_precision,
                          tf32=tf32, pipeline=pipeline, parallelism=parallelism, nproc=nproc), goal)


def smaller_settings(args, cards, budget, nccl, *, candidates_at=None):
    def fits(length, batch):
        if candidates_at is not None:
            return any(x.layout.spare >= 0 for x in candidates_at(length, batch))
        return recommend(cards, budget, goal=args.goal, optimizer=args.optimizer,
                         max_length=length, batch_size=batch, nccl=nccl,
                         stage=getattr(args, 'stage', 'cpt'), mixed_precision=getattr(args, 'mixed_precision', 'auto'),
                         tf32=getattr(args, 'tf32', 'auto'), pipeline=getattr(args, 'mp_pipeline', None),
                         parallelism=getattr(args, 'parallelism', None), nproc=getattr(args, 'nproc', None)) is not None

    # Preserve sequence length first; a smaller microbatch often needs only
    # one flag change. Try a single-parameter length change before changing both.
    batch = args.batch_size
    while batch > 1:
        batch //= 2
        if fits(args.max_length, batch):
            return dict(max_length=args.max_length, batch_size=batch)

    # Prefer a conventional smaller window rather than the highest number this
    # heuristic barely clears. Never emit training commands for altered settings.
    first = 1 << max(0, (args.max_length - 1).bit_length() - 1)
    for batch in dict.fromkeys((args.batch_size, 1)):
        length = first
        while length >= 64 and length > (getattr(args, 'lastkv_chunk_size', None) or 0) + 1:
            if fits(length, batch):
                return dict(max_length=length, batch_size=batch)
            length //= 2
    return None


def batching_memory_shape(length, budget, *, packing, args=None, revision=None):
    """Return a physical-token envelope for a planned microbatch.

    Packed rows contain at most ``budget`` decoder tokens (or one complete
    over-budget sample). Padded rows can be much wider than their token sum:
    ``[2048, 1]`` under a 2049-token budget occupies 4096 physical tokens.
    Use the prepared lengths when available; otherwise bound every possible
    positive-length bin rather than assuming a fixed padding multiplier.
    """
    if packing:
        return 1, max(length, budget)
    physical = None
    if args is not None and plan_eta.has_training_file(args):
        try:
            lengths, _ = batching_lengths(args, revision, max_length=length)
            decoder = tuple(value - 1 for value in lengths)
            from .variable import pack_indices

            bins = pack_indices(decoder, budget, seed=getattr(args, 'seed', 42), shuffle=False)
            physical = max((len(bin_) * max(decoder[index] for index in bin_) for bin_ in bins),
                           default=0)
        except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            physical = None
    if physical is None:
        # For n rows with maximum decoder length M, the smallest feasible token
        # sum is M + n - 1. Maximizing n * min(length, budget - n + 1) over
        # integer n gives an exact worst-case bound without iterating a huge budget.
        candidates = {1, budget, (budget + 1) // 2, (budget + 2) // 2, budget - length + 1}
        physical = max(n * min(length, budget - n + 1)
                       for n in candidates if 1 <= n <= budget)
    return 1, max(length, physical)


def report(args, torch, *, progress=None):
    if progress is not None:
        progress.update('Reading available GPU memory')
    cards, count, nccl, errors = detect(torch)
    if progress is not None:
        if cards:
            progress.finish(f'{len(cards)} usable CUDA GPU{"s" if len(cards) != 1 else ""}.')
        else:
            progress.finish('Could not read any CUDA GPU.', status='WARN')
    torch_version = getattr(torch, '__version__', None)
    cuda_build = getattr(getattr(torch, 'version', None), 'cuda', None)
    result = dict(torch_version=str(torch_version) if torch_version else None, cuda_build=cuda_build,
                  stage=args.stage, model=args.model, architecture=public_architecture(args.architecture), optimizer=args.optimizer,
                  requested_optimizer=args.optimizer, requested_max_length=args.max_length,
                  requested_parallelism=args.parallelism, requested_nproc=args.nproc,
                  max_length=args.max_length, batch_size=args.batch_size, goal=args.goal, gpus=[dict(asdict(g), peers=list(g.peers)) for g in cards],
                  notes=list(errors), recommendation=None)
    args = copy(args)
    if plan_search.compare_fused(args):
        if args.mixed_precision in ('auto', 'bf16') and any(g.bf16 for g in cards):
            args._cut_ce = result['cut_ce'] = ce.cut_availability()
        availability = ce.fused_availability()
        args._fused_ce = result['fused_ce'] = availability
        if not availability['installed']:
            action = 'is unavailable' if args.loss_backend == 'fused' else 'was not benchmarked'
            result['notes'].append(f'Liger fused CE {action}: {availability["reason"]}.')
    if args.output is not None:
        try:
            planned_output = unused_output(args.output, args.stage)
        except ValueError as error:
            result['reason'] = str(error)
            return result
        if str(planned_output) != str(args.output):
            result['notes'].append(f'{args.output} already exists; this run will train into '
                                   f'{planned_output}, the same child kai train would claim.')
    if not cards:
        result['reason'] = ('Could not read free memory on any CUDA GPU. Check that CUDA GPUs are visible, '
                            'then run ./kai doctor to diagnose the environment.')
        if torch_version and cuda_build is None:
            result['notes'].append('This PyTorch build has no CUDA support. Use the README GPU environment setup.')
        return result
    if getattr(args, 'float8', None) not in (None, 'off'):
        if not any(g.float8 for g in cards):
            result['reason'] = 'Float8 requires an NVIDIA SM90+ GPU with BF16 support.'
            return result
        result['float8'] = float8_training.resolve(args)
    if getattr(args, 'attention_backend', 'auto') in kernels.FLASH:
        if not any(args.attention_backend in kernels.choices(
                'bf16' if g.bf16 else 'fp16', [g.index]) for g in cards):
            result['reason'] = f'{args.attention_backend} requires a compatible local CUDA package and BF16 or FP16.'
            return result
    if getattr(args, 'fused_ops', None) == 'liger' and not kernels.installed('liger-kernel'):
        result['reason'] = 'Install compatible liger-kernel to use --fused-ops liger.'
        return result
    args._global_units = plan_search.global_units(args, cards)
    args._kai_batching_lengths_cache = {}
    args._kai_cpt_offsets = {}
    args._kai_bin_counts = {}
    if args.parallelism is not None:
        required = args.nproc or args.mp_size or 2
        if len(cards) < required:
            result['reason'] = f'--parallelism {args.parallelism} needs {required} readable CUDA GPUs; found {len(cards)}.'
            return result
        if args.parallelism in PROCESS_MODES and not nccl:
            result['reason'] = f'--parallelism {args.parallelism} requires NCCL for CUDA.'
            return result
        if (args.parallelism in ('ddp', 'fsdp2') and args._global_units
                and not any(args._global_units % n == 0 for n in range(2, len(cards) + 1))):
            result['reason'] = 'No available replica count divides --global-batch-size / --batch-size evenly.'
            return result
        if args.parallelism in ('fsdp2', 'cp-fsdp2') and args.mixed_precision == 'fp16':
            result['reason'] = precision.FSDP_FP16
            return result
    from .optimizer_mix import requires_muon

    muon_available = hasattr(getattr(torch, 'optim', None), 'Muon')
    needs_muon = requires_muon(args.optimizer, getattr(args, 'optimizer_mix', None))
    if args.optimizer == 'mix':
        result['optimizer_mix'] = args.optimizer_mix
    if needs_muon and not muon_available:
        result['reason'] = 'Muon is unavailable in this PyTorch build; run the documented environment setup.'
        return result
    if args.mixed_precision == 'bf16' and not any(g.bf16 for g in cards):
        result['reason'] = (precision.BF16_WARNING +
                            ' Re-run plan with --mixed-precision auto or off; FP16 may overflow.')
        return result
    if args.mixed_precision == 'fp16' and not any(g.fp16 for g in cards):
        result['reason'] = 'No visible GPU supports FP16. Re-run plan with --mixed-precision off.'
        return result
    if args.tf32 == 'on' or (args.tf32 == 'off' and any(g.tf32 for g in cards)):
        try:
            precision.resolve_tf32(precision.Capabilities(False, False, any(g.tf32 for g in cards)), args.tf32)
        except ValueError as error:
            result['reason'] = str(error)
            return result
    allowed = plan_choices.optimizer_order(args.stage, args.optimizer, muon_available=muon_available,
                                           native_bf16=any(g.bf16 for g in cards))
    model_args = copy(args)
    model_args.optimizer, model_args.optimizer_candidates = allowed[0], allowed
    if progress is not None:
        progress.stage(2, 'Model shape', 'Reading configuration (no model weights)')
    revision, metadata = model_budget(model_args, torch)
    if result.get('float8') and metadata.get('float8'):
        result['float8'].update(metadata['float8'])
    if args.parallelism in CONTEXT_MODES:
        from kai_model.context_parallel import validate_config
        # A smaller world can be valid even if the largest one is not.
        # An explicitly fixed world must pass with its actual head counts.
        counts = (args.nproc,) if args.nproc else range(2, len(cards) + 1)
        for count in counts:
            try:
                validate_config(metadata.get('config', {}), count)
                break
            except ValueError as error:
                reason = str(error)
        else:
            result['reason'] = reason
            return result
    args._trial_revision = revision
    if progress is not None:
        progress.finish('Model dimensions ready.')
        progress.stage(3, 'Memory fit', 'Estimating VRAM for allowed layouts')
    budgets = metadata.get('by_optimizer', {allowed[0]: metadata})

    planning_goal = 'throughput' if args.parallelism == 'ddp' else args.goal
    memory_shapes = {}

    @lru_cache(maxsize=None)
    def local_flash(mixed, indices):
        return kernels.for_model(metadata.get('config') or {}, mixed, indices)

    def candidates_at(length, batch=None):
        choices = batch_search.strategies(args, length, revision) if batch is None else ()
        for batches in choices or (None,):
            options = batches.options(args) if batches else args
            for item in for_strategy(options, length, batch or options.batch_size):
                if batches:
                    item = replace(item, layout=replace(item.layout, batches=batches))
                yield item

    def for_strategy(args, length, batch):
        if args.parallelism in CONTEXT_MODES and not execution.supports_context(args):
            return
        if getattr(args, 'attention_backend', 'auto') in kernels.FLASH and args.packing == 'bfd':
            return
        token_batching = args.packing == 'bfd' or args.token_budget is not None

        def token_shape(mode, layout_cards):
            replicas = len(layout_cards) if mode in ('ddp', 'fsdp2') else 1
            accumulation = (max(1, args._global_units // replicas) if args._global_units else
                            args.gradient_accumulation or plan_eta.TRAIN_ACCUMULATION)
            policy = batching_policy(args, world=replicas, accumulation=accumulation)
            key = (length, policy.token_budget, policy.packing, policy.bucket)
            if policy.bucket and key not in memory_shapes:
                rows = bucket_row_limit(args, revision, length, policy.token_budget)
                memory_shapes[key] = (1, max(length, policy.token_budget), rows)
            if key not in memory_shapes:
                memory_shapes[key] = batching_memory_shape(
                    length, policy.token_budget, packing=policy.packing,
                    args=args, revision=revision)
            return memory_shapes[key]

        # CE policy search is layout-independent. Use the largest local-token
        # envelope (single rank) so global budgets remain conservative there,
        # while each actual layout gets its exact world-resolved shape below.
        policy_batch, policy_length = (token_shape('single', ())[:2] if token_batching else (batch, length))
        for kind in allowed:
            if kind not in budgets:
                continue
            units = args._global_units
            if getattr(args, 'global_batch_size', None):
                if args.global_batch_size % batch:
                    continue
                units = args.global_batch_size // batch

            def project(policy, *, modes=None):
                profile = dict(budgets[kind], linear_ce=policy, global_units=units)
                for layout in layouts(cards, profile, goal=planning_goal, optimizer=kind, batch_size=batch, modes=modes,
                                      max_length=length, nccl=nccl, stage=args.stage,
                                      mixed_precision=args.mixed_precision, tf32=args.tf32, pipeline=args.mp_pipeline,
                                      parallelism=args.parallelism, nproc=args.nproc,
                                      token_batching=token_batching, mp_size=args.mp_size,
                                      accumulation=units or args.gradient_accumulation,
                                      activation_checkpointing=args.activation_checkpointing,
                                      auto_activations=args._auto_activations and not args.no_benchmark,
                                      context=execution.supports_context(args),
                                      flash=getattr(args, 'attention_backend', 'auto') in kernels.FLASH,
                                      flash_rescue=(local_flash if getattr(args, 'attention_backend', 'auto') == 'auto'
                                                    and args.packing != 'bfd' and profile.get('linear_ce') else None),
                                      fsdp_prefetch_depth=getattr(args, 'fsdp_prefetch_depth', None),
                                      measure=not args.no_benchmark, fsdp_policy=args.fsdp_policy,
                                      activation_offload_mib=args.activation_offload_mib,
                                      token_memory_shape=token_shape if token_batching else None):
                    if units and units % layout.replicas:
                        continue
                    if getattr(args, 'attention_backend', 'auto') in kernels.FLASH:
                        if args.attention_backend not in local_flash(
                                layout.mixed_precision, tuple(card.index for card in layout.cards)):
                            continue
                    if layout.mp_pipeline and (units == 1 or getattr(args, 'gradient_accumulation', None) == 1):
                        continue
                    yield layout

            choices = plan_search.policies(args, budgets[kind].get('linear_ce'), policy_length, policy_batch)
            for layout in plan_search.ce_layouts(args, choices, project):
                yield plan_choices.Candidate(kind, layout)

    lengths = plan_choices.context_lengths(args.max_length, metadata.get('context_limit', plan_choices.CONTEXT_TARGET))
    if size := getattr(args, 'lastkv_chunk_size', None):
        lengths = tuple(length for length in lengths if length > size + 1)
        if not lengths:
            raise ValueError('LastKV needs a longer context. Set --max-length above --lastkv-chunk-size + 1')
    decision = plan_choices.select_windows(lengths, candidates_at, goal=planning_goal, preference=allowed,
                                           automatic_precision=args.mixed_precision == 'auto')
    best = decision.choice
    closest = max(decision.candidates, key=lambda x: x.layout.spare, default=None)
    winner_or_closest = best or closest
    requested_optimizer, requested_length = args.optimizer, args.max_length
    args.optimizer = winner_or_closest.optimizer if winner_or_closest is not None else allowed[0]
    args.max_length = decision.max_length
    budget = budgets[args.optimizer]
    if budget.get('linear_ce'):
        result['linear_ce'] = (winner_or_closest.layout.linear_ce if winner_or_closest else None) or budget['linear_ce']
        if budget['linear_ce']['backend'] == 'fused' and (
                args.no_benchmark or planning_goal != 'throughput' or args.stage != 'cpt'):
            result['notes'].append('Experimental Liger CE uses a conservative full projection allowance.')
    candidates = [item.layout for item in decision.candidates if item.optimizer == args.optimizer]
    layout = best.layout if best else None
    if args.goal == 'throughput' and winner_or_closest:
        result['ce_candidates'] = [
            dict(mode=x.mode, mp_pipeline=x.mp_pipeline, linear_ce=x.linear_ce,
                 batching=x.batches.label if x.batches else None, gpus=[g.index for g in x.cards],
                 mixed_precision=x.mixed_precision, tf32=x.tf32, required_bytes=[p.required for p in x.peaks],
                 spare_bytes=x.spare, status='eligible' if x.spare >= 0 else 'insufficient_vram')
            for x in plan_search.representatives(candidates, winner_or_closest.layout, args.goal)]
    if getattr(args, 'mtp', False):
        result['mtp'] = mtp_config.from_args(args)
    if size := getattr(args, 'lastkv_chunk_size', None):
        shape = budget['shape']
        layers = shape.layer_types.count('full_attention')
        result['lastkv'] = dict(chunk_size=size, chunks=(args.max_length - 2) // size + 1,
                                full_attention_layers=layers, gate_parameters=(layers - 1) * shape.kv_heads)
        result['notes'].append('LastKV changes attention history. Training retains differentiable chunk states. '
                               'The long-term inference KV ratio does not predict peak training VRAM.')
    if getattr(args, 'esc', False):
        result['esc'] = dict(parameters=len(budget['shape'].layer_types))
        result['notes'].append('ESC injects once per physical layer and uses serial MP for split models.')
    if getattr(args, 'block_attnres', False):
        shape = budget['shape']
        boundaries = len(shape.layer_types) // 4 - 1
        result['block_attnres'] = dict(boundaries=boundaries, parameters=boundaries * (shape.hidden + 1))
        result['notes'].append('Block AttnRes reads once per four-layer boundary and uses serial MP for split models.')
    if getattr(args, 's0', False):
        shape = budget['shape']
        layer_count = len(shape.s0_layers)
        result['s0'] = dict(layers=layer_count, parameters=layer_count * shape.delta_heads * shape.delta_key_dim * shape.delta_value_dim)
        result['notes'].append('S0 trains one initial state per physical Gated DeltaNet layer, shared across Loop visits.')
    if getattr(args, 'gated_residual', False):
        shape = budget['shape']
        result['gated_residual'] = dict(modules=2 * len(shape.layer_types),
                                        parameters=4 * shape.hidden * len(shape.layer_types))
    if getattr(args, 'ple', False):
        shape = budget['shape']
        added = 2 * ple_config.ROWS * ple_config.WIDTH + 4 * shape.hidden * ple_config.WIDTH * len(shape.ple_layers)
        result['ple'] = dict(groups=[i // 4 + 1 for i in shape.ple_layers], layers=list(shape.ple_layers),
                             rows_per_order=ple_config.ROWS, width_per_order=ple_config.WIDTH, added_parameters=added)
        result['notes'].append(f'PLE adds {added:,} parameters and uses serial MP, not MP pipeline.')
    display_profile = (budget.get('fp32_muon') or budget) if (
        winner_or_closest and getattr(winner_or_closest.layout, 'muon_compute_dtype', None) == 'fp32') else budget
    result.update(revision=revision, parameters=budget['parameters'], single_floor_bytes=sum(display_profile['single']),
                  optimizer=args.optimizer, max_length=args.max_length)
    if public_architecture(args.architecture) == 'loop':
        counts = getattr(budget.get('shape'), 'checkpoint_groups', ())
        shape = budget['shape']
        visits = [shape.layer_types[i] for group in counts for i in group]
        result['architecture_work'] = dict(physical_layers=len(shape.layer_types), logical_layers=len(visits),
                                           loop_layers=sum(len(core) for core in shape.dual_cores),
                                           cache_slots=len(visits),
                                           delta_visits=visits.count('linear_attention'),
                                           attention_visits=visits.count('full_attention'),
                                           gate_updates=len(shape.dual_cores), cores=list(map(list, shape.dual_cores)))
        if getattr(args, 'loop_lora', False):
            result['loop_lora'] = dict(rank=shape.loop_lora_rank, layers=list(shape.loop_lora_layers),
                                       parameters=shape.loop_lora_parameters)
            result['loop_rmsnorm'] = dict(modules=shape.loop_rmsnorm_parameters // shape.hidden,
                                           parameters=shape.loop_rmsnorm_parameters)
    if best and requested_optimizer == 'auto':
        result['optimizer_reason'] = plan_choices.OPTIMIZER_REASONS[args.optimizer]
    if best and requested_length is None and args.max_length != plan_choices.CONTEXT_TARGET:
        result['automatic_context_target'] = plan_choices.CONTEXT_TARGET
    result['notes'].append('Shape-based VRAM estimate, not a CUDA measurement. Includes full-length training '
                           'backward (including logits/loss), optimizer update and extra safety margin. '
                           'Model/data access and runtime errors unrelated to VRAM are not checked.')
    if layout and layout.batches:
        result['notes'].append('Trials share a sample of prepared lengths or fixed synthetic rows. '
                               'Estimates only prioritize candidates. Timed updates determine throughput.')
    elif args.token_budget is not None and args.packing is None:
        args.packing = 'bucket'
    comparison = None
    chosen = {}
    if layout is not None:
        if progress is not None:
            progress.finish('Found a layout with enough estimated VRAM.')
        layout, comparison = compare_layouts(args, layout, candidates, budget, count, progress=progress)
        if comparison is None and progress is not None:
            why = 'Disabled by --no-benchmark.' if args.no_benchmark else 'No eligible layouts to compare.'
            progress.finish(why, status='SKIP', stage=(4, 'Layout trials'))
        if comparison is not None:
            result['benchmark'] = comparison
            screening = comparison.pop('screening', None)
            if screening and result.get('ce_candidates'):
                for item, decision in zip(result['ce_candidates'], screening, strict=True):
                    item.update(decision)
            if comparison.get('gdn_fallback'):
                args.gdn_kernels = result['gdn_kernels'] = 'off'
                result['notes'].append('Automatic GDN probe timed out. All timings and the command use PyTorch GDN.')
            chosen = next((trial for trial in comparison['runs'] if trial.get('selected')), {})
            if chosen.get('varlen'):
                result['varlen'] = chosen['varlen']
                for kind, row in chosen['varlen'].items():
                    setattr(args, 'varlen_' + kind, row['backend'])
            if len({run['trial_global_batch_size'] for run in comparison['runs']
                    if not run.get('screening_only')}) > 1:
                result['batch_warning'] = ('Fixed per-rank accumulation gives different global batches. '
                                           'Use --global-batch-size for equal work per update.')
            if layout is None:
                result.pop('linear_ce', None)
                result['reason'] = 'None of the tested layouts completed the synthetic training trial.'
    args.activation_checkpointing = result['activation_checkpointing'] = chosen.get(
        'activation_checkpointing', layout.activation_checkpointing if layout else args.activation_checkpointing)
    args.h2d_prefetch = result['h2d_prefetch'] = chosen.get('h2d_prefetch', 'on' if args.h2d_prefetch == 'on' else 'off')
    if layout is not None and layout.mode == 'fsdp2':
        args.fsdp_policy = result['fsdp_policy'] = layout.fsdp_policy
        args.fsdp_prefetch_depth = result['fsdp_prefetch_depth'] = layout.fsdp_prefetch_depth
    args.compile_mode = result['compile_mode'] = chosen.get('compile_mode', 'off')
    args.attention_backend = result['attention_backend'] = chosen.get(
        'attention_backend', (layout and layout.required_attention) or getattr(args, 'attention_backend', 'auto'))
    fused_ops = getattr(args, 'fused_ops', 'auto')
    args.fused_ops = result['fused_ops'] = chosen.get('fused_ops', 'torch' if fused_ops == 'auto' else fused_ops)
    if layout is not None and layout.mode in ('cp', 'ddp'):
        args.ddp_batched_grad_copy = result['ddp_batched_grad_copy'] = bool(
            chosen.get('ddp_batched_grad_copy', getattr(args, 'ddp_batched_grad_copy', False)))
    if layout is not None and layout.mode in CONTEXT_MODES:
        from kai_model.context_parallel import validate_config
        result['context_parallel'] = validate_config(budget['config'], len(layout.cards))
    if layout is not None and layout.batches:
        args = layout.batches.options(args)
        result['batch_size'] = args.batch_size
    if layout is not None and (args.goal == 'throughput' or args._global_units):
        args.gradient_accumulation = chosen.get('gradient_accumulation', plan_search.accumulation(args, layout))
        result.update(gradient_accumulation=args.gradient_accumulation,
                      global_batch_size=args.batch_size * layout.replicas * args.gradient_accumulation)
        if layout.linear_ce:
            result['linear_ce'] = layout.linear_ce
        if comparison:
            result['tokens_per_second'] = chosen['tokens_per_second']
            result['trial_global_batch_size'] = chosen['trial_global_batch_size']
    if layout is not None:
        accumulation = args.gradient_accumulation or plan_search.accumulation(args, layout)
        policy = batching_policy(args, world=layout.replicas, accumulation=accumulation)
        if policy is not None:
            result.pop('global_batch_size', None)
            result['batching'] = policy.record()
            metrics = batching_metrics(args, revision, policy, world=layout.replicas,
                                       accumulation=accumulation)
            if metrics is not None:
                result['batching_metrics'] = metrics
    eta_stage = (5, 'Training time')
    if comparison is not None:
        if progress is not None and progress.stages >= 5:
            progress.stage(*eta_stage, 'Counting the prepared training tokens')
        result['training_time'] = plan_eta.report(args, revision, comparison)
        if progress is not None and progress.stages >= 5:
            estimated = result['training_time']['status'] == 'estimated'
            progress.finish('Estimated time from measured throughput.' if estimated else 'No time estimate available.',
                            status='OK' if estimated else 'SKIP')
    elif plan_eta.has_training_file(args):
        result['training_time'] = dict(status='unavailable', reason='No layout was timed.',
                                       data_supplied=args.data is not None)
        if progress is not None and progress.stages >= 5:
            progress.finish('No layout was timed.', status='SKIP', stage=eta_stage)
    result['layout_options'] = layout_options(args, candidates, layout, comparison, nccl=nccl, cards=cards)
    if comparison and layout is None:
        return result
    result['precision_warnings'] = []
    if not any(g.bf16 for g in (layout.cards if layout else cards)):
        result['precision_warnings'].append(precision.BF16_WARNING)
    if layout is None:
        if args.mixed_precision == 'fp16' and nccl and len(cards) > 1:
            result['precision_warnings'].append(precision.FSDP_FP16)
        result['reason'] = (f'No compatible GPU set can run the requested --parallelism {args.parallelism}.'
                            if args.parallelism and not candidates else
                            'No supported CUDA layout has enough free memory for the estimated peak plus safety margin.')
        if candidates:
            result['closest_layout'] = layout_report(max(candidates, key=lambda x: x.spare))
            if progress is not None:
                progress.update('Checking whether a smaller context or batch fits')
            if alternative := smaller_settings(args, cards, budget, nccl, candidates_at=candidates_at):
                result['alternative_settings'] = alternative
                result['notes'].append('A smaller setting cleared the estimate. The requested settings were not changed.')
            else:
                result['notes'].append('Free GPU memory, use a GPU with more VRAM, or choose a smaller model, '
                                       'then rerun ./kai plan.')
        if len({gpu.bf16 for gpu in cards}) > 1:
            result['notes'].append('A multi-GPU layout uses devices with matching native BF16 support.')
        if progress is not None:
            progress.finish('No layout fits the requested settings.', status='WARN')
            progress.finish('No layout cleared the VRAM estimate.', status='SKIP', stage=(4, 'Layout trials'))
        return result

    reasons = {
        'single': 'One GPU clears the estimated peak with safety margin; no multi-GPU communication is needed.',
        'ddp': 'Throughput requested, and every selected GPU clears the estimated peak with safety margin.',
        'cp': 'Split sequences across GPUs with one replicated model and optimizer per GPU.',
        'cp-fsdp2': 'Shard both sequence activations and model training state over the selected GPUs.',
        'split': f'Split one model across {len(layout.cards)} GPUs with VRAM headroom on every stage.',
        'fsdp2': 'Shard optimizer state, weights and gradients; every rank clears the estimated peak with safety margin.',
    }
    result.update(layout_report(layout), recommendation=layout.mode, reason=reasons[layout.mode],
                  reserve_bytes=max(p.margin for p in layout.peaks), roomy=True,
                  recommended_usage=command(args, revision, layout, count, os.environ.get('CUDA_VISIBLE_DEVICES')))
    if layout.mode == 'split' and layout.cuts and 'architecture_work' in result:
        ranges = mp_layout.intervals(len(shape.layer_types), layout.cuts)
        result['architecture_work']['split_layer_visits'] = [sum(a <= g[0] < b for g in counts) for a, b in ranges]
        result['architecture_work']['split_before_layer'] = layout.cuts[0] if len(layout.cuts) == 1 else list(layout.cuts)
    if layout.mixed_precision == 'fp16':
        result['precision_warnings'].append(precision.FP16_WARNING)
    elif not all(g.bf16 for g in layout.cards) and all(g.fp16 for g in layout.cards):
        if layout.mode == 'fsdp2':
            result['precision_warnings'].append(precision.FSDP_FP16)
        else:
            result['precision_warnings'].append('FP16 is available as an opt-in. ' + precision.FP16_WARNING)
    if not layout.tf32 and args.tf32 == 'auto':
        reason = ('NVIDIA_TF32_OVERRIDE=0 disables TF32.' if os.environ.get('NVIDIA_TF32_OVERRIDE') == '0'
                  else 'TF32 is not supported by every selected GPU.')
        result['notes'].append(reason)
    if args.data is None:
        result['notes'].append(f'Replace data/{args.stage} with your prepared data directory if it differs.')
    return result


def main(argv=None):
    from . import wsd
    from .arguments import add_token_batching_options, check_token_batching_args

    parser = argparse.ArgumentParser(
        prog='kai plan', description='Detect visible CUDA GPUs and recommend a command for fresh full CPT/SFT.')
    parser.add_argument('stage', nargs='?', choices=('cpt', 'sft'), default='cpt',
                        help='fresh full-weight training stage (default: cpt)')
    precision.add_options(parser, planner=True)
    add_compile_workers(parser)
    add_parallelism_option(parser, planner=True)
    mp_pipeline.add_option(parser, argparse)
    mtp_config.add_options(parser)
    loss_config.add_options(parser)
    from kai_model.architecture_config import add_residual_options
    from .model_flags import add_lastkv_option, check_lastkv

    from . import model_preset
    model_preset.add_option(parser)
    add_lastkv_option(parser)
    add_residual_options(parser)
    ple_config.add_options(parser)
    parser.add_argument('--nproc', type=int, metavar='N',
                        help='fix the number of GPUs for --parallelism ddp, cp, cp-fsdp2 or fsdp2')
    parser.add_argument('--model', default=qwen.MODEL_ID, help='default: pinned Qwen3.5-2B (Instruct)')
    parser.add_argument('--revision', metavar='REF',
                        help='Hub commit, tag or branch; omitted: pinned built-ins, latest for other Hub models, '
                             'no revision for local folders')
    add_loop_option(parser)
    add_loop_layers_option(parser)
    parser.add_argument('--optimizer', choices=plan_choices.OPTIMIZERS, default='auto',
                        help='picks by stage and GPU fit (default: auto); any named optimizer is fixed')
    from . import optimizer_mix

    optimizer_mix.add_option(parser)
    parser.add_argument('--goal', choices=('auto', 'fit', 'throughput'), default='auto',
                        help='auto uses throughput with benchmarks, otherwise fit. '
                             'Fit favors fewer GPUs. Throughput compares eligible CE backends '
                             'across eligible GPU layouts by aggregate tokens/s')
    parser.add_argument('--compare-fused', action=argparse.BooleanOptionalAction, default=None,
                        help='include installed Liger fused CE and BF16 Cut CE in throughput trials '
                             '(default: automatic for unpinned CPT with BF16 or FP32)')
    parser.add_argument('--compare-streamed', action=argparse.BooleanOptionalAction, default=None,
                        help='time single-pass PyTorch CE when it changes the memory tradeoff (auto for CPT)')
    parser.add_argument('--max-length', type=int, metavar='N',
                        help='fixed context length; omit to try 2048 and shorter windows as needed')
    parser.add_argument('--batch-size', type=int, metavar='N',
                        help='fix examples per device. Throughput tunes legal microbatch sizes when omitted')
    add_token_batching_options(parser)
    execution.add_options(parser, runtime=True, planner=True)
    parser.add_argument('--benchmark-cache', type=Path, metavar='DIR',
                        help='reuse matching timings after a successful live warmup and VRAM check')
    parser.add_argument('--gdn-kernels', choices=('auto', 'off'), default='auto')
    parser.add_argument('--require-gdn-kernels', action='store_true')
    parser.add_argument('--attention-backend', choices=kernels.ATTENTION, default='auto')
    parser.add_argument('--data', metavar='DIR',
                        help='prepared directory for trainee command and time estimate (default: data/<stage>)')
    parser.add_argument('--epochs', type=int, default=1, metavar='N', help='full passes in the estimate (default: 1)')
    parser.add_argument('--max-steps', type=int, metavar='N', help='cap optimizer updates in the estimate and command')
    wsd.add_options(parser)
    batches = parser.add_mutually_exclusive_group()
    batches.add_argument('--gradient-accumulation', type=int, metavar='N',
                         help='fix microbatches per rank for trials and training (global batch can vary by layout)')
    batches.add_argument('--global-batch-size', type=int, metavar='N',
                         help='fix examples per update across layouts for trials and training')
    parser.add_argument('--seed', type=int, default=plan_eta.TRAIN_SEED, metavar='N',
                        help='training shuffle seed (default: 42)')
    from .engine.policy import parse_eval_batch_size, parse_positive_int

    parser.add_argument('--validation-config', type=Path, metavar='PATH',
                        help='YAML multi-dataset validation config to forward to kai train')
    parser.add_argument('--validation-tokens', type=parse_positive_int, metavar='N',
                        help='hard supervised-token cap for Quick validation')
    parser.add_argument('--eval-batch-size', type=parse_eval_batch_size, default=None, metavar='N|auto',
                        help='validation-only batch size; auto probes a safe complete batch')
    parser.add_argument('--output', metavar='DIR',
                        help='exact output path, must not exist; omit for first free runs/<stage>-01, -02, etc.')
    parser.add_argument('--no-benchmark', action='store_true',
                        help='use VRAM estimates only; skip synthetic training trials')
    from .planning.budget import DEFAULT_SECONDS
    parser.add_argument('--budget-seconds', type=parse_positive_int, default=DEFAULT_SECONDS, metavar='SECONDS',
                        help=f'total trial budget including worker startup, warm-up and rechecks (default: {DEFAULT_SECONDS}s)')
    from .plan_benchmark import STARTUP_TIMEOUT, TIMEOUT
    parser.add_argument('--benchmark-startup-timeout', type=int, default=STARTUP_TIMEOUT, metavar='SECONDS',
                        help=f'per-layout setup and warm-up limit (default: {STARTUP_TIMEOUT}s)')
    parser.add_argument('--benchmark-timeout', type=int, metavar='SECONDS',
                        help=f'per-layout timed updates limit (default: {TIMEOUT}s, scaled for accumulation)')
    display = parser.add_mutually_exclusive_group()
    display.add_argument('--details', action='store_true', help='show per-GPU estimates and notes after the summary')
    display.add_argument('--json', action='store_true', help='print a machine-readable plan')
    args = parser.parse_args(argv)
    if args.goal == 'auto':
        args.goal = 'fit' if args.no_benchmark else 'throughput'
    args._auto_activations = args.activation_checkpointing == 'auto'
    if args._auto_activations:
        args.activation_checkpointing = 'full'
    if args.h2d_prefetch == 'on' and args.parallelism is None and args.mp_pipeline is None:
        args.mp_pipeline = False
    args._fixed_batch = args.batch_size is not None
    if not args._fixed_batch:
        args.batch_size = 1
    if args.validation_tokens is not None and args.validation_config is None:
        parser.error('--validation-tokens requires --validation-config')
    check_token_batching_args(parser, args)
    execution.check(parser, args)
    if args.require_gdn_kernels and args.gdn_kernels == 'off':
        parser.error('--require-gdn-kernels conflicts with --gdn-kernels off')
    if args.packing != 'bfd' and 'native' in (args.varlen_attention, args.varlen_gdn) and not args.validation_config:
        parser.error('native varlen requires --packing bfd or padding-free validation')
    check_loop_layers(parser, args)
    check_lastkv(parser, args)
    check_compile_workers(parser, args)
    wsd.check_args(parser, args)
    optimizer_mix.check_args(parser, args)
    mtp_config.check_args(parser, args)
    loss_config.check_args(parser, args)
    if args.compile_mode in ('block', 'mlp') and (args.goal != 'throughput' or args.no_benchmark):
        parser.error('Compile comparisons require --goal throughput with benchmarks enabled')
    mp_layout.check(parser, args)
    if args.compare_fused and args.goal != 'throughput':
        parser.error('--compare-fused requires --goal throughput')
    if args.compare_streamed and (args.goal != 'throughput' or args.no_benchmark or args.mixed_precision == 'fp16'
                                  or args.loss_backend not in (None, 'auto')
                                  or args.logit_chunk_size not in (None, 'auto')):
        parser.error('--compare-streamed requires timed throughput, FP32 or BF16 and automatic CE')
    if args.compare_fused and args.no_benchmark:
        parser.error('--compare-fused requires synthetic trials; omit --no-benchmark')
    if args.compare_fused and args.mixed_precision == 'fp16':
        parser.error('--compare-fused requires BF16 or FP32; fused CE does not support FP16')
    if args.ple_groups is not None:
        try:
            args.ple_groups = ','.join(map(str, ple_config.groups(args.ple_groups)))
        except ValueError as error:
            parser.error(str(error))
        if not args.ple:
            parser.error('--ple-groups requires --ple')
    if args.block_attnres and (args.parallelism == 'mp-pipeline' or args.mp_pipeline is True):
        parser.error('--block-attnres requires serial MP, use --parallelism mp')
    if (args.packing == 'bfd' or args.token_budget is not None) and (args.parallelism == 'mp-pipeline' or args.mp_pipeline is True):
        parser.error('token batching does not support --parallelism mp-pipeline; use single, DDP, FSDP2 or serial MP')
    if (args.packing == 'bfd' or args.token_budget is not None) and args.global_batch_size is not None:
        parser.error('token batching cannot be combined with --global-batch-size; use --gradient-accumulation')
    if args.esc and (args.parallelism == 'mp-pipeline' or args.mp_pipeline is True):
        parser.error('--esc requires serial MP, use --parallelism mp')
    if args.ple and (args.parallelism == 'mp-pipeline' or args.mp_pipeline is True):
        parser.error('PLE uses Dense or Loop, with serial MP rather than MP pipeline')
    if args.benchmark_startup_timeout < 1 or (args.benchmark_timeout is not None and args.benchmark_timeout < 1):
        parser.error('benchmark timeout settings must be at least one second')
    if any(x is not None and x < 1 for x in (args.epochs, args.max_steps, args.gradient_accumulation)):
        parser.error('--epochs, --max-steps and --gradient-accumulation must be positive')
    if args.gradient_accumulation == 1 and (args.parallelism == 'mp-pipeline' or args.mp_pipeline is True):
        parser.error('MP pipeline requires at least two microbatches per update')
    if args.mtp and (args.parallelism == 'mp-pipeline' or args.mp_pipeline is True):
        parser.error('MTP can use serial MP, DDP or FSDP2, not --parallelism mp-pipeline')
    if args.parallelism is not None and args.mp_pipeline is not None:
        parser.error('--parallelism cannot be combined with the old --[no-]mp-pipeline flags')
    if args.nproc is not None and (args.parallelism not in PROCESS_MODES or args.nproc < 2):
        parser.error('--nproc needs --parallelism ddp, cp, cp-fsdp2 or fsdp2 and a value of at least 2')
    if (args.max_length is not None and args.max_length < 2) or args.batch_size < 1:
        parser.error('--max-length must be at least 2 and --batch-size must be positive')
    if args.global_batch_size is not None:
        if args.global_batch_size < 1 or args.global_batch_size % args.batch_size:
            parser.error('--global-batch-size must be a positive multiple of --batch-size')
        units = args.global_batch_size // args.batch_size
        if args.nproc and args.parallelism not in CONTEXT_MODES and units % args.nproc:
            parser.error('--global-batch-size must be divisible by --batch-size times --nproc')
        if units == 1 and (args.parallelism in ('ddp', 'fsdp2', 'mp-pipeline') or args.mp_pipeline):
            parser.error('the requested parallelism needs at least two batches per global update')
    stages = 5 if not args.no_benchmark and plan_eta.has_training_file(args) else 4
    with CommandProgress('Plan', stages, enabled=not args.json, transient=True) as progress:
        progress.stage(1, 'Python & CUDA', 'Importing PyTorch')
        try:
            import torch
        except (ImportError, OSError):
            progress.finish('PyTorch import failed.', status='FAIL')
            progress.clear()
            parser.exit(1, 'PyTorch could not be imported. Activate .venv or follow the README environment setup.\n')
        try:
            result = report(args, torch, progress=progress)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            progress.finish('Could not prepare a training plan.', status='FAIL')
            progress.clear()
            parser.exit(1, f'Could not estimate training memory: {error}\n')
        if result.get('recommendation'):
            progress.dismiss()
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print_report(result, details=args.details, default_data=args.data is None)
    return result
