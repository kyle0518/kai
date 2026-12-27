"""Recommend one CUDA layout for a fresh full CPT/SFT run."""
from copy import copy
import gc
import json
import os

from kai_model import ce, mtp_config, ple_config
from kai_model.architecture_config import public_architecture
from . import mp_layout, plan_eta, plan_search, precision, qwen
from .arguments import CONTEXT_MODES
from .plan_memory import GIB, Shape, estimate, fsdp_state, stage_estimator
from .progress_style import CommandProgress
from .planning import choices as plan_choices
from .planning.batching import batching_lengths, batching_metrics, batching_policy, batching_update_budget
from .planning.candidates import layouts as enumerate_layouts, mp_groups
from .planning.commands import command, next_child, unused_output
from .planning.display import gib, print_details, print_other_options, print_report, print_training_time
from .planning.hardware import (
    GPU, detect, model_budget, model_revision, pinned_text_config, reclaim_unused_memory, selected_visibility,
)
from .planning.layouts import MODES, Layout, choose, layout_options, layout_report, option_name
from .planning.options import parse as parse_options
from .planning.preflight import compatible_model, eligible_optimizers, inventory
from .planning.search import SearchSpace
from .planning.trials import compare_layouts


# Keep the historical facade names available for callers that patch planner primitives.
def layouts(cards, budget, *, goal, optimizer, batch_size, max_length, nccl,
            stage='cpt', mixed_precision='auto', tf32='auto', pipeline=None, parallelism=None, nproc=None,
            token_batching=False, token_memory_shape=None, mp_size=None, accumulation=None,
            activation_checkpointing='full', activation_offload_mib=0, auto_activations=False, measure=True,
            fsdp_policy=None, modes=None, context=False, flash=False, fsdp_prefetch_depth=None, flash_rescue=None):
    """Compatibility entry point; keep the injectable estimator patchable here."""
    return enumerate_layouts(
        cards, budget, goal=goal, optimizer=optimizer, batch_size=batch_size, max_length=max_length, nccl=nccl,
        stage=stage, mixed_precision=mixed_precision, tf32=tf32, pipeline=pipeline, parallelism=parallelism,
        nproc=nproc, token_batching=token_batching, token_memory_shape=token_memory_shape, mp_size=mp_size,
        accumulation=accumulation, activation_checkpointing=activation_checkpointing,
        activation_offload_mib=activation_offload_mib, auto_activations=auto_activations, measure=measure,
        fsdp_policy=fsdp_policy, modes=modes, context=context, flash=flash,
        fsdp_prefetch_depth=fsdp_prefetch_depth, flash_rescue=flash_rescue, forecast_memory=estimate)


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
    result = inventory(args, torch, cards, errors)
    args = copy(args)
    allowed = eligible_optimizers(args, torch, cards, nccl, result)
    if allowed is None:
        return result
    model_args = copy(args)
    model_args.optimizer, model_args.optimizer_candidates = allowed[0], allowed
    if progress is not None:
        progress.stage(2, 'Model shape', 'Reading configuration (no model weights)')
    revision, metadata = model_budget(model_args, torch)
    if not compatible_model(args, metadata, cards, result):
        return result
    args._trial_revision = revision
    if progress is not None:
        progress.finish('Model dimensions ready.')
        progress.stage(3, 'Memory fit', 'Estimating VRAM for allowed layouts')
    planning_goal = 'throughput' if args.parallelism == 'ddp' else args.goal
    search = SearchSpace(args, cards, nccl, revision, metadata, allowed,
                         layouts=layouts, memory_shape=batching_memory_shape)
    decision = search.select()
    candidates_at = search.candidates_at
    budgets = search.budgets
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
    parser, args = parse_options(argv)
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
