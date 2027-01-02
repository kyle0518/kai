"""Build a Plan recommendation from environment, model, and candidate evidence."""
from copy import copy, deepcopy
import os
from types import SimpleNamespace

from kai_model import mtp_config, ple_config
from kai_model.architecture_config import public_architecture

from .. import mp_layout, plan_eta, plan_search, precision
from ..arguments import CONTEXT_MODES
from . import budget as trial_budget, choices as plan_choices
from .batching import batching_memory_shape, batching_metrics, batching_policy, bucket_row_limit
from .candidates import layouts as candidate_layouts
from .commands import command, unused_output
from .hardware import detect, model_budget
from .layouts import layout_options, layout_report, recommend
from .preflight import compatible_model, eligible_optimizers, inventory, output_checker_scope
from .search import SearchSpace, smaller_settings
from .trials import compare_layouts


def default_hooks():
    """Return the production dependencies; the public facade supplies its patchable names."""
    return SimpleNamespace(
        copy_fn=copy,
        detect=detect,
        inventory=inventory,
        eligible_optimizers=eligible_optimizers,
        model_budget=model_budget,
        compatible_model=compatible_model,
        search_space=SearchSpace,
        layouts=candidate_layouts,
        batching_memory_shape=batching_memory_shape,
        batching_policy=batching_policy,
        batching_metrics=batching_metrics,
        bucket_row_limit=bucket_row_limit,
        compare_layouts=compare_layouts,
        smaller_settings=smaller_settings,
        command=command,
        unused_output=unused_output,
        layout_options=layout_options,
        layout_report=layout_report,
        public_architecture=public_architecture,
    )


def report(args, torch, *, progress=None, hooks=None):
    h = hooks or default_hooks()
    if progress is not None:
        progress.update('Reading available GPU memory')
    cards, count, nccl, errors = h.detect(torch)
    if progress is not None:
        if cards:
            progress.finish(f'{len(cards)} usable CUDA GPU{"s" if len(cards) != 1 else ""}.')
        else:
            progress.finish('Could not read any CUDA GPU.', status='WARN')
    result = h.inventory(args, torch, cards, errors)
    args = h.copy_fn(args)
    with output_checker_scope(h.unused_output):
        allowed = h.eligible_optimizers(args, torch, cards, nccl, result)
    if allowed is None:
        return result
    model_args = h.copy_fn(args)
    model_args.optimizer, model_args.optimizer_candidates = allowed[0], allowed
    if progress is not None:
        progress.stage(2, 'Model shape', 'Reading configuration (no model weights)')
    revision, metadata = h.model_budget(model_args, torch)
    if not h.compatible_model(args, metadata, cards, result):
        return result
    args._trial_revision = revision
    if progress is not None:
        progress.finish('Model dimensions ready.')
        progress.stage(3, 'Memory fit', 'Estimating VRAM for allowed layouts')
    planning_goal = 'throughput' if args.parallelism == 'ddp' else args.goal
    search = h.search_space(args, cards, nccl, revision, metadata, allowed,
                            layouts=h.layouts, memory_shape=h.batching_memory_shape)
    search.batching_policy_fn = h.batching_policy
    search.bucket_row_limit_fn = h.bucket_row_limit
    if getattr(args, '_auto_float8', False):
        recipes = getattr(search, 'float8_recipes', ())
        result['float8_candidates'] = list(recipes)
        if not recipes:
            if not any(g.float8 for g in cards):
                result['notes'].append('FP8 unavailable: no eligible NVIDIA SM90+ BF16 device.')
            elif args.mixed_precision not in ('auto','bf16'):
                result['notes'].append('FP8 unavailable at the pinned training precision.')
            else:
                result['notes'].append('FP8 unavailable for this stage, local torchao installation or model projections.')

    if getattr(args, 'fsdp_cpu_offload', False) and not search.cpu_offload:
        result['reason'] = 'FSDP2 CPU state offload requires NCCL, compatible AdamW and sufficient verified host RAM.'
        return result
    decision = search.select()
    # Every optimizer attempt shares one deadline. The estimated preference is
    # not a proof of fit; a measured CUDA allocation failure may invalidate it.
    started = trial_budget.perf_counter()
    if getattr(args, 'budget_seconds', None) is not None:
        args._trial_deadline = started + args.budget_seconds
    original = deepcopy(result)
    result = _report_decision(h, h.copy_fn(args), result, search, decision, cards, count, nccl,
                              revision, allowed, progress=progress)
    if args.optimizer != 'auto' or getattr(args, 'no_benchmark', False) or not _memory_failure(result):
        return result
    preferred = result['optimizer']
    attempts = [_optimizer_attempt(result)]
    for kind in allowed[allowed.index(preferred) + 1:]:
        if trial_budget.perf_counter() >= getattr(args, '_trial_deadline', float('inf')):
            break
        choices = tuple(c for c in decision.candidates if c.optimizer == kind)
        selected = plan_choices.pick(choices, planning_goal, (kind,))
        if selected is None:
            # Preserve the original context and hardware pins. Only try a
            # lower-state optimizer with an eligible measured layout.
            continue
        retry = h.copy_fn(args)
        retry._optimizer_memory_rescue = True
        if progress is not None:
            progress.stage(3, 'Memory fit', f'{preferred} memory check failed; trying {kind} at the same context')
        attempt = _report_decision(h, retry, deepcopy(original), search,
                                   plan_choices.Decision(decision.max_length, selected, choices),
                                   cards, count, nccl, revision, allowed, progress=progress)
        attempts.append(_optimizer_attempt(attempt))
        # Do not turn an estimate-only recommendation into a successful rescue.
        if not (attempt.get('benchmark') or {}).get('runs'):
            continue
        result = attempt
        if result.get('recommendation'):
            result['optimizer_reason'] = (f'{preferred} failed the measured memory check; {kind} '
                                          'completed the training trial at the same context')
            break
        if not _memory_failure(result):
            break
    if len(attempts) > 1:
        result['optimizer_attempts'] = attempts
        result['optimizer_search_elapsed_seconds'] = trial_budget.perf_counter() - started
        result['notes'].append('Auto optimizer rescue preserves the selected context and requested model; '
                               'timings and checkpoint storage refer to the final optimizer.')
    return result


def _memory_failure(result):
    """Only a measured allocation failure can trigger an automatic optimizer switch."""
    rows = (result.get('benchmark') or {}).get('runs', ())
    return (not result.get('recommendation') and any(r['status'] in ('oom', 'insufficient_vram') for r in rows)
            and not any(r['status'] == 'passed' and not r.get('screening_only') for r in rows))


def _optimizer_attempt(result):
    comparison = result.get('benchmark') or {}
    return dict(optimizer=result['optimizer'], recommendation=result.get('recommendation'),
                reason=result.get('reason'), workers_launched=comparison.get('workers_launched', 0),
                elapsed_seconds=comparison.get('elapsed_seconds', 0.), runs=comparison.get('runs', []))


def _report_decision(h, args, result, search, decision, cards, count, nccl, revision, allowed, *, progress):
    planning_goal = 'throughput' if args.parallelism == 'ddp' else args.goal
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
    # Disk is a prerequisite, not a timed optimization. Check the actual
    # destination even for --no-benchmark / final-only checkpoint schedules.
    if layout is not None:
        from .. import checkpoint_storage

        checkpoint_bytes = checkpoint_storage.estimated_bytes(
            budget.get('shapes', ()), args.optimizer, methods=budget.get('optimizer_methods'),
            muon_masks=budget.get('muon_masks'), parameters=budget.get('parameters'))
        output = h.unused_output(args.output, args.stage)
        try:
            storage = checkpoint_storage.capacity(
                output, checkpoint_bytes, getattr(args, 'keep_checkpoints', 1),
                best=getattr(args, 'save_best', False), best_previous=getattr(args, 'keep_best_previous', False),
                validation_config=getattr(args, 'validation_config', None) is not None)
        except OSError as error:
            result['reason'] = f'Could not verify checkpoint destination storage: {error}'
            return result
        result['checkpoint_storage'] = storage
        if storage['status'] != 'ok':
            try:
                checkpoint_storage.require_capacity(storage)
            except OSError as error:
                result['reason'] = str(error)
            if progress is not None:
                progress.finish('Destination disk does not fit checkpoint retention.', status='WARN')
                progress.finish('Resolve checkpoint disk space before timing layouts.', status='SKIP',
                                stage=(4, 'Layout trials'))
            return result
    if args.goal == 'throughput' and winner_or_closest:
        result['ce_candidates'] = [
            dict(mode=x.mode, mp_pipeline=x.mp_pipeline, fsdp_cpu_offload=x.fsdp_cpu_offload, linear_ce=x.linear_ce,
                 required_attention=x.required_attention, required_varlen_attention=x.required_varlen_attention,
                 batching=x.batches.label if x.batches else None, gpus=[g.index for g in x.cards],
                 mixed_precision=x.mixed_precision, tf32=x.tf32,
                 activation_checkpointing=x.activation_checkpointing,
                 activation_options=[name for name, _ in x.activation_options],
                 required_bytes=[p.required for p in x.peaks],
                 spare_bytes=x.spare, status='eligible' if x.spare >= 0 else
                 'live_memory_probe' if x.probe_only else 'insufficient_vram',
                 memory_probe=dict(x.memory_probe))
            for x in plan_search.representatives(candidates, winner_or_closest.layout, args.goal)]
    if getattr(args, 'mtp', False):
        result['mtp'] = mtp_config.from_args(args)
    if size := getattr(args, 'lastkv_chunk_size', None):
        shape = budget['shape']
        layers = shape.layer_types.count('full_attention')
        result['lastkv'] = dict(chunk_size=size, chunks=(args.max_length - 2) // size + 1,
                                full_attention_layers=layers, gate_parameters=(layers - 1) * shape.kv_heads)
        result['notes'].append('LastKV changes attention history. Training retains differentiable chunk states. '
                               'The long-term inference KV ratio does not predict peak training VRAM. '
                               'The estimate includes pending history gradients and overlapping unsharded parameter gradients across accumulation microbatches.')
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
    if h.public_architecture(args.architecture) == 'loop':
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
            progress.finish('Found an optional kernel recipe with feasible persistent state; checking live memory.'
                            if layout.probe_only else 'Found a layout with enough estimated VRAM.')
        layout, comparison = h.compare_layouts(args, layout, candidates, budget, count, progress=progress)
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
            if comparison.get('capacity_verified') is False and layout is not None:
                result['notes'].append('Provisional capacity: the selected recipe passed its representative trial, '
                                       'but the complete legal training shape was not verified.')
            if layout is None:
                result.pop('linear_ce', None)
                result['reason'] = ('No candidate passed the final full-capacity witness.'
                                    if comparison.get('capacity_failures') else
                                    'None of the tested layouts completed the synthetic training trial.')
    if layout and layout.required_varlen_attention and not chosen.get('varlen'):
        args.varlen_attention = layout.required_varlen_attention
    from ..activations import split_policy
    selected_policy = chosen.get('activation_checkpointing', layout.activation_checkpointing if layout else args.activation_checkpointing)
    checkpoint, offload = split_policy(selected_policy)
    args.activation_checkpointing = result['activation_checkpointing'] = checkpoint
    args.activation_offload = result['activation_offload'] = 'on' if offload else 'off'
    args.h2d_prefetch = result['h2d_prefetch'] = chosen.get('h2d_prefetch', 'on' if args.h2d_prefetch == 'on' else 'off')
    if layout is not None and layout.mode == 'fsdp2':
        args.fsdp_cpu_offload = result['fsdp_cpu_offload'] = layout.fsdp_cpu_offload
        args.fsdp_policy = result['fsdp_policy'] = layout.fsdp_policy
        args.fsdp_prefetch_depth = result['fsdp_prefetch_depth'] = layout.fsdp_prefetch_depth
    args.compile_mode = result['compile_mode'] = chosen.get(
        'compile_mode', getattr(args, 'compile_mode', 'off') if getattr(args, 'compile_mode', 'off') != 'auto' else 'off')
    if chosen.get('gdn_kernels') in ('auto', 'off'):
        args.gdn_kernels = chosen['gdn_kernels']
        result['gdn_kernels'] = args.gdn_kernels
        paths = chosen.get('gdn_dispatch') or ()
        # Pin actual measured native execution instead of allowing a later
        # startup to silently fall back to a different recipe.
        if args.gdn_kernels == 'auto' and paths and all(path == 'fla+causal-conv1d' for path in paths):
            args.require_gdn_kernels = True
        elif (args.gdn_kernels == 'auto' and paths and all(path == 'torch' for path in paths)
              and getattr(args, 'varlen_gdn', None) != 'native'):
            args.gdn_kernels = result['gdn_kernels'] = 'off'
    args.prefetch_depth = result['prefetch_depth'] = chosen.get('prefetch_depth', getattr(args, 'prefetch_depth', 0))
    if comparison and (checkpoint := comparison.get('checkpoint_trial')):
        args.async_checkpoint_mib = result['async_checkpoint_mib'] = checkpoint['selected_mib']
    if chosen.get('float8_recipe') not in (None, 'off'):
        args.float8 = chosen['float8_recipe']
        result['float8'] = chosen.get('float8') or dict(recipe=args.float8)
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
        policy = h.batching_policy(args, world=layout.replicas, accumulation=accumulation)
        if policy is not None:
            result.pop('global_batch_size', None)
            result['batching'] = policy.record()
            metrics = h.batching_metrics(args, revision, policy, world=layout.replicas,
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
    result['layout_options'] = h.layout_options(args, candidates, layout, comparison, nccl=nccl, cards=cards)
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
            result['closest_layout'] = h.layout_report(max(candidates, key=lambda x: x.spare))
            if progress is not None:
                progress.update('Checking whether a smaller context or batch fits')
            if alternative := h.smaller_settings(args, cards, budget, nccl, candidates_at=candidates_at):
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
    result.update(h.layout_report(layout), recommendation=layout.mode, reason=reasons[layout.mode],
                  reserve_bytes=max(p.margin for p in layout.peaks), roomy=True,
                  recommended_usage=h.command(args, revision, layout, count, os.environ.get('CUDA_VISIBLE_DEVICES')))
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
