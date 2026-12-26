"""Run matched training trials and compare eligible layouts and backends."""
from copy import copy
import os

from kai_model import ple_config
from .. import plan_eta, plan_search
from . import workload as trial_workload
from .batching import batching_lengths
from .hardware import selected_visibility
from .layouts import choose, option_name


def compare_layouts(args, selected, candidates, budget, count, *, progress=None):
    """Time eligible CE and layout combinations with real optimizer updates."""
    eta = plan_eta.has_training_file(args) if hasattr(args, 'data') else False
    goal = 'throughput' if getattr(args, 'parallelism', None) == 'ddp' else args.goal
    if (getattr(args, 'no_benchmark', False) or selected is None
            or (goal != 'throughput' and selected.mode == 'single' and not eta)):
        return selected, None
    profiles = [layout for layout in plan_search.representatives(candidates, selected, goal)
                if layout.spare >= 0]
    if not profiles or (len(profiles) < 2 and selected.mode != 'ddp' and not eta and
                        (args.goal != 'throughput' or not selected.linear_ce)):
        return selected, None
    order = {'ddp': 0, 'single': 1, 'split': 2, 'fsdp2': 3}
    profiles.sort(key=lambda x: (order[x.mode], x.mp_pipeline))
    from .. import plan_benchmark

    if progress is not None:
        action = ('Comparing eligible layouts' if len(profiles) > 1
                  else f'Verifying {option_name(selected.mode, selected.mp_pipeline)}')
        progress.stage(4, 'Layout trials', f'{action} with synthetic training')
    prepared = None
    shape_error = None
    if eta:
        try:
            prepared = batching_lengths(args, getattr(args, '_trial_revision', None))
        except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            shape_error = str(error)
    workloads = {}
    reports = []
    startup_timeout = getattr(args, 'benchmark_startup_timeout', plan_benchmark.STARTUP_TIMEOUT)
    trial_units = plan_search.trial_units(args, profiles, plan_benchmark.MICROBATCHES)
    # A supported kernel is not necessarily faster. Challenge automatic
    # native choices on the same layout, with the same CE and workload.
    overrides = {}
    for position, layout in enumerate(profiles, 1):
        microbatches = (trial_units // layout.replicas if trial_units else
                        getattr(args, 'gradient_accumulation', None) or plan_benchmark.MICROBATCHES)
        default_timeout = plan_benchmark.TIMEOUT * max(1., microbatches / plan_benchmark.MICROBATCHES)
        measurement_timeout = getattr(args, 'benchmark_timeout', None) or default_timeout
        policy = layout.linear_ce or budget.get('linear_ce')
        indices = tuple(g.index for g in layout.cards)
        visible = selected_visibility(indices, count, os.environ.get('CUDA_VISIBLE_DEVICES'))
        name = option_name(layout.mode, layout.mp_pipeline)
        if policy and args.goal == 'throughput':
            name += f' {plan_search.label(policy)}'
        override = overrides.get(id(layout), {})
        if override:
            name += ' segmented ' + '+'.join(k.removeprefix('varlen_') for k in override)
        trial = f'{name} ({position}/{len(profiles)})'

        def show_trial(detail, *, count=None):
            progress.update(f'{trial}: {detail}', count=count)
        payload = dict(stage=args.stage, model=args.model, config=budget['config'], parameters=budget['parameters'],
                       architecture=args.architecture, optimizer=args.optimizer, max_length=args.max_length,
                       batch_size=args.batch_size, mode=layout.mode, mixed_precision=layout.mixed_precision,
                       tf32=layout.tf32, mp_pipeline=layout.mp_pipeline, microbatches=microbatches,
                       startup_timeout=startup_timeout,
                       measurement_timeout=measurement_timeout)
        if budget.get('architecture') is not None:
            payload['architecture_config'] = budget['architecture']
        if getattr(args, 'gdn_compile_workers', None):
            payload['gdn_compile_workers'] = args.gdn_compile_workers
        if policy:
            payload['linear_ce'] = policy
        width = getattr(args, 'loop_layers', None)
        if width is None and (budget.get('architecture') or {}).get('architecture') == 'dualloop':
            width = len(budget['architecture']['layers'])
        if width is not None:
            payload['loop_layers'] = width
        if args.optimizer == 'mix':
            payload['optimizer_mix'] = args.optimizer_mix
        if getattr(args, 'gated_residual', False):
            payload['gated_residual'] = True
        if getattr(args, 'loop_lora', False):
            payload['loop_lora'] = True
            payload['loop_lora_rank'] = getattr(args, 'loop_lora_rank', None)
        if getattr(args, 'esc', False):
            payload['esc'] = True
        if getattr(args, 's0', False):
            payload['s0'] = True
        if getattr(args, 'block_attnres', False):
            payload['block_attnres'] = True
        if getattr(args, 'mtp', False):
            payload.update(mtp_depth=args.mtp_depth, mtp_min_depth=getattr(args, 'mtp_min_depth', args.mtp_depth),
                           mtp_weight=args.mtp_weight, seed=getattr(args, 'seed', plan_eta.TRAIN_SEED))
        if getattr(args, 'ple', False):
            # Use the exact groups used for the meta-model shape estimate.
            architecture = budget.get('architecture') or {}
            config = budget['config']
            default = ple_config.default_for_model(
                config['num_hidden_layers'], config.get('model_type'), width or 8,
                architecture.get('layers') if architecture.get('architecture') == 'dualloop' else None)
            payload['ple_groups'] = budget.get('ple_groups') or ple_config.groups(args.ple_groups or default)
        train_accumulation = plan_search.accumulation(args, layout)
        key = layout.replicas, train_accumulation, microbatches
        if key not in workloads:
            workloads[key] = trial_workload.workload(
                args, world=layout.replicas, accumulation=train_accumulation,
                microbatches=microbatches, prepared=prepared)
        spec = workloads[key]
        payload.update(workload=spec, revision=getattr(args, '_trial_revision', None),
                       varlen_attention=getattr(args, 'varlen_attention', None),
                       varlen_gdn=getattr(args, 'varlen_gdn', None),
                       gdn_kernels=getattr(args, 'gdn_kernels', 'auto'),
                       require_gdn_kernels=getattr(args, 'require_gdn_kernels', False),
                       attention_backend=getattr(args, 'attention_backend', 'auto'))
        payload.update(override)
        if directory := getattr(args, 'benchmark_cache', None):
            payload.update(benchmark_cache=str(directory.expanduser().resolve()),
                           selected_gpus=list(indices), free_bytes=[gpu.free for gpu in layout.cards],
                           estimated_bytes=[p.estimated for p in layout.peaks])
        if progress is None or not progress.enabled:
            timing = plan_benchmark.worker_command(layout, visible, payload=payload)
        else:
            show_trial('Starting synthetic worker')
            timing = plan_benchmark.worker_command(layout, visible, payload=payload, show_progress=show_trial)
            status = timing['status']
            summary = (f'{timing["tokens_per_second"]:,.0f} supervised tokens/s'
                       if status == 'passed' else {
                           'oom': 'CUDA memory exhausted', 'host_oom': 'System RAM exhausted',
                           'timeout': 'Timed out', 'nonfinite': 'Non-finite values',
                           'terminated': 'Worker terminated', 'skipped': 'Worker could not start',
                       }.get(status, 'Trial failed'))
            progress.finish(f'{trial}: {summary}.', status='OK' if status == 'passed' else 'WARN',
                            count=(plan_benchmark.SAMPLES, plan_benchmark.SAMPLES, 'timed updates')
                            if progress.animated and status == 'passed' else None)
        if timing['status'] == 'passed' and timing.get('measured_peak_bytes'):
            peaks = timing['measured_peak_bytes']
            if len(peaks) != len(layout.cards) or any(
                    peak + estimate.margin > gpu.free
                    for peak, estimate, gpu in zip(peaks, layout.peaks, layout.cards)):
                timing.update(status='insufficient_vram', error='Measured peak leaves too little VRAM headroom.')
        if not override and goal == 'throughput' and spec['packing'] == 'bfd':
            native = [key for key in ('varlen_attention', 'varlen_gdn')
                      if payload[key] in (None, 'auto') and (
                          (timing.get('varlen') or {}).get(key[7:], {}).get('backend') == 'native')]
            # Only test alternatives to paths the worker actually selected.
            alternatives = [[key] for key in native]
            if len(native) > 1:
                alternatives.append(native)
            if timing['status'] in ('oom', 'failed') and not native:
                fallback = [k for k in ('varlen_attention', 'varlen_gdn') if payload[k] in (None, 'auto')]
                if fallback:
                    alternatives.append(fallback)
            for keys in alternatives:
                challenger = copy(layout)
                overrides[id(challenger)] = dict.fromkeys(keys, 'segmented')
                profiles.append(challenger)
        reports.append(dict(mode=layout.mode, mixed_precision=layout.mixed_precision, tf32=layout.tf32,
                            gpus=list(indices), mp_pipeline=layout.mp_pipeline, linear_ce=policy,
                            microbatches_per_step=microbatches, measurement_timeout=measurement_timeout,
                            trial_global_batch_size=spec['examples'], workload=spec['kind'],
                            trial_effective_tokens=spec['effective_tokens'],
                            trial_supervised_tokens=spec['supervised_tokens'],
                            gradient_accumulation=train_accumulation,
                            global_batch_size=args.batch_size * train_accumulation * layout.replicas,
                            required_bytes=[p.required for p in layout.peaks], **timing))
    winner, decision = plan_search.select_trial(profiles, reports, choose)
    selected_run = next((r for r in reports if r.get('selected')), None)
    measurement_timeout = max(r['measurement_timeout'] for r in reports)
    comparison = dict(runs=reports, warmup_steps=plan_benchmark.WARMUP, timed_steps=plan_benchmark.SAMPLES,
                      microbatches_per_step=max(r['microbatches_per_step'] for r in reports), startup_timeout=startup_timeout,
                      measurement_timeout=measurement_timeout, per_layout_timeout=startup_timeout + measurement_timeout)
    if selected_run:
        comparison['microbatches_per_step'] = selected_run['microbatches_per_step']
    if shape_error:
        comparison['workload_warning'] = 'Could not read prepared lengths, using fixed synthetic rows: ' + shape_error
    return winner, dict(comparison, decision=decision)
