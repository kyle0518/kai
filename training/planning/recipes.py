"""Translate a feasible training layout into an isolated worker request."""
from kai_model import ple_config
from .. import plan_eta


def model_options(args, budget):
    """Serialize the exact backbone, auxiliary heads and optimizer for Plan and Verify."""
    payload = dict(architecture=getattr(args, 'architecture', 'dense'))
    if budget.get('architecture') is not None:
        payload['architecture_config'] = budget['architecture']
    if getattr(args, 'gdn_compile_workers', None):
        payload['gdn_compile_workers'] = args.gdn_compile_workers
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
    return payload


def worker_payload(args, layout, budget, spec, *, microbatches, startup_timeout, measurement_timeout,
                   snapshot_path, reuse_snapshot):
    policy = layout.linear_ce or budget.get('linear_ce')
    indices = tuple(g.index for g in layout.cards)
    payload = dict(stage=args.stage, model=args.model, config=budget['config'], parameters=budget['parameters'],
                   optimizer=args.optimizer, max_length=args.max_length,
                   batch_size=args.batch_size, mode=layout.mode, mixed_precision=layout.mixed_precision,
                   tf32=layout.tf32, mp_pipeline=layout.mp_pipeline, microbatches=microbatches,
                   startup_timeout=startup_timeout,
                   measurement_timeout=measurement_timeout, progress_timeout=True)
    if layout.mode == 'fsdp2':
        payload['fsdp_policy'] = layout.fsdp_policy
        if layout.fsdp_cpu_offload:
            payload['fsdp_cpu_offload'] = True
        if layout.fsdp_prefetch_depth:
            payload['fsdp_prefetch_depth'] = layout.fsdp_prefetch_depth
    if layout.mode == 'split':
        payload.update(mp_size=len(indices), mp_cuts=layout.cuts or None)
    payload['startup_peak'] = True
    payload['activation_checkpointing'] = layout.activation_checkpointing
    if getattr(args, 'compile_mode', 'off') in ('mlp', 'block'):
        payload['compile_mode'] = args.compile_mode
    payload['fused_ops'] = 'liger' if getattr(args, 'fused_ops', None) == 'liger' else 'torch'
    if getattr(args, 'float8', None) not in (None, 'off'):
        payload['float8'] = args.float8
    if layout.mode in ('ddp', 'cp') and getattr(args, 'ddp_batched_grad_copy', False):
        payload['ddp_batched_grad_copy'] = True
    payload['activation_offload_mib'] = getattr(args, 'activation_offload_mib', 1024)
    payload['h2d_prefetch'] = 'on' if getattr(args, 'h2d_prefetch', None) == 'on' else 'off'
    if (getattr(args, '_auto_cpu_prefetch', False) and spec['kind'] == 'prepared-lengths'
            or getattr(args, 'prefetch_depth', 0)):
        payload.update(prefetch_depth=getattr(args, 'prefetch_depth', 0),
                       prefetch_mib=getattr(args, 'prefetch_mib', 256))
    if snapshot_path:
        payload.update(snapshot_path=snapshot_path, reuse_snapshot=reuse_snapshot)
    if policy:
        payload['linear_ce'] = policy
    payload.update(model_options(args, budget))
    payload.update(workload=spec, revision=getattr(args, '_trial_revision', None),
                   varlen_attention=(layout.required_varlen_attention or
                                     getattr(args, 'varlen_attention', None)),
                   varlen_gdn=getattr(args, 'varlen_gdn', None),
                   gdn_kernels=getattr(args, 'gdn_kernels', 'auto'),
                   require_gdn_kernels=getattr(args, 'require_gdn_kernels', False),
                   attention_backend=layout.required_attention or getattr(args, 'attention_backend', 'auto'))
    payload.update(dict(layout.memory_probe))
    if directory := getattr(args, 'benchmark_cache', None):
        payload.update(benchmark_cache=str(directory.expanduser().resolve()),
                       selected_gpus=list(indices), free_bytes=[gpu.free for gpu in layout.cards],
                       estimated_bytes=[p.estimated for p in layout.peaks])
    return payload
