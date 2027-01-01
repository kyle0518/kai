"""Checkpoint source and execution metadata."""
from pathlib import Path

from .. import prepare_sft


def validation_source_hashes():
    """Hash every validation module without colliding with trainer basenames."""
    from ..validation import benchmark, benchmark_worker, config as validation_config_module
    from ..validation import datasets as validation_datasets_module
    from ..validation import distributed as validation_distributed_module, engine as validation_engine_module
    from ..validation import executor as validation_executor_module, metrics as validation_metrics_module
    from ..validation import monitoring as validation_monitoring_module, report as validation_report_module
    from ..validation import sampling as validation_sampling_module
    from ..validation import scheduler as validation_scheduler_module, selection as validation_selection_module

    modules = (validation_config_module, validation_datasets_module, validation_distributed_module,
               validation_executor_module, validation_metrics_module, validation_monitoring_module,
               validation_report_module, validation_sampling_module, validation_scheduler_module,
               validation_selection_module, validation_engine_module, benchmark, benchmark_worker)
    return {f'validation/{Path(module.__file__).name}': prepare_sft.file_hash(Path(module.__file__))
            for module in modules}


def engine_sources():
    """Track the complete engine package, including newly added modules."""
    root = Path(__file__).parent
    return {'engine/' + file.relative_to(root).as_posix(): prepare_sft.file_hash(file)
            for file in sorted(root.rglob('*.py'))}


def record_features(signature, args, model, hardware, *, device, batching_policy, settings,
                    schedule, validation_datasets, group, sharded, scheme):
    """Bind active execution paths and their source identities to the checkpoint."""
    from kai_model import loss_config, mtp_config, ple_config
    from .. import execution, full, mp_pipeline, optimizer_mix, update_stream, wsd

    signature['source_sha256'].update(engine_sources())

    def record(*modules):
        for module in modules:
            path = Path(module.__file__)
            signature['source_sha256'][path.name] = prepare_sft.file_hash(path)

    from .. import prefetch
    record(update_stream, prefetch)
    from .. import activations
    record(activations)
    if hardware.get('decoder_kernels'):
        from .. import kernels
        signature['decoder_kernels'] = hardware['decoder_kernels']
        record(kernels)
    if hardware.get('float8'):
        from .. import float8_training
        signature['float8'] = {k: hardware['float8'][k] for k in ('recipe', 'torchao_version', 'pad_inner_dim')}
        record(float8_training)
    if hardware.get('context_parallel'):
        from kai_model import context_parallel, cp_layers
        signature['context_parallel'] = hardware['context_parallel']
        record(context_parallel, cp_layers)
    if hardware.get('ddp_batched_grad_copy'):
        signature['ddp_batched_grad_copy'] = True
    if batching_policy is not None:
        from .. import plan_storage, token_batching as batching_module, variable

        signature['batching'] = batching_policy.record()
        record(variable, plan_storage, batching_module)
        if batching_policy.packing:
            from kai_model import varlen

            record(varlen)
            signature['packed_execution'] = varlen.describe(model)
    if getattr(args, 'split_model', False):
        from .. import mp_layout
        record(mp_layout)
    if getattr(model, '_kai_mp_pipeline', None) is not None:
        signature['mp_pipeline'] = hardware['mp_pipeline']
        record(mp_pipeline)
        if 'lastkv_chunk_size' not in settings and (
                settings['architecture'] == 'dualloop' or len(hardware['partitions']) > 2):
            from .. import mp_dual

            record(mp_dual)
    if device.type == 'cuda':
        from .. import acceleration, precision
        signature.update(acceleration.gdn_signature(hardware))
        record(acceleration)
        if args.mixed_precision is not None or args.tf32 is not None:
            signature['tf32'] = hardware['tf32']
            record(precision)
    signature.update(full.signature(args))
    if args.validation_config_obj is not None:
        signature['validation'] = dict(
            config=args.validation_config_obj.to_dict(),
            eval_batch_size=args.eval_batch_size,
            max_length=args.max_length,
            datasets={name: dict(fingerprint=dataset.fingerprint,
                                 source_fingerprint=dataset.source_fingerprint,
                                 kind=dataset.kind, role=dataset.role, rows=len(dataset),
                                 supervised_tokens=dataset.supervised_tokens())
                      for name, dataset in validation_datasets.items()})
        signature['source_sha256'].update(validation_source_hashes())
        if args.validation_config_obj.padding_free:
            from .. import plan_storage, variable
            from kai_model import varlen

            record(variable, plan_storage, varlen)
            signature['packed_execution'] = varlen.describe(model)
    if 'packed_execution' in signature:
        from kai_model import varlen_gdn, varlen_attention
        record(execution, varlen_gdn, varlen_attention)
    from kai_model import projection

    if args.linear_ce:
        signature['linear_ce'] = args.linear_ce
        if args.linear_ce['backend'] in ('streamed', 'cut', 'fused-hybrid'):
            from kai_model import efficient_ce
            record(efficient_ce)
        if args.linear_ce['backend'] == 'fused-hybrid':
            from kai_model import hybrid_ce
            record(hybrid_ce)
    record(projection, loss_config)
    if hardware.get('muon_compute_dtype') == 'fp32':
        from .. import muon_precision

        signature['muon_compute_dtype'] = 'fp32'
        record(muon_precision)
    wsd.record(signature, schedule)
    if getattr(args, '_kai_ple_index', None) is not None:
        from kai_model import ple

        record(ple, ple_config)
    if getattr(args, 'mtp', False):
        from kai_model import mtp
        record(mtp)
        if signature['mtp'].get('sampling'):
            record(mtp_config)
    record(full)
    if args.optimizer == 'muon':
        from .. import optimizers
        record(optimizers)
    if args.optimizer in ('lion', 'mix'):
        from .. import lion
        record(lion)
    if args.optimizer == 'mix':
        from .. import mixed_optimizer

        record(mixed_optimizer, optimizer_mix, wsd, wsd.lr_schedule)
    if args.device == 'tpu':
        from .. import tpu_full
        record(tpu_full)
    if args.stage == 'qat':
        from .. import qat
        signature['quantization'] = scheme
        record(qat)
    # Record the configured length for every full training stage. SFT/QAT
    # used to record only the effective data lengths, which cannot recover
    # an omitted flag after a default change or a checkpoint-only backup.
    signature['max_length'] = args.max_length
    if args.stage == 'cpt':
        from .. import cpt, cpt_tokens
        record(cpt)
        record(cpt_tokens)
    from kai_model import architecture, architecture_config, forward

    signature['architecture'] = settings
    record(architecture, architecture_config, forward)
    if settings.get('lastkv_chunk_size'):
        from kai_model import lastkv, varlen
        from .. import model_flags

        record(lastkv, varlen, model_flags)
    if settings.get('loop_lora'):
        from kai_model import loop_lora

        record(loop_lora)
    if settings.get('s0'):
        from kai_model import s0

        record(s0)
    if settings.get('block_attnres'):
        from kai_model import block_attnres

        record(block_attnres)
    if settings.get('gated_residual'):
        from kai_model import gated_residual

        record(gated_residual)
    if settings['architecture'] == 'dualloop':
        from kai_model import dual_loop, loop_cache

        record(dual_loop, loop_cache)
    if group:
        from .. import distributed
        signature.update(distribution=hardware['distribution'], world_size=group.size)
        record(distributed)
        if sharded:
            from .. import fsdp2
            signature['fsdp_cpu_offload'] = args.fsdp_cpu_offload
            if hardware.get('fsdp_policy', 'full') != 'full':
                signature['fsdp_policy'] = hardware['fsdp_policy']
            record(fsdp2)
            if args.optimizer in ('adafactor', 'muon', 'mix'):
                from .. import fsdp_optimizers

                record(fsdp_optimizers)
