"""Full-parameter Qwen3.5 CPT, answer-only SFT and QAT."""
from contextlib import ExitStack, closing
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

from . import data_cache, full, lineage, prepare_sft, qwen, validation_sampling, wandb_monitor, wsd
from .variable import VariableLengthBatch
from . import execution, update_stream
from kai_model import loss_config
from kai_model.architecture_config import RECURRENT, architecture_settings, stored_lora_version


# The stage entry point continues to expose the established training API.
from .engine import options
from .engine.checkpoints import (
    BEST_CHECKPOINT_FORMAT, _checkpoint_identity, _copy_best_checkpoint, _fsync_directory,
    _read_best_metadata, _resolve_best_checkpoint, _restore_best_metadata, _restore_best_previous, _rank0_result,
    _restore_best_weights, _rotate_best_metadata, _synchronize_rank_error, best_metadata_path,
    _preserve_best_previous, _discard_best_recovery, resolve_best_for_resume,
    CheckpointWriter, checkpoint, previous_checkpoint, resolve_checkpoint, restore_best, resume, verify_best_checkpoint,
    write_json,
)
from .engine.devices import configure_device, create_model, optimizer_backend
from .engine.examples import Example, batches, chat_parts, collate, encode, read_split, token_count, verify_inputs
from .engine.options import LOCAL_MAX_LENGTH, TPU_MAX_LENGTH
from .engine.policy import (
    AUTO_CALIBRATION_UPDATES, AUTO_VALIDATION_OVERHEAD, BAD_BATCH_CONSECUTIVE_LIMIT,
    BAD_BATCH_RATIO_GRACE, BAD_BATCH_RATIO_LIMIT, DEFAULT_VALIDATION_INTERVAL, NonFiniteLoss,
    automatic_validation_interval, bad_batch_policy, bad_batch_stop, calibration_seconds,
    disable_packed_mp_pipeline, effective_validation_eval_every, non_finite_gradients,
    parse_eval_batch_size, parse_eval_every, parse_positive_int, resolve_batching_args,
    smoothed_validation_score,
)
from .engine.signature import record_features, validation_source_hashes


def cross_entropy_sum(logits, labels):
    import torch.nn.functional as F

    return F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), reduction='sum')


def loss_sum(model, batch, pad, device, *, track_components=False, mtp_depth=None, selective_logits=True):
    from . import activations

    prepared = batch if isinstance(batch, activations.Prepared) else activations.collate(batch, pad, device, selective_logits)
    inputs, labels, lengths, packed = prepared.inputs, prepared.labels, prepared.lengths, prepared.packed
    with full.precision(model):
        base = getattr(model, 'module', model)
        if getattr(base, '_kai_context_parallel', None) and base.training:
            from kai_model import context_parallel
            return context_parallel.loss_sum(model, prepared, pad)
        weight = getattr(base, '_kai_mtp_weight', None)
        model_inputs = {key: value for key, value in inputs.items()
                        if key not in ('loss_mask', 'sample_ids', 'document_ids')}
        decoder = getattr(base, 'model', None)
        right_padded = not packed and prepared.layout == 'right-padded'
        if packed and prepared.layout == 'packed' and getattr(decoder, '_kai_equal_lastkv_rows', False):
            model_inputs['_kai_canonical_packed_rows'] = True
        if (right_padded and weight is None and hasattr(decoder, 'kai_lastkv_chunk_size')
                and getattr(decoder, '_kai_right_padding_causal', False)):
            # The KAI collator only pads on the right and assigns no loss to
            # these positions. Causal mixing cannot affect any earlier token.
            # Keep SDPA on its lower-right bias path without a GPU mask scan.
            model_inputs['attention_mask'] = None
        projection_labels = labels
        if packed:
            # The trunk consumes every prompt token, but the vocabulary head only
            # projects supervised positions so answer-only SFT keeps its savings.
            # Full-logit validation deliberately projects every physical position.
            if selective_logits:
                model_inputs['logits_to_keep'], projection_labels, lengths = activations.packed_selection(prepared)
            else:
                model_inputs['logits_to_keep'] = inputs['logits_to_keep']
                projection_labels = labels
            model_inputs['output_router_logits'] = False
        if weight is None or not base.training:
            if getattr(base, '_kai_linear_ce', None) is not None:
                if selective_logits:
                    return model(**model_inputs, kai_labels=projection_labels, kai_lengths=lengths)
                # Full-logit validation deliberately bypasses the compact CE
                # wrapper, whose forward contract requires selected positions.
                # Keep the call on the DDP/FSDP2 root so its hooks still run.
                return cross_entropy_sum(model(**model_inputs, _kai_full_logits=True).logits, projection_labels)
            return cross_entropy_sum(model(**model_inputs).logits, projection_labels)
        from kai_model.mtp import packed_positions_and_labels, positions_and_labels
        depth = base._kai_mtp_depth if mtp_depth is None else mtp_depth
        if packed and selective_logits:
            positions, targets = activations.packed_mtp(model_inputs['logits_to_keep'], projection_labels, lengths, depth)
        elif packed:
            positions, targets = packed_positions_and_labels(inputs, labels, depth)
        else:
            positions, targets = positions_and_labels(inputs, labels, depth)
        # The model projects and checkpoints small chunks of vocabulary logits.
        # Both objectives still use the same global NTP denominator in update().
        return model(**model_inputs, mtp_positions=positions, mtp_targets=targets,
                     mtp_main_labels=projection_labels, mtp_loss_components=track_components,
                     mtp_lengths=lengths, mtp_right_padded=right_padded)


def validate(model, examples, batch_size, pad, device, budget=None, group=None):
    import torch

    model.eval()
    with torch.no_grad():
        # Match the previous Python-float accumulation order while avoiding one
        # host/device synchronization per batch. Float64 also avoids float32
        # rounding changes in validation scores and best-checkpoint selection.
        # Keep the scalar path on accelerators without reliable float64 support.
        accumulate_on_device = device.type in ('cpu', 'cuda')
        total = torch.zeros((), dtype=torch.float64, device=device) if accumulate_on_device else 0.
        for rows in batches(examples, batch_size):
            if budget and budget.requested(group, device):
                return None  # Caller checkpoints instead of publishing a partial validation loss.
            if group and getattr(model, '_kai_context_parallel', None):
                from kai_model import context_parallel
                from . import activations
                with full.precision(model):
                    value = context_parallel.loss_sum(model, activations.collate(rows, pad, device, True), pad)
            else:
                value = loss_sum(model, rows, pad, device)
            total += value.to(dtype=torch.float64) if accumulate_on_device else value.item()
        if group and getattr(model, '_kai_context_parallel', None):
            torch.distributed.all_reduce(total)
        value = total.item() if accumulate_on_device else total
    if not math.isfinite(value):
        raise FloatingPointError('Non-finite validation loss')
    return value / token_count(examples)


def update(model, optimizer, scaler, examples, batch_size, pad, device, *, parallel=None, loss_metrics=None,
           mtp_depth=None):
    import torch

    model.train()
    depth = mtp_depth if mtp_depth is not None else getattr(model, '_kai_mtp_depth', None)
    track_components = loss_metrics is not None and depth is not None
    # Token-planned callers supply already materialized microbatches: packed
    # batches are VariableLengthBatch objects and padded plans are lists of
    # legacy Example rows. Legacy callers still supply one flat row list.
    planned = bool(examples) and all(
        isinstance(item, VariableLengthBatch) or isinstance(item, (list, tuple)) for item in examples)
    if parallel:
        group, wrapper, global_tokens, fallback = parallel
    else:
        count = token_count(examples)
    # Normalize by *all* supervised tokens in the optimizer step, including a short last batch.
    for _ in range(12):
        full.zero_grad(model, optimizer)
        total, components = 0., None
        if parallel:
            from .distributed import backward
            with update_stream.span('distributed_forward_backward', device):
                result = backward(wrapper, examples, fallback, group, global_tokens, scaler, pad, device,
                                  track_components=track_components, mtp_depth=mtp_depth)
            if track_components:
                total, components = result
            else:
                total = result
        elif getattr(model, '_kai_mp_pipeline', None) is not None and (planned or len(examples) > batch_size):
            microbatches = examples if planned else batches(examples, batch_size)
            total = model._kai_mp_pipeline.backward(model, microbatches, pad, count, scaler)
        else:
            microbatches = examples if planned else batches(examples, batch_size)
            if hasattr(model, '_kai_copy_stream'):
                from .activations import prefetch
                microbatches = prefetch(model, microbatches, pad)
            for batch in microbatches:
                with update_stream.span('forward_loss', device):
                    value = loss_sum(model, batch, pad, device, track_components=track_components, mtp_depth=mtp_depth)
                if track_components:
                    value, parts = value
                    normalized = parts / count
                    components = normalized if components is None else components + normalized
                loss = value / count
                total = total + loss.detach()
                with update_stream.span('backward', device):
                    scaler.scale(loss).backward()
        if not torch.isfinite(total).item():
            raise NonFiniteLoss('Non-finite train loss')
        if getattr(model, '_kai_full', False):
            full.check_gradients(model)
        with update_stream.span('gradient_processing', device):
            scaler.unscale_(optimizer)
            parameters = full.gradient_parameters(model)
            # Separate the norm check from clipping: a NaN clipping coefficient contaminates
            # otherwise finite gradients, and an infinite norm can silently turn them to zero.
            norm = torch.nn.utils.get_total_norm(
                [p.grad for p in parameters if p.grad is not None], foreach=False)
            finite = bool(torch.isfinite(norm).item())
        if parallel:
            # All ranks must abort/retry/step together, including in AMP.
            finite = parallel[0].all_finite(finite, device)
        if not finite:
            if not scaler.is_enabled():
                raise NonFiniteLoss('Non-finite gradient norm')
            # GradScaler checks elementwise Inf/NaN, not overflow in the aggregate norm.
            # Never call optimizer.step() for a non-finite norm, even if every element is finite.
            next_scale = scaler.get_scale() * scaler.get_backoff_factor()
            if next_scale <= 0:
                scaler.update(new_scale=scaler.get_scale())
                raise NonFiniteLoss('FP16 gradient scale exhausted; no optimizer step completed')
            scaler.update(new_scale=next_scale)
            # An explicit scale override does not reset the growth tracker as normal
            # overflow backoff does. Keep the next successful update from immediately
            # undoing the overflow reduction.
            scale_state = scaler.state_dict()
            scale_state['_growth_tracker'] = 0
            scaler.load_state_dict(scale_state)
            continue
        torch.nn.utils.clip_grads_with_norm_(parameters, 1., norm, foreach=False)
        old_scale = scaler.get_scale()
        with update_stream.span('optimizer', device):
            with optimizer_backend(optimizer, device):
                scaler.step(optimizer)
            scaler.update()
        if scaler.get_scale() >= old_scale:
            full.refreshed(model)
            if components is not None:
                ntp, mtp = components.tolist()
                loss_metrics.update(ntp_loss=ntp, mtp_loss=mtp / depth, mtp_depth=depth)
            return total.item(), norm.item()
        # An FP16 overflow skipped the update. Retry exactly the same examples at lower scale.
    raise NonFiniteLoss('Persistent FP16 overflow; no optimizer step completed')


def run(args):
    with ExitStack() as stack:
        return train(args, stack)


def train(args, stack):
    if getattr(args, 'mtp', False) and args.device == 'tpu':
        raise ValueError('MTP is supported for full-parameter CPT/SFT/QAT on CPU/CUDA only')
    from kai_model import mtp_config
    from . import optimizer_mix

    saved = None
    saved_step = None
    resume_architecture = {}
    checkpoint_seconds_estimate = 0.
    if args.resume:
        import torch
        from .model_flags import check_resume_switches

        # A host crash can truncate the primary file; use the rotated copy when it cannot open.
        args.resume = resolve_checkpoint(args.resume)
        saved_state = torch.load(args.resume, map_location='cpu', weights_only=True, mmap=True)
        saved = saved_state.get('signature') if isinstance(saved_state, dict) else None
        if not isinstance(saved, dict) or saved.get('stage') != args.stage:
            raise ValueError('--resume requires a KAI checkpoint from the same training stage')
        resolve_batching_args(args, saved)
        saved_step = saved_state.get('step', 0)
        check_resume_switches(saved, {'architecture': args.architecture_config,
                                     'ple': getattr(args, 'ple', False), 'mtp': getattr(args, 'mtp', False)})
        resume_architecture = saved.get('architecture') or {}
        if resume_architecture.get('architecture') in RECURRENT:
            rank = getattr(args, 'loop_lora_rank', None)
            if rank is not None and rank != resume_architecture.get('loop_lora_rank'):
                raise ValueError('Cannot change Loop LoRA rank on resume')
            saved_width = len(resume_architecture.get('layers', ()))
            requested_width = getattr(args, 'loop_layers', None)
            if requested_width is not None and requested_width != saved_width:
                raise ValueError('Cannot change Loop width on resume; omit --loop-layers to inherit the checkpoint')
        mtp_config.inherit_resume_depth(args, saved)
        from . import mp_layout
        mp_layout.restore(args, saved)
        full.restore_lion(args, saved)
        saved_validation_config = ((saved.get('validation') or {}).get('config'))
        if saved_validation_config:
            from .validation import ValidationConfig

            inherited = ValidationConfig.from_mapping(saved_validation_config)
            if args.validation_config_obj is None:
                args.validation_config_obj = inherited
            elif args.validation_config_obj.to_dict() != inherited.to_dict():
                raise ValueError('--validation-config does not match the checkpoint validation configuration')
            if getattr(args, 'eval_batch_size', None) is None:
                args.eval_batch_size = (saved.get('validation') or {}).get('eval_batch_size')
        del saved_state
    resolve_batching_args(args, saved)
    if args.packing == 'bfd' and getattr(args, 'mp_pipeline', False):
        raise ValueError('--packing bfd is not supported with --mp-pipeline; use serial/split MP or DDP/FSDP2')
    disable_packed_mp_pipeline(args)
    validation_tokens_override = getattr(args, 'validation_tokens', None)
    if validation_tokens_override is not None:
        if args.validation_config_obj is None:
            raise ValueError('--validation-tokens requires --validation-config or a resumable validation checkpoint')
        from dataclasses import replace

        args.validation_config_obj = replace(
            args.validation_config_obj,
            quick=replace(args.validation_config_obj.quick, max_tokens=validation_tokens_override))
    if args.keep_checkpoints > 2 and args.save_best and args.validation_config_obj is not None:
        raise ValueError('Validation-selected best recovery supports --keep-checkpoints up to 2; '
                         'older ordinary snapshots can reference a best file no longer retained')
    if args.save_best:
        if args.eval_every == 0 and args.validation_config_obj is None:
            raise ValueError('--save-best requires --eval-every > 0 or auto')
        if args.validation_config_obj is not None:
            if args.validation_config_obj.selection is None:
                raise ValueError('--save-best requires validation.selection in --validation-config')
            if getattr(args, 'best_loss_ema', 0.) != 0:
                raise ValueError('--best-loss-ema is only supported by legacy validation; '
                                 'multi-dataset selection uses the raw configured objective')
    args.linear_ce = loss_config.resolve(args, saved)
    from . import float8_training, kernels
    kernels.resolve(args, saved)
    float8_training.resolve(args, saved)
    context_parallel = getattr(args, 'context_parallel', False)
    if saved and bool(saved.get('context_parallel')) != context_parallel:
        raise ValueError('--parallelism cp must match the checkpoint')
    if getattr(args, 'ddp_batched_grad_copy', None) is None:
        args.ddp_batched_grad_copy = (saved or {}).get('ddp_batched_grad_copy', False)
    optimizer_mix.resolve_training(args, saved)
    if args.stage == 'qat' and not (args.init_full or args.resume):
        raise ValueError('QAT needs an SFT or RL --init-full')
    if args.stage == 'cpt':
        from . import cpt, cpt_tokens, prepare_stage
        if args.train.name != 'train.jsonl' or args.validation != args.train.parent / 'validation.jsonl':
            raise ValueError('Supply the two files from a single CPT split')
        def verify_data():
            return prepare_stage.verify(args.train.parent, 'cpt')
    else:
        def verify_data():
            return verify_inputs(args.train, args.validation)
        if args.train.name != 'train.jsonl' or args.validation != args.train.parent / 'validation.jsonl':
            raise ValueError('Use train.jsonl and validation.jsonl from one training.prepare_sft run')
    group = None
    sharded = getattr(args, 'fsdp2', False)
    collective_validation = sharded or context_parallel
    if getattr(args, 'ddp', False) or sharded:
        from . import distributed
        if args.dry_run:
            raise ValueError('Distributed training does not support --dry-run')
        group = distributed.Group.open(args.device, stack)
    lead = group is None or group.rank == 0
    budget = getattr(args, 'budget', None)
    checkpoint_timer = getattr(args, 'checkpoint_timer', None)
    backup_repo = getattr(args, 'backup_repo', None)
    if lead and backup_repo:
        from .timebox import private_api
        private_api(backup_repo)
    args.model, args.revision = lineage.training_model(args, args.stage)
    if not args.dry_run:
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError('Use a new output directory; never overwrite previous runs')
        from . import precision
        import torch

        device, _, hardware = configure_device(args.device, local_rank=group.local if group else None)
        dtype = precision.runtime(torch, args, device, hardware, group=group)
    tokenizer = qwen.load_tokenizer(args.model, args.revision)
    local_files = lineage.snapshot(args.model) if args.init_full or not args.dry_run else {}
    if args.architecture_config['architecture'] in RECURRENT or getattr(args, 'ple', False):
        config = qwen.config_for_model(args.model, args.revision)
        args._kai_depth = config.num_hidden_layers
        args._kai_model_type = config.model_type
        if resume_architecture.get('architecture') in RECURRENT:
            # Resume from the serialized interval, never from today's default.
            args.architecture_config = architecture_settings(
                resume_architecture['architecture'], layers=resume_architecture['layers'],
                repeats=resume_architecture['repeats'], experts=resume_architecture['experts'],
                gated_residual=resume_architecture.get('gated_residual', False),
                loop_lora=resume_architecture.get('loop_lora', False),
                loop_lora_rank=resume_architecture.get('loop_lora_rank'),
                loop_lora_version=stored_lora_version(resume_architecture),
                lastkv_chunk_size=resume_architecture.get('lastkv_chunk_size'),
                s0=resume_architecture.get('s0', False),
                block_attnres=resume_architecture.get('block_attnres', False),
                esc=resume_architecture.get('esc', False), depth=args._kai_depth)
            args._kai_architecture_resolved = True
        else:
            full.resolve_architecture(args, args._kai_depth)
    # A same-stage checkpoint contains every parameter and its original
    # parent identity. The predecessor's weights are not needed again.
    # When explicitly supplied, still verify the actual parent's lineage.
    parent = (saved.get('parent') if saved is not None and not args.init_full
              else full.resolve(args, tokenizer, local_files))
    if args.stage == 'qat' and not parent:
        raise ValueError('QAT requires a recorded SFT or RL parent')
    settings = args.architecture_config
    if settings.get('block_attnres'):
        if args.stage not in ('cpt', 'sft') or args.device not in ('cpu', 'cuda'):
            raise ValueError('Block AttnRes supports full CPT/SFT on CPU or CUDA')
        if args.mp_pipeline:
            raise ValueError('Block AttnRes requires serial MP, use --parallelism mp')
        args.mp_pipeline = False
    if settings.get('esc'):
        if args.stage not in ('cpt', 'sft') or args.device not in ('cpu', 'cuda'):
            raise ValueError('ESC supports full CPT/SFT on CPU or CUDA')
        if args.mp_pipeline:
            raise ValueError('ESC requires serial MP, use --parallelism mp')
        args.mp_pipeline = False
    if settings.get('s0') and (args.stage not in ('cpt', 'sft') or args.device not in ('cpu', 'cuda')):
        raise ValueError('S0 supports full CPT/SFT on CPU or CUDA')
    if settings.get('gated_residual') and (args.stage not in ('cpt', 'sft') or args.device not in ('cpu', 'cuda')):
        raise ValueError('Gated Residual supports full CPT/SFT on CPU or CUDA')
    if settings['architecture'] in RECURRENT and (
            args.stage not in ('cpt', 'sft') or args.device not in ('cpu', 'cuda')):
        raise ValueError('Loop supports full CPT/SFT on CPU or CUDA')
    kind = 'cpt' if args.stage == 'cpt' else 'sft'
    cached = (cpt_tokens.load(args, stack, args.train.parent, tokenizer,
                              cap=args.validation_windows, group=group) if kind == 'cpt' else None)
    if cached is None:
        cached = data_cache.load(args, stack, args.train.parent, kind, tokenizer, verify_data,
                                 cap=args.validation_windows if kind == 'cpt' else None, group=group)
    if cached is not None:
        manifest, train, valid = cached
    else:
        manifest = verify_data()
        if kind == 'cpt':
            train = cpt.Corpus(args.train, tokenizer, args.max_length)
            stack.callback(train.close)
            valid = cpt.Corpus(args.validation, tokenizer, args.max_length)
            stack.callback(valid.close)
        else:
            train, valid = [read_split(path, tokenizer, args.max_length)
                            for path in (args.train, args.validation)]
    # Older checkpoints scored a bounded CPT prefix or the complete SFT split.
    # Reproduce that exact view on resume; new runs use reproducible stratification.
    saved_validation = ((saved or {}).get('data') or {}).get('validation') or {}
    legacy_sampling = saved is not None and kind in ('cpt', 'sft') and 'sampling' not in saved_validation
    if legacy_sampling and kind == 'cpt':
        selection_cap = saved_validation.get('used_windows', args.validation_windows)
        selection_method = 'prefix'
    elif legacy_sampling:
        selection_cap, selection_method = len(valid), 'stratified'
    else:
        selection_cap, selection_method = args.validation_windows, 'stratified'
    valid = validation_sampling.select_validation(
        valid, cap=selection_cap, seed=args.seed, kind=kind, method=selection_method)
    validation_datasets = None
    if args.validation_config_obj is not None:
        if args.stage not in ('cpt', 'sft'):
            raise ValueError('Multi-dataset validation currently supports CPT and SFT')
        from .validation.datasets import load_datasets

        cache_root = data_cache.location(args)
        cache_dir = cache_root / 'validation' if cache_root is not None else None
        validation_datasets = load_datasets(args.validation_config_obj, tokenizer, args.max_length,
                                            cache_dir=cache_dir)
    splits = {}
    for name, rows in [('train', train), ('validation', valid)]:
        splits[name] = dict(**manifest['files'][name],
                            supervised_tokens=rows.supervised if hasattr(rows, 'supervised') else token_count(rows),
                            max_tokens=rows.longest if hasattr(rows, 'longest') else max(e.length for e in rows))
        if kind == 'cpt':
            splits[name]['used_windows'] = len(rows)
        if name == 'validation':
            splits[name]['sampling'] = rows.spec
    world = group.size if group else 1
    from . import token_batching

    replicas = 1 if context_parallel else world
    batching_policy = token_batching.policy_from_args(args, replicas)
    plan_for_epoch = token_batching.EpochPlanCache(train, batching_policy, world=replicas)

    if batching_policy is None:
        group_size = replicas * args.batch_size * args.gradient_accumulation
        steps_per_epoch = math.ceil(len(train) / group_size)
    else:
        group_size = None
        steps_per_epoch = len(plan_for_epoch(0))
    attempt_limit = args.epochs * steps_per_epoch
    stop = min(attempt_limit, args.max_steps or math.inf)
    # WSD and --max-steps count successful updates; attempt_limit bounds data cursor advancement.
    schedule_saved = dict(saved, step=saved_step) if saved is not None else None
    schedule = wsd.select(args, stop, schedule_saved)
    policy = bad_batch_policy(args)
    if args.dry_run:
        splits.update(wsd.preview(schedule))
        if batching_policy is not None:
            splits['batching'] = batching_policy.record()
            splits['batching_metrics'] = plan_for_epoch.epoch_zero_metrics
        if args.linear_ce:
            splits['linear_ce'] = args.linear_ce
        splits.update(attempt_limit=attempt_limit, planned_optimizer_steps=stop, bad_batch_policy=policy,
                      eval_every=args.eval_every, save_best=args.save_best)
    if lead:
        print(json.dumps(splits), flush=True)
    if args.dry_run:
        return splits

    import torch
    from kai_model import ple_config

    best_state = best_index = None
    restore_info = {}
    if getattr(args, 'restore_best', None) is not None:
        best_path, best_state, digest = _resolve_best_checkpoint(args.restore_best)
        restore_info = dict(restore_best=str(best_path), restore_best_sha256=digest,
                            restore_best_step=best_state['step'])
        best_index = best_state.get('ple_index')
        if (best_index is not None) != args.ple:
            raise ValueError('--restore-best requires the same --ple setting as the checkpoint')
        if best_index is not None:
            sig = best_state['signature']
            if (sig.get('snapshots') != local_files
                    or (not local_files and (sig.get('model'), sig.get('revision')) != (args.model, args.revision))
                    or sig.get('template_sha256') != lineage.template_hash(tokenizer)):
                raise ValueError('PLE best checkpoint requires the same model, revision and tokenizer')
            if sig.get('architecture') != settings:
                raise ValueError('PLE best checkpoint requires the same model architecture and Loop layout')
    if getattr(args, 'ple', False):
        if lead and best_index is None and not args.resume and not (parent and parent.get('ple')):
            print('Building exact PLE bigram/trigram keys from the training split', flush=True)
        args._kai_ple_index = ple_config.resolve(args, train, tokenizer, parent, group, best_index=best_index)
    # Check shared RAM once, before any rank starts reading FP32 replicas.
    # All ranks receive the same decision; never race against another rank's
    # allocations while evaluating a node-wide capacity prerequisite.
    if sharded:
        from . import host_memory
        host_error = None
        if lead:
            try:
                hardware['fsdp_host_memory'] = host_memory.check_training(args, world)
            except Exception as error:
                host_error = error
        _synchronize_rank_error(group, device, host_error)
    torch.manual_seed(args.seed)
    model = create_model(args, dtype, device, hardware)
    # Portable checkpoints hold a full model and optimizer regardless of the
    # GPU split. Check the destination before any optimizer update/validation.
    from . import checkpoint_storage
    storage = None
    storage_error = None
    if lead:
        try:
            storage = checkpoint_storage.capacity(
                args.output, checkpoint_storage.model_bytes(model, args), args.keep_checkpoints,
                best=args.save_best or bool(args.resume and args.validation_config_obj),
                best_previous=args.keep_best_previous, validation_config=args.validation_config_obj is not None)
            print(checkpoint_storage.describe(storage), flush=True)
            checkpoint_storage.require_capacity(storage)
        except Exception as failure:
            storage_error = failure
    _synchronize_rank_error(group, device, storage_error)
    hardware['prefetch_depth'] = getattr(args, 'prefetch_depth', 0)
    packed_report = execution.configure(model, args, dtype, device, hardware, group=group, saved=saved)
    if lead and packed_report:
        print('KAI | Packed ' + execution.describe(packed_report), flush=True)
    from . import mp_pipeline

    mp_pipeline.configure(model, args, hardware)
    if parent and not args.resume:
        full.initialize(model, args.init_full, parent)
    if best_state is not None:
        # This is a fresh run initialized from weights only. It must not inherit the
        # best checkpoint's optimizer, scaler, data cursor, or resume signature.
        # Restore before FSDP2 wrapping so parameters are ordinary local tensors.
        _restore_best_weights(best_state, model)
        del best_state
    if sharded:
        from . import fsdp2
        fsdp2.wrap(model, device, group, dtype, args.fsdp_cpu_offload)
        hardware.update(
            sharded_parameters_per_rank=group.numbers(fsdp2.local_elements(model), device),
            fsdp_cpu_offload=args.fsdp_cpu_offload, compute_dtype=str(dtype).removeprefix('torch.'))
    if args.stage == 'qat':
        from . import qat
        scheme = qat.enable_full(model)
    args.pretrained_ple = (saved.get('optimizer_mix_ple_pretrained', False) if saved is not None else
                           bool(args.ple and (best_index is not None or (parent and parent.get('ple')))))
    optimizer = full.optimizer(model, args.learning_rate, args.optimizer,
                               mix_config=getattr(args, 'optimizer_mix', None), stage=args.stage,
                               pretrained_ple=args.pretrained_ple)
    if args.optimizer == 'mix':
        hardware['optimizer_groups'] = {g['kai_role']: dict(optimizer=g['kai_update'], weight_decay=g['weight_decay'],
                                                            peak_lr=g['kai_peak_lr'],
                                                            parameters=sum(p.numel() for p in g['params']))
                                        for g in optimizer.param_groups}
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    pad = tokenizer.pad_token_id
    distribution = 'fsdp2' if sharded else 'cp' if context_parallel else 'ddp'
    if group:
        hardware.update(distribution=distribution, backend=group.backend, world_size=world)
    # Local snapshots can be replaced without changing their path. Bind resumes to
    # their actual weights and tokenizer as well as the train and validation checksums.
    signature = dict(stage=args.stage, parent=parent, model=args.model, revision=args.revision, dtype=str(dtype), snapshots=local_files,
                     source_sha256={Path(f).name: prepare_sft.file_hash(Path(f))
                                    for f in (__file__, qwen.__file__, data_cache.__file__, validation_sampling.__file__)},
                     template_sha256=lineage.template_hash(tokenizer),
                     data=splits, seed=args.seed, batch_size=args.batch_size,
                     gradient_accumulation=args.gradient_accumulation, method='full',
                     data_lineage=dict(
                         prepared_manifest_sha256=prepare_sft.file_hash(args.train.parent / 'manifest.json'),
                         studio=manifest.get('studio'),
                         studio_exports=[source['studio_export'] for source in manifest['sources']
                                         if 'studio_export' in source]),
                     lr=args.learning_rate, attention_backend=hardware['attention_backend'],
                     gdn_kernel_packages=hardware.get('gdn_kernel_packages', {}))
    from . import runtime_identity
    runtime_identity.bind(signature)
    record_features(signature, args, model, hardware, device=device, batching_policy=batching_policy,
                    settings=settings, schedule=schedule, validation_datasets=validation_datasets,
                    group=group, sharded=sharded, scheme=scheme if args.stage == 'qat' else None)
    tracking = {} if lead else None
    cursor = {}
    start = resume(args.resume, signature, model, optimizer, scaler, extra=cursor,
                   tracking=tracking, lead=lead) if args.resume else 0
    # Legacy checkpoints had no skipped attempts, so their data cursor equals the optimizer step.
    start_attempt = cursor.get('attempt', start) if args.resume else 0
    start_streak = cursor.get('consecutive_bad_batches', 0)
    if (type(start) is not int or type(start_attempt) is not int or
            not 0 <= start <= start_attempt or start_attempt > attempt_limit or
            type(start_streak) is not int or not 0 <= start_streak <= start_attempt - start):
        raise ValueError('Invalid checkpoint progress cursor')
    bucket_options = dict(batched_grad_copy=True) if args.ddp_batched_grad_copy else {}
    wrapper = model if sharded else group.wrap(model, device, **bucket_options) if group else None
    out = args.output
    validation_engine = None
    if args.validation_config_obj is not None:
        from .validation.distributed import ValidationDistribution
        from .validation.engine import ValidationEngine

        distribution = ValidationDistribution.from_training(
            group=group, sharded=sharded, parallelism=getattr(args, 'parallelism', None), device=device)
        validation_state = cursor.get('validation')
        if validation_state is None and cursor.get('tokens_seen') is not None:
            validation_state = {'tokens_seen': cursor['tokens_seen']}
        validation_engine = ValidationEngine(
            args.validation_config_obj, validation_datasets, model=wrapper or model, pad=pad, device=device,
            distribution=distribution, output=out, state=validation_state,
            quick_steps=args.eval_every if isinstance(args.eval_every, int) else None,
            full_steps=0 if args.eval_every == 0 else None, batch_size=args.eval_batch_size,
            schedule_explicit=bool(getattr(args, '_eval_every_explicit', False)))
    effective_eval_every = (effective_validation_eval_every(validation_engine.scheduler)
                            if validation_engine is not None else args.eval_every)
    effective_eval_interval = effective_eval_every if isinstance(effective_eval_every, int) else None
    at_stop = start_attempt >= attempt_limit or start >= stop
    from .timebox import finalization_mode
    local_error = None
    try:
        finalize_only = finalization_mode(args, cursor, at_stop)
    except ValueError as error:
        local_error, finalize_only = error, False
    if group:
        # All ranks must take the same branch even if a local receipt is missing or stale.
        modes = group.numbers(-1 if local_error else int(finalize_only), device)
        if -1 in modes or len(set(modes)) != 1:
            if local_error:
                raise local_error
            raise ValueError('Distributed checkpoint finalization state mismatch')
        finalize_only = bool(modes[0])
    elif local_error:
        raise local_error
    monitor = wandb_monitor.Monitor()
    resume_best_error = None
    resume_best = validation_engine is not None and validation_engine.best_step is not None and args.resume
    if lead:
        out.mkdir(parents=True)
        if resume_best:
            try:
                source_best = args.resume.parent / 'checkpoint.best.pt'
                expected_loss = (validation_engine.best_result.target.loss
                                 if validation_engine.best_result is not None
                                 and validation_engine.best_result.target is not None else None)
                best_path, _, _ = resolve_best_for_resume(
                    source_best, step=validation_engine.best_step, loss=expected_loss,
                    score=validation_engine.best_score, signature=signature)
                destination_best = out / 'checkpoint.best.pt'
                if best_path.resolve() != destination_best.resolve():
                    _copy_best_checkpoint(best_path, destination_best)
            except Exception as error:
                resume_best_error = error
    if resume_best:
        _synchronize_rank_error(group, device, resume_best_error)
    monitoring_error = None
    if lead:
        try:
            if args.stage == 'cpt':
                monitor = wandb_monitor.start(
                    args, out, args.stage, tracking.get('wandb'), stack,
                    cpt_history=(parent or {}).get('cpt_history'), dataset=splits['train']['sha256'],
                    parent_tracking=getattr(args, '_kai_cpt_parent_wandb', None))
            else:
                monitor = wandb_monitor.start(args, out, args.stage, tracking.get('wandb'), stack)
        except ValueError as error:
            monitoring_error = error
    _synchronize_rank_error(group, device, monitoring_error)
    info = dict(signature=signature, hardware=hardware, start_step=start, stop_step=stop,
                start_attempt=start_attempt, attempt_limit=attempt_limit, finalize_only=finalize_only,
                start_consecutive_bad_batches=start_streak, bad_batch_policy=policy,
                epochs=args.epochs, max_length=args.max_length, manifest=manifest,
                eval_every=effective_eval_every, requested_eval_every=args.eval_every,
                eval_every_interval=effective_eval_interval, save_best=args.save_best,
                keep_best_previous=getattr(args, 'keep_best_previous', False),
                best_loss_ema=getattr(args, 'best_loss_ema', 0.),
                calibration_method=getattr(args, 'calibration_method', 'median'),
                eval_batch_size=args.eval_batch_size, keep_checkpoints=args.keep_checkpoints,
                **({'validation_config': args.validation_config_obj.to_dict()} if validation_engine is not None else {}),
                **restore_info,
                versions={name: version(name) for name in ('torch', 'transformers', 'accelerate')})
    if args.stage == 'cpt' and parent and parent.get('cpt_history'):
        history = parent['cpt_history']
        info['cpt_continuation'] = dict(dataset_number=len(history) + 1, parent_checkpoint_sha256=history[-1]['checkpoint_sha256'],
                                        train_sha256=splits['train']['sha256'], validation_sha256=splits['validation']['sha256'],
                                        same_validation=splits['validation']['sha256'] == history[-1]['validation_sha256'])
    if budget:
        info['budget'] = budget.info()
    if checkpoint_timer:
        info['checkpoint_timer'] = checkpoint_timer.info()
    if batching_policy is not None:
        info['batching'] = batching_policy.record()
        info['batching_metrics'] = plan_for_epoch.epoch_zero_metrics
    from .timebox import PeriodicBackup
    periodic_backup = PeriodicBackup.configured(args, backup_repo)
    if backup_repo:
        info['hf_backup_repo'] = backup_repo
        info['hf_upload_every'] = periodic_backup.every if periodic_backup else 0
    if monitor.identity is not None:
        info['wandb'] = monitor.identity
    staging_mib = getattr(args, 'async_checkpoint_mib', 0)
    writer = CheckpointWriter(staging_mib) if lead and staging_mib else None
    if writer:
        stack.callback(writer.close)
        info['async_checkpoint_mib'] = staging_mib
    if lead:
        info['checkpoint_storage'] = storage
        write_json(out / 'run.json', info)
        print(json.dumps(hardware), flush=True)
    # DDP validates only on the unwrapped rank-0 replica. FSDP2 validation
    # requires every rank to enter the same collectives and forward batches.
    step, attempt, tokens, longest_update, saved = start, start_attempt, 0, 0., None
    valid_tokens = 0
    streak = start_streak
    last_failure = None
    validation_seconds_total = 0.
    validation_tokens_this_run = 0
    training_seconds_total = 0.
    checkpoint_seconds_total = 0.
    validation_deferred_total = 0
    best_checkpoint_deferred = False
    validation_tokens = token_count(valid)
    calibration_updates = []
    calibration_validation_seconds = []
    calibration_resolved = False
    calibration_recalibrated = False
    # A scheduled ordinary snapshot may have the correct update cursor but
    # predate completed validation. Pause must not mistake it for current state.
    validation_dirty = False
    pending_write = False

    def done():
        return attempt >= attempt_limit or step >= stop

    def flush_checkpoint(*, wait=True):
        nonlocal saved, pending_write, checkpoint_seconds_estimate, checkpoint_seconds_total
        if not pending_write:
            return 0.
        completed = None
        error = None
        if writer:
            try:
                completed = writer.drain(wait=wait)
            except Exception as failure:
                error = failure
        # Every rank tracks the same pending state. A background failure is
        # observed on the next update boundary, before another collective.
        completed = _rank0_result(group, error, completed)
        if completed:
            saved, blocked, duration = completed
            pending_write = False
            if lead:
                checkpoint_seconds_total += blocked
                checkpoint_seconds_estimate = max(checkpoint_seconds_estimate, duration)
                return blocked
        return 0.

    def save_checkpoint(path, *, published=False, background=False):
        nonlocal saved, pending_write, checkpoint_seconds_estimate, checkpoint_seconds_total, validation_dirty
        waited = flush_checkpoint()
        source_phase = cursor.get('phase')
        eligible = step > start or (finalize_only and step > 0
                                    and source_phase in (None, 'finalize', 'publish'))
        if published and not eligible:
            raise RuntimeError('Refusing to publish a checkpoint without a successful optimizer update')
        phase = ('publish' if published else
                 'finalize' if done() and eligible else
                 'no_updates' if done() else 'train')
        extra = dict(cursor, attempt=attempt, consecutive_bad_batches=streak, phase=phase)
        if validation_engine is not None:
            extra['validation'] = validation_engine.state_dict()
            extra['tokens_seen'] = validation_engine.tokens_seen
        started = perf_counter()
        options = dict(writer=writer) if background and writer and phase == 'train' else {}
        try:
            queued = checkpoint(path, signature, step, model, optimizer, scaler,
                                extra=extra, wandb=monitor.identity, lead=lead,
                                rotate=args.keep_checkpoints, group=group, **options)
        finally:
            elapsed = perf_counter() - started
            if lead:
                checkpoint_seconds_total += elapsed
                checkpoint_seconds_estimate = max(checkpoint_seconds_estimate, elapsed)
        pending_write = bool(queued)
        if not queued:
            saved = (step, attempt, phase)
            if validation_engine is not None:
                cleanup_error = None
                if lead:
                    try:
                        _discard_best_recovery(out / 'checkpoint.best.pt')
                    except Exception as failure:
                        cleanup_error = failure
                _synchronize_rank_error(group, device, cleanup_error)
        validation_dirty = False
        return waited + elapsed if lead else 0.

    def save_for_attempt(successful):
        if done() or (successful and step % args.save_every == 0):
            return save_checkpoint(out / 'checkpoint.pt', background=not done())
        return 0.

    # Legacy best state is local to each output run. The opt-in validation
    # engine persists its protocol, constraints and score for exact resume.
    if validation_engine is None:
        cursor.pop('best_validation_loss', None)
        cursor.pop('best_step', None)
        cursor.pop('best_score', None)
    best_loss = (validation_engine.best_result.target.loss
                 if validation_engine is not None and validation_engine.best_result is not None
                 and validation_engine.best_result.target is not None else None)
    best_step = validation_engine.best_step if validation_engine is not None else None
    best_score = validation_engine.best_score if validation_engine is not None else None
    smoothed_loss = None

    def record_validation_score(validation_loss):
        nonlocal smoothed_loss
        if validation_loss is None:
            return None
        smoothed_loss = smoothed_validation_score(
            smoothed_loss, validation_loss, getattr(args, 'best_loss_ema', 0.))
        return smoothed_loss

    def save_best_checkpoint(validation_step, validation_loss, validation_score, *, phase,
                             validation_result=None, selection_mode='min'):
        nonlocal best_loss, best_step, best_score, checkpoint_seconds_estimate, checkpoint_seconds_total
        if not args.save_best or validation_loss is None:
            return 0.
        improved = (best_score is None or
                    (validation_score > best_score if selection_mode == 'max'
                     else validation_score < best_score))
        if best_score is not None and not improved:
            return 0.
        extra = dict(cursor, attempt=attempt, consecutive_bad_batches=streak, phase=phase,
                     best_validation_loss=validation_loss, best_step=validation_step,
                     best_score=validation_score)
        if validation_engine is not None and validation_result is not None:
            # A best checkpoint is independently resumable. Persist the engine
            # state with this candidate promoted before the atomic write; the
            # in-memory promotion below still happens only after verification.
            validation_state = validation_engine.state_dict()
            validation_state.update(best_score=validation_score, best_step=validation_step,
                                    best_result=validation_result.to_dict())
            extra.update(validation=validation_state, tokens_seen=validation_engine.tokens_seen)
        path = out / 'checkpoint.best.pt'
        local_error = None
        best_started = perf_counter()
        if lead:
            metadata_path = best_metadata_path(path)
            # A resumable validation engine may reference the old best from
            # checkpoint.pt or checkpoint.prev.pt even if the user did not
            # request a weights-only backup.
            keep_previous = (getattr(args, 'keep_best_previous', False)
                             or validation_engine is not None)
            rotated = keep_previous and path.exists()
            previous_metadata = None
            previous_identity = None
            rotated_metadata = None
            gather_entered = False
            mutation_started = False
            try:
                # Read the old pair before the FSDP2 gather, but defer any error
                # until after the collective so non-leads cannot be stranded.
                previous_metadata = _read_best_metadata(path) if path.exists() else None
                previous_identity = _checkpoint_identity(path) if rotated else None
                if rotated:
                    try:
                        rotated_metadata = _read_best_metadata(previous_checkpoint(path))
                    except ValueError:
                        rotated_metadata = None
                if rotated and validation_engine is not None:
                    _preserve_best_previous(path)
                # Rotate/remove the old sidecar before replacing its checkpoint.
                # A crash then leaves either a valid legacy checkpoint or a valid
                # rotated pair, never new bytes paired with an old checksum.
                mutation_started = True
                if rotated:
                    _rotate_best_metadata(path)
                elif metadata_path.exists():
                    metadata_path.unlink()
                    _fsync_directory(out)
                gather_entered = True
                checkpoint(path, signature, validation_step, model, optimizer, scaler,
                           extra=extra, wandb=monitor.identity, lead=lead, rotate=keep_previous)
                _, digest, size = verify_best_checkpoint(
                    path, step=validation_step, loss=validation_loss, phase=phase,
                    signature=signature, require_optimizer=True, check_sidecar=False)
                write_json(metadata_path, dict(format=BEST_CHECKPOINT_FORMAT, sha256=digest, bytes=size,
                                               step=validation_step, loss=validation_loss,
                                               score=validation_score, phase=phase))
            except Exception as error:
                # Never advertise a best score for an unverified write. Restore
                # the last verified pair before broadcasting the failure.
                try:
                    if mutation_started:
                        if rotated:
                            if _checkpoint_identity(path) == previous_identity:
                                _restore_best_metadata(path, previous_metadata)
                                _restore_best_metadata(previous_checkpoint(path), rotated_metadata)
                            elif (previous_checkpoint(path).is_file() or best_metadata_path(
                                    previous_checkpoint(path)).is_file()):
                                _restore_best_previous(path)
                        elif not rotated:
                            if previous_metadata is not None and path.is_file():
                                try:
                                    _, old_digest, old_size = verify_best_checkpoint(path, check_sidecar=False)
                                except ValueError:
                                    pass
                                else:
                                    if (old_digest == previous_metadata['sha256']
                                            and old_size == previous_metadata['bytes']):
                                        write_json(metadata_path, previous_metadata)
                            if metadata_path.exists() and previous_metadata is None:
                                metadata_path.unlink()
                except Exception as rollback_error:
                    error = rollback_error
                local_error = error
                if sharded and not gather_entered:
                    # Preflight failed before rank 0 entered portable_state().
                    # Join the single gather already waiting on non-lead ranks.
                    try:
                        from .fsdp2 import portable_state

                        portable_state(model, optimizer, lead=True)
                    except Exception as gather_error:
                        local_error = gather_error
        elif sharded:
            # Every FSDP2 rank must enter portable_state() collectives, even though
            # only rank 0 writes and verifies files. Commit state only after the
            # rank-0 write has been synchronized as successful.
            try:
                checkpoint(path, signature, validation_step, model, optimizer, scaler,
                           extra=extra, wandb=monitor.identity, lead=False, rotate=False)
            except Exception as error:
                local_error = error
        # DDP non-leads skip file ownership but still wait here. No rank may enter
        # the next training collective while rank 0 is aborting a failed write.
        message = _synchronize_rank_error(group, device, local_error)
        if message is not None:
            if group is None:
                raise local_error
            raise RuntimeError(f"Distributed checkpoint operation failed: {message}")
        if lead:
            # Include post-write hashing/loading, sidecar publication, synchronization
            # and any rollback in both the timebox estimate and reported overhead.
            best_elapsed = perf_counter() - best_started
            checkpoint_seconds_total += best_elapsed
            checkpoint_seconds_estimate = max(checkpoint_seconds_estimate, best_elapsed)
        cursor.update(best_validation_loss=validation_loss, best_step=validation_step,
                      best_score=validation_score)
        best_loss, best_step, best_score = validation_loss, validation_step, validation_score
        if validation_engine is not None and validation_result is not None:
            validation_engine.commit_best(validation_result, validation_score)
        return best_elapsed if lead else 0.

    def upload_periodic():
        if (periodic_backup is None or done() or not periodic_backup.due(
                step, args.save_every, budget=budget, group=group, device=device)):
            return 0., None
        # A scheduled save may have used the bounded asynchronous writer.
        # Complete its publication before reading and hashing its files.
        blocked = flush_checkpoint()
        return blocked, periodic_backup.publish(out, step, group=group)

    def insurance_checkpoint(prior_upload=None):
        if checkpoint_timer is None or not checkpoint_timer.requested(group, device):
            return 0., None
        # This runs only after a successful update. Reuse the ordinary scheduled
        # (or terminal pre-validation) snapshot, including an in-flight writer.
        blocked = flush_checkpoint()
        phase = 'finalize' if done() else 'train'
        same_snapshot = saved == (step, attempt, phase) and not validation_dirty
        if not same_snapshot:
            blocked += save_checkpoint(out / 'checkpoint.pt')
        event = checkpoint_timer.publish(out, backup_repo, step, attempt, phase,
                                         group=group, prior_upload=prior_upload if same_snapshot else None)
        return blocked, event

    def best_write_deferred_by_budget():
        if budget is None:
            return False
        # Before the first completed checkpoint write there is no trustworthy
        # duration estimate. Defer optionally rather than guessing and risking
        # the upload reserve; the collective still keeps every rank aligned.
        estimate = checkpoint_seconds_estimate if checkpoint_seconds_estimate > 0 else math.inf
        return budget.requested(group, device, estimate=estimate)

    def synchronize_validation(value, seconds):
        if not group:
            return value, seconds
        # DDP validates only on rank 0. CP and FSDP2 validate on every rank. Broadcast the
        # authoritative loss and slowest-rank duration so scheduling, calibration,
        # metrics, and best selection make the same decision on every worker.
        import torch.distributed as dist

        shared = torch.tensor([value is not None, value if value is not None else 0.,
                               seconds if seconds is not None else 0.],
                              dtype=torch.float64, device=device)
        dist.broadcast(shared, src=0)
        if collective_validation:
            duration = torch.tensor([seconds if seconds is not None else 0.],
                                    dtype=torch.float64, device=device)
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
            shared[2] = duration[0]
        return (float(shared[1]) if shared[0].item() else None), float(shared[2])

    def resolve_auto_interval(*, validation_seconds):
        nonlocal eval_every, calibration_resolved, calibration_recalibrated
        if not auto_eval_every or len(calibration_updates) < AUTO_CALIBRATION_UPDATES:
            return False
        update_seconds = calibration_seconds(
            calibration_updates, getattr(args, 'calibration_method', 'median'))
        proposed = (automatic_validation_interval(validation_seconds, update_seconds)
                    if lead else 0)
        if group:
            # DDP and FSDP2 ranks must agree on the schedule. In particular, an
            # FSDP2 rank must not skip a validation collective chosen by rank 0.
            import torch.distributed as dist

            shared = torch.tensor([proposed], dtype=torch.int64, device=device)
            dist.broadcast(shared, src=0)
            eval_every = int(shared.item())
        else:
            eval_every = proposed
        if not calibration_resolved:
            calibration_resolved = True
        else:
            calibration_recalibrated = True
        if lead:
            write_json(out / 'run.json', dict(
                info, eval_every_interval=eval_every,
                calibration=dict(
                    method=getattr(args, 'calibration_method', 'median'),
                    update_count=len(calibration_updates),
                    update_seconds=list(calibration_updates),
                    update_estimate=update_seconds,
                    validation_seconds=list(calibration_validation_seconds),
                    resolved=calibration_resolved, recalibrated=calibration_recalibrated)))
        return True

    def pause_if_due(estimate=0.):
        if done():
            return False  # Terminal no-update handlers must run; never upload them as paused work.
        if writer and writer.pending:
            estimate += checkpoint_seconds_estimate
        if not budget or not budget.requested(group, device, estimate=estimate):
            return False
        flush_checkpoint()
        # Both DDP and FSDP2 keep peers alive through the coordinated save
        # and publication, rather than letting a non-writing rank race ahead.
        budget.pause(out, start, step, save_checkpoint,
                     already_saved=saved == (step, attempt, 'train') and not validation_dirty,
                     group=group)
        return True

    requested_eval_every = args.eval_every
    # Auto scheduling stays pending until three successful updates provide a
    # stable update-time sample. None cannot accidentally satisfy a modulo test.
    eval_every = None if requested_eval_every == 'auto' else requested_eval_every
    auto_eval_every = requested_eval_every == 'auto' and validation_engine is None

    def run_engine_validation(level, step, *, validation_budget=budget, train_loss=None):
        nonlocal validation_dirty
        if validation_engine is None:
            return None
        from .validation.executor import ValidationInterrupted

        try:
            result = validation_engine.run(level, step=step, budget=validation_budget, train_loss=train_loss)
            validation_dirty = True
            return result
        except ValidationInterrupted:
            # The engine never appended history or published a partial result.
            return None

    def save_engine_best(result, *, phase):
        if validation_engine is None or result is None or result.level != 'full' or not args.save_best:
            return 0., False, None
        decision = validation_engine.selection_decision(result, best_score=best_score)
        if not decision.eligible or not decision.improved:
            return 0., False, decision
        # An improving Full result is the only copy of these weights. Deferring
        # it while training continues would permanently lose the best model when
        # a later result is worse, so publish the candidate before the next update.
        score = decision.score
        elapsed = save_best_checkpoint(
            result.step, result.target.loss, score, phase=phase, validation_result=result,
            selection_mode=validation_engine.config.selection.mode)
        return elapsed, False, decision

    initial_validation_seconds = None
    before = None
    if not finalize_only:
        if pause_if_due():
            return
        if validation_engine is not None:
            baseline_level = 'full' if validation_engine.config.baseline_full else 'quick'
            initial_run = None
            restored_baseline = validation_engine.baselines.get(baseline_level) if args.resume else None
            if restored_baseline is not None:
                before = restored_baseline.target.loss
                initial_validation_seconds = 0.
                validation_tokens = restored_baseline.total_tokens
            else:
                initial_run = run_engine_validation(baseline_level, start)
            if initial_run is None and restored_baseline is None:
                before, initial_validation_seconds = None, None
            elif initial_run is not None:
                before = initial_run.result.target.loss
                initial_validation_seconds = initial_run.result.seconds
                validation_tokens = initial_run.result.total_tokens
                validation_tokens_this_run += validation_tokens
                if lead:
                    print(initial_run.text, flush=True)
        else:
            validation_started = perf_counter()
            before = validate(model, valid, args.batch_size, pad, device, budget=budget,
                              group=group if collective_validation else None) if lead or collective_validation else None
            validation_elapsed = perf_counter() - validation_started if lead or collective_validation else None
            before, initial_validation_seconds = synchronize_validation(before, validation_elapsed)
            if initial_validation_seconds is not None:
                calibration_validation_seconds.append(initial_validation_seconds)
        validation_seconds_total += initial_validation_seconds or 0.
        if pause_if_due():
            return
        if lead:
            initial_row = dict(step=start, validation_loss=before,
                               validation_seconds=initial_validation_seconds,
                               validation_tokens=validation_tokens,
                               validation_kind='initial')
            if initial_validation_seconds and initial_validation_seconds > 0:
                initial_row['validation_tokens_per_second'] = validation_tokens / initial_validation_seconds
            if validation_engine is not None and initial_run is not None:
                initial_row['validation_datasets'] = {
                    name: item.loss for name, item in initial_run.result.datasets.items()}
                initial_row['validation_level'] = initial_run.result.level
            print(json.dumps(initial_row), flush=True)
            monitor.mark(validation_loss_before=before,
                         validation_seconds_initial=initial_validation_seconds,
                         validation_tokens=validation_tokens)
    readers = stack.enter_context(ExitStack())
    profiler = stack.enter_context(update_stream.profiling(args, group))
    with ((out / 'metrics.jsonl').open('x', encoding='utf-8') if lead else open(os.devnull, 'w')) as log:
        if finalize_only:
            row = dict(finalize_only=True, step=step, attempt=attempt)
            print(json.dumps(row), file=log, flush=True)
            if lead:
                print(json.dumps(row), flush=True)
        for epoch in range(start_attempt // steps_per_epoch, args.epochs):
            if batching_policy is None:
                rows = list(range(len(train)))
                random.Random(args.seed + epoch).shuffle(rows)
                prepared = enumerate(batches(rows, group_size))
            else:
                plan = plan_for_epoch(epoch)
                first = max(0, attempt - epoch * steps_per_epoch)
                prepared = ((group_index, plan.group_indices(group_index))
                            for group_index in range(first, len(plan)))
            stream = update_stream.updates(
                prepared, train, args=args, epoch=epoch, start=max(0, attempt - epoch * steps_per_epoch),
                plan=plan if batching_policy is not None else None, group=group, device=device)
            readers.enter_context(closing(stream))
            for index, indices, read in stream:
                if done():
                    break
                if pending_write:
                    flush_checkpoint(wait=False)
                if pause_if_due(longest_update):
                    return
                t0 = perf_counter()
                if profiler:
                    profiler.begin_step(attempt)
                parallel = None
                rank_metrics = plan.metrics(index) if batching_policy is not None else None
                with update_stream.span('data_wait'):
                    examples, fallback = read()
                if group:
                    with update_stream.span('communication', device):
                        if context_parallel:
                            from kai_model.context_parallel import local_token_count
                            local_count = local_token_count(examples, group.rank, group.size)
                        else:
                            local_count = sum(token_count(batch) for batch in examples)
                        rank_tokens = group.numbers(local_count, device)
                    n = sum(rank_tokens)
                    parallel = (group, wrapper, n, fallback)
                else:
                    n = token_count(examples)
                apply_schedule = optimizer_mix.apply_schedule if args.optimizer == 'mix' else wsd.apply
                lr_metrics = apply_schedule(optimizer, args.learning_rate, schedule, step)
                # The disabled schedule still uses a constant reference LR.
                # Capture the real group LRs after scheduling, before the update.
                lr_metrics.setdefault('learning_rate', args.learning_rate)
                if args.optimizer == 'mix':
                    lr_metrics['learning_rate_groups'] = {
                        group['kai_role']: float(group['lr']) for group in optimizer.param_groups}
                mtp_depth = mtp_config.sample_depth(args, step)
                objectives = {} if mtp_depth is not None else None
                try:
                    loss, norm = update(model, optimizer, scaler, examples,
                                        1 if batching_policy is not None else args.batch_size,
                                        pad, device, parallel=parallel, loss_metrics=objectives,
                                        mtp_depth=mtp_depth)
                except NonFiniteLoss as error:
                    if profiler:
                        update_stream.finish(profiler, n, rank_metrics, skipped=True)
                    # Never change weights, the LR schedule, or MTP depth on a failed update.
                    # Only explicitly permitted skips advance the dataset cursor.
                    next_attempt, next_streak = attempt + 1, streak + 1
                    stop_reason = bad_batch_stop(policy, step, next_attempt, next_streak)
                    failure = dict(attempt=next_attempt, step=step, next_optimizer_step=step + 1,
                                   epoch=epoch + 1, reason=str(error), supervised_tokens=n,
                                   prepared_indices=indices, index_kind='cpt_window' if kind == 'cpt' else 'prepared_example',
                                   learning_rate=lr_metrics.get('learning_rate', args.learning_rate),
                                   mtp_depth=mtp_depth, consecutive_bad_batches=next_streak,
                                   non_finite_parameters=non_finite_gradients(model, group=group, device=device))
                    last_failure = failure
                    full.zero_grad(model, optimizer)
                    seconds = perf_counter() - t0
                    longest_update = max(longest_update, seconds)
                    if stop_reason:
                        flush_checkpoint()
                        failure.update(stop_reason=stop_reason, checkpoint_attempt=attempt,
                                       skipped_batches_total=attempt - step, bad_batch_policy=policy)
                        if lead:
                            write_json(out / 'failure.json', failure)
                            monitor.mark(failure_reason=stop_reason, skipped_batches_total=attempt - step,
                                         optimizer_step=step, attempt=attempt)
                        # Persist the latest successful state, but deliberately do not consume
                        # the offending attempt; it may be retried after investigating the cause.
                        if saved != (step, attempt, 'train') or validation_dirty:
                            save_checkpoint(out / 'checkpoint.pt')
                        raise NonFiniteLoss(
                            f'{error} at attempt {next_attempt} (next optimizer step {step + 1}); '
                            f'{stop_reason}. No optimizer step was applied. '
                            f'Checkpoint: {out / "checkpoint.pt"}. Details: {out / "failure.json"}. ' +
                            ('Investigate the non-finite loss/gradient before resuming.' if policy['enabled'] else
                             'Investigate the cause, or explicitly opt in to --skip-bad-batch.')
                            ) from error
                    attempt, streak = next_attempt, next_streak
                    row = dict(seconds=seconds, skipped=True, skipped_batches_total=attempt-step, **failure)
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
                    if lead:
                        print(json.dumps(row), flush=True)
                        monitor.log(row)
                    save_for_attempt(False)
                    if done():
                        break
                    if pause_if_due():
                        return
                    continue
                seconds = perf_counter() - t0
                if group:
                    # Calibration and ETA must use the slowest worker, not a
                    # potentially faster rank-0 replica.
                    import torch.distributed as dist
                    shared_seconds = torch.tensor([seconds], dtype=torch.float64, device=device)
                    dist.all_reduce(shared_seconds, op=dist.ReduceOp.MAX)
                    seconds = float(shared_seconds[0])
                training_seconds_total += seconds
                longest_update = max(longest_update, seconds)
                attempt += 1
                step += 1
                streak = 0
                tokens += n
                if validation_engine is not None:
                    validation_engine.advance(n)
                    validation_engine.observe_update(seconds, n)
                if rank_metrics is not None:
                    valid_tokens += rank_metrics['valid_tokens']
                row = dict(step=step, attempt=attempt, epoch=epoch + 1, loss=loss, grad_norm=norm,
                           skipped_batches_total=attempt-step, consecutive_bad_batches=streak,
                           supervised_tokens=n, seconds=seconds, supervised_tokens_per_second=n / seconds)
                if rank_metrics is not None:
                    row.update({key: value for key, value in rank_metrics.items()
                                if key != 'supervised_tokens'})
                    row['valid_tokens_per_second'] = rank_metrics['valid_tokens'] / seconds
                    if rank_metrics['rank_workload_difference'] is not None:
                        row['rank_workload_difference'] = rank_metrics['rank_workload_difference']
                row.update(lr_metrics)
                if objectives is not None:
                    row.update(objectives)
                if group:
                    row['supervised_tokens_per_rank'] = rank_tokens
                if device.type == 'tpu':
                    row['peak_allocated_tpu_bytes'] = torch.accelerator.max_memory_allocated()
                if device.type == 'cuda':
                    row['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
                    if group:
                        row['peak_allocated_per_gpu'] = group.numbers(row['peak_allocated_bytes'], device)
                    else:
                        row['peak_allocated_per_gpu'] = full.peaks(hardware)
                # Keep a pre-validation recovery point in case evaluation is
                # interrupted. Refresh it after successful validation below when
                # this step is scheduled for saving or promotes a new best.
                with update_stream.span('checkpoint'):
                    checkpoint_elapsed = save_for_attempt(True)
                    blocked, timer_event = insurance_checkpoint()
                    checkpoint_elapsed += blocked
                # The legacy best path can replace a referenced best during
                # validation without refreshing the pre-validation ordinary
                # checkpoint. Back up before that replacement. The validation
                # engine refreshes its ordinary snapshot after validation.
                if validation_engine is None and timer_event is None:
                    blocked, backup_event = upload_periodic()
                    checkpoint_elapsed += blocked
                    if backup_event is not None:
                        row['hub_backup'] = backup_event
                if auto_eval_every:
                    calibration_updates.append(seconds)
                    update_estimate = calibration_seconds(
                        calibration_updates, getattr(args, 'calibration_method', 'median'))
                    row.update(calibration_update_count=len(calibration_updates),
                               calibration_update_estimate=update_estimate,
                               calibration_method=getattr(args, 'calibration_method', 'median'),
                               calibration_complete=len(calibration_updates) >= AUTO_CALIBRATION_UPDATES)
                    if len(calibration_updates) <= AUTO_CALIBRATION_UPDATES:
                        row.update(calibration_update_seconds=list(calibration_updates),
                                   calibration_validation_seconds=list(calibration_validation_seconds))
                    if len(calibration_updates) == AUTO_CALIBRATION_UPDATES:
                        resolve_auto_interval(validation_seconds=calibration_seconds(
                            calibration_validation_seconds, getattr(args, 'calibration_method', 'median')))
                        row['eval_every_interval'] = eval_every
                periodic_loss = None
                periodic_seconds = None
                periodic_result = None
                periodic_level = None
                validation_deferred = False
                if validation_engine is not None:
                    average_tokens = validation_engine.scheduler.update_tokens_ema or n
                    remaining_tokens = max(0, int((stop - step) * average_tokens))
                    tokens_to_checkpoint = max(0, (args.save_every - step % args.save_every) * int(average_tokens))
                    full_due = (not done() and validation_engine.due(
                        'full', step=step, remaining_tokens=remaining_tokens,
                        tokens_to_checkpoint=tokens_to_checkpoint))
                    quick_due = (not done() and validation_engine.due(
                        'quick', step=step, remaining_tokens=remaining_tokens,
                        tokens_to_checkpoint=tokens_to_checkpoint))
                    periodic_due = full_due or quick_due
                    # When both levels are due, serve the one that has waited
                    # longer. Always choosing Quick starves Full under a fast
                    # Quick cadence (for example --eval-every 1).
                    if full_due and quick_due:
                        periodic_level = ('full' if step - validation_engine.scheduler.last_full_step
                                          >= step - validation_engine.scheduler.last_quick_step else 'quick')
                    else:
                        periodic_level = 'quick' if quick_due else 'full'
                else:
                    updates_this_run = step - start
                    schedule_step = updates_this_run if auto_eval_every else step
                    periodic_due = (not done() and isinstance(eval_every, int) and eval_every > 0
                                    and schedule_step % eval_every == 0)
                if periodic_due:
                    checkpoint_elapsed += flush_checkpoint()
                    validation_estimate = max(
                        [item.seconds for item in validation_engine.history] if validation_engine is not None
                        else calibration_validation_seconds or [0.])
                    # This collective is intentionally outside any rank-local loss
                    # branch: every DDP/FSDP2 worker must make the same defer decision.
                    if budget and budget.requested(group, device, estimate=validation_estimate):
                        validation_deferred = True
                        validation_deferred_total += 1
                        row.update(validation_kind='periodic_deferred',
                                   validation_seconds_estimate=validation_estimate)
                    elif validation_engine is not None:
                        full.zero_grad(model, optimizer)
                        with update_stream.span('validation', device):
                            periodic_run = run_engine_validation(periodic_level, step, train_loss=loss)
                        if periodic_run is None:
                            row['validation_kind'] = 'periodic_incomplete'
                        else:
                            periodic_result = periodic_run.result
                            periodic_loss = periodic_result.target.loss
                            periodic_seconds = periodic_result.seconds
                            validation_tokens = periodic_result.total_tokens
                            validation_tokens_this_run += validation_tokens
                            validation_engine.mark(periodic_level, step=step)
                            row.update(validation_loss=periodic_loss,
                                       validation_kind='periodic_' + periodic_level,
                                       validation_level=periodic_level,
                                       validation_seconds=periodic_seconds,
                                       validation_tokens=validation_tokens,
                                       validation_datasets={name: item.loss
                                                            for name, item in periodic_result.datasets.items()},
                                       validation_issues=[issue.to_dict() for issue in periodic_run.issues])
                            if periodic_seconds and periodic_seconds > 0:
                                row['validation_tokens_per_second'] = validation_tokens / periodic_seconds
                            validation_seconds_total += periodic_seconds
                            if lead:
                                print(periodic_run.text, flush=True)
                            # A quick run may request an unscheduled full run. The
                            # quick result remains valid history; only the complete
                            # full result is eligible for best-checkpoint selection.
                            if periodic_level == 'quick' and not done() and validation_engine.quick_requests_full():
                                full_run = run_engine_validation('full', step, train_loss=loss)
                                if full_run is not None:
                                    periodic_result = full_run.result
                                    periodic_loss = full_run.result.target.loss
                                    periodic_seconds += full_run.result.seconds
                                    validation_tokens += full_run.result.total_tokens
                                    validation_tokens_this_run += full_run.result.total_tokens
                                    validation_engine.mark('full', step=step)
                                    row.update(validation_loss=periodic_loss,
                                               validation_kind='periodic_full_triggered',
                                               validation_level='full',
                                               validation_seconds=periodic_seconds,
                                               validation_tokens=validation_tokens,
                                               validation_datasets={name: item.loss
                                                                    for name, item in full_run.result.datasets.items()})
                                    validation_seconds_total += full_run.result.seconds
                                    if periodic_seconds and periodic_seconds > 0:
                                        row['validation_tokens_per_second'] = validation_tokens / periodic_seconds
                                    if lead:
                                        print(full_run.text, flush=True)
                    else:
                        # Match the gradient-free initial/final validation path. Besides
                        # lowering peak memory, this keeps auto calibration comparable.
                        full.zero_grad(model, optimizer)
                        if lead or collective_validation:
                            validation_started = perf_counter()
                            periodic_loss = validate(model, valid, args.batch_size, pad, device, budget=budget,
                                                     group=group if collective_validation else None)
                            validation_elapsed = perf_counter() - validation_started
                            periodic_loss, periodic_seconds = synchronize_validation(
                                periodic_loss, validation_elapsed)
                        else:
                            periodic_loss, periodic_seconds = synchronize_validation(None, None)
                        row['validation_seconds'] = periodic_seconds
                        row['validation_tokens'] = validation_tokens
                        if periodic_seconds and periodic_seconds > 0:
                            row['validation_tokens_per_second'] = validation_tokens / periodic_seconds
                        validation_seconds_total += periodic_seconds or 0.
                        if periodic_loss is None:
                            row['validation_kind'] = 'periodic_incomplete'
                        else:
                            row.update(validation_loss=periodic_loss, validation_kind='periodic')
                            if not calibration_recalibrated:
                                calibration_validation_seconds.append(periodic_seconds or 0.)
                                if auto_eval_every and calibration_resolved:
                                    resolve_auto_interval(validation_seconds=calibration_seconds(
                                        calibration_validation_seconds,
                                        getattr(args, 'calibration_method', 'median')))
                                    row.update(calibration_recalibrated=True,
                                               calibration_update_seconds=list(calibration_updates),
                                               calibration_validation_seconds=list(calibration_validation_seconds),
                                               eval_every_interval=eval_every)
                best_deferred = False
                best_decision = None
                best_elapsed = 0.
                if validation_engine is not None:
                    previous_best_step = validation_engine.best_step
                    best_elapsed, best_deferred, best_decision = save_engine_best(
                        periodic_result, phase='train')
                    if best_decision is not None:
                        row['best_selection'] = best_decision.reason
                        row['best_constraint_violations'] = best_decision.violations
                else:
                    score = record_validation_score(periodic_loss) if periodic_loss is not None else None
                    if args.save_best and periodic_loss is not None:
                        best_deferred = best_write_deferred_by_budget()
                        if best_deferred:
                            best_checkpoint_deferred = True
                        row['best_checkpoint_deferred'] = best_deferred
                    if periodic_loss is not None and not best_deferred:
                        best_elapsed = save_best_checkpoint(step, periodic_loss, score, phase='train')
                if validation_engine is not None:
                    row['best_checkpoint_deferred'] = best_deferred
                    # Persist both scheduler/history and promoted best before
                    # the next optimizer update. Even an unscheduled Full
                    # improvement needs a matching ordinary checkpoint.
                    if validation_dirty and (step % args.save_every == 0
                                             or validation_engine.best_step != previous_best_step):
                        checkpoint_elapsed += save_checkpoint(out / 'checkpoint.pt')
                    if timer_event is None:
                        blocked, timer_event = insurance_checkpoint()
                        checkpoint_elapsed += blocked
                    if timer_event is None:
                        blocked, backup_event = upload_periodic()
                        checkpoint_elapsed += blocked
                        if backup_event is not None:
                            row['hub_backup'] = backup_event
                # A timer may mature during validation or an ordinary upload at
                # this same update. Reuse the exact snapshot and confirmed upload.
                if timer_event is None:
                    blocked, timer_event = insurance_checkpoint(row.get('hub_backup'))
                    checkpoint_elapsed += blocked
                if timer_event is not None:
                    row['checkpoint_timer'] = timer_event
                if profiler:
                    update_stream.finish(profiler, n, rank_metrics)
                row['checkpoint_seconds'] = checkpoint_elapsed + best_elapsed
                row['wall_seconds'] = perf_counter() - t0
                row['validation_overhead_seconds'] = periodic_seconds or 0.
                if row['wall_seconds'] > 0:
                    row['validation_overhead_fraction'] = row['validation_overhead_seconds'] / row['wall_seconds']
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                if lead:
                    print(json.dumps(row), flush=True)
                    monitor.log(row)
                if done():
                    break
                if pause_if_due():
                    return
            readers.close()
            if done():
                break
    full.zero_grad(model, optimizer)
    flush_checkpoint()
    if (step == start and not finalize_only) or (finalize_only and step == 0):
        # Preserve the data cursor for a later resume, but never publish a completed run with no real update.
        save_checkpoint(out / 'checkpoint.pt')
        if lead:
            write_json(out / 'failure.json', dict(
                reason='no_successful_updates', start_step=start, step=step,
                start_attempt=start_attempt, attempt=attempt,
                skipped_batches_this_run=attempt - start_attempt,
                skipped_batches_total=attempt-step, consecutive_bad_batches=streak,
                bad_batch_policy=policy, last_failure=last_failure))
            monitor.mark(failure_reason='no_successful_updates', skipped_batches_total=attempt-step,
                         optimizer_step=step, attempt=attempt)
        raise RuntimeError('No successful optimizer updates in this run; increase --epochs or --max-steps '
                           'after fixing the non-finite batches. See failure.json; no summary was published.')
    # Terminal validation is part of publication, not another training-time pause point.
    # The unpublished terminal checkpoint lets a crash resume finalize without new updates.
    if saved != (step, attempt, 'finalize'):
        save_checkpoint(out / 'checkpoint.pt')
    final_result = None
    final_validation_seconds = None
    after = None
    if validation_engine is not None:
        if validation_engine.config.final_full:
            final_result = validation_engine.result_at('full', step)
            restored_final = final_result is not None
            if final_result is None:
                final_run = run_engine_validation('full', step, validation_budget=None)
                if final_run is not None:
                    final_result = final_run.result
                    validation_tokens_this_run += final_result.total_tokens
            if final_result is not None:
                after = final_result.target.loss
                final_validation_seconds = 0. if restored_final else final_result.seconds
                validation_tokens = final_result.total_tokens
                validation_seconds_total += final_validation_seconds
                validation_engine.mark('full', step=step)
                if lead and not restored_final:
                    print(final_run.text, flush=True)
        final_best_deferred = False
        if final_result is not None:
            _, final_best_deferred, final_decision = save_engine_best(final_result, phase='finalize')
            if final_best_deferred:
                best_checkpoint_deferred = True
    else:
        validation_started = perf_counter()
        after = validate(model, valid, args.batch_size, pad, device,
                         group=group if context_parallel else None) if lead or collective_validation else None
        validation_elapsed = perf_counter() - validation_started if lead or collective_validation else None
        after, final_validation_seconds = synchronize_validation(after, validation_elapsed)
        validation_seconds_total += final_validation_seconds or 0.
        final_score = record_validation_score(after)
        final_best_deferred = bool(args.save_best and after is not None and best_write_deferred_by_budget())
        if final_best_deferred:
            best_checkpoint_deferred = True
        elif after is not None:
            save_best_checkpoint(step, after, final_score, phase='finalize')
    if saved != (step, attempt, 'publish'):
        save_checkpoint(out / 'checkpoint.pt', published=True)
    benchmark_status = None
    benchmark_name = None
    if validation_engine is not None and validation_engine.config.benchmark is not None \
            and validation_engine.config.benchmark.run_at_end:
        from .validation.benchmark import reconcile_final_benchmark

        benchmark_config = validation_engine.config.benchmark
        benchmark_name = benchmark_config.output_name
        benchmark_status = reconcile_final_benchmark(
            benchmark_config, out / 'checkpoint.pt', out / benchmark_name,
            stored_status=validation_engine.benchmarks.get(benchmark_name),
            resume=args.resume, device=args.device)
    if group:
        # Only rank 0 owns the optional worker/files. Share its serializable
        # status before the FSDP2 state gather so every rank checkpoints it.
        import torch.distributed as dist

        shared = [benchmark_status]
        dist.broadcast_object_list(shared, src=0)
        benchmark_status = shared[0]
    if validation_engine is not None and benchmark_name is not None:
        validation_engine.benchmarks[benchmark_name] = benchmark_status
        save_checkpoint(out / 'checkpoint.pt', published=True)
    if not lead:
        return
    state = torch.load(out / 'checkpoint.pt', map_location='cpu', weights_only=True, mmap=True)
    checkpoint_step = state.get('step')
    extra = state.get('extra') or {}
    checkpoint_attempt = extra.get('attempt', checkpoint_step)
    checkpoint_streak = extra.get('consecutive_bad_batches', 0)
    published = extra.get('phase') == 'publish'
    del state
    if ((checkpoint_step, checkpoint_attempt, checkpoint_streak) != (step, attempt, streak)
            or not published):
        raise RuntimeError(
            f'Refusing to publish summary: checkpoint progress mismatch '
            f'(checkpoint step/attempt/streak {checkpoint_step}/{checkpoint_attempt}/{checkpoint_streak}, '
            f'summary step/attempt/streak {step}/{attempt}/{streak})')
    artifact = full.result(out)
    reported_eval_every = effective_eval_every
    reported_eval_interval = effective_eval_interval
    if validation_engine is None:
        reported_eval_every = requested_eval_every
        reported_eval_interval = eval_every if isinstance(eval_every, int) else None
    summary = dict(start_step=start, step=step, start_attempt=start_attempt, attempt=attempt,
                   keep_checkpoints=args.keep_checkpoints,
                   skipped_batches_this_run=(attempt - start_attempt) - (step - start),
                   skipped_batches_total=attempt-step, consecutive_bad_batches=streak,
                   stop_reason='epoch_limit' if attempt >= attempt_limit else 'max_steps',
                   supervised_tokens_this_run=tokens, training_complete=True,
                   **({'valid_tokens_this_run': valid_tokens,
                       'valid_tokens_per_second': (valid_tokens / training_seconds_total
                                                   if training_seconds_total > 0 else None),
                       'supervised_tokens_per_second': (tokens / training_seconds_total
                                                        if training_seconds_total > 0 else None),
                       'batching': batching_policy.record(),
                       'batching_metrics': plan_for_epoch.epoch_zero_metrics}
                      if batching_policy is not None else {}),
                   **({'finalize_only': True} if finalize_only else {}), **artifact,
                   eval_every=reported_eval_every, requested_eval_every=requested_eval_every,
                   eval_every_interval=reported_eval_interval,
                   validation_loss_before=before, validation_loss_after=after,
                   validation_seconds_initial=initial_validation_seconds,
                   validation_seconds_final=final_validation_seconds,
                   validation_seconds_total=validation_seconds_total,
                   validation_tokens=validation_tokens,
                   validation_deferred_total=validation_deferred_total,
                   **({'tokens_seen': validation_engine.tokens_seen,
                      'validation_datasets_after': ({name: item.loss for name, item in final_result.datasets.items()}
                                                    if final_result is not None else None),
                      'validation_fingerprint': validation_engine.fingerprint,
                      'validation_scheduler': validation_engine.scheduler.to_dict()}
                     if validation_engine is not None else {}),
                   best_checkpoint_deferred=best_checkpoint_deferred,
                   training_seconds_total=training_seconds_total,
                   checkpoint_seconds_total=checkpoint_seconds_total,
                   calibration=dict(
                       method=getattr(args, 'calibration_method', 'median'),
                       update_count=len(calibration_updates),
                       update_seconds=list(calibration_updates),
                       update_estimate=calibration_seconds(
                           calibration_updates, getattr(args, 'calibration_method', 'median')),
                       validation_seconds=list(calibration_validation_seconds),
                       resolved=calibration_resolved, recalibrated=calibration_recalibrated),
                   **({'best_loss_ema': getattr(args, 'best_loss_ema', 0.)} if args.save_best else {}))
    if writer:
        summary['async_checkpoint'] = writer.report()
    if periodic_backup:
        summary['periodic_hub_backup'] = periodic_backup.report()
    if checkpoint_timer:
        summary['checkpoint_timer'] = checkpoint_timer.report()
    accounted_seconds = training_seconds_total + validation_seconds_total + checkpoint_seconds_total
    summary['validation_overhead_fraction'] = (
        validation_seconds_total / accounted_seconds if accounted_seconds > 0 else 0.)
    if validation_engine is not None:
        summary['validation_tokens_per_second'] = (
            validation_tokens_this_run / validation_seconds_total if validation_seconds_total > 0 else None)
        summary['validation_peak_bytes'] = max(
            (item.peak_bytes for item in validation_engine.history), default=0)
    summary.setdefault('supervised_tokens_per_second',
                       tokens / training_seconds_total if training_seconds_total > 0 else None)
    if args.save_best:
        summary.update(best_validation_loss=best_loss, best_step=best_step, best_score=best_score,
                       best_checkpoint='checkpoint.best.pt' if best_step is not None else None)
    if validation_engine is not None:
        summary['capability_benchmarks'] = validation_engine.benchmarks
    write_json(out / 'summary.json', summary)
    if validation_engine is not None:
        from .validation.monitoring import assess
        from .validation.report import training_report

        report_result = final_result or validation_engine.latest('full')
        final_issues = (assess(validation_engine.config, validation_engine.baselines.get('full'), report_result,
                               history=validation_engine.history, train_loss=loss if 'loss' in locals() else None)
                        if report_result is not None else [])
        training_report(out, summary, validation_engine.history,
                        benchmarks=validation_engine.benchmarks, issues=final_issues)
    monitor.mark(validation_loss_after=after, optimizer_step=step, attempt=attempt,
                 skipped_batches_total=attempt-step, skipped_batches_this_run=summary['skipped_batches_this_run'],
                 validation_seconds_initial=initial_validation_seconds,
                 validation_seconds_final=final_validation_seconds,
                 validation_seconds_total=validation_seconds_total,
                 validation_tokens=validation_tokens,
                 validation_overhead_fraction=summary['validation_overhead_fraction'],
                 validation_deferred_total=validation_deferred_total,
                 best_checkpoint_deferred=best_checkpoint_deferred,
                 training_seconds_total=training_seconds_total,
                 checkpoint_seconds_total=checkpoint_seconds_total,
                 calibration_method=summary['calibration']['method'],
                 calibration_update_count=summary['calibration']['update_count'],
                 calibration_update_estimate=summary['calibration']['update_estimate'],
                 calibration_update_seconds=summary['calibration']['update_seconds'],
                 calibration_validation_seconds=summary['calibration']['validation_seconds'],
                 calibration_resolved=summary['calibration']['resolved'],
                 calibration_recalibrated=summary['calibration']['recalibrated'],
                 **({k: summary[k] for k in ('best_validation_loss', 'best_step', 'best_score')
                    if summary.get(k) is not None}))
    if backup_repo:
        from .timebox import complete
        complete(out, backup_repo, step)
    print(json.dumps(summary), flush=True)
    return summary


def main(argv=None, *, stage=None, prog=None):
    return options.launch(argv, stage=stage, prog=prog, run=run)


if __name__ == '__main__':
    main()
