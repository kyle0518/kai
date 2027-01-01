"""Full-parameter Qwen3.5 CPT, answer-only SFT and QAT."""
import argparse
import math
import os
from pathlib import Path
from time import perf_counter

from kai_model import loss_config
from kai_model.architecture_config import architecture_settings
from .. import data_cache, execution, full, lineage, wsd
from ..sequence_length import DEFAULT_LOCAL_MAX_LENGTH as LOCAL_MAX_LENGTH, LEGACY_LOCAL_MAX_LENGTH, TPU_MAX_LENGTH
from .checkpoints import previous_checkpoint, resolve_checkpoint
from .policy import (disable_packed_mp_pipeline, parse_eval_batch_size, parse_eval_every,
                     parse_positive_int, resolve_batching_args)


def training_length(args):
    """Choose the fresh default, or retain the exact recorded resume context."""
    default = TPU_MAX_LENGTH if args.device == 'tpu' else LOCAL_MAX_LENGTH
    if not args.resume:
        return default if args.max_length is None else args.max_length

    import json
    import sys
    import torch

    # Use the same rotated-copy recovery as the trainer. Inspect metadata only.
    args.resume = resolve_checkpoint(args.resume)
    checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True, mmap=True)
    signature = checkpoint.get('signature') if isinstance(checkpoint, dict) else None
    if (not isinstance(signature, dict) or signature.get('stage') != args.stage
            or signature.get('method') != 'full'):
        raise ValueError('--resume requires a full KAI checkpoint from the same training stage')
    recorded = signature.get('max_length')
    if recorded is None and args.stage in ('sft', 'qat'):
        # Old SFT/QAT signatures pinned the effective data but did not store
        # the configured window. A matching local run.json carries that value.
        try:
            metadata = json.loads((args.resume.parent / 'run.json').read_text(encoding='utf-8'))
            if metadata.get('signature') == signature:
                recorded = metadata.get('max_length')
        except (OSError, ValueError, AttributeError):
            pass
        if recorded is None:
            if args.max_length is not None:
                return args.max_length
            recorded = TPU_MAX_LENGTH if args.device == 'tpu' else LEGACY_LOCAL_MAX_LENGTH
            print(f'KAI | Legacy {args.stage} checkpoint does not record --max-length; '
                  f'using the historical default {recorded}. If you used another value, '
                  'pass the original --max-length explicitly.', file=sys.stderr, flush=True)
    if type(recorded) is not int or recorded < 2:
        raise ValueError('Resume checkpoint lacks a valid recorded max length')
    if args.max_length is not None and args.max_length != recorded:
        raise ValueError(f'--max-length {args.max_length} cannot change the recorded resume length {recorded}; '
                         'omit --max-length or pass the original value')
    return recorded


def launch(argv, *, stage, prog, run):
    from ..arguments import (add_runtime, add_split, add_token_batching_options, apply_training_parallelism,
                             check_attention_options, check_model_split, require_model_source, resolve_split)
    from ..timebox import configure, origin
    started = origin(perf_counter())

    p = argparse.ArgumentParser(prog=prog, description=__doc__, allow_abbrev=False)
    if stage is None:
        p.add_argument('--stage', choices=('sft', 'cpt', 'qat'), default='sft')
    else:
        p.set_defaults(stage=stage)
    p.add_argument('--init-full', type=Path, help='completed full run directory; new CPT data or next stage, fresh optimizer and cursor')
    p.add_argument('--validation-windows', type=int, default=128, help='maximum validation rows selected by supervised-length quartiles')
    p.add_argument('--validation-config', type=Path,
                   help='YAML multi-dataset validation config; omitted keeps legacy validation behavior')
    p.add_argument('--validation-tokens', type=parse_positive_int,
                   help='hard supervised-token cap for quick validation (overrides YAML)')
    p.add_argument('--eval-batch-size', type=parse_eval_batch_size, default=None, metavar='N|auto',
                   help='validation batch size independent of training; auto probes a safe value (default: YAML setting)')
    add_split(p, directory_only=stage is not None)
    add_runtime(p, context=stage in (None, 'cpt'))
    from .. import mp_pipeline
    mp_pipeline.add_option(p, argparse)
    data_cache.add_options(p)
    # A group containing only suppressed actions leaves an extra space in
    # CPython 3.10's generated usage; its formatter then raises AssertionError.
    # Keep both legacy options hidden and enforce their mutual exclusion below.
    p.add_argument('--ddp', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--fsdp2', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--fsdp-cpu-offload', action='store_true',
                   help='with --parallelism fsdp2 on CUDA and AdamW, keep shards on host CPU')
    p.add_argument('--nproc', type=int, metavar='N',
                   help='local workers for a multi-process layout (default: 2)')
    from ..model_flags import add_loop_option, add_loop_layers_option, check_loop_layers
    from ..model_flags import add_lastkv_option, check_lastkv

    add_lastkv_option(p)
    add_loop_option(p)
    add_loop_layers_option(p)
    p.set_defaults(method='full')
    from kai_model import mtp_config, ple_config
    from kai_model.architecture_config import add_residual_options

    mtp_config.add_options(p)
    loss_config.add_options(p)
    add_residual_options(p)
    ple_config.add_options(p)
    p.add_argument('--optimizer', choices=tuple(full.OPTIMIZER_IDS),
                   help='default: Adafactor (FSDP2: AdamW); mix uses configurable parameter groups')
    from .. import optimizer_mix

    optimizer_mix.add_option(p)
    p.add_argument('--learning-rate', type=float)
    wsd.add_options(p)
    p.add_argument('--max-length', type=int,
                   help=f'tokens per CPT window or conversation (default: {LOCAL_MAX_LENGTH} '
                        f'on CPU/CUDA; {TPU_MAX_LENGTH} on TPU; resume inherits its recorded length)')
    for name, default in [('epochs', 1), ('max-steps', None),
                          ('batch-size', 1), ('gradient-accumulation', 16),
                          ('save-every', 50)]:
        p.add_argument('--' + name, type=int, default=default)
    p.add_argument('--keep-checkpoints', type=parse_positive_int, default=1, metavar='N',
                   help='keep N ordinary completed checkpoints, including checkpoint.pt (default: 1); staging needs one extra file')
    add_token_batching_options(p)
    execution.add_options(p, runtime=True)
    p.add_argument('--eval-every', type=parse_eval_every, default=None, metavar='N|auto',
                   help='validate after every N successful optimizer updates; auto budgets periodic '
                        'validation at about 5%% of update time (default: auto); 0 disables periodic validation')
    p.add_argument('--calibration-method', choices=('median', 'ema'), default='median',
                   help='aggregate the first three successful update times for auto validation; '
                        'ema uses a fixed 0.5 smoothing factor (default: median)')
    p.add_argument('--best-loss-ema', type=float, default=0., metavar='ALPHA',
                   help='with --save-best, select checkpoints by an EMA of validation loss; '
                        '0 disables smoothing, 1 is equivalent to raw loss (default: 0)')
    p.add_argument('--save-best', action='store_true',
                   help='write checkpoint.best.pt when periodic or final validation loss improves; '
                        'requires --eval-every > 0 or auto')
    p.add_argument('--keep-best-previous', action='store_true',
                   help='with --save-best, retain the replaced checkpoint as checkpoint.best.prev.pt '
                        'with its metadata sidecar; legacy default: replace without rotation. '
                        'Multi-dataset validation retains the previous best for resume recovery.')
    p.add_argument('--restore-best', type=Path, metavar='PATH',
                   help='start a fresh run from checkpoint.best.pt weights only; never restores optimizer, '
                        'scaler, cursor, or resume state (cannot be combined with --resume or --init-full)')
    p.add_argument('--skip-bad-batch', action='store_true',
                   help='optionally skip non-finite attempts within safety limits; default: fail fast')
    p.add_argument('--max-consecutive-bad-batches', type=int,
                   help='abort at this consecutive failure count (default: 3; requires --skip-bad-batch)')
    p.add_argument('--max-bad-batch-ratio', type=float,
                   help='maximum cumulative skipped fraction (default: 0.05; first 20 attempts use a grace denominator)')
    args = p.parse_args(argv)
    if args.ddp and args.fsdp2:
        p.error('--ddp cannot be combined with --fsdp2')
    try:
        import sys
        lineage.inherit_cpt_parent(args, sys.argv[1:] if argv is None else argv)
    except (OSError, ValueError, KeyError, TypeError) as error:
        p.error(str(error))
    execution.check(p, args)
    args._eval_every_explicit = args.eval_every is not None
    if args.eval_every is None:
        args.eval_every = 'auto'
    resolve_batching_args(args, resuming=args.resume is not None)
    if args.packing == 'bfd' and args.mp_pipeline:
        p.error('--packing bfd is not supported with --mp-pipeline; use serial/split MP or DDP/FSDP2')
    if args.validation_windows < 1:
        p.error('--validation-windows must be positive')
    if args.validation_tokens is not None and args.validation_config is None and not args.resume:
        p.error('--validation-tokens requires --validation-config or a resumable validation checkpoint')
    if args.validation_config is not None:
        from ..validation import load_validation_config

        try:
            args.validation_config_obj = load_validation_config(args.validation_config)
        except (OSError, ValueError) as error:
            p.error(str(error))
        if args.validation_tokens is not None:
            from dataclasses import replace

            args.validation_config_obj = replace(
                args.validation_config_obj,
                quick=replace(args.validation_config_obj.quick, max_tokens=args.validation_tokens))
    else:
        args.validation_config_obj = None
    limits = (args.max_consecutive_bad_batches, args.max_bad_batch_ratio)
    if any(value is not None for value in limits) and not args.skip_bad_batch:
        p.error('bad batch limits require --skip-bad-batch')
    if args.max_consecutive_bad_batches is not None and args.max_consecutive_bad_batches < 1:
        p.error('--max-consecutive-bad-batches must be positive')
    if args.max_bad_batch_ratio is not None and not 0 < args.max_bad_batch_ratio <= 1:
        p.error('--max-bad-batch-ratio must be in (0, 1]')
    if args.save_best and args.eval_every == 0 and args.validation_config_obj is None and not args.resume:
        p.error('--save-best requires --eval-every > 0 or auto')
    if args.save_best and args.validation_config_obj is not None and args.validation_config_obj.selection is None:
        p.error('--save-best requires validation.selection in --validation-config')
    if not math.isfinite(args.best_loss_ema) or not 0 <= args.best_loss_ema <= 1:
        p.error('--best-loss-ema must be in [0, 1]')
    if args.best_loss_ema and not args.save_best:
        p.error('--best-loss-ema requires --save-best')
    if args.best_loss_ema and args.validation_config_obj is not None:
        p.error('--best-loss-ema is only supported by legacy validation; '
                'multi-dataset selection uses the raw configured objective')
    if args.keep_best_previous and not args.save_best:
        p.error('--keep-best-previous requires --save-best')
    if args.restore_best is not None:
        if args.resume or args.init_full:
            p.error('--restore-best cannot be combined with --resume or --init-full')
        if args.dry_run:
            p.error('--restore-best cannot be combined with --dry-run')
        if not args.restore_best.is_file() and not previous_checkpoint(args.restore_best).is_file():
            p.error(f'--restore-best checkpoint does not exist: {args.restore_best}')
    check_loop_layers(p, args)
    loss_config.check_args(p, args)
    wsd.check_args(p, args)
    optimizer_mix.check_args(p, args)
    args._optimizer_explicit = args.optimizer is not None
    args._lr_explicit = args.learning_rate is not None
    apply_training_parallelism(p, args, stage=args.stage)
    if args.packing == 'bfd' and args.mp_pipeline:
        p.error('--packing bfd is not supported with --mp-pipeline; use serial/split MP or DDP/FSDP2')
    disable_packed_mp_pipeline(args)
    if args.ple_groups is not None:
        if not args.ple:
            p.error('--ple-groups requires --ple')
        try:
            args.ple_groups = ','.join(map(str, ple_config.groups(args.ple_groups)))
        except ValueError as error:
            p.error(str(error))
    if args.ple and not ple_config.supports(args):
        p.error('--ple supports full Dense/Loop CPT and SFT on CPU or CUDA')
    if args.block_attnres and args.mp_pipeline:
        p.error('--block-attnres requires serial MP, use --parallelism mp')
    if args.block_attnres and (args.stage not in ('cpt', 'sft') or args.device == 'tpu'):
        p.error('--block-attnres requires full CPT/SFT on CPU or CUDA')
    if args.s0 and (args.stage not in ('cpt', 'sft') or args.device == 'tpu'):
        p.error('--s0 requires full CPT/SFT on CPU or CUDA')
    if args.esc and args.mp_pipeline:
        p.error('--esc requires serial MP, use --parallelism mp')
    if args.ple and args.mp_pipeline:
        p.error('--ple supports serial MP, not --parallelism mp-pipeline')
    if args.mp_pipeline and not mp_pipeline.compatible(args):
        p.error('--mp-pipeline requires CUDA full CPT or SFT with --split-model and without MTP.')
    check_model_split(p, args, full=True,
                      ddp=args.ddp or args.fsdp2 or getattr(args, 'nproc', None) is not None)
    check_attention_options(p, args)
    from ..precision import check_args as check_precision_args

    check_precision_args(p, args)
    try:
        args.max_length = training_length(args)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        p.error(str(error))
    check_lastkv(p, args)
    resolve_split(p, args)
    args.backup_repo, args.budget = configure(p, args, started)
    require_model_source(p, args)
    mtp_config.check_args(p, args, supported=args.device != 'tpu')
    if args.esc and (args.stage not in ('cpt', 'sft') or args.device == 'tpu'):
        p.error('--esc requires full CPT/SFT on CPU or CUDA')
    if args.gated_residual and (args.stage not in ('cpt', 'sft') or args.device == 'tpu'):
        p.error('--gated-residual requires full CPT/SFT on CPU or CUDA')
    if args.fsdp_cpu_offload and (not args.fsdp2 or args.device != 'cuda'):
        p.error('--fsdp-cpu-offload requires --fsdp2 on CUDA')
    if args.fsdp2:
        if args.stage not in ('cpt', 'sft') or args.device not in ('cpu', 'cuda') or args.dry_run:
            p.error('--fsdp2 supports full Dense/Loop CPT and SFT on CUDA/CPU, without --dry-run')
        if getattr(args, 'nproc', None) is None and 'LOCAL_RANK' not in os.environ:
            p.error('--fsdp2 needs --nproc N (N >= 2) or an external torchrun launcher')
        args.optimizer = args.optimizer or 'adamw'
        if args.fsdp_cpu_offload and args.optimizer != 'adamw':
            p.error('--fsdp-cpu-offload is currently supported with --optimizer adamw')
    args.optimizer = args.optimizer or 'adafactor'
    if args.device == 'tpu' and args.optimizer != 'adafactor':
        p.error('Full TPU training requires --optimizer adafactor')
    if args.optimizer == 'muon':
        import torch
        if not hasattr(torch.optim, 'Muon'):
            p.error('Muon requires the native torch.optim.Muon from the pinned PyTorch environment')
    if getattr(args, 'nproc', None) is not None:
        if args.ddp or args.dry_run or args.nproc < 2:
            p.error('--nproc requires N >= 2 and cannot be combined with --ddp or --dry-run')
        from ..distributed import launch
        import sys
        flags = list(sys.argv[1:] if argv is None else argv)
        # Strip the launcher-only option. The ordinary parser has already validated the values.
        normalized = []
        it = iter(flags)
        parent_flags = ('--nproc', '--model', '--revision', '--stage', '--parallelism', '--max-length')
        parent_prefixes = tuple(f'{flag}=' for flag in parent_flags)
        for flag in it:
            if flag in parent_flags:
                next(it)
            elif flag != '--fsdp2' and not flag.startswith(parent_prefixes):
                normalized.append(flag)
        # Pin symbolic Hub refs once before starting ranks, so they cannot resolve different commits.
        model, revision = lineage.training_model(args, args.stage)
        normalized.extend(('--model', model, '--max-length', str(args.max_length)))
        if revision is not None:
            normalized.extend(('--revision', revision))
        settings = dict(context_parallel=True) if getattr(args, 'context_parallel', False) else {}
        return launch(args.stage, normalized, args.nproc, args.device, fsdp2=args.fsdp2, **settings)
    if args.learning_rate is None:
        args.learning_rate = full.default_lr(args.stage, args.optimizer)
    if args.max_length < 2:
        p.error('--max-length must be at least two')
    if not args.dry_run and not args.output:
        p.error('--output is required unless --dry-run')
    if any(value <= 0 or not math.isfinite(value) for key, value in vars(args).items()
           if type(value) in (int, float) and key not in (
                'seed', 'warmup_steps', 'eval_every', 'best_loss_ema', 'prefetch_depth', 'fsdp_prefetch_depth',
                'async_checkpoint_mib', 'hf_upload_every')):
        p.error('Training sizes and learning rate must be positive and finite')
    try:
        args.architecture_config = architecture_settings(
            args.architecture, gated_residual=args.gated_residual, esc=args.esc,
            lastkv_chunk_size=args.lastkv_chunk_size,
            s0=args.s0, block_attnres=args.block_attnres,
            loop_layers=args.loop_layers, loop_lora=args.loop_lora, loop_lora_rank=args.loop_lora_rank)
    except ValueError as e:
        p.error(str(e))
    return run(args)
