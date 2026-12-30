"""Render a reproducible training command and choose unused output directories."""
from pathlib import Path
import shlex

from kai_model import loss_config, mtp_config
from .. import execution, model_preset, plan_eta
from ..arguments import PROCESS_MODES, LAYOUT_PARALLELISMS, default_model_revision
from ..model_flags import loop_flags
from .hardware import selected_visibility


def next_child(root, prefix='run'):
    """Mirror `kai train`: an existing output directory receives a numbered child."""
    for number in range(1, 1_000_000):
        path = root / f'{prefix}-{number:04d}'
        if path.exists() or path.is_symlink() or (root / f'.{path.name}.pending').exists():
            continue
        return path
    raise ValueError(f'No available {prefix} directory under {root}')


def unused_output(requested, stage):
    if requested is not None:
        path = Path(requested)
        if path.exists() or path.is_symlink():
            # `kai train` never overwrites: it claims a numbered child under this path, so plan
            # the same child instead of refusing to plan the run the user is about to continue.
            if not path.is_dir():
                raise ValueError(f'Output exists but is not a directory: {requested}')
            return str(next_child(path))
        return requested
    base = Path(f'runs/{stage}-01')
    prefix, _, suffix = base.name.rpartition('-')
    numbered = bool(prefix and suffix.isascii() and suffix.isdecimal())
    if numbered:
        start, width = int(suffix), len(suffix)
    for i in range(10000):
        if i == 0:
            path = base
        elif numbered:
            path = base.with_name(f'{prefix}-{start + i:0{width}d}')
        else:
            path = Path(f'{base}-{i}')
        if not path.exists() and not path.is_symlink():
            return str(path)
    raise ValueError(f'No unused training output name near {base}')


def model_flags(args):
    flags = loop_flags(args.architecture, getattr(args, 'loop_layers', None),
                       loop_lora=getattr(args, 'loop_lora', False),
                       loop_lora_rank=getattr(args, 'loop_lora_rank', None))
    for key in ('gated_residual', 'esc', 's0', 'block_attnres'):
        if getattr(args, key, False):
            flags.append('--' + key.replace('_', '-'))
    if size := getattr(args, 'lastkv_chunk_size', None):
        flags.extend(('--lastkv-chunk-size', str(size)))
    if getattr(args, 'mtp', False):
        flags.extend(mtp_config.flags(args))
    if getattr(args, 'ple', False):
        flags.append('--ple')
        if args.ple_groups is not None:
            flags.extend(('--ple-groups', args.ple_groups))
    return model_preset.command_flags(args, flags)


def command(args, revision, layout, count, original_visibility):
    indices = tuple(g.index for g in layout.cards)
    visible = selected_visibility(indices, count, original_visibility)
    flags = ['./kai', 'train', args.stage, '--device', 'cuda', *model_flags(args),
             '--model', args.model, '--optimizer', args.optimizer,
             '--mixed-precision', layout.mixed_precision, '--tf32', 'on' if layout.tf32 else 'off',
             '--max-length', str(args.max_length),
             '--batch-size', str(args.batch_size), '--data', args.data if args.data is not None else f'data/{args.stage}',
             '--output', unused_output(args.output, args.stage)]
    if args.optimizer == 'mix' and getattr(args, 'optimizer_config', None) is not None:
        flags.extend(('--optimizer-config', str(args.optimizer_config)))
    for name, default in (('gdn_compile_workers', None), ('epochs', 1), ('max_steps', None), ('gradient_accumulation', None),
                          ('seed', plan_eta.TRAIN_SEED), ('save_every', 50), ('keep_checkpoints', 1)):
        value = getattr(args, name, default)
        if value != default:
            flags.extend(('--' + name.replace('_', '-'), str(value)))
    if getattr(args, 'save_best', False):
        flags.append('--save-best')
    if getattr(args, 'keep_best_previous', False):
        flags.append('--keep-best-previous')
    if getattr(args, 'validation_config', None) is not None:
        flags.extend(('--validation-config', str(args.validation_config)))
    if getattr(args, 'validation_tokens', None) is not None:
        flags.extend(('--validation-tokens', str(args.validation_tokens)))
    if getattr(args, 'eval_batch_size', None) is not None:
        flags.extend(('--eval-batch-size', str(args.eval_batch_size)))
    flags.extend(execution.flags(args))
    if getattr(args, 'fsdp_cpu_offload', False):
        flags.append('--fsdp-cpu-offload')
    if getattr(args, 'gdn_kernels', 'auto') == 'off':
        flags.extend(('--gdn-kernels', 'off'))
    if getattr(args, 'require_gdn_kernels', False):
        flags.append('--require-gdn-kernels')
    if getattr(args, 'attention_backend', 'auto') != 'auto':
        flags.extend(('--attention-backend', args.attention_backend))
    if getattr(args, 'packing', None) is not None:
        flags.extend(('--packing', args.packing))
    if getattr(args, 'token_budget', None) is not None:
        flags.extend(('--token-budget', str(args.token_budget)))
    if getattr(args, 'token_budget_scope', None) is not None:
        flags.extend(('--token-budget-scope', args.token_budget_scope))
    if getattr(args, 'packing_shuffle', None) is not None:
        flags.append('--packing-shuffle' if args.packing_shuffle else '--no-packing-shuffle')
    if getattr(args, 'wsd', False):
        flags.append('--wsd')
    elif getattr(args, 'warmup', False):
        flags.append('--warmup')
    elif warmup := getattr(args, 'warmup_steps', None):
        flags.extend(('--warmup-steps', str(warmup)))
    if getattr(args, 'goal', None) == 'throughput' and layout.linear_ce:
        flags.extend(('--loss-backend', layout.linear_ce['backend']))
        if layout.linear_ce['backend'] == 'fused':
            flags.extend(('--liger-chunk-mem-const', str(layout.linear_ce.get('chunk_mem_const', 1))))
            if layout.linear_ce.get('liger_mode') == 'deferred':
                flags.extend(('--liger-ce-mode', 'deferred'))
        if 'chunk_size' in layout.linear_ce:
            flags.extend(('--logit-chunk-size', str(layout.linear_ce['chunk_size'])))
    else:
        flags.extend(loss_config.flags(args))
    if revision and (args.revision or revision != default_model_revision(args.model)):
        flags.extend(('--revision', revision))
    mode = LAYOUT_PARALLELISMS.get((layout.mode, layout.mp_pipeline))
    if mode:
        flags.extend(('--parallelism', mode))
    if layout.mode == 'split':
        flags.extend(('--mp-size', str(len(indices))))
        if layout.cuts:
            flags.extend(('--mp-cuts', ','.join(map(str, layout.cuts))))
    if layout.mode in PROCESS_MODES:
        flags.extend(('--nproc', str(len(indices))))
    return ('CUDA_VISIBLE_DEVICES=' + shlex.quote(visible) + ' ' if visible is not None else '') + shlex.join(flags)
