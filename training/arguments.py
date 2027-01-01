"""Shared arguments for local and hosted trainers. No accelerator imports at CLI startup."""
import argparse
import os
from pathlib import Path


def add_token_batching_options(parser, *, prefix=''):
    """Add the optional token planner flags shared by GPU-facing commands."""
    parser.add_argument(f'--{prefix}packing', choices=('off', 'bucket', 'bfd'), default=None,
                        help='bucket pads similar lengths, bfd packs isolated sequences, off with a budget uses physical padded BFD (legacy checkpoints retain their grouping)')
    parser.add_argument(f'--{prefix}token-budget', type=int, metavar='N', default=None,
                        help='decoder-token budget per microbatch; automatically chooses its example count')
    parser.add_argument(f'--{prefix}token-budget-scope', choices=('rank', 'global'), default=None,
                        help='whether the token budget is per rank/microbatch or per optimizer step (default: rank)')
    parser.add_argument(f'--{prefix}packing-shuffle', action=argparse.BooleanOptionalAction, default=None,
                        help='seeded per-epoch repacking and bin shuffle (default: on)')


def check_token_batching_args(parser, args, *, prefix='', allow_missing_budget=False):
    """Validate planner flags without resolving their world-dependent budget."""
    packing = getattr(args, prefix.replace('-', '_') + 'packing', None) or 'off'
    budget = getattr(args, prefix.replace('-', '_') + 'token_budget', None)
    scope = getattr(args, prefix.replace('-', '_') + 'token_budget_scope', None) or 'rank'
    if budget is not None and budget < 1:
        parser.error(f'--{prefix}token-budget must be positive')
    if packing in ('bfd', 'bucket') and budget is None and not allow_missing_budget:
        parser.error(f'--{prefix}packing {packing} requires --{prefix}token-budget')
    if scope not in ('rank', 'global'):
        parser.error(f'--{prefix}token-budget-scope must be rank or global')


def add_runtime(parser, *, context=False):
    from .precision import add_options as add_precision_options
    from .progress import add_options as add_log_options
    from .timebox import add_options
    from .wandb_monitor import add_options as add_wandb_options

    add_options(parser)
    add_log_options(parser)
    add_wandb_options(parser)
    add_precision_options(parser)
    add_model_split(parser)
    add_parallelism_option(parser, context=context)
    if parser.get_default('stage') in ('cpt', 'sft'):
        from . import model_preset
        model_preset.add_option(parser)
    add_attention_options(parser)
    parser.add_argument('--output', type=Path,
                        help='output path; kai train reuses existing directories via run-NNNN or resume-NNNN children')
    parser.add_argument('--model', help='required for a fresh run; inherited from a checkpoint or parent stage')
    parser.add_argument('--revision', help='Hub commit, tag or branch override; built-in Qwen revisions are automatic and resumed runs inherit their pin')
    parser.add_argument('--device', choices=('cuda', 'cpu', 'tpu'), default='cuda',
                        help='default: cuda; no automatic CPU fallback')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', type=Path, help='trusted local checkpoint.pt, or OWNER/PRIVATE_REPO via kai train')
    parser.add_argument('--finalize-only', action='store_true',
                        help='with --resume at the epoch/step limit: finish validation and summary without new updates '
                             '(finalize-phase resumes automatically; publish-phase and legacy checkpoints require this flag)')
    parser.add_argument('--dry-run', action='store_true', help='verify data/tokenization without loading weights')


def default_model_revision(model):
    """The built-in Hub checkpoints need no user-provided revision."""
    from . import qwen

    if model is None or Path(model).is_dir():
        return None
    return qwen.REVISIONS.get(str(model))


def require_model_source(parser, args):
    if args.resume or args.init_full:
        # Inherited training must never substitute the default for a recorded pin.
        return
    if not args.model:
        parser.error('a fresh training run requires --model HUB_ID_OR_LOCAL_SNAPSHOT')
    if args.revision is None:
        args.revision = default_model_revision(args.model)


def add_model_split(parser):
    parser.add_argument('--split-model', action='store_true', help=argparse.SUPPRESS)


CONTEXT_MODES = ('cp', 'cp-fsdp2')
PROCESS_MODES = ('ddp', 'fsdp2', *CONTEXT_MODES)
PARALLELISMS = ('ddp', 'fsdp2', 'mp', 'mp-pipeline', *CONTEXT_MODES)
PARALLEL_LAYOUTS = {'ddp': ('ddp', False), 'fsdp2': ('fsdp2', False),
                    'mp': ('split', False), 'mp-pipeline': ('split', True),
                    **{name: (name, False) for name in CONTEXT_MODES}}
LAYOUT_PARALLELISMS = {layout: name for name, layout in PARALLEL_LAYOUTS.items()}


def add_parallelism_option(parser, *, planner=False, context=False):
    from .mp_layout import parse_cuts

    parser.add_argument('--mp-size', type=int, metavar='N',
                        help='number of GPUs for one MP process (default: Plan chooses, train uses visible GPUs)')
    if not planner:
        parser.add_argument('--mp-cuts', type=parse_cuts, metavar='I,J,...',
                            help='pin physical layer boundaries from Plan')
    default = 'omit to let plan choose' if planner else 'omit for single-device training'
    modes = PARALLELISMS if context or planner else tuple(m for m in PARALLELISMS if m not in CONTEXT_MODES)
    extra = ' Context parallelism requires CPT.' if context or planner else ''
    parser.add_argument('--parallelism', choices=modes,
                        help=f'data parallel, sharded or serial/pipeline layer split.{extra} {default}')


def apply_training_parallelism(parser, args, *, stage):
    """Translate the public mode into the established launcher and model settings."""
    from .mp_layout import check
    check(parser, args)
    mode = args.parallelism
    if mode is None:
        return  # Legacy flags still mean exactly what they used to.
    if (any(getattr(args, flag, False) for flag in ('ddp', 'fsdp2', 'split_model'))
            or getattr(args, 'mp_pipeline', None) is not None):
        parser.error('--parallelism cannot be combined with the old --ddp, --fsdp2, --split-model '
                     'or --[no-]mp-pipeline flags')
    nproc = getattr(args, 'nproc', None)
    if mode in ('mp', 'mp-pipeline'):
        if nproc is not None or 'LOCAL_RANK' in os.environ:
            parser.error('MP uses one process and two GPUs or more. Use --mp-size, not --nproc or torchrun')
        if args.device != 'cuda':
            parser.error(f'--parallelism {mode} requires CUDA')
        if mode == 'mp-pipeline' and stage not in ('cpt', 'sft'):
            parser.error('--parallelism mp-pipeline supports CPT and SFT only')
        args.split_model = True
        args.mp_pipeline = mode == 'mp-pipeline'
        return
    if (mode in CONTEXT_MODES and stage != 'cpt') or stage not in (
            ('cpt', 'sft') if mode == 'fsdp2' else ('cpt', 'sft', 'qat')):
        parser.error(f'--parallelism {mode} is not supported for {stage.upper()}')
    if args.device not in ('cpu', 'cuda'):
        parser.error(f'--parallelism {mode} requires CUDA or CPU')
    external = 'LOCAL_RANK' in os.environ
    if external and nproc is not None:
        parser.error('Do not pass --nproc inside torchrun')
    args.nproc = None if external else (nproc if nproc is not None else 2)
    args.context_parallel = mode in CONTEXT_MODES
    args.ddp = mode in ('ddp', 'cp') and external
    args.fsdp2 = mode in ('fsdp2', 'cp-fsdp2')


def check_model_split(parser, args, *, full, ddp=False):
    if not args.split_model:
        return
    if ddp:
        parser.error('--split-model cannot be combined with --ddp, --fsdp2 or --nproc')
    if not full or args.device != 'cuda':
        parser.error('--split-model requires CUDA full-parameter training')


def add_attention_options(parser):
    from .kernels import ATTENTION
    parser.add_argument('--attention-backend', choices=ATTENTION, default='auto',
                        help='full attention backend (auto: SDPA on CUDA, eager elsewhere)')
    add_gdn_options(parser)


def add_compile_workers(parser):
    parser.add_argument('--gdn-compile-workers', type=int, metavar='N',
                        help='CPU workers for cold Triton candidates (default: auto CPU/RAM '
                             'shared across local ranks/verification lanes; 1 for serial)')


def check_compile_workers(parser, args):
    limit = getattr(args, 'gdn_compile_workers', None)
    if limit is not None and limit < 1:
        parser.error('--gdn-compile-workers must be a positive integer')


def add_gdn_options(parser):
    add_compile_workers(parser)
    parser.add_argument('--gdn-kernels', choices=('auto', 'off'), default='auto',
                        help='probe and enable local Gated DeltaNet CUDA kernels when usable')
    parser.add_argument('--require-gdn-kernels', action='store_true',
                        help='fail unless local FLA and causal-conv1d pass the CUDA backward check')


def resolve_attention_backend(device, requested='auto'):
    return ('sdpa' if device == 'cuda' else 'eager') if requested == 'auto' else requested


def check_attention_options(parser, args):
    check_compile_workers(parser, args)
    args._explicit_attention = args.attention_backend != 'auto'
    args.attention_backend = resolve_attention_backend(args.device, args.attention_backend)
    if args.require_gdn_kernels and args.device != 'cuda':
        parser.error('--require-gdn-kernels requires CUDA')
    if args.require_gdn_kernels and args.gdn_kernels == 'off':
        parser.error('--require-gdn-kernels cannot be combined with --gdn-kernels off')


def add_split(parser, *, directory_only):
    parser.add_argument('--data', type=Path, required=directory_only,
                        help='prepared directory with train.jsonl, validation.jsonl, manifest.json')
    if not directory_only:
        parser.add_argument('--train', type=Path, help='legacy: explicit train.jsonl with --validation')
        parser.add_argument('--validation', type=Path, help='legacy: validation.jsonl with --train')


def resolve_split(parser, args):
    if args.data is not None:
        if getattr(args, 'train', None) is not None or getattr(args, 'validation', None) is not None:
            parser.error('use --data OR the --train / --validation pair, not both')
        args.train, args.validation = args.data / 'train.jsonl', args.data / 'validation.jsonl'
    elif args.train is None or args.validation is None:
        parser.error('supply --data or both --train and --validation')
