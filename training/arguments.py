"""Shared arguments for local and hosted trainers. No accelerator imports at CLI startup."""
from pathlib import Path


def add_runtime(parser):
    from .precision import add_options as add_precision_options
    from .progress import add_options as add_log_options
    from .timebox import add_options
    from .wandb_monitor import add_options as add_wandb_options

    add_options(parser)
    add_log_options(parser)
    add_wandb_options(parser)
    add_precision_options(parser)
    add_model_split(parser)
    add_attention_options(parser)
    parser.add_argument('--output', type=Path, help='output directory; lai train --resume uses a fresh child if it already exists')
    parser.add_argument('--model', help='required for a fresh run; inherited from a checkpoint or parent stage')
    parser.add_argument('--revision', help='Hub commit, tag or branch override; built-in Qwen revisions are automatic and resumed runs inherit their pin')
    parser.add_argument('--device', choices=('cuda', 'cpu', 'tpu'), default='cuda',
                        help='default: cuda; no automatic CPU fallback')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', type=Path, help='trusted local checkpoint.pt, or OWNER/PRIVATE_REPO via lai train')
    parser.add_argument('--dry-run', action='store_true', help='verify data/tokenization without loading weights')


def default_model_revision(model):
    """The two built-in Hub checkpoints need no user-provided revision."""
    from . import qwen

    if model is None or Path(model).is_dir():
        return None
    return {qwen.BASE_ID: qwen.BASE_REVISION, qwen.MODEL_ID: qwen.MODEL_REVISION}.get(model)


def require_model_source(parser, args):
    if args.resume or args.init_full or args.init_adapter:
        # Inherited training must never substitute the default for a recorded pin.
        return
    if not args.model:
        parser.error('a fresh training run requires --model HUB_ID_OR_LOCAL_SNAPSHOT')
    if args.revision is None:
        args.revision = default_model_revision(args.model)


def add_model_split(parser):
    parser.add_argument('--split-model', action='store_true',
                        help='split full training across the first two visible CUDA GPUs (not DDP)')


def check_model_split(parser, args, *, full, ddp=False):
    if not args.split_model:
        return
    if ddp:
        parser.error('--split-model cannot be combined with --ddp, --fsdp2 or --nproc')
    if not full or args.device != 'cuda':
        parser.error('--split-model requires CUDA full-parameter training')


def add_attention_options(parser):
    parser.add_argument('--attention-backend', choices=('auto', 'sdpa', 'eager'), default='auto',
                        help='full attention backend (auto: SDPA on CUDA, eager elsewhere)')
    add_gdn_options(parser)


def add_gdn_options(parser):
    parser.add_argument('--gdn-kernels', choices=('auto', 'off'), default='auto',
                        help='probe and enable local Gated DeltaNet CUDA kernels when usable')
    parser.add_argument('--require-gdn-kernels', action='store_true',
                        help='fail unless local FLA and causal-conv1d pass the CUDA backward check')


def resolve_attention_backend(device, requested='auto'):
    return ('sdpa' if device == 'cuda' else 'eager') if requested == 'auto' else requested


def check_attention_options(parser, args):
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
