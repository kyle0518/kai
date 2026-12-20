"""CLI and checkpoint identity for Qwen-native recurrent MTP."""
import argparse
import math

SCHEME = 'qwen35-shared-recurrent-mtp-v2'
DEFAULT_WEIGHT = 0.3
DEFAULT_DEPTH = 2
MAX_DEPTH = 3
LOGIT_CHUNK = 128


def add_options(parser):
    parser.add_argument('--mtp', action=argparse.BooleanOptionalAction, default=False,
                        help='train the pretrained Qwen3.5 MTP branch (default: off)')
    parser.add_argument('--mtp-depth', type=int, metavar='N',
                        help=f'number of extra future-token steps (1–{MAX_DEPTH}, default: {DEFAULT_DEPTH})')
    parser.add_argument('--mtp-weight', type=float, default=DEFAULT_WEIGHT,
                        help=f'weight of the mean auxiliary loss (default: {DEFAULT_WEIGHT})')


def check_args(parser, args, *, supported=True):
    if args.mtp_depth is not None and not args.mtp:
        parser.error('--mtp-depth requires --mtp')
    args.mtp_depth = DEFAULT_DEPTH if args.mtp_depth is None else args.mtp_depth
    if not 1 <= args.mtp_depth <= MAX_DEPTH:
        parser.error(f'--mtp-depth must be between 1 and {MAX_DEPTH}')
    length = getattr(args, 'max_length', None)
    if args.mtp and length is not None and length < args.mtp_depth + 2:
        parser.error('--max-length must leave room for all requested MTP horizons')
    if not math.isfinite(args.mtp_weight) or args.mtp_weight <= 0:
        parser.error('--mtp-weight must be finite and positive')
    if args.mtp and not supported:
        parser.error('--mtp requires full CPT/SFT or Dense QAT on CPU/CUDA')


def signature(depth, weight):
    return dict(scheme=SCHEME, depth=depth, weight=weight)
