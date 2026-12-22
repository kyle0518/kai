"""CLI, reproducible per-update sampling, and checkpoint identity for Qwen MTP."""
import math
from random import Random

SCHEME = 'qwen35-shared-recurrent-mtp-v2'
SAMPLING = 'uniform-update-v1'
DEFAULT_WEIGHT = 0.3
DEFAULT_MIN_DEPTH = 1
DEFAULT_MAX_DEPTH = 2
DEFAULT_DEPTH = DEFAULT_MAX_DEPTH
MAX_DEPTH = 3
LOGIT_CHUNK = 128


def add_options(parser):
    parser.add_argument('--mtp', action='store_true',
                        help='train the pretrained Qwen3.5 MTP branch (default: off)')
    parser.add_argument('--mtp-depth', type=int, metavar='N',
                        help=f'fix the MTP depth to N (1–{MAX_DEPTH}) instead of sampling it')
    parser.add_argument('--mtp-min-depth', type=int, metavar='N',
                        help=f'minimum sampled MTP depth (default: {DEFAULT_MIN_DEPTH})')
    parser.add_argument('--mtp-max-depth', type=int, metavar='N',
                        help=f'maximum sampled MTP depth (default: {DEFAULT_MAX_DEPTH})')
    parser.add_argument('--mtp-weight', type=float, default=DEFAULT_WEIGHT,
                        help=f'weight of the mean auxiliary loss (default: {DEFAULT_WEIGHT})')


def bounds(fixed=None, low=None, high=None):
    if fixed is not None:
        if low is not None or high is not None:
            raise ValueError('--mtp-depth cannot be combined with --mtp-min-depth or --mtp-max-depth')
        if type(fixed) is not int or not 1 <= fixed <= MAX_DEPTH:
            raise ValueError(f'--mtp-depth must be between 1 and {MAX_DEPTH}')
        return fixed, fixed
    low = DEFAULT_MIN_DEPTH if low is None else low
    high = DEFAULT_MAX_DEPTH if high is None else high
    if type(low) is not int or type(high) is not int or not 1 <= low <= high <= MAX_DEPTH:
        raise ValueError(f'MTP must satisfy 1 <= --mtp-min-depth <= --mtp-max-depth <= {MAX_DEPTH}')
    return low, high


def check_args(parser, args, *, supported=True):
    given = (args.mtp_depth, getattr(args, 'mtp_min_depth', None), getattr(args, 'mtp_max_depth', None))
    for flag, value in zip(('--mtp-depth', '--mtp-min-depth', '--mtp-max-depth'), given, strict=True):
        if value is not None and not args.mtp:
            parser.error(f'{flag} requires --mtp')
    args._mtp_depth_defaulted = all(value is None for value in given)
    try:
        args.mtp_min_depth, args.mtp_depth = bounds(*given)
    except ValueError as error:
        parser.error(str(error))
    args.mtp_max_depth = args.mtp_depth
    length = getattr(args, 'max_length', None)
    if args.mtp and length is not None and length < args.mtp_depth + 2:
        parser.error('--max-length must leave room for all requested MTP horizons')
    if not math.isfinite(args.mtp_weight) or args.mtp_weight <= 0:
        parser.error('--mtp-weight must be finite and positive')
    if args.mtp and not supported:
        parser.error('--mtp requires full CPT/SFT or Dense QAT on CPU/CUDA')


def inherit_resume_depth(args, saved):
    """Omitting depth options on resume keeps the checkpoint's fixed depth or range."""
    old = saved.get('mtp') or {}
    if not getattr(args, 'mtp', False) or old.get('scheme') != SCHEME or not getattr(args, '_mtp_depth_defaulted', False):
        return
    high = old.get('depth')
    sampling = old.get('sampling')
    low = old.get('min_depth') if sampling == SAMPLING else high
    if (type(low) is not int or type(high) is not int or not 1 <= low <= high <= MAX_DEPTH
            or sampling not in (None, SAMPLING)):
        raise ValueError('Invalid MTP depth policy in checkpoint')
    if args.max_length < high + 2:
        raise ValueError('--max-length must leave room for all saved MTP horizons')
    args.mtp_min_depth, args.mtp_depth, args.mtp_max_depth = low, high, high


def depth_at(seed, completed_updates, low, high):
    """Pick one uniform depth per global update, independently of other RNG state."""
    return low if low == high else Random(f'kai-mtp-depth:{seed}:{completed_updates}').randint(low, high)


def sample_depth(args, completed_updates):
    if not getattr(args, 'mtp', False):
        return None
    high = args.mtp_depth
    return depth_at(args.seed, completed_updates, getattr(args, 'mtp_min_depth', high), high)


def signature(depth, weight, low=None):
    result = dict(scheme=SCHEME, depth=depth, weight=weight)
    if low is not None and low != depth:
        result.update(min_depth=low, sampling=SAMPLING)
    return result


def from_args(args):
    return signature(getattr(args, 'mtp_depth', DEFAULT_DEPTH), args.mtp_weight,
                     getattr(args, 'mtp_min_depth', None))


def flags(args):
    high = args.mtp_depth
    low = getattr(args, 'mtp_min_depth', high)
    depths = (['--mtp-depth', str(high)] if low == high else
              ['--mtp-min-depth', str(low), '--mtp-max-depth', str(high)])
    return ['--mtp', *depths, '--mtp-weight', str(args.mtp_weight)]
