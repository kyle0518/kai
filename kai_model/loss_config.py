"""Serializable linear CE policy shared by training, planning and synthetic trials."""
from importlib.metadata import PackageNotFoundError, version

BACKENDS = ('auto', 'standard', 'chunked', 'fused')


def add_options(parser, *, baseline=False):
    prefix = '--baseline-' if baseline else '--'
    parser.add_argument(prefix + 'loss-backend', choices=BACKENDS,
                        help='linear CE implementation (auto uses PyTorch only, fused requires CUDA and Liger)')
    parser.add_argument(prefix + 'logit-chunk-size', metavar='N|auto',
                        help='maximum projected positions per PyTorch chunk (auto: 256, MTP: 128)')


def check_args(parser, args, *, baseline=False):
    prefix = 'baseline_' if baseline else ''
    name = prefix + 'logit_chunk_size'
    size = getattr(args, name)
    backend = getattr(args, prefix + 'loss_backend')
    if size is not None:
        if backend in ('standard', 'fused'):
            parser.error('--logit-chunk-size requires --loss-backend auto or chunked')
        if size != 'auto':
            if len(size) > 10 or not size.isascii() or not size.isdecimal() or not 1 <= int(size) <= 2**31 - 1:
                parser.error('--logit-chunk-size must be auto or a positive 32-bit integer')
            setattr(args, name, int(size))
    if getattr(args, 'device', None) == 'tpu' and (backend not in (None, 'standard', 'auto') or size is not None):
        parser.error('TPU requires standard CE')
    if backend == 'fused':
        if getattr(args, 'device', 'cuda') != 'cuda':
            parser.error('--loss-backend fused requires CUDA')
        if getattr(args, 'mixed_precision', None) == 'fp16':
            parser.error('Fused CE requires BF16 or FP32 because Liger computes gradients before loss scaling')


def describe(policy):
    name = policy['backend']
    if name == 'chunked':
        return f"chunked (up to {policy['chunk_size']} targets per projection)"
    if name == 'fused':
        return f"fused (Liger {policy['liger_version']})"
    return name


def flags(args):
    result = []
    for key in ('loss_backend', 'logit_chunk_size'):
        value = getattr(args, key, None)
        if value is not None:
            result.extend(('--' + key.replace('_', '-'), str(value)))
    return result


def resolve(args, saved=None):
    """Never change a resumed run's reduction order, including pre-policy checkpoints."""
    request = getattr(args, 'loss_backend', None)
    size = getattr(args, 'logit_chunk_size', None)
    prior = saved.get('linear_ce') if saved is not None else None
    if saved is not None and prior is None:
        if request not in (None, 'auto') or size is not None:
            raise ValueError('Legacy checkpoint uses its original CE path. Omit loss options to resume.')
        return None
    if getattr(args, 'stage', None) == 'rl':
        return None
    if prior is not None and (not isinstance(prior, dict) or prior.get('backend') not in BACKENDS[1:]):
        raise ValueError('Invalid checkpoint linear CE policy')
    if request in (None, 'auto'):
        if prior:
            request = prior['backend']
        elif getattr(args, 'device', None) == 'tpu':
            request = 'standard'
        else:
            request = 'chunked'
    policy = dict(backend=request)
    if request == 'chunked':
        if size in (None, 'auto'):
            size = prior.get('chunk_size') if prior else (128 if getattr(args, 'mtp', False) else 256)
        if type(size) is not int or not 1 <= size <= 2**31 - 1:
            raise ValueError('Invalid linear CE chunk size')
        policy['chunk_size'] = size
    elif size is not None:
        raise ValueError('The checkpoint CE backend does not use --logit-chunk-size')
    if request == 'fused':
        if getattr(args, 'device', 'cuda') != 'cuda':
            raise ValueError('Fused CE requires CUDA')
        try:
            policy['liger_version'] = version('liger-kernel')
        except PackageNotFoundError as error:
            raise ValueError('Install optional liger-kernel for --loss-backend fused or use chunked') from error
    if saved is not None and prior != policy:
        raise ValueError('Resume mismatch: linear CE backend, chunk size or Liger version changed')
    return policy
