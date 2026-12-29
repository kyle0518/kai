"""Serializable linear CE policy shared by training, planning and synthetic trials."""
from importlib.metadata import PackageNotFoundError, version

BACKENDS = ('auto', 'standard', 'chunked', 'fused', 'streamed', 'cut', 'fused-hybrid')
LIGER_TILE_TARGET = 128


def liger_policy(installed_version, setting=None, *, mode=None):
    # A new run uses bounded, shape-aware tiles; absent policy fields in old
    # checkpoints retain the original class and its memory constant of one.
    policy = dict(backend='fused', liger_version=installed_version,
                  chunk_mem_const='auto' if setting is None else setting)
    if mode == 'deferred':
        policy['liger_mode'] = 'deferred'
    return policy


def supports_liger_deferred(installed_version):
    # v0.8.7 explicitly supports per-token upstream gradients and deferred dW.
    if installed_version is None:
        return False
    from packaging.version import InvalidVersion, Version
    try:
        return Version(installed_version) >= Version('0.8.7')
    except InvalidVersion:
        return False


def hybrid_policy(installed_version, size):
    return dict(backend='fused-hybrid', chunk_size=size, liger_version=installed_version)


def streamed_policy(size, *, mtp=False):
    policy = dict(backend='streamed', chunk_size=size)
    if mtp:
        policy['shared_mtp'] = 'v1'
    return policy


def grouped_mtp(policy):
    return bool(policy and ((policy['backend'] == 'streamed' and policy.get('shared_mtp') == 'v1')
                            or (policy['backend'] == 'fused' and policy.get('liger_mode') == 'deferred')
                            or policy['backend'] == 'fused-hybrid'))


def liger_chunk_mem_const(tokens, hidden, vocab, policy):
    setting = policy.get('chunk_mem_const', 1)
    if setting != 'auto':
        if type(setting) is not int or not 1 <= setting <= 2**31 - 1:
            raise ValueError('Invalid Liger chunk memory constant')
        return setting
    # Liger v0.8.7 factor = ceil(V / (C * H)); tile = nextpow2(ceil(N/factor)).
    # Choose the largest safe integer C so the tile targets <=128 rows.
    # If even C=1 exceeds the target (small vocab / extremely long batch),
    # keep C=1; the memory estimator still accounts for the actual larger tile.
    factor = (tokens + LIGER_TILE_TARGET - 1) // LIGER_TILE_TARGET
    if factor <= 1:
        return max(1, (vocab + hidden - 1) // hidden)
    return max(1, (vocab - 1) // (hidden * (factor - 1)))


def liger_tile_rows(tokens, hidden, vocab, policy=None):
    if tokens <= 0:
        return 0
    c = liger_chunk_mem_const(tokens, hidden, vocab, policy or {})
    factor = (vocab + c * hidden - 1) // (c * hidden)
    rows = (tokens + factor - 1) // factor
    return min(tokens, 1 << (rows - 1).bit_length())



def add_options(parser, *, baseline=False):
    prefix = '--baseline-' if baseline else '--'
    parser.add_argument(prefix + 'loss-backend', choices=BACKENDS,
                        help='linear CE (streamed uses PyTorch, fused uses Liger, fused-hybrid uses FP32 Liger token CE, cut uses BF16 Apple CCE)')
    parser.add_argument(prefix + 'logit-chunk-size', metavar='N|auto',
                        help='maximum projected positions per PyTorch or hybrid chunk (auto: 256, MTP: 128)')
    parser.add_argument(prefix + 'liger-chunk-mem-const', metavar='N|auto',
                        help='Liger fused CE workspace factor (auto: target <=128 rows; 1: legacy; Verify CE adds N as a comparison)')
    parser.add_argument(prefix + 'liger-ce-mode', choices=('forward', 'deferred'),
                        help='Liger CE gradient schedule (deferred recomputes in backward and shares NTP/MTP dW)')


def check_args(parser, args, *, baseline=False, fused_candidate=False):
    prefix = 'baseline_' if baseline else ''
    name = prefix + 'logit_chunk_size'
    size = getattr(args, name, None)
    backend = getattr(args, prefix + 'loss_backend', None)
    const_name = prefix + 'liger_chunk_mem_const'
    const = getattr(args, const_name, None)
    mode = getattr(args, prefix + 'liger_ce_mode', None)
    if mode is not None and not fused_candidate:
        if backend not in (None, 'auto', 'fused'):
            parser.error('--liger-ce-mode requires --loss-backend fused')
        backend = 'fused'
        setattr(args, prefix + 'loss_backend', backend)
    if const is not None:
        if not fused_candidate:
            if backend not in (None, 'auto', 'fused'):
                parser.error('--liger-chunk-mem-const requires --loss-backend fused')
            backend = 'fused'
            setattr(args, prefix + 'loss_backend', backend)
        if const != 'auto':
            if (not isinstance(const, str) or len(const) > 10 or not const.isascii()
                    or not const.isdecimal() or not 1 <= int(const) <= 2**31 - 1):
                parser.error('--liger-chunk-mem-const must be auto or a positive 32-bit integer')
            setattr(args, const_name, int(const))
    if size is not None:
        if backend in ('standard', 'fused', 'cut'):
            parser.error('--logit-chunk-size requires --loss-backend auto, chunked, streamed or fused-hybrid')
        if size != 'auto':
            if len(size) > 10 or not size.isascii() or not size.isdecimal() or not 1 <= int(size) <= 2**31 - 1:
                parser.error('--logit-chunk-size must be auto or a positive 32-bit integer')
            setattr(args, name, int(size))
    if getattr(args, 'device', None) == 'tpu' and (backend not in (None, 'standard', 'auto') or size is not None or const is not None or mode is not None):
        parser.error('TPU requires standard CE')
    if backend in ('cut', 'fused', 'fused-hybrid') and getattr(args, 'device', 'cuda') != 'cuda':
        parser.error(f'--loss-backend {backend} requires CUDA')
    if backend == 'fused-hybrid' and getattr(args, 'mixed_precision', None) != 'off':
        parser.error('Hybrid CE requires --mixed-precision off (FP32)')
    if backend == 'cut' and getattr(args, 'mixed_precision', None) not in (None, 'auto', 'bf16'):
        parser.error('Cut CE requires BF16')
    if backend in ('streamed', 'fused') and getattr(args, 'mixed_precision', None) == 'fp16':
        parser.error('Fused CE and streamed CE require BF16 or FP32 because they compute gradients before loss scaling')


def describe(policy):
    name = policy['backend']
    if name in ('chunked', 'streamed'):
        grouping = ', shared MTP gradient' if policy.get('shared_mtp') == 'v1' else ''
        return f"{name} (up to {policy['chunk_size']} targets per projection{grouping})"
    if name == 'fused-hybrid':
        return f"fused-hybrid (Liger {policy['liger_version']}, FP32 shared dW, up to {policy['chunk_size']} targets)"
    if name == 'cut':
        return f"cut (CCE {policy['cce_version']}, FP32 accumulation, no gradient filtering)"
    if name == 'fused':
        return f"fused (Liger {policy['liger_version']}, workspace {policy.get('chunk_mem_const', 1)}, {policy.get('liger_mode', 'forward')})"
    return name


def flags(args):
    result = []
    for key in ('loss_backend', 'logit_chunk_size', 'liger_chunk_mem_const', 'liger_ce_mode'):
        value = getattr(args, key, None)
        if value is not None:
            result.extend(('--' + key.replace('_', '-'), str(value)))
    return result


def resolve(args, saved=None):
    """Never change a resumed run's reduction order, including pre-policy checkpoints."""
    request = getattr(args, 'loss_backend', None)
    size = getattr(args, 'logit_chunk_size', None)
    const = getattr(args, 'liger_chunk_mem_const', None)
    mode = getattr(args, 'liger_ce_mode', None)
    prior = saved.get('linear_ce') if saved is not None else None
    if saved is not None and prior is None:
        if request not in (None, 'auto') or size is not None or const is not None or mode is not None:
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
        elif const is not None or mode is not None:
            request = 'fused'
        else:
            request = 'chunked'
    policy = dict(backend=request)
    if request in ('chunked', 'streamed', 'fused-hybrid'):
        if size in (None, 'auto'):
            size = prior.get('chunk_size') if prior else (128 if getattr(args, 'mtp', False) else 256)
        if type(size) is not int or not 1 <= size <= 2**31 - 1:
            raise ValueError('Invalid linear CE chunk size')
        policy['chunk_size'] = size
        if request == 'streamed':
            if prior is None:
                policy = streamed_policy(size, mtp=getattr(args, 'mtp', False))
            elif 'shared_mtp' in prior:
                if prior['shared_mtp'] != 'v1':
                    raise ValueError('Unknown streamed MTP policy')
                policy['shared_mtp'] = prior['shared_mtp']
    elif size is not None:
        raise ValueError('The checkpoint CE backend does not use --logit-chunk-size')
    if request != 'fused' and (const is not None or mode is not None):
        raise ValueError('The checkpoint CE backend does not use Liger workspace or mode options')
    if request == 'fused':
        if getattr(args, 'device', 'cuda') != 'cuda':
            raise ValueError('Fused CE requires CUDA')
        try:
            policy['liger_version'] = version('liger-kernel')
            if prior is None:
                policy.update(liger_policy(policy['liger_version'], const, mode=mode))
            elif 'chunk_mem_const' in prior:
                policy['chunk_mem_const'] = prior['chunk_mem_const'] if const is None else const
            elif const not in (None, 1):
                raise ValueError('Resume mismatch: legacy Liger workspace factor is one')
            if prior is not None:
                saved_mode = prior.get('liger_mode', 'forward')
                if mode is not None and mode != saved_mode:
                    raise ValueError('Resume mismatch: Liger gradient schedule changed')
                if saved_mode == 'deferred':
                    policy['liger_mode'] = saved_mode
                elif saved_mode != 'forward':
                    raise ValueError('Unknown Liger gradient schedule')
            if 'chunk_mem_const' in policy:
                liger_chunk_mem_const(1, 1, 1, policy)
            if policy.get('liger_mode') == 'deferred' and not supports_liger_deferred(policy['liger_version']):
                raise ValueError('Deferred Liger CE requires liger-kernel >=0.8.7')
        except PackageNotFoundError as error:
            raise ValueError('Install optional liger-kernel for --loss-backend fused or use chunked') from error
    if request == 'fused-hybrid':
        if prior and prior.get('backend') == 'fused-hybrid' and getattr(args, 'mixed_precision', None) is None:
            args.mixed_precision = 'off'  # The saved hybrid policy is strictly FP32.
        if getattr(args, 'device', 'cuda') != 'cuda' or getattr(args, 'mixed_precision', None) != 'off':
            raise ValueError('Hybrid CE requires CUDA and --mixed-precision off (FP32)')
        try:
            installed = version('liger-kernel')
        except PackageNotFoundError as error:
            raise ValueError('Install optional liger-kernel for --loss-backend fused-hybrid') from error
        if not supports_liger_deferred(installed):
            raise ValueError('Hybrid CE requires liger-kernel >=0.8.7')
        policy = hybrid_policy(installed, size)
    if request == 'cut':
        if getattr(args, 'device', 'cuda') != 'cuda':
            raise ValueError('Cut CE requires CUDA')
        try:
            policy['cce_version'] = version('cut-cross-entropy')
        except PackageNotFoundError as error:
            raise ValueError('Install optional cut-cross-entropy for --loss-backend cut') from error
    if saved is not None and prior != policy:
        raise ValueError('Resume mismatch: linear CE backend, chunk size, Liger workspace or kernel version changed')
    return policy
