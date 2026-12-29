"""Unified CE backend interface and hardware/numerical preflight probes.

Training keeps token normalization in the trainer.  Every backend exposed here
returns the same summed, full-vocabulary cross entropy and supports autograd.
"""
from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec

from .loss_config import BACKENDS as ALL_BACKENDS, hybrid_policy, liger_policy, supports_liger_deferred

BACKENDS = ALL_BACKENDS[1:]


def family(policy):
    """Standard and checkpointed CE compete for one placement. Other kernels need independent trials."""
    backend = (policy or {}).get('backend', 'standard')
    if backend == 'fused' and policy.get('liger_mode') == 'deferred':
        return 'fused-deferred'
    return 'standard' if backend == 'chunked' else backend


def linear_ce(head, hidden, labels, policy, lengths=None, *, multiple_heads=False):
    """Dispatch through the model framework's canonical CE implementation."""
    from .projection import linear_ce as implementation

    return implementation(head, hidden, labels, policy, lengths, multiple_heads=multiple_heads)


def attach(model, policy):
    """Install the cache-free supervised forward while preserving generation."""
    from .projection import attach as implementation

    return implementation(model, policy)


def fused_availability():
    """Report install-time requirements without importing Torch or Liger."""
    try:
        installed = version('liger-kernel')
    except (PackageNotFoundError, ValueError):
        return dict(backend='fused', installed=False, version=None,
                    reason='liger-kernel is not installed')
    if find_spec('triton') is None:
        return dict(backend='fused', installed=False, version=installed,
                    reason='Triton is not installed')
    return dict(backend='fused', installed=True, version=installed, reason=None)


def cut_availability():
    """Cheap package check. An actual trial must still validate the CUDA implementation."""
    try:
        installed = version('cut-cross-entropy')
    except (PackageNotFoundError, ValueError):
        return dict(backend='cut', installed=False, version=None, reason='cut-cross-entropy is not installed')
    reason = None
    if find_spec('triton') is None:
        reason = 'Triton is not installed'
    else:
        try:
            triton = version('triton')
        except (PackageNotFoundError, ValueError):
            # Some PyTorch builds supply the module via pytorch-triton.
            try:
                triton = version('pytorch-triton')
            except (PackageNotFoundError, ValueError):
                triton = None
        if not triton:
            reason = 'Cannot verify the installed Triton version'
        elif triton.split('.')[:2] == ['3', '2']:
            reason = 'Cut CE reports a gradient bug with Triton 3.2'
    return dict(backend='cut', installed=reason is None, version=installed, reason=reason)


def _tolerance(dtype, torch):
    if dtype in (getattr(torch, 'float16', None), getattr(torch, 'bfloat16', None)):
        return .03, .01
    return 2e-5, 2e-6


def _difference(actual, expected):
    if actual is None or expected is None:
        return 0. if actual is expected else float('inf')
    if not actual.numel():
        return 0.
    return (actual - expected).abs().max().item()


def numerical_check(torch, device, policy, *, dtype=None, vocab_size=320, hidden_size=64,
                    sequence_length=5, chunk_size=3):
    """Compare one backend with standard CE for loss, hidden grad and tied-head grad."""
    if policy['backend'] not in BACKENDS:
        raise ValueError(f'Unknown CE backend: {policy["backend"]}')
    if policy['backend'] in ('chunked', 'streamed', 'fused-hybrid'):
        size = policy.get('chunk_size', chunk_size)
        if type(size) is not int or size < 1:
            raise ValueError('CE chunk size must be a positive integer')
    device = torch.device(device)
    dtype = dtype or torch.float32
    rtol, atol = _tolerance(dtype, torch)
    torch.manual_seed(1729)
    embedding = torch.nn.Embedding(vocab_size, hidden_size, device=device)
    head = torch.nn.Linear(hidden_size, vocab_size, bias=False, device=device)
    head.weight = embedding.weight
    ids = torch.arange(2 * sequence_length, device=device).remainder(vocab_size).reshape(2, sequence_length)
    base_hidden = (embedding(ids) * .125).detach()
    valid = max(1, sequence_length // 2)
    labels = torch.arange(1, 2 * sequence_length + 1, device=device).remainder(vocab_size).reshape(2, sequence_length)
    labels[0, valid:] = -100

    def run(selected):
        head.zero_grad(set_to_none=True)
        hidden = base_hidden.detach().clone().requires_grad_(True)
        autocast = (torch.autocast(device_type=device.type, dtype=dtype, cache_enabled=False)
                    if dtype != torch.float32 else nullcontext())
        with autocast:
            loss = linear_ce(head, hidden, labels, selected, (valid, sequence_length))
        loss.backward()
        return loss.detach(), hidden.grad, head.weight.grad

    expected = run(dict(backend='standard'))
    actual = run(policy)
    names = ('loss', 'hidden_grad', 'weight_grad')
    deltas = {name: _difference(a, b) for name, a, b in zip(names, actual, expected, strict=True)}
    for name, a, b in zip(names, actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=rtol, atol=atol, msg=lambda message: f'{name}: {message}')
    return dict(status='ok', policy=dict(policy), loss=actual[0].item(),
                max_abs_delta=deltas, rtol=rtol, atol=atol)


def probe(torch, device, dtype=None, *, requested=None, chunk_size=3, liger_chunk_mem_const=None, liger_ce_mode=None):
    """Check native CE always and Liger when requested or installed.

    Optional Liger failures are reported without making the native PyTorch path
    unusable.  An explicitly requested backend must pass for ``ok`` to be true.
    """
    device = torch.device(device)
    dtype = dtype or torch.float32
    requested = None if requested in (None, 'auto') else requested
    if requested is not None and requested not in BACKENDS:
        raise ValueError(f'Unknown CE backend: {requested}')
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('CE chunk size must be a positive integer')
    rows = {}

    def check(name, policy):
        try:
            rows[name] = numerical_check(torch, device, policy, dtype=dtype, chunk_size=chunk_size)
        except Exception as error:
            # A broken optional kernel should be reported as an unavailable CE
            # backend, not abort the rest of Doctor with a traceback.
            rows[name] = dict(status='failed', policy=policy,
                              reason=f'{type(error).__name__}: {error}')

    check('standard', dict(backend='standard'))
    check('chunked', dict(backend='chunked', chunk_size=chunk_size))
    if dtype == getattr(torch, 'float16', None):
        rows['streamed'] = dict(status='unavailable', reason='Streamed CE requires FP32 or BF16')
    else:
        check('streamed', dict(backend='streamed', chunk_size=chunk_size))
    cut = cut_availability()
    if not cut['installed'] or device.type != 'cuda' or dtype != torch.bfloat16:
        rows['cut'] = dict(status='unavailable', reason=cut['reason'] or 'Cut CE requires CUDA SM80+ and BF16')
    else:
        check('cut', dict(backend='cut', cce_version=cut['version']))
    fused = fused_availability()
    if not fused['installed']:
        rows['fused'] = dict(status='unavailable', policy=dict(backend='fused'), reason=fused['reason'])
    elif dtype == getattr(torch, 'float16', None):
        rows['fused'] = dict(status='unavailable', policy=dict(backend='fused'),
                             reason='Liger fused CE requires BF16 or FP32, not FP16')
    else:
        check('fused', liger_policy(fused['version'], liger_chunk_mem_const, mode=liger_ce_mode))
        if rows['fused']['status'] == 'failed':
            rows['fused']['reason'] = f'{fused["reason"] or "Liger probe failed"}: {rows["fused"]["reason"]}'
    if device.type != 'cuda' or dtype != torch.float32 or not fused['installed'] or not supports_liger_deferred(fused['version']):
        rows['fused-hybrid'] = dict(status='unavailable', reason=fused['reason'] or 'Hybrid CE requires CUDA FP32 and Liger >=0.8.7')
    else:
        check('fused-hybrid', hybrid_policy(fused['version'], chunk_size))
    required = ('standard', 'chunked', requested) if requested else ('standard', 'chunked')
    return dict(device=str(device), dtype=str(dtype), liger=fused, cce=cut, backends=rows,
                ok=all(rows[name]['status'] == 'ok' for name in required if name))


def format_probe(report):
    parts = []
    for name in BACKENDS:
        row = report['backends'][name]
        status = row['status']
        if status == 'ok' and row.get('max_abs_delta'):
            delta = max(row['max_abs_delta'].values())
            version = (f"Liger {report['liger']['version']}, workspace {row.get('policy', {}).get('chunk_mem_const', 1)}; "
                       if name == 'fused' and report['liger'].get('version') else '')
            status = f'ok ({version}max |delta| {delta:.3g})'
        elif status != 'ok':
            status = f'{status} ({row.get("reason", "probe failed")})'
        parts.append(f'{name}={status}')
    return '; '.join(parts)
