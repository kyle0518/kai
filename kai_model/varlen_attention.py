"""Packed full-attention backend selection for Qwen3.5.

The public :func:`attention_packed` entry point accepts the post-RoPE tensors
produced by ``kai_model.varlen._attention_forward``.  It does not repeat Q/K
normalization, RoPE, gating, or output projection.  Native execution goes
through the Transformers version pinned by this repository and its varlen
FlashAttention integration; unsupported cases use the existing segmented SDPA
semantics.

Backend selection is packed-only and never mutates ``module.config``:

* ``module.kai_varlen_attention_backend = 'auto'`` (default) uses native only
  when the model's configured backend is FlashAttention.
* ``'native'`` explicitly requests native packed attention and chooses an
  installed FlashAttention backend when the ordinary model backend is SDPA or
  eager.  Normal sequences and inference keep their original backend.
* ``'segmented-sdpa'`` forces the fallback.
* ``module.kai_require_native_attention = True`` makes an unavailable native
  backend an error instead of allowing fallback.

Call :func:`probe` once before a run.  Unlike the per-layer path, it executes a
tiny native varlen forward (and backward with the module's configured dropout
when ``training=True`` and nonzero dropout is supported).  Runtime OOM,
non-finite, and device errors are deliberately not converted into a fallback.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
import inspect
import math
import weakref

import torch
from torch.nn import functional as F


PINNED_TRANSFORMERS = '5.27.1'
NATIVE_BACKEND = 'transformers-flash-attention-varlen'
SEGMENTED_BACKEND = 'segmented-sdpa'
_FLASH_BACKENDS = ('flash_attention_2', 'flash_attention_3', 'flash_attention_4')
_NATIVE_DTYPES = (torch.float16, torch.bfloat16)
_INT32_MAX = 2**31 - 1
_BOUNDARY_CACHE = {}
_BOUNDARY_CACHE_LIMIT = 128


@dataclass(frozen=True)
class AttentionProbe:
    """Capability and selection record suitable for logs and run signatures."""

    requested: str
    required: bool
    native_available: bool
    backend: str | None
    native_backend: str | None
    configured_backend: str | None
    adapter: str
    reason: str
    device: str
    dtype: str
    training: bool
    head_dim: int | None
    gqa_groups: int | None
    executed: bool = False
    forward_backward_checked: bool = False
    dropout_checked: bool = False

    def to_dict(self):
        return dict(self.__dict__)


def _selection(module):
    requested = getattr(module, 'kai_varlen_attention_backend', 'auto')
    aliases = {
        'auto': 'auto',
        'native': 'native',
        'flash-attention-varlen': 'native',
        'segmented-sdpa': 'segmented-sdpa',
        'sdpa': 'segmented-sdpa',
    }
    if requested not in aliases:
        raise ValueError(
            "kai_varlen_attention_backend must be 'auto', 'native', or 'segmented-sdpa'")
    required = getattr(module, 'kai_require_native_attention', False)
    if type(required) is not bool:
        raise TypeError('kai_require_native_attention must be a bool')
    requested = aliases[requested]
    if requested == 'native':
        required = True
    if requested == 'segmented-sdpa' and required:
        raise ValueError('segmented-sdpa cannot be combined with kai_require_native_attention')
    return requested, required


def _configured_backend(module):
    config = getattr(module, 'config', None)
    value = getattr(config, '_attn_implementation', None)
    return value if isinstance(value, str) else None


def _head_counts(module, head_dim):
    config = getattr(module, 'config', None)
    query_heads = getattr(config, 'num_attention_heads', None)
    kv_heads = getattr(config, 'num_key_value_heads', None)
    if query_heads is None:
        projection = getattr(module, 'q_proj', None)
        query_heads = getattr(projection, 'out_features', None)
        if type(query_heads) is int and type(head_dim) is int and head_dim > 0:
            query_heads //= 2 * head_dim
    if kv_heads is None:
        projection = getattr(module, 'k_proj', None)
        kv_heads = getattr(projection, 'out_features', None)
        if type(kv_heads) is int and type(head_dim) is int and head_dim > 0:
            kv_heads //= head_dim
    return query_heads, kv_heads


def _is_pinned_flash_interface(interface):
    return (interface is not None
            and getattr(interface, '__name__', None) == 'flash_attention_forward'
            and getattr(interface, '__module__', None) == 'transformers.integrations.flash_attention')


def _installed_flash_backend(device=None):
    # Import only Transformers' availability helpers.  They inspect package and
    # device metadata without importing the optional native extension.
    from transformers.utils import (
        is_flash_attn_2_available,
        is_flash_attn_3_available,
        is_flash_attn_4_available,
    )

    for backend, available in (
        ('flash_attention_4', is_flash_attn_4_available),
        ('flash_attention_3', is_flash_attn_3_available),
        ('flash_attention_2', is_flash_attn_2_available),
    ):
        if device is not None and not _backend_capability_ok(backend, device):
            continue
        if available():
            return backend
    return None


def _flash_backend_available(backend):
    from transformers.utils import (
        is_flash_attn_2_available,
        is_flash_attn_3_available,
        is_flash_attn_4_available,
    )

    checks = {
        'flash_attention_2': is_flash_attn_2_available,
        'flash_attention_3': is_flash_attn_3_available,
        'flash_attention_4': is_flash_attn_4_available,
    }
    return bool(checks[backend]())


def _backend_capability_ok(backend, device):
    """Apply the pinned Transformers CUDA capability matrix to the target GPU."""
    from transformers.modeling_flash_attention_utils import FLASH_ATTENTION_COMPATIBILITY_MATRIX

    version_number = int(backend.rsplit('_', 1)[1])
    minimum = FLASH_ATTENTION_COMPATIBILITY_MATRIX[version_number].get('cuda_min_major_version')
    if minimum is None:
        return True
    major, _ = torch.cuda.get_device_capability(device)
    return major >= minimum


@lru_cache(maxsize=None)
def _native_dropout_supported(backend):
    """Return True only when the loaded varlen API explicitly accepts dropout_p."""
    from transformers import modeling_flash_attention_utils as flash_utils

    flash_utils.lazy_import_flash_attention(backend)
    function = flash_utils._flash_varlen_fn
    if function is None:
        return False
    parameter = inspect.signature(function).parameters.get('dropout_p')
    return parameter is not None and parameter.kind != inspect.Parameter.VAR_KEYWORD


def _inspect(module, device, dtype, *, training, dropout=0.0):
    """Non-executing inspection used by the per-layer attention path."""
    if type(training) is not bool:
        raise TypeError('training must be a bool')
    if not isinstance(dtype, torch.dtype):
        raise TypeError('dtype must be a torch.dtype')
    device = torch.device(device)
    requested, required = _selection(module)
    configured = _configured_backend(module)
    head_dim = getattr(module, 'head_dim', None)
    query_heads, kv_heads = _head_counts(module, head_dim)
    groups = None
    if (type(query_heads) is int and type(kv_heads) is int
            and query_heads > 0 and kv_heads > 0 and query_heads % kv_heads == 0):
        groups = query_heads // kv_heads
    adapter = f"transformers=={PINNED_TRANSFORMERS}:ALL_ATTENTION_FUNCTIONS"
    common = dict(
        requested=requested, required=required,
        configured_backend=configured, adapter=adapter, device=str(device),
        dtype=str(dtype).removeprefix('torch.'), training=training,
        head_dim=head_dim if type(head_dim) is int else None, gqa_groups=groups,
    )

    def unavailable(reason):
        return AttentionProbe(
            **common, native_available=False, native_backend=None,
            backend=None if required else SEGMENTED_BACKEND, reason=reason)

    def available(backend, reason):
        return AttentionProbe(
            **common, native_available=True, backend=NATIVE_BACKEND,
            native_backend=backend, reason=reason)

    if requested == 'segmented-sdpa':
        return unavailable('packed backend is explicitly restricted to segmented SDPA')

    # Auto mode preserves an ordinary eager/SDPA restriction.  Explicit native
    # mode is a packed-only opt-in and does not rewrite the model config.
    if requested == 'auto' and configured not in _FLASH_BACKENDS:
        return unavailable(
            f"configured backend {configured!r} is not FlashAttention; auto preserves it")

    try:
        installed_transformers = version('transformers')
    except PackageNotFoundError:
        return unavailable('transformers is not installed')
    if installed_transformers != PINNED_TRANSFORMERS:
        return unavailable(
            f'pinned adapter requires transformers=={PINNED_TRANSFORMERS}; '
            f'found {installed_transformers}')
    if dtype not in _NATIVE_DTYPES:
        return unavailable(f'FlashAttention varlen does not support dtype {dtype}')
    if device.type != 'cuda':
        return unavailable(f'FlashAttention varlen requires CUDA; found {device.type}')
    if not torch.cuda.is_available():
        return unavailable('CUDA is not available')
    if type(head_dim) is not int or head_dim <= 0 or head_dim > 256 or head_dim % 8:
        return unavailable('FlashAttention varlen requires a positive head_dim <= 256 divisible by 8')
    if groups is None:
        return unavailable('query/key heads must define a positive integral GQA group count')

    if requested == 'auto':
        backend = configured
        if not _backend_capability_ok(backend, device):
            return unavailable(f'{backend} is incompatible with the target CUDA GPU')
        if not _flash_backend_available(backend):
            return unavailable(f'{backend} is unavailable for this device and package set')
    else:
        backend = None
        if (configured in _FLASH_BACKENDS
                and _backend_capability_ok(configured, device)
                and _flash_backend_available(configured)):
            backend = configured
        else:
            backend = _installed_flash_backend(device)
            if backend is None:
                return unavailable('no compatible supported FlashAttention package is installed')

    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except ImportError as error:
        return unavailable(f'pinned Transformers attention registry is unavailable: {error}')

    interface = ALL_ATTENTION_FUNCTIONS.get_interface(backend, None)
    if not _is_pinned_flash_interface(interface):
        return unavailable(f'{backend} does not resolve to the pinned FlashAttention integration')
    if dropout > 0 and not _native_dropout_supported(backend):
        return unavailable(
            f'{backend} does not expose varlen dropout_p; nonzero training dropout '
            'requires segmented SDPA')
    return available(
        backend,
        f'{backend} resolved through {adapter}; dtype, CUDA, head_dim and GQA checks passed')


class _AttentionProxy:
    """Local config view for HF FlashAttention; never mutates the real config."""

    def __init__(self, module, backend):
        self._module = module
        self.config = copy(getattr(module, 'config'))
        self.config._attn_implementation = backend
        self.layer_idx = getattr(module, 'layer_idx', None)
        self.num_key_value_groups = getattr(module, 'num_key_value_groups', None)
        self.head_dim = getattr(module, 'head_dim', None)
        self.scaling = getattr(module, 'scaling', None)

    def modules(self):
        return self._module.modules()

    def __getattr__(self, name):
        return getattr(self._module, name)


def _native_attention(module, query, key, value, cu, maximum, dropout, backend, scaling):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    interface = ALL_ATTENTION_FUNCTIONS.get_interface(backend, None)
    if not _is_pinned_flash_interface(interface):
        raise RuntimeError(f'Packed native backend is unavailable: {backend}')
    proxy = _AttentionProxy(module, backend)
    output, _ = interface(
        proxy, query, key, value, None, dropout=dropout, scaling=scaling,
        is_causal=True, cu_seq_lens_q=cu, cu_seq_lens_k=cu,
        max_length_q=maximum, max_length_k=maximum)
    return output


def _exercise_native(module, report):
    """Execute the selected native op once, including training backward."""
    device = torch.device(report.device)
    dtype = getattr(torch, report.dtype)
    lengths = (1, 3)
    total = sum(lengths)
    query_heads, kv_heads = _head_counts(module, report.head_dim)
    generator = torch.Generator(device=device).manual_seed(0)
    shape_q = (1, query_heads, total, report.head_dim)
    shape_kv = (1, kv_heads, total, report.head_dim)
    query = torch.randn(shape_q, device=device, dtype=dtype, generator=generator,
                        requires_grad=report.training)
    key = torch.randn(shape_kv, device=device, dtype=dtype, generator=generator,
                      requires_grad=report.training)
    value = torch.randn(shape_kv, device=device, dtype=dtype, generator=generator,
                        requires_grad=report.training)
    cu = torch.tensor([0, 1, 4], device=device, dtype=torch.int32)
    scaling = float(getattr(module, 'scaling', report.head_dim**-0.5))
    configured_dropout = (_validate_dropout(getattr(module, 'attention_dropout', 0.0))
                          if report.training else 0.0)
    supports_dropout = False
    if report.training and configured_dropout > 0:
        supports_dropout = _native_dropout_supported(report.native_backend)
        if not supports_dropout:
            reason = (report.reason + '; module attention_dropout is nonzero but the native '
                      'varlen API does not expose dropout_p')
            return replace(
                report, native_available=False,
                backend=None if report.required else SEGMENTED_BACKEND, reason=reason)
    # Probe the configuration that will actually run.  In particular, do not
    # introduce dropout into a zero-dropout FA2 head_dim=256 backward merely to
    # obtain a positive capability signal; some kernels reject that combination.
    dropout = configured_dropout if supports_dropout else 0.0
    if report.training:
        output = _native_attention(
            module, query, key, value, cu, 3, dropout, report.native_backend, scaling)
        output.float().square().mean().backward()
        tensors = (output, query.grad, key.grad, value.grad)
        if any(tensor is None or not bool(torch.isfinite(tensor).all()) for tensor in tensors):
            raise FloatingPointError('Native packed attention probe produced non-finite values')
        detail = (f'with configured dropout {configured_dropout:g} passed' if supports_dropout
                  else 'with zero dropout passed')
        reason = report.reason + f'; tiny varlen forward/backward {detail}'
        return replace(report, executed=True, forward_backward_checked=True,
                       dropout_checked=supports_dropout, reason=reason)
    with torch.no_grad():
        output = _native_attention(
            module, query, key, value, cu, 3, dropout, report.native_backend, scaling)
    if not bool(torch.isfinite(output).all()):
        raise FloatingPointError('Native packed attention probe produced non-finite values')
    return replace(report, executed=True, reason=report.reason + '; tiny varlen forward passed')


def probe(module, device, dtype, *, training):
    """Inspect and, when native is selected, execute a tiny varlen capability check.

    Unsupported static conditions return a fallback record (or ``backend=None``
    when native is required).  Errors from an available native kernel propagate,
    including OOM, non-finite, and device failures.
    """
    report = _inspect(module, device, dtype, training=training)
    return _exercise_native(module, report) if report.native_available else report


def _validate_dropout(dropout):
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
        raise TypeError('dropout must be a real number')
    if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
        raise ValueError('dropout must be finite and in [0, 1)')
    return float(dropout)


def _validate_tensors(module, query, key, value):
    if not all(isinstance(tensor, torch.Tensor) for tensor in (query, key, value)):
        raise TypeError('q, k and v must be tensors')
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError('q, k and v must have shape [1, heads, tokens, head_dim]')
    if query.size(0) != 1 or key.size(0) != 1 or value.size(0) != 1:
        raise ValueError('packed attention requires one physical row')
    if query.size(1) <= 0 or key.size(1) <= 0 or value.size(1) <= 0:
        raise ValueError('attention head counts must be positive')
    if query.size(2) != key.size(2) or query.size(2) != value.size(2):
        raise ValueError('q, k and v cumulative token lengths must match')
    if query.size(3) != key.size(3) or query.size(3) != value.size(3):
        raise ValueError('q, k and v head dimensions must match')
    if key.size(1) != value.size(1):
        raise ValueError('k and v head counts must match')
    if query.size(1) % key.size(1):
        raise ValueError('query heads must be divisible by key/value heads for GQA')
    if query.device != key.device or query.device != value.device:
        raise ValueError('q, k and v must be on the same device')
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise ValueError('q, k and v must have the same dtype')
    if not query.is_floating_point():
        raise ValueError('q, k and v must have a floating dtype')
    groups = query.size(1) // key.size(1)
    configured_groups = getattr(module, 'num_key_value_groups', groups)
    if configured_groups != groups:
        raise ValueError('q/k GQA ratio does not match module.num_key_value_groups')
    head_dim = getattr(module, 'head_dim', query.size(3))
    if head_dim != query.size(3):
        raise ValueError('q/k/v head_dim does not match module.head_dim')
    return groups


def _cache_key(cu, total, maximum):
    return (cu._version, tuple(cu.shape), cu.stride(), str(cu.device), cu.dtype,
            total, maximum)


def _read_ranges(cu, total, maximum):
    boundaries = cu.tolist()
    if len(boundaries) < 2:
        raise ValueError('cu_seqlens must contain at least two boundaries')
    if boundaries[0] != 0 or boundaries[-1] != total:
        raise ValueError('cu_seqlens must cover the physical row exactly once')
    if any(left >= right for left, right in zip(boundaries, boundaries[1:])):
        raise ValueError('cu_seqlens must be strictly increasing')
    if any(type(value) is not int for value in boundaries):
        raise ValueError('cu_seqlens must contain integers')
    if boundaries[-1] > _INT32_MAX or maximum > _INT32_MAX:
        raise ValueError('cu_seqlens and max_seqlen must fit a positive 32-bit integer')
    ranges = tuple(zip(boundaries[:-1], boundaries[1:]))
    if any(end - start > maximum for start, end in ranges):
        raise ValueError('max_seqlen is smaller than a packed sample')
    return ranges


def _validated_ranges(cu, total, maximum):
    """Validate once per immutable tensor version, avoiding per-layer CUDA sync."""
    identity = id(cu)
    if isinstance(cu, torch.Tensor) and cu.is_inference():
        # Inference tensors do not expose mutation counters. Never reuse
        # unversioned boundaries after an in-place validation batch update.
        return _read_ranges(cu, total, maximum)
    key = _cache_key(cu, total, maximum)
    cached = _BOUNDARY_CACHE.get(identity)
    if cached is not None and cached[0]() is cu and cached[1] == key:
        return cached[2]
    ranges = _read_ranges(cu, total, maximum)
    if len(_BOUNDARY_CACHE) >= _BOUNDARY_CACHE_LIMIT:
        _BOUNDARY_CACHE.pop(next(iter(_BOUNDARY_CACHE)))
    identity = id(cu)

    def remove(ref, key=identity):
        entry = _BOUNDARY_CACHE.get(key)
        if entry is not None and entry[0] is ref:
            _BOUNDARY_CACHE.pop(key, None)

    _BOUNDARY_CACHE[identity] = (weakref.ref(cu, remove), key, ranges)
    return ranges


def _validate_boundaries(query, cu_seqlens, max_seqlen):
    if not isinstance(cu_seqlens, torch.Tensor):
        raise TypeError('cu_seqlens must be a tensor')
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError('cu_seqlens must be a one-dimensional tensor with at least two boundaries')
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise TypeError('cu_seqlens must have dtype int32 or int64')
    if cu_seqlens.device != query.device:
        raise ValueError('cu_seqlens must be on the same device as q, k and v')
    if type(max_seqlen) is not int:
        raise TypeError('max_seqlen must be an int')
    if max_seqlen < 1:
        raise ValueError('max_seqlen must be positive')
    if max_seqlen > _INT32_MAX:
        raise ValueError('max_seqlen must fit a positive 32-bit integer')
    total = query.size(2)
    if total > _INT32_MAX:
        raise ValueError('packed token count must fit a positive 32-bit integer')
    return _validated_ranges(cu_seqlens, total, max_seqlen)


def _segmented_attention(module, query, key, value, ranges, dropout, scaling, groups):
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    outputs = []
    for start, end in ranges:
        output = F.scaled_dot_product_attention(
            query[:, :, start:end], key[:, :, start:end], value[:, :, start:end],
            is_causal=True, dropout_p=dropout, scale=scaling)
        outputs.append(output.transpose(1, 2))
    return torch.cat(outputs, dim=1)


def attention_packed(module, q, k, v, *, cu_seqlens, max_seqlen, dropout):
    """Execute isolated causal attention over one packed physical row.

    Args follow ``varlen._attention_forward`` after RoPE: q is
    ``[1, Hq, T, D]``, k/v are ``[1, Hkv, T, D]``.  The return value is
    ``[1, T, Hq, D]``.  ``cu_seqlens`` is an int32/int64 tensor on the same
    device, starts at zero, ends at ``T``, and is strictly increasing.
    ``max_seqlen`` is a positive upper bound on each segment length.

    The caller remains responsible for Q/K normalization, per-sample RoPE
    positions, sigmoid gating, and output projection.  Dropout is disabled in
    eval mode, matching the existing packed path.
    """
    groups = _validate_tensors(module, q, k, v)
    dropout = _validate_dropout(dropout)
    ranges = _validate_boundaries(q, cu_seqlens, max_seqlen)
    scaling = getattr(module, 'scaling', q.size(3)**-0.5)
    if not isinstance(scaling, (int, float)) or not math.isfinite(scaling) or scaling <= 0:
        raise ValueError('module.scaling must be a finite positive number')
    scaling = float(scaling)
    training = bool(getattr(module, 'training', False))
    effective_dropout = dropout if training else 0.0
    report = getattr(module, '_kai_attention_probe', None)
    if (report is None or str(q.device) != report.device or str(q.dtype).removeprefix('torch.') != report.dtype
            or training and not report.training or effective_dropout and not report.dropout_checked
            or getattr(module, 'kai_varlen_attention_backend', None) != 'native'):
        report = _inspect(module, q.device, q.dtype, training=training, dropout=effective_dropout)
    if report.required and not report.native_available:
        raise RuntimeError(f'Native packed attention is required but unavailable: {report.reason}')
    if report.native_available:
        cu = cu_seqlens.to(dtype=torch.int32).contiguous()
        output = _native_attention(
            module, q, k, v, cu, max_seqlen, effective_dropout,
            report.native_backend, scaling)
    else:
        output = _segmented_attention(
            module, q, k, v, ranges, effective_dropout, scaling, groups)
    expected = (1, q.size(2), q.size(1), q.size(3))
    if not isinstance(output, torch.Tensor) or tuple(output.shape) != expected:
        raise RuntimeError(f'packed attention backend returned {getattr(output, "shape", None)}; expected {expected}')
    return output


__all__ = [
    'AttentionProbe',
    'NATIVE_BACKEND',
    'PINNED_TRANSFORMERS',
    'SEGMENTED_BACKEND',
    'attention_packed',
    'probe',
]
