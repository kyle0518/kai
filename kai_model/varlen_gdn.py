"""Native variable-length Gated DeltaNet execution for packed Qwen3.5 rows.

The stock KAI wrapper calls a Gated DeltaNet once per sample.  This module keeps
the model's projections, normalization, gates and output projection, but runs
one causal convolution and one FLA gated-delta-rule call for the whole packed
row.  ``causal-conv1d`` receives a per-token ``seq_idx`` and FLA receives
``cu_seqlens`` plus a CPU boundary copy, so neither convolution history nor the
recurrent state can cross a sample boundary.

No package is installed or downloaded here.  ``probe`` executes the installed
operators on the requested CUDA device and distinguishes forward-only, partial
and complete support.  Fatal CUDA, OOM and non-finite errors are deliberately
not converted into a fallback decision.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import inspect
from importlib.metadata import PackageNotFoundError, version
from types import MethodType

import torch
from torch.nn import functional as F


_FATAL_CUDA = (
    'illegal memory access', 'device-side assert', 'unspecified launch failure',
    'context is destroyed', 'misaligned address',
)
_NONFINITE = ('non-finite', 'nonfinite', 'contains nan', 'nan detected')
_PREPARED = ContextVar('kai_varlen_gdn_prepared', default=None)


def _tensor_version(tensor):
    try:
        return tensor._version
    except RuntimeError as error:
        if 'Inference tensors do not track version counter' in str(error):
            return None
        raise


@dataclass(frozen=True)
class PreparedPackedGDN:
    """Validated, device-resident packed metadata prepared once per batch."""

    total: int
    device: torch.device
    cu_seqlens: torch.Tensor
    cu_seqlens_cpu: torch.Tensor
    seq_idx: torch.Tensor
    max_seqlen: int
    ranges: tuple[tuple[int, int], ...]
    source_cu: torch.Tensor
    cu_version: int | None
    device_cu_version: int | None

    @property
    def num_samples(self):
        return len(self.ranges)


class NativeGDNUnavailable(RuntimeError):
    """Raised when native packed GDN was explicitly required but cannot run."""

    def __init__(self, report):
        self.report = report
        reason = report.get('reason') or 'native packed GDN is unavailable'
        super().__init__(f'Native packed Gated DeltaNet unavailable: {reason}')


class _ProbeMismatch(Exception):
    """A non-fatal correctness mismatch which makes an operator unavailable."""


def _canonical_ranges(ranges, total):
    if ranges is None:
        return None
    try:
        canonical = tuple(tuple(item) for item in ranges)
    except TypeError as error:
        raise ValueError('ranges must be an iterable of integer (start, end) pairs') from error
    if not canonical or any(len(item) != 2 for item in canonical):
        raise ValueError('ranges must contain non-empty (start, end) pairs')
    previous = 0
    for start, end in canonical:
        if type(start) is not int or type(end) is not int or start != previous or end <= start:
            raise ValueError('ranges must be contiguous, zero-based and strictly increasing')
        previous = end
    if previous != total:
        raise ValueError('ranges must cover the physical row exactly once')
    return canonical


def prepare(*, total, device, cu_seqlens, max_seqlen, ranges):
    """Validate and convert packed boundaries once, before any decoder layer.

    The returned CPU boundary copy is passed to FLA as ``cu_seqlens_cpu``.  FLA
    otherwise copies CUDA boundaries to the host while constructing chunk
    indices, which would add a device synchronization in every layer.
    """
    if type(total) is not int or total < 1:
        raise ValueError('total must be a positive integer')
    if type(max_seqlen) is not int or max_seqlen < 1:
        raise ValueError('max_seqlen must be a positive integer')
    device = _as_device(device)
    cu = torch.as_tensor(cu_seqlens)
    if cu.dtype not in (torch.int32, torch.int64):
        raise ValueError('cu_seqlens must have an integer dtype')
    if cu.ndim != 1 or cu.numel() < 2:
        raise ValueError('cu_seqlens must contain at least two boundaries')

    canonical = _canonical_ranges(ranges, total)
    boundaries = cu.detach().cpu().tolist()
    if boundaries[0] != 0 or boundaries[-1] != total:
        raise ValueError('cu_seqlens must start at zero and end at the physical token count')
    if any(left >= right for left, right in zip(boundaries, boundaries[1:])):
        raise ValueError('cu_seqlens must be strictly increasing')
    derived = tuple(zip(boundaries[:-1], boundaries[1:]))
    if canonical is not None and canonical != derived:
        raise ValueError('ranges do not match cu_seqlens')
    if max_seqlen != max(end - start for start, end in derived):
        raise ValueError('max_seqlen does not match the longest sample')

    lengths = tuple(end - start for start, end in derived)
    # Derived metadata must remain ordinary, versioned tensors even when the
    # caller is inside inference_mode; otherwise it cannot safely be reused by
    # a later training/checkpoint pass.
    with torch.inference_mode(False):
        cu_cpu = torch.tensor(boundaries, dtype=torch.int64)
        cu_device = cu.to(device=device, dtype=torch.int32).contiguous()
        if torch.is_inference(cu_device):
            cu_device = cu_device.clone()
        sample_ids = torch.repeat_interleave(
            torch.arange(len(derived), dtype=torch.int32),
            torch.tensor(lengths, dtype=torch.int32))
        seq_idx = sample_ids.unsqueeze(0).to(device=device).contiguous()
    return PreparedPackedGDN(
        total=total, device=device, cu_seqlens=cu_device, cu_seqlens_cpu=cu_cpu,
        seq_idx=seq_idx, max_seqlen=max_seqlen, ranges=derived,
        source_cu=cu, cu_version=_tensor_version(cu),
        device_cu_version=_tensor_version(cu_device))


def _matches(prepared, hidden_states, cu_seqlens=None, *, max_seqlen=None, ranges=None):
    if prepared is None or hidden_states.ndim != 3 or hidden_states.size(0) != 1:
        return False
    if hidden_states.size(1) != prepared.total or hidden_states.device != prepared.device:
        return False
    if max_seqlen is not None and max_seqlen != prepared.max_seqlen:
        return False
    if ranges is not None:
        try:
            canonical = tuple(tuple(item) for item in ranges)
        except TypeError:
            return False
        if canonical != prepared.ranges:
            return False
    if cu_seqlens is not None:
        cu = torch.as_tensor(cu_seqlens)
        if cu is prepared.source_cu:
            version = prepared.cu_version
        elif cu is prepared.cu_seqlens:
            version = prepared.device_cu_version
        else:
            return False
        if version is not None and cu._version != version:
            return False
    return True


@contextmanager
def prepared_scope(prepared):
    """Reuse one prepared batch in a model forward, including wrapper calls."""
    token = _PREPARED.set(prepared)
    try:
        yield prepared
    finally:
        _PREPARED.reset(token)


def _prepare_cached(hidden_states, *, cu_seqlens, max_seqlen, ranges):
    cu = torch.as_tensor(cu_seqlens)
    if ranges is not None:
        try:
            ranges = tuple(tuple(item) for item in ranges)
        except TypeError as error:
            raise ValueError('ranges must be an iterable of integer (start, end) pairs') from error
    scoped = _PREPARED.get()
    if _matches(scoped, hidden_states, cu, max_seqlen=max_seqlen, ranges=ranges):
        return scoped
    version = _tensor_version(cu)
    key = (cu.data_ptr(), version, hidden_states.device, hidden_states.size(1),
           max_seqlen, ranges)
    # Inference tensors have no mutation counter.  Do not retain an automatic
    # cache on one: callers must use prepare()/prepared_scope() once per batch.
    cached = getattr(cu, '_kai_varlen_gdn_prepared', None) if version is not None else None
    if cached is not None and cached[0] == key:
        return cached[1]
    prepared = prepare(total=hidden_states.size(1), device=hidden_states.device,
                       cu_seqlens=cu, max_seqlen=max_seqlen, ranges=ranges)
    # Tensor attributes survive checkpoint recomputation and let later layers
    # reuse the one host validation.  A mutated boundary tensor changes _version.
    if version is not None:
        try:
            cu._kai_varlen_gdn_prepared = (key, prepared)
        except (AttributeError, RuntimeError):
            pass
    return prepared


def _ops(module):
    if hasattr(module, '_ops'):
        return module._ops
    names = {base.__name__ for base in type(module).__mro__}
    if names & {'Qwen3_5MoeGatedDeltaNet', 'S0MoeDeltaNet'}:
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

        return modeling_qwen3_5_moe
    if names & {'Qwen3_5GatedDeltaNet', 'S0DeltaNet'}:
        from transformers.models.qwen3_5 import modeling_qwen3_5

        return modeling_qwen3_5
    raise ValueError(f'Unsupported Gated DeltaNet module: {type(module).__name__}')


def _validate_module(module):
    required = (
        'in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a', 'conv1d', 'norm',
        'out_proj', 'A_log', 'dt_bias', 'num_v_heads', 'num_k_heads', 'head_k_dim',
        'head_v_dim', 'key_dim', 'value_dim', 'activation',
    )
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise ValueError(f'Unsupported Gated DeltaNet module; missing {missing}')


def _forward_packed_impl(module, hidden_states, prepared, *, conv_fn=None, gdn_fn=None):
    """Shared math hook; tests inject real CPU reference operators here."""
    _validate_module(module)
    if hidden_states.ndim != 3 or hidden_states.size(0) != 1:
        raise ValueError('Native packed GDN requires one physical row [1, T, hidden]')
    if not _matches(prepared, hidden_states):
        raise ValueError('Prepared packed metadata does not match hidden_states')

    ops = _ops(module)
    conv_fn = ops.causal_conv1d_forward if conv_fn is None else conv_fn
    gdn_fn = ops.torch_chunk_gated_delta_rule if gdn_fn is None else gdn_fn
    batch, length, _ = hidden_states.shape

    mixed_qkv = module.in_proj_qkv(hidden_states).transpose(1, 2)
    z = module.in_proj_z(hidden_states).reshape(batch, length, -1, module.head_v_dim)
    b = module.in_proj_b(hidden_states)
    a = module.in_proj_a(hidden_states)
    mixed_qkv = conv_fn(
        module.conv1d, mixed_qkv, None, module.layer_idx,
        activation=module.activation, seq_idx=prepared.seq_idx).transpose(1, 2)
    query, key, value = torch.split(
        mixed_qkv, (module.key_dim, module.key_dim, module.value_dim), dim=-1)
    query = query.reshape(batch, length, -1, module.head_k_dim)
    key = key.reshape(batch, length, -1, module.head_k_dim)
    value = value.reshape(batch, length, -1, module.head_v_dim)
    beta = b.sigmoid()
    g = -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias)

    initial = None
    if hasattr(module, 'kai_s0'):
        # One differentiable source value per sample; autograd sums the
        # per-sample gradients back into the same learned parameter.
        initial = module.kai_s0.float().expand(prepared.num_samples, -1, -1, -1).contiguous()
    out, _ = gdn_fn(
        query, key, value, g=g, beta=beta, initial_state=initial,
        output_final_state=False, use_qk_l2norm_in_kernel=True,
        cu_seqlens=prepared.cu_seqlens, cu_seqlens_cpu=prepared.cu_seqlens_cpu)
    out = module.norm(out.reshape(-1, module.head_v_dim), z.reshape(-1, module.head_v_dim))
    return module.out_proj(out.reshape(batch, length, -1))


def _as_dtype(dtype):
    if isinstance(dtype, torch.dtype):
        return dtype
    try:
        resolved = getattr(torch, str(dtype).removeprefix('torch.'))
    except AttributeError as error:
        raise ValueError(f'Unknown dtype {dtype!r}') from error
    if not isinstance(resolved, torch.dtype):
        raise ValueError(f'Unknown dtype {dtype!r}')
    return resolved


def _as_device(device):
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None and torch.cuda.is_available():
        try:
            device = torch.device('cuda', torch.cuda.current_device())
        except RuntimeError:
            # Keep the unresolved device so probe can report the initialization
            # failure through its normal capability path.
            pass
    return device


def _kernel_dtype(hidden_states):
    """Dtype produced by the projection lines under the active autocast context."""
    device_type = hidden_states.device.type
    if torch.is_autocast_enabled(device_type):
        return torch.get_autocast_dtype(device_type)
    return hidden_states.dtype


def _package_versions():
    installed = {}
    for name in ('flash-linear-attention', 'fla-core', 'causal-conv1d', 'torch', 'transformers'):
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            pass
    return installed


def _project_pins():
    try:
        from training.gpu_kernels import CAUSAL, FLA

        return {'flash-linear-attention': FLA, 'causal-conv1d': CAUSAL}
    except (ImportError, RuntimeError):
        return {}


def _is_fatal(error):
    if isinstance(error, getattr(torch.cuda, 'OutOfMemoryError', ())):
        return True
    text = str(error).lower()
    return any(mark in text for mark in (*_FATAL_CUDA, *_NONFINITE))


def _operator_error(error):
    if _is_fatal(error) or isinstance(error, FloatingPointError):
        raise error
    return f'{type(error).__name__}: {error}'


def _tolerances(dtype):
    if dtype == torch.float32:
        return 5e-4, 5e-4
    if dtype == torch.float16:
        return 3e-3, 3e-3
    if dtype == torch.bfloat16:
        return 3e-2, 3e-2
    return 1e-2, 1e-2


def _compare(name, actual, expected, *, atol, rtol):
    if actual is None or expected is None:
        raise _ProbeMismatch(f'{name} is missing on one path')
    if actual.shape != expected.shape:
        raise _ProbeMismatch(f'{name} shape differs: {tuple(actual.shape)} != {tuple(expected.shape)}')
    nonfinite = int((~torch.isfinite(actual)).sum().item() + (~torch.isfinite(expected)).sum().item())
    if nonfinite:
        raise FloatingPointError(f'{name} contains {nonfinite} non-finite values')
    difference = (actual.float() - expected.float()).abs()
    max_abs = difference.max().item() if difference.numel() else 0.0
    denominator = expected.float().abs() + torch.finfo(actual.dtype).eps
    max_relative = (difference / denominator).max().item() if difference.numel() else 0.0
    metrics = dict(max_abs=max_abs, max_relative=max_relative, nonfinite=nonfinite)
    if not torch.allclose(actual, expected, atol=atol, rtol=rtol):
        raise _ProbeMismatch(
            f'{name} differs from isolated reference (max_abs={max_abs:.6g}, '
            f'max_relative={max_relative:.6g})')
    return metrics


def _example(shape, device, dtype, *, start, end, grad):
    from math import prod

    return (torch.linspace(start, end, prod(shape), device=device, dtype=torch.float32)
            .reshape(shape).to(dtype).requires_grad_(grad))


def _probe_conv(ops, module, device, dtype, training, ranges):
    result = dict(forward=False, backward=None, reason=None, metrics={})
    total = ranges[-1][1]
    channels, kernel = module.conv_dim, module.conv1d.kernel_size[0]
    weight_dtype = module.conv1d.weight.dtype
    seq_idx = torch.repeat_interleave(
        torch.arange(len(ranges), dtype=torch.int32, device=device),
        torch.tensor([end - start for start, end in ranges], dtype=torch.int32, device=device),
    ).unsqueeze(0)

    def inputs():
        # Match in_proj_qkv(...).transpose(1, 2). seq_idx needs stride(1) == 1
        # in the [batch, channels, time] view. Enable gradients on the leaf view.
        x = _example((1, total, channels), device, dtype, start=-.2, end=.2, grad=False)
        x = x.transpose(1, 2).requires_grad_(training)
        conv = torch.nn.Conv1d(
            channels, channels, kernel, groups=module.conv1d.groups,
            bias=module.conv1d.bias is not None, device='meta', dtype=weight_dtype).to_empty(
                device=device)
        with torch.no_grad():
            conv.weight.copy_(torch.linspace(
                -.3, .3, conv.weight.numel(), device=device, dtype=weight_dtype).reshape_as(conv.weight))
            if conv.bias is not None:
                conv.bias.copy_(torch.linspace(
                    -.1, .1, conv.bias.numel(), device=device, dtype=weight_dtype).reshape_as(conv.bias))
        return x, conv

    def call(conv, x, seq_idx=None):
        options = {} if seq_idx is None else dict(seq_idx=seq_idx)
        return ops.causal_conv1d_forward(
            conv, x, None, module.layer_idx, activation=module.activation, **options)

    def isolated(x, conv):
        return torch.cat([
            call(conv, x[:, :, start:end]) for start, end in ranges
        ], dim=-1)

    try:
        x, conv = inputs()
        actual = call(conv, x, seq_idx=seq_idx)
        ref_x, ref_conv = inputs()
        expected = isolated(ref_x, ref_conv)
        result['metrics']['output'] = _compare(
            'causal-conv1d output', actual, expected, atol=_tolerances(dtype)[0],
            rtol=_tolerances(dtype)[1])
        result['forward'] = True
    except _ProbeMismatch as error:
        result['reason'] = str(error)
        return result
    except (RuntimeError, ValueError, TypeError, NotImplementedError) as error:
        result['reason'] = _operator_error(error)
        return result

    if training:
        try:
            actual.float().square().mean().backward()
            expected.float().square().mean().backward()
            pairs = [('input', x.grad, ref_x.grad),
                     ('weight', conv.weight.grad, ref_conv.weight.grad)]
            if conv.bias is not None:
                pairs.append(('bias', conv.bias.grad, ref_conv.bias.grad))
            for name, left, right in pairs:
                result['metrics'][name] = _compare(
                    f'causal-conv1d {name} gradient', left, right,
                    atol=_tolerances(dtype)[0], rtol=_tolerances(dtype)[1])
            result['backward'] = True
        except _ProbeMismatch as error:
            result['reason'] = str(error)
        except (RuntimeError, ValueError, TypeError, NotImplementedError) as error:
            result['reason'] = _operator_error(error)
    return result


def _probe_gdn(ops, module, device, dtype, training, ranges, cu_seqlens, cu_seqlens_cpu):
    result = dict(forward=False, backward=None, reason=None, metrics={})
    total = ranges[-1][1]
    query_shape = (1, total, module.num_k_heads, module.head_k_dim)
    value_shape = (1, total, module.num_v_heads, module.head_v_dim)
    gate_shape = (1, total, module.num_v_heads)

    def inputs():
        query = _example(query_shape, device, dtype, start=-.2, end=.2, grad=training)
        key = _example(query_shape, device, dtype, start=-.3, end=.3, grad=training)
        value = _example(value_shape, device, dtype, start=-.4, end=.4, grad=training)
        gate = _example(gate_shape, device, torch.float32, start=-.5, end=-.1, grad=training)
        beta = _example(gate_shape, device, dtype, start=.2, end=.8, grad=training)
        if hasattr(module, 'kai_s0'):
            base = module.kai_s0.detach().to(device=device, dtype=torch.float32).clone()
            base.requires_grad_(training)
            initial = base.expand(len(ranges), -1, -1, -1).contiguous()
        else:
            base, initial = None, None
        return query, key, value, gate, beta, base, initial

    def call(query, key, value, gate, beta, initial, **kwargs):
        return ops.torch_chunk_gated_delta_rule(
            query, key, value, g=gate, beta=beta, initial_state=initial,
            output_final_state=False, use_qk_l2norm_in_kernel=True, **kwargs)[0]

    def isolated(query, key, value, gate, beta, initial):
        outputs = []
        for index, (start, end) in enumerate(ranges):
            state = None if initial is None else initial[index:index + 1]
            outputs.append(call(
                query[:, start:end], key[:, start:end], value[:, start:end],
                gate[:, start:end], beta[:, start:end], state))
        return torch.cat(outputs, dim=1)

    try:
        query, key, value, gate, beta, base, initial = inputs()
        actual = call(query, key, value, gate, beta, initial,
                      cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu)
        ref_query, ref_key, ref_value, ref_gate, ref_beta, ref_base, ref_initial = inputs()
        expected = isolated(ref_query, ref_key, ref_value, ref_gate, ref_beta, ref_initial)
        result['metrics']['output'] = _compare(
            'FLA GDN output', actual, expected, atol=_tolerances(dtype)[0],
            rtol=_tolerances(dtype)[1])
        result['forward'] = True
    except _ProbeMismatch as error:
        result['reason'] = str(error)
        return result
    except (RuntimeError, ValueError, TypeError, NotImplementedError) as error:
        result['reason'] = _operator_error(error)
        return result

    if training:
        try:
            actual.float().square().mean().backward()
            expected.float().square().mean().backward()
            pairs = [('query', query.grad, ref_query.grad), ('key', key.grad, ref_key.grad),
                     ('value', value.grad, ref_value.grad), ('gate', gate.grad, ref_gate.grad),
                     ('beta', beta.grad, ref_beta.grad)]
            if base is not None:
                pairs.append(('initial_state', base.grad, ref_base.grad))
            for name, left, right in pairs:
                result['metrics'][name] = _compare(
                    f'FLA GDN {name} gradient', left, right,
                    atol=_tolerances(dtype)[0], rtol=_tolerances(dtype)[1])
            result['backward'] = True
        except _ProbeMismatch as error:
            result['reason'] = str(error)
        except (RuntimeError, ValueError, TypeError, NotImplementedError) as error:
            result['reason'] = _operator_error(error)
    return result


def _routed_to_reference(function, device):
    upstream = getattr(function, '_kai_upstream_gdn', None)
    if upstream is None:
        return False
    try:
        reference = inspect.getclosurevars(function).nonlocals.get('reference', ())
    except (TypeError, ValueError):
        return True
    return str(device) in reference


def _summarize(report, conv, gdn):
    report['operators'] = {'causal_conv1d': conv, 'fla_gated_delta_rule': gdn}
    forward = bool(conv['forward'] and gdn['forward'])
    backward = bool(conv['backward'] and gdn['backward']) if report['training'] else None
    available = forward and (not report['training'] or backward)
    if available:
        support = 'full'
    elif forward and report['training']:
        support = 'forward-only'
    elif conv['forward'] or gdn['forward']:
        support = 'partial'
    else:
        support = 'none'
    reasons = [f"causal-conv1d: {conv['reason']}" for conv in (conv,) if conv['reason']]
    reasons += [f"FLA GDN: {gdn['reason']}" for gdn in (gdn,) if gdn['reason']]
    if forward and report['training'] and not backward and not reasons:
        reasons.append('packed forward works but packed backward was not validated')
    actual_operators = []
    if conv['forward']:
        actual_operators.append('causal-conv1d(seq_idx)')
    if gdn['forward']:
        actual_operators.append('FLA chunk_gated_delta_rule(cu_seqlens)')
    report.update(available=available, available_forward=forward, available_backward=backward,
                  support=support, reason='; '.join(reasons) if reasons else None,
                  actual_operators=actual_operators)
    return report


def probe(module, device, dtype, *, training, _execute=True):
    """Report actual packed operator support for one module/device/dtype.

    ``training=True`` requires both forward and backward to match isolated calls
    to the same installed operators.  ``training=False`` validates forward only.
    Missing packages, CPU devices and incompatible APIs return an unavailable
    report; OOM, non-finite values and fatal CUDA errors propagate unchanged.
    """
    device = _as_device(device)
    dtype = _as_dtype(dtype)
    if type(training) is not bool:
        raise ValueError('training must be a bool')
    versions = _package_versions()
    pins = _project_pins()
    report = dict(
        schema_version=1, device=str(device), dtype=str(dtype), training=training,
        available=False, available_forward=False, available_backward=None,
        support='none', reason=None, actual_operators=[], versions=versions,
        project_pins=pins, operators={}, limitations=[
            'packed execution is cache-free and requires one physical row',
            'canonical kai_seq_ranges avoids per-layer boundary host copies',
            'FLA use_graph/context-parallel modes are not used',
        ], validated=False,
    )
    try:
        _validate_module(module)
        ops = _ops(module)
    except (ValueError, ImportError, OSError, RuntimeError) as error:
        report['reason'] = _operator_error(error)
        return report
    report['s0'] = dict(present=hasattr(module, 'kai_s0'),
                        supported=hasattr(module, 'kai_s0'),
                        mode='learned-expanded' if hasattr(module, 'kai_s0') else 'zero')
    if device.type != 'cuda':
        report['reason'] = 'native packed GDN requires CUDA'
        return report
    if not torch.cuda.is_available():
        report['reason'] = 'CUDA is not available in this process'
        return report
    if not dtype.is_floating_point:
        report['reason'] = f'unsupported dtype {dtype}'
        return report

    try:
        from causal_conv1d import causal_conv1d_fn
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except (ImportError, OSError, RuntimeError) as error:
        report['reason'] = _operator_error(error)
        return report

    conv_params = inspect.signature(causal_conv1d_fn).parameters
    gdn_params = inspect.signature(chunk_gated_delta_rule).parameters
    report['api'] = {
        'causal_conv1d_fn': list(conv_params),
        'chunk_gated_delta_rule': list(gdn_params),
    }
    missing = []
    if 'seq_idx' not in conv_params:
        missing.append('causal_conv1d_fn(seq_idx=...)')
    for name in ('cu_seqlens', 'cu_seqlens_cpu', 'initial_state'):
        if name not in gdn_params:
            missing.append(f'chunk_gated_delta_rule({name}=...)')
    if missing:
        report['reason'] = 'installed API lacks ' + ', '.join(missing)
        return report
    # The packed adapter invokes the newer HF convolution wrapper in both
    # the parity probe and the actual forward. Legacy Transformers 5.20.2
    # exposes only the lower-level causal_conv1d_fn, so importing the native
    # package alone does not establish native packed support.
    if not callable(getattr(ops, 'causal_conv1d_forward', None)):
        report['reason'] = ('installed Transformers lacks causal_conv1d_forward; '
                            'use segmented packed GDN or the primary dependency profile')
        return report
    if _routed_to_reference(ops.causal_conv1d_fn, device) or _routed_to_reference(
            ops.torch_chunk_gated_delta_rule, device):
        report['reason'] = 'training.acceleration forced the reference dispatcher on this device'
        return report
    mismatched = [f'{name} {versions[name]} (project pins {pin})'
                  for name, pin in pins.items() if name in versions and versions[name] != pin]
    if mismatched:
        report['limitations'].append('version differs from project pin: ' + ', '.join(mismatched))
    if not _execute:
        report.update(available=True, available_forward=True, support='unvalidated',
                      reason=None, actual_operators=['causal-conv1d(seq_idx)',
                                                     'FLA chunk_gated_delta_rule(cu_seqlens)'])
        return report

    ranges = ((0, 5), (5, 8), (8, 10), (10, 11))
    try:
        context = torch.enable_grad() if training else torch.no_grad()
        rng_devices = [device.index] if device.index is not None else []
        with torch.random.fork_rng(devices=rng_devices), context, torch.cuda.device(device):
            conv = _probe_conv(ops, module, device, dtype, training, ranges)
            if not conv['forward'] or (training and not conv['backward']):
                skipped = dict(forward=False, backward=None, metrics={},
                               reason='skipped after causal-conv1d check failed')
                return _summarize(report, conv, skipped)
            cu_cpu = torch.tensor([0, 5, 8, 10, 11], dtype=torch.int64)
            cu_device = cu_cpu.to(device=device, dtype=torch.int32)
            gdn = _probe_gdn(ops, module, device, dtype, training, ranges, cu_device, cu_cpu)
    except (RuntimeError, ValueError, TypeError, NotImplementedError) as error:
        report['reason'] = _operator_error(error)
        return report
    report['validated'] = True
    return _summarize(report, conv, gdn)


def _capability_for(module, device, dtype, training, *, refresh=False):
    conv_weight = getattr(getattr(module, 'conv1d', None), 'weight', None)
    conv_dtype = None if conv_weight is None else conv_weight.dtype
    key = (str(device), str(dtype), conv_dtype, bool(training), hasattr(module, 'kai_s0'))
    cache = module.__dict__.setdefault('_kai_varlen_gdn_probes', {})
    if refresh or key not in cache:
        cache[key] = probe(module, device, dtype, training=training)
    return cache[key]


def forward_packed(module, hidden_states, *, cu_seqlens, max_seqlen, ranges,
                   prepared=None, capability=None):
    """Run one native packed GDN call for ``hidden_states`` shaped ``[1, T, H]``.

    Call ``prepare`` once per batch and pass ``prepared`` when possible.  Without
    it, metadata is validated and cached on the boundary tensor, so later layers
    and gradient-checkpoint recomputation do not repeat the host copy.
    """
    if prepared is None:
        prepared = _prepare_cached(
            hidden_states, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, ranges=ranges)
    elif not _matches(prepared, hidden_states, cu_seqlens,
                      max_seqlen=max_seqlen, ranges=ranges):
        raise ValueError('Prepared packed metadata does not match this forward')
    capability = _capability_for(
        module, hidden_states.device, _kernel_dtype(hidden_states), module.training
    ) if capability is None else capability
    if not capability.get('available'):
        raise NativeGDNUnavailable(capability)
    return _forward_packed_impl(module, hidden_states, prepared)


def _segmented_from_ranges(module, hidden_states, ranges, **kwargs):
    """Segmented fallback using metadata already parsed by the native wrapper."""
    from kai_model import varlen

    return torch.cat([
        varlen._unwrapped_forward(module, 'linear')(
            hidden_states[:, start:end], cache=None, attention_mask=None, **kwargs)
        for start, end in ranges
    ], dim=1)


def _attached_forward(module, hidden_states, cache=None, attention_mask=None, **kwargs):
    from kai_model import varlen

    from .hf_compat import take_cache

    cache = take_cache(cache, kwargs, "cache_params")
    original = module._kai_varlen_gdn_original_forward
    mode = module._kai_varlen_gdn_mode
    if mode == 'off':
        return original(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
    forward_kwargs = dict(kwargs)
    packed = varlen._packed_arguments(forward_kwargs, hidden_states)
    if packed is None:
        return original(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
    cu, ranges = packed
    if cache is not None or kwargs.get('use_cache'):
        raise ValueError('Packed Gated DeltaNet requires cache-free training')
    if attention_mask is not None:
        raise ValueError('Packed Gated DeltaNet uses sample boundaries, not a padding mask')

    report = _capability_for(
        module, hidden_states.device, _kernel_dtype(hidden_states), module.training)
    if mode == 'auto' and not report['available']:
        return _segmented_from_ranges(module, hidden_states, ranges, **forward_kwargs)
    if not report['available']:
        raise NativeGDNUnavailable(report)
    maximum = max(end - start for start, end in ranges)
    supplied_maximums = [kwargs[name] for name in
                         ('max_seqlen', 'kai_max_seqlen', 'max_length_q', 'max_length_k')
                         if kwargs.get(name) is not None]
    if supplied_maximums and (type(supplied_maximums[0]) is not int
                              or supplied_maximums[0] != maximum):
        raise ValueError('max_seqlen does not match the longest sample')
    return forward_packed(module, hidden_states, cu_seqlens=cu, max_seqlen=maximum,
                          ranges=ranges, capability=report)


def attach(model, *, mode='auto', device=None, dtype=None, training=None, refresh=False):
    """Install the optional packed-GDN call-site wrapper after ``varlen.attach``.

    ``auto`` probes before the run and keeps the existing segmented path when
    native support is absent.  ``native`` raises before the run.  ``off`` leaves
    the existing segmented behavior active.  No CLI or training default changes.
    """
    from kai_model import varlen

    if mode not in ('auto', 'native', 'off'):
        raise ValueError("mode must be 'auto', 'native' or 'off'")
    modules = [module for module in model.modules()
               if varlen._kind(module) == 'linear' and getattr(module, '_kai_varlen_attached', False)]
    if not modules:
        raise RuntimeError('Call kai_model.varlen.attach(model) before varlen_gdn.attach(model)')

    reports = []
    for module in modules:
        if mode == 'off':
            reports.append(dict(layer=getattr(module, 'layer_idx', None), backend='segmented-stock-forward'))
            continue
        parameter = next(module.parameters(), None)
        selected_device = _as_device(device) if device is not None else (
            parameter.device if parameter is not None else None)
        selected_dtype = _as_dtype(dtype) if dtype is not None else (
            parameter.dtype if parameter is not None else None)
        if selected_device is None or selected_dtype is None:
            raise ValueError('attach requires a device/dtype or a model with parameters')
        if dtype is None and torch.is_autocast_enabled(selected_device.type):
            selected_dtype = torch.get_autocast_dtype(selected_device.type)
        selected_training = module.training if training is None else bool(training)
        report = _capability_for(module, selected_device, selected_dtype, selected_training,
                                 refresh=refresh)
        if mode == 'native' and not report['available']:
            raise NativeGDNUnavailable(report)
        reports.append(dict(
            layer=getattr(module, 'layer_idx', None),
            backend='native-varlen' if report['available'] else 'segmented-stock-forward',
            reason=report['reason'], support=report['support'], training=selected_training,
            device=str(selected_device), dtype=str(selected_dtype)))

    for module in modules:
        if not getattr(module, '_kai_varlen_gdn_wrapped', False):
            original = module.forward
            if getattr(original, '__func__', None) is not varlen._linear_forward:
                raise RuntimeError('Call kai_model.varlen.attach(model) before varlen_gdn.attach(model)')
            module._kai_varlen_gdn_original_forward = original
            module.forward = MethodType(_attached_forward, module)
            module._kai_varlen_gdn_wrapped = True
        module._kai_varlen_gdn_mode = mode
    native = sum(row['backend'] == 'native-varlen' for row in reports)
    return dict(attached=len(modules), native=native, segmented=len(modules) - native, reports=reports)


def format_report(report):
    """Terminal-readable probe summary."""
    lines = [
        f"native packed GDN: {report['support']} (available={report['available']}, "
        f"training={report['training']}, {report['device']}, {report['dtype']})",
        f"operators: {', '.join(report['actual_operators']) or 'none'}",
    ]
    if report.get('reason'):
        lines.append(f"reason: {report['reason']}")
    for name, operator in report.get('operators', {}).items():
        lines.append(f"  {name}: forward={operator['forward']} backward={operator['backward']}")
        for metric, values in operator.get('metrics', {}).items():
            lines.append(
                f"    {metric}: max_abs={values['max_abs']:.6g} "
                f"max_relative={values['max_relative']:.6g} nonfinite={values['nonfinite']}")
    return '\n'.join(lines)
