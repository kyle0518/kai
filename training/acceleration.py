"""Choose local CUDA accelerators before loading model weights. Never install packages."""
from functools import wraps
import inspect

from . import qwen

_LOCAL = 'fla+causal-conv1d'
_REFERENCE = 'torch'
_FUNCTIONS = ('torch_chunk_gated_delta_rule', 'torch_recurrent_gated_delta_rule',
              'causal_conv1d_fn', 'causal_conv1d_update')
_FATAL_CUDA = ('illegal memory access', 'device-side assert', 'unspecified launch failure',
               'context is destroyed', 'misaligned address')


def gdn_plan(torch, devices, dtype, *, mode='auto', required=False,
             model=qwen.MODEL_ID, revision=None, config=None):
    """Probe both local operators on the GPUs actually selected for this job."""
    packages = qwen.gdn_kernel_versions()
    rows = []
    for device in devices:
        reason = None
        if mode == 'off':
            reason = 'disabled by --gdn-kernels off'
        elif not {'flash-linear-attention', 'fla-core'}.intersection(packages) or 'causal-conv1d' not in packages:
            reason = 'local flash-linear-attention and causal-conv1d are both required'
        else:
            try:
                qwen.probe_gdn_kernels(device, dtype, config, model=model, revision=revision)
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                detail = str(error)
                if any(mark in detail.lower() for mark in _FATAL_CUDA):
                    raise RuntimeError('CUDA may no longer be usable in this process. Restart with '
                                       '--gdn-kernels off, or repair the local kernels.') from error
                reason = detail
        rows.append(dict(device=str(device), backend=_REFERENCE if reason is not None else _LOCAL, reason=reason))

    # DDP has one probed device per rank. Do not select different paths on different ranks:
    # only the lead rank serializes the run, and resume must use the same effective path.
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        available = torch.tensor(int(all(row['backend'] == _LOCAL for row in rows)),
                                 device=devices[0], dtype=torch.int32)
        torch.distributed.all_reduce(available, op=torch.distributed.ReduceOp.MIN)
        if not available.item():
            for row in rows:
                if row['backend'] == _LOCAL:
                    row.update(backend=_REFERENCE, reason='a different DDP rank could not enable local kernels')

    if required and any(row['backend'] != _LOCAL for row in rows):
        summary = '; '.join(f"{row['device']}: {row['reason']}" for row in rows if row['reason'])
        raise RuntimeError(f'Required Gated DeltaNet kernels unavailable: {summary}')
    return packages, rows


def report_gdn(rows):
    for row in rows:
        backend, reason = row['backend'], row['reason']
        print(f"Gated DeltaNet {row['device']}: {backend}" + (f' ({reason})' if reason else ''),
              flush=True)


def reference_gdn(upstream):
    """Find the reference under a Transformers function or a Kernels Func module."""
    plain = inspect.unwrap(upstream)
    if plain is not upstream:
        return plain
    # The optional (often installed transitively) Kernels library reifies a
    # decorated function as an nn.Module. Its class's original forward retains
    # the decorated Python function in the `func` cell.
    if getattr(upstream, 'kernel_layer_name', None):
        forward = inspect.unwrap(getattr(type(upstream), 'forward', None))
        if inspect.isfunction(forward):
            wrapped = inspect.getclosurevars(forward).nonlocals.get('func')
            if inspect.isfunction(wrapped):
                plain = inspect.unwrap(wrapped)
                if plain is not wrapped:
                    return plain
    return None


def route_gdn(module, rows):
    """Prevent HF auto-dispatch from retrying a locally installed kernel that failed preflight.

    Configure once before model creation; reconfiguration restores the upstream wrapper
    for devices which passed. CPU/TPU and unselected devices keep upstream behavior.
    """
    reference = frozenset(row['device'] for row in rows if row['backend'] == _REFERENCE)

    def routed(upstream, plain):
        @wraps(plain)
        def dispatch(*args, **kwargs):
            device = next((value.device for value in (*args, *kwargs.values())
                           if getattr(value, 'device', None) is not None), None)
            if str(device) in reference:
                return plain(*args, **kwargs)
            return upstream(*args, **kwargs)
        dispatch._kai_upstream_gdn = upstream
        return dispatch

    replacements = {}
    for name in _FUNCTIONS:
        current = getattr(module, name)
        upstream = getattr(current, '_kai_upstream_gdn', current)
        plain = reference_gdn(upstream) if reference else None
        if reference and plain is None:
            raise RuntimeError(f'Cannot safely route {name} to the reference implementation. '
                               'Use the pinned Transformers version or remove the incompatible local kernels.')
        replacements[name] = routed(upstream, plain) if reference else upstream
    for name, fn in replacements.items():
        setattr(module, name, fn)


def gdn_signature(hardware):
    # Add a marker only if opting out or overriding possible local-package dispatch
    # would change the effective CUDA path.
    rows = hardware.get('gdn_kernel_dispatch', ())
    packages = hardware.get('gdn_kernel_packages', {})
    if hardware.get('gdn_mode') == 'off' or (packages and any(row['backend'] == _REFERENCE for row in rows)):
        return {'gdn_reference_devices': [i for i, row in enumerate(rows) if row['backend'] == _REFERENCE]}
    return {}
