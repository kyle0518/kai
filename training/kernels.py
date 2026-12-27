"""Optional decoder kernels from local packages. Training preserves the original modules by default."""
from importlib.metadata import PackageNotFoundError, version
from types import MethodType


FLASH = {'flash_attention_4': 'flash-attn-4', 'flash_attention_3': 'flash-attn-3', 'flash_attention_2': 'flash-attn'}
ATTENTION = ('auto', 'sdpa', 'eager', *FLASH)


def installed(package):
    try:
        return version(package)
    except (PackageNotFoundError, ValueError):
        return None


def choices(dtype, devices, *, packed=False, lastkv=False):
    """Only shortlist local kernels that are plausible on every participating GPU."""
    if dtype not in ('bf16', 'fp16') or packed or lastkv:
        return ()
    available = []
    for name, package in FLASH.items():
        if not installed(package):
            continue
        try:
            import torch
            from transformers.modeling_flash_attention_utils import FLASH_ATTENTION_COMPATIBILITY_MATRIX

            meta = FLASH_ATTENTION_COMPATIBILITY_MATRIX[int(name[-1])]
            if not meta['pkg_availability_check']() or not meta['general_availability_check']():
                continue
            majors = [torch.cuda.get_device_capability(device)[0] for device in devices]
            if (not majors or min(majors) < max(8, meta.get('cuda_min_major_version', 8))
                    or (name == 'flash_attention_3' and set(majors) != {9})):
                continue
            available.append(name)
        except (ImportError, OSError, RuntimeError, ValueError, KeyError):
            continue
    return tuple(available)


def for_model(config, dtype, devices, **constraints):
    available = choices(dtype, devices, **constraints)
    if config.get('attention_dropout', 0):
        return tuple(name for name in available if name == 'flash_attention_2')
    return available


def check(parser, args):
    flash = getattr(args, 'attention_backend', 'auto') in FLASH
    liger = getattr(args, 'fused_ops', None) == 'liger'
    if (flash or liger) and (getattr(args, 'device', 'cuda') != 'cuda' or
                             getattr(args, 'stage', None) not in ('cpt', 'sft')):
        parser.error('FlashAttention and Liger decoder kernels require CUDA CPT or SFT')
    if flash and (getattr(args, 'lastkv_chunk_size', None) or getattr(args, 'packing', None) == 'bfd'):
        parser.error('Dense FlashAttention needs ordinary rows. Use SDPA for LastKV or --varlen-attention for BFD')
    if flash and getattr(args, 'mixed_precision', 'auto') == 'off':
        parser.error('FlashAttention requires BF16 or FP16')


def resolve(args, saved):
    """Restore execution settings before loading weights. Versions are checked in the signature."""
    previous = (saved or {}).get('decoder_kernels', {})
    if previous.get('attention') and not getattr(args, '_explicit_attention', False):
        args.attention_backend = previous['attention']
    if not getattr(args, 'fused_ops', None):
        args.fused_ops = previous.get('fused_ops', 'torch')


def require_attention(args, dtype, devices):
    import torch

    backend = getattr(args, 'attention_backend', 'auto')
    if backend in FLASH:
        name = {torch.float16: 'fp16', torch.bfloat16: 'bf16'}.get(dtype, 'off')
        if backend not in choices(name, devices, packed=getattr(args, 'packing', None) == 'bfd',
                                  lastkv=bool(getattr(args, 'lastkv_chunk_size', None))):
            raise ValueError(f'{backend} requires a compatible local {FLASH[backend]} build on all selected GPUs')


def _liger(model, rms, silu):
    """Patch instances, never the global Transformers classes or parameter paths."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5MLP, Qwen3_5RMSNorm

    def norm(self, hidden):
        # Qwen3.5 uses a zero-centred offset and multiplies before rounding.
        # Preserve incoming gradients used by the residual and Loop paths.
        return rms.apply(hidden, self.weight, self.eps, 1., 'gemma', False)

    def mlp(self, hidden):
        return self.down_proj(silu.apply(self.gate_proj(hidden), self.up_proj(hidden)))

    modules = list(model.model.modules())
    norms = [m for m in modules if type(m) is Qwen3_5RMSNorm]
    mlps = [m for m in modules if type(m) is Qwen3_5MLP]
    if not norms or not mlps or not all(m.config.hidden_act == 'silu' for m in mlps):
        raise ValueError('Liger decoder kernels require a dense Qwen3.5 decoder with SwiGLU')
    for module in norms:
        module.forward = MethodType(norm, module)
    for module in mlps:
        module.forward = MethodType(mlp, module)
    return dict(rms_norm=len(norms), swiglu=len(mlps))


def configure(model, args, device, hardware):
    backend = getattr(args, 'attention_backend', 'auto')
    settings = {}
    if backend in FLASH:
        attentions = [layer.self_attn for layer in model.model.layers if layer.block_type == 'full_attention']
        if backend != 'flash_attention_2' and any(getattr(m.config, 'attention_dropout', 0) for m in attentions):
            raise ValueError(f'{backend} cannot preserve attention dropout. Use SDPA or FlashAttention 2.')
        if (not attentions or any(m.config._attn_implementation != backend for m in attentions)
                or hasattr(model.model, 'kai_lastkv_chunk_size')):
            raise ValueError(f'The model did not select the requested {backend} backend')
        settings.update(attention=backend, attention_version=version(FLASH[backend]))
    if getattr(args, 'fused_ops', None) == 'liger':
        if device.type != 'cuda':
            raise ValueError('Liger decoder kernels require CUDA')
        try:
            from liger_kernel.ops import LigerRMSNormFunction, LigerSiLUMulFunction
        except (ImportError, OSError) as error:
            raise RuntimeError('Install compatible liger-kernel for --fused-ops liger') from error
        counts = _liger(model, LigerRMSNormFunction, LigerSiLUMulFunction)
        settings.update(fused_ops='liger', liger_version=version('liger-kernel'), **counts)
    if settings:
        hardware['decoder_kernels'] = settings
