"""Training precision policy shared by the CUDA planner and trainers."""
from dataclasses import dataclass
import os
import sys

MIXED = ('auto', 'bf16', 'fp16', 'off')
TF32 = ('auto', 'on', 'off')
FP16_WARNING = ('FP16 can overflow, especially with BF16-pretrained checkpoints such as Qwen. '
                'GradScaler skips non-finite gradients but cannot prevent forward overflow; '
                'use --mixed-precision off if loss becomes non-finite.')
BF16_WARNING = 'Native BF16 is not supported by every selected GPU.'
FSDP_FP16 = 'FSDP2 supports BF16 or FP32; FP16 needs a validated sharded GradScaler.'
LABELS = {'off': 'FP32 (mixed precision off)', 'bf16': 'BF16 mixed precision',
          'fp16': 'FP16 mixed precision'}


@dataclass(frozen=True)
class Capabilities:
    bf16: bool
    fp16: bool
    tf32: bool

    def bits(self):
        return int(self.bf16) | (int(self.fp16) << 1) | (int(self.tf32) << 2)

    @classmethod
    def from_bits(cls, value):
        return cls(*(bool(value & bit) for bit in (1, 2, 4)))


def add_options(parser, *, planner=False):
    default = 'auto' if planner else None
    parser.add_argument('--mixed-precision', choices=MIXED, default=default,
                        help='compute precision; off uses FP32; auto prefers native BF16')
    parser.add_argument('--tf32', choices=TF32, default=default,
                        help='independent control for eligible FP32 CUDA matmul/convolutions')


def capable(torch, index):
    with torch.cuda.device(index):
        major, minor = torch.cuda.get_device_capability()
        return Capabilities(torch.cuda.is_bf16_supported(including_emulation=False),
                            (major, minor) >= (5, 3),
                            major >= 8 and not getattr(torch.version, 'hip', None))


def merge(caps):
    return Capabilities(*(all(getattr(c, name) for c in caps)
                          for name in ('bf16', 'fp16', 'tf32')))


def require_options(mixed, tf32, *, device, sharded=False):
    if device == 'cpu' and mixed in ('bf16', 'fp16'):
        raise ValueError('CPU training uses FP32; use --mixed-precision off or auto.')
    if device == 'tpu' and mixed in ('fp16', 'off'):
        raise ValueError('Native TPU training keeps its existing BF16 policy.')
    if device != 'cuda' and tf32 == 'on':
        raise ValueError('--tf32 on needs supported CUDA GPUs.')
    if sharded and mixed == 'fp16':
        raise ValueError(FSDP_FP16)


def check_args(parser, args):
    try:
        require_options(args.mixed_precision, args.tf32, device=args.device,
                        sharded=getattr(args, 'fsdp2', False))
    except ValueError as error:
        parser.error(str(error))


def resolve_tf32(caps, request):
    if os.environ.get('NVIDIA_TF32_OVERRIDE') == '0':
        if request == 'on':
            raise ValueError('NVIDIA_TF32_OVERRIDE=0 disables TF32; remove it or use --tf32 off.')
        return False
    forced = os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE') == '1'
    if forced and request == 'off' and caps.tf32:
        raise ValueError('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 can force TF32; unset it to use --tf32 off.')
    if request == 'on' and not caps.tf32:
        raise ValueError('TF32 is not supported by every selected GPU; use --tf32 off or auto.')
    return caps.tf32 and request != 'off'


def plan_modes(caps, request, stage, *, sharded):
    if request == 'auto':
        if caps.bf16:
            return ('bf16',)
        # Both stages prefer FP32 without BF16. CPT may offer an explicitly
        # warned FP16 command if no safer layout fits; SFT makes FP16 opt-in.
        return ('off', 'fp16') if stage == 'cpt' and caps.fp16 and not sharded else ('off',)
    if request == 'bf16' and not caps.bf16:
        return ()
    if request == 'fp16' and (not caps.fp16 or sharded):
        return ()
    return (request,)


def runtime(torch, args, device, hardware, *, group=None):
    mixed, tf32 = getattr(args, 'mixed_precision', None), getattr(args, 'tf32', None)
    sharded = getattr(args, 'fsdp2', False)
    require_options(mixed, tf32, device=device.type, sharded=sharded)
    if device.type != 'cuda':
        mode = 'bf16' if device.type == 'tpu' else 'off'
        hardware.update(mixed_precision=mode, tf32={'matmul': False, 'convolution': False})
        return torch.bfloat16 if mode == 'bf16' else torch.float32
    if getattr(args, 'split_model', False):
        from . import full, qwen
        size = getattr(args, 'mp_size', None)
        if size is None and getattr(args, 'parallelism', None) in ('mp', 'mp-pipeline'):
            depth = qwen.model_depth(args.model, args.revision)
            settings = getattr(args, 'architecture_config', {})
            width = len(settings.get('layers', ())) if settings.get('architecture') == 'dualloop' else 0
            size = min(torch.cuda.device_count(), depth - max(0, width - 2))
        args.mp_size = full.placement_count(device, True, mp_size=size)
        caps = merge([capable(torch, i) for i in range(args.mp_size)])
    else:
        local = capable(torch, device.index if device.index is not None else torch.cuda.current_device())
        caps = merge([Capabilities.from_bits(bits) for bits in group.numbers(local.bits(), device)]) if group else local
    from .optimizer_mix import requires_muon

    if requires_muon(getattr(args, 'optimizer', None), getattr(args, 'optimizer_mix', None)):
        # DDP ranks and MP/FSDP2 devices must agree on one update rule.
        hardware['muon_compute_dtype'] = 'bf16' if caps.bf16 else 'fp32'
    # Omitted flags retain the old trainer policy; plan always emits explicit values.
    if mixed is None:
        mode = 'bf16' if caps.bf16 else ('fp16' if caps.fp16 and not sharded else 'off')
    elif mixed == 'auto':
        mode = 'bf16' if caps.bf16 else 'off'
    else:
        if not plan_modes(caps, mixed, getattr(args, 'stage', 'rl'), sharded=sharded):
            if mixed == 'bf16':
                raise ValueError(BF16_WARNING + ' Set --mixed-precision off or fp16 where supported.')
            raise ValueError('FP16 is not supported on the selected GPU set and training mode.')
        mode = mixed
    matmul, conv = torch.backends.cuda.matmul, torch.backends.cudnn.conv
    if tf32 is not None:
        enabled = resolve_tf32(caps, tf32)
        matmul.fp32_precision = 'tf32' if enabled else 'ieee'
        conv.fp32_precision = 'tf32' if enabled else 'ieee'
    tf32_allowed = caps.tf32 and os.environ.get('NVIDIA_TF32_OVERRIDE') != '0'
    forced = os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE') == '1'
    hardware.update(mixed_precision=mode, native_bf16=caps.bf16, tf32_available=tf32_allowed,
                    tf32={'matmul': tf32_allowed and (matmul.fp32_precision == 'tf32' or forced),
                          'convolution': tf32_allowed and conv.fp32_precision == 'tf32'})
    if group is None or group.rank == 0:
        flags = hardware['tf32']
        print(f'KAI | {LABELS[mode]} | TF32 matmul: {"on" if flags["matmul"] else "off"}, '
              f'convolution: {"on" if flags["convolution"] else "off"}', file=sys.stderr, flush=True)
        if hardware.get('muon_compute_dtype') == 'fp32':
            print('KAI | Muon orthogonalization: FP32 (not every selected GPU has native BF16).',
                  file=sys.stderr, flush=True)
        if not caps.bf16:
            print('Warning: ' + BF16_WARNING, file=sys.stderr, flush=True)
        if mode == 'fp16':
            print('Warning: ' + FP16_WARNING, file=sys.stderr, flush=True)
    return {'bf16': torch.bfloat16, 'fp16': torch.float16, 'off': torch.float32}[mode]
