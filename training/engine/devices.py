"""Runtime placement, accelerator dispatch and model creation."""
from contextlib import nullcontext
from importlib.metadata import version
import os
import sys

from .. import full


def optimizer_backend(optimizer, device):
    """Keep PyTorch's BF16 fallback scoped to CPU Muon, including DCP's dummy step."""
    if device.type == 'cpu' and any(g.get('kai_update') == 'muon' for g in optimizer.param_groups):
        import torch

        # A failed oneDNN BF16 addmm can disable it process-wide and change
        # the next GDN convolution, even before the first resumed update.
        caps = getattr(torch.cpu, 'get_capabilities', lambda: {})()
        if torch.backends.mkldnn.enabled and caps and not any(
                caps.get(flag) for flag in ('bf16', 'sve_bf16', 'avx512_bf16', 'amx_bf16')):
            return torch.backends.mkldnn.flags(enabled=False, deterministic=None, allow_tf32=None, fp32_precision=None)
    return nullcontext()


def configure_device(name, *, local_rank=None):
    import torch

    if int(os.environ.get('WORLD_SIZE', '1')) != 1 and local_rank is None:
        raise ValueError('Under torchrun use --ddp for CPT/SFT/QAT; otherwise launch one process')
    if name == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable: select a GPU runtime with CUDA-enabled PyTorch')
        torch.cuda.set_device(0 if local_rank is None else local_rank)
        torch.cuda.reset_peak_memory_stats()
        free, total = torch.cuda.mem_get_info()
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        return torch.device('cuda', local_rank), dtype, dict(name=torch.cuda.get_device_name(),
                                                 free_bytes=free, total_bytes=total)
    if name == 'tpu':
        try:
            import torch_tpu  # noqa: F401 - registers the native backend
        except ImportError as exc:
            raise RuntimeError('Native TorchTPU is required for --device tpu') from exc
        if not torch.accelerator.is_available() or torch.accelerator.current_accelerator().type != 'tpu':
            raise RuntimeError('No TPU device available')
        props = torch.tpu.get_device_properties()
        return torch.device('tpu'), torch.bfloat16, dict(
            name=props.name, total_bytes=props.hbm_bytes_per_device,
            torch_tpu=version('torch-tpu'), libtpu=version('libtpu'))
    return torch.device('cpu'), torch.float32, dict(name='CPU')


def create_model(args, dtype, device, hardware):
    import torch
    backend = getattr(args, 'attention_backend', 'eager')
    hardware['attention_backend'] = backend
    if device.type == 'cuda':
        from .. import acceleration, triton_warmup

        count = full.placement_count(device, getattr(args, 'split_model', False), mp_size=getattr(args, 'mp_size', None))
        devices = [torch.device('cuda', i if device.index is None else device.index) for i in range(count)]
        from .. import kernels
        kernels.require_attention(args, dtype, devices)
        mode = getattr(args, 'gdn_kernels', 'auto')

        def progress(detail):
            print(f'KAI | {detail}', file=sys.stderr, flush=True)

        packages, dispatch, report = triton_warmup.probe(torch, devices, dtype, args, progress)
        if report.prepared:
            progress(f'Prepared {report.prepared} Triton candidates with up to {report.workers} CPU workers')
        from transformers.models.qwen3_5 import modeling_qwen3_5
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe
        acceleration.route_gdn(modeling_qwen3_5, dispatch)
        acceleration.route_gdn(modeling_qwen3_5_moe, dispatch)
        acceleration.report_gdn(dispatch)
        hardware.update(gdn_kernel_packages=packages, gdn_kernel_dispatch=dispatch, gdn_mode=mode)
        if getattr(args, 'require_gdn_kernels', False):
            hardware['gdn_kernel_probe'] = 'passed'
        progress(f'Building model and placing weights on {", ".join(map(str, devices))}')
    policy = getattr(args, 'linear_ce', None)
    if policy and policy['backend'] in ('fused', 'streamed') and dtype == torch.float16:
        raise ValueError('Fused CE and streamed CE require --mixed-precision bf16 or off')
    if policy and policy['backend'] == 'fused-hybrid' and (dtype != torch.float32 or device.type != 'cuda'):
        raise ValueError('Hybrid CE requires CUDA and --mixed-precision off (FP32)')
    if policy and policy['backend'] == 'cut':
        from kai_model import ce
        if dtype != torch.bfloat16 or device.type != 'cuda' or torch.cuda.get_device_capability(device)[0] < 8:
            raise ValueError('Cut CE requires CUDA SM80+ and BF16')
        if reason := ce.cut_availability()['reason']:
            raise ValueError(reason)
    model = full.create(args, dtype, device, hardware)
    if policy:
        from kai_model import projection

        projection.attach(model, policy)
        hardware['linear_ce'] = policy
    return model
