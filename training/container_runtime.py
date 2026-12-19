"""GPU Linux setup and preflight. Never auto-install PyTorch, start jobs, or access Kaggle."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

REQ = Path(__file__).with_name('requirements-sft.txt')


def setup(argv):
    p = argparse.ArgumentParser(prog='kai setup', description=__doc__)
    p.add_argument('--wheelhouse', type=Path, help='optional local wheels; disables the package index')
    args = p.parse_args(argv)
    try:
        installed = version('torch')
        import torch
    except (PackageNotFoundError, ImportError, OSError) as error:
        p.exit(1, f'Cannot import the current Python environment’s PyTorch: {error}. Install CUDA-enabled PyTorch into the active Python environment.\n')
    if torch.version.cuda is None:
        p.exit(1, 'CPU-only PyTorch: install CUDA-enabled PyTorch in the active environment. Nothing was installed.\n')
    # pip can otherwise silently replace the image’s CUDA build while resolving PEFT.
    with TemporaryDirectory(prefix='kai-install-') as tmp:
        constraint = Path(tmp) / 'torch.txt'
        constraint.write_text(f'torch==={installed}\n', encoding='utf-8')
        source = ['--no-index', '--find-links', str(args.wheelhouse)] if args.wheelhouse else []
        subprocess.run([sys.executable, '-m', 'pip', 'install', *source, '-c', str(constraint),
                        '-r', str(REQ)], check=True)
    print(f'Installed training dependencies; kept torch {installed}. Next: ./kai doctor')


def doctor(argv):
    p = argparse.ArgumentParser(prog='kai doctor', description='Check the actual training Python and visible GPUs.')
    p.add_argument('--require-gdn-kernels', action='store_true', help='also verify local FLA and causal-conv1d backward')
    args = p.parse_args(argv)
    print(f'Python: {sys.version.split()[0]} ({sys.executable})', flush=True)
    try:
        import torch
    except (ImportError, OSError) as error:
        p.exit(1, f'Cannot import PyTorch: {error}. Install CUDA-enabled PyTorch in the active environment.\n')
    print(f'PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}', flush=True)
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        p.exit(1, 'Run doctor once before launching DDP workers.\n')
    if not torch.cuda.is_available():
        p.exit(1, 'CUDA unavailable. Check the NVIDIA driver, PyTorch CUDA build and device visibility.\n')
    count = torch.cuda.device_count()
    if count > 1:
        print('Default training uses one GPU. Choose --split-model for two-way layer splitting '
              'or --nproc N for data-parallel training.')
    for i in range(count):
        free, total = torch.cuda.mem_get_info(i)
        x = torch.ones((16, 16), device=f'cuda:{i}', requires_grad=True)
        (x @ x).mean().backward()
        if not torch.isfinite(x.grad).all().item() or x.grad.abs().sum().item() == 0:
            p.exit(1, f'cuda:{i}: backward check failed.\n')
        device = torch.device('cuda', i)
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(i)[0] >= 8 else torch.float16
        try:
            qkv = torch.ones((1, 2, 16, 64), device=device, dtype=dtype, requires_grad=True)
            torch.nn.functional.scaled_dot_product_attention(qkv, qkv, qkv, is_causal=True).float().mean().backward()
            if qkv.grad is None or not torch.isfinite(qkv.grad).all().item() or not qkv.grad.abs().sum().item():
                raise RuntimeError('SDPA produced a missing, zero or non-finite gradient')
            if args.require_gdn_kernels:
                from .qwen import probe_gdn_kernels
                probe_gdn_kernels(device, dtype)
        except (RuntimeError, OSError, ValueError) as error:
            p.exit(1, f'cuda:{i}: attention check failed: {error}\n')
        suffix = ', SDPA and GDN kernel backward OK' if args.require_gdn_kernels else ', SDPA backward OK'
        print(f'cuda:{i}: {torch.cuda.get_device_name(i)}, {free/2**30:.1f}/{total/2**30:.1f} GiB free{suffix}')
    for line in REQ.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        name, expected = line.strip().split('==')
        try:
            found = version(name)
        except PackageNotFoundError:
            found = 'missing'
        if found != expected:
            p.exit(1, f'{name}: expected {expected}, got {found}. Run ./kai setup in this environment.\n')
    try:
        from transformers import Qwen3_5ForCausalLM
        from peft import PeftModel
        from torch.optim import Adafactor
    except (ImportError, OSError, RuntimeError) as error:
        p.exit(1, f'Training import failed: {error}. Check PyTorch compatibility and run ./kai setup.\n')
    if not hasattr(torch.optim, 'Muon'):
        print('Optional Muon unavailable in this PyTorch build; Adafactor and AdamW are available.')
    print('GPU environment checks passed. No model or data was downloaded.')
