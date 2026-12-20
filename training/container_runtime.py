"""GPU Linux setup and preflight. Never auto-install PyTorch, start jobs, or access Kaggle."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

REQ = Path(__file__).with_name('requirements-sft.txt')
UV_SETUP_HINT = 'From the Lai checkout, run bash training/setup-uv.sh, then source .venv/bin/activate.'


def check_python(parser):
    if sys.version_info[:2] < (3, 11):
        found = '.'.join(str(n) for n in sys.version_info[:3])
        parser.exit(1, f'Python {found} ({sys.executable}) is too old: the pinned training '
                       f'dependencies need Python 3.11 or newer. {UV_SETUP_HINT}\n')


def setup(argv):
    p = argparse.ArgumentParser(prog='lai setup', description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--wheelhouse', type=Path, help='install all dependencies from local wheels only')
    source.add_argument('--causal-wheel', type=Path, help='reuse a single prebuilt causal-conv1d wheel; keep the index for other packages')
    args = p.parse_args(argv)
    check_python(p)
    if args.causal_wheel is not None and (args.causal_wheel.suffix != '.whl' or not args.causal_wheel.is_file()):
        p.error(f'No .whl file at --causal-wheel path: {args.causal_wheel}')
    try:
        installed = version('torch')
        import torch
    except (PackageNotFoundError, ImportError, OSError) as error:
        p.exit(1, f'Cannot import the current Python environment’s PyTorch: {error}. Install CUDA-enabled PyTorch into the active Python environment.\n')
    if torch.version.cuda is None:
        p.exit(1, 'CPU-only PyTorch: install CUDA-enabled PyTorch in the active environment. Nothing was installed.\n')
    # pip can otherwise silently replace the image’s CUDA build while resolving PEFT.
    with TemporaryDirectory(prefix='lai-install-') as tmp:
        constraint = Path(tmp) / 'torch.txt'
        constraint.write_text(f'torch==={installed}\n', encoding='utf-8')
        source = ['--no-index', '--find-links', str(args.wheelhouse)] if args.wheelhouse else []
        try:
            subprocess.run([sys.executable, '-m', 'pip', 'install', *source, '-c', str(constraint),
                            '-r', str(REQ)], check=True)
            gpu_flags = ['--wheelhouse', str(args.wheelhouse)] if args.wheelhouse else []
            if args.causal_wheel is not None:
                gpu_flags.extend(['--causal-wheel', str(args.causal_wheel.resolve())])
            subprocess.run([sys.executable, str(REQ.with_name('gpu_kernels.py')), *gpu_flags], check=True)
        except (subprocess.CalledProcessError, OSError) as exc:
            p.exit(1, f'Could not install the training packages with {sys.executable}: {exc}. '
                      f'{UV_SETUP_HINT}\n')
    print(f'Installed training dependencies; kept torch {installed}. Next: ./lai doctor')


def doctor(argv):
    from . import acceleration, gpu_kernels
    from .arguments import PARALLELISMS, add_gdn_options
    from .progress_style import ProgressStyle

    p = argparse.ArgumentParser(prog='lai doctor', description='Check the actual training Python and visible GPUs.')
    add_gdn_options(p)
    args = p.parse_args(argv)
    check_python(p)
    if args.require_gdn_kernels and args.gdn_kernels == 'off':
        p.error('--require-gdn-kernels cannot be combined with --gdn-kernels off')
    style = ProgressStyle(sys.stdout)

    def progress(message):
        print(f'Doctor | {message}', flush=True)

    def completed(label, done, total, units):
        if total:
            ratio = done / total
            _, bar = style.bar(ratio)
            progress(f'{label} [{bar}] {style.counter(ratio, done, total, units)}')

    print(f'Python: {sys.version.split()[0]} ({sys.executable})', flush=True)
    progress('Importing PyTorch')
    try:
        import torch
    except (ImportError, OSError) as error:
        p.exit(1, f'Cannot import PyTorch: {error}. {UV_SETUP_HINT}\n')
    print(f'PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}', flush=True)
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        p.exit(1, 'Run doctor once before launching DDP workers.\n')
    progress('Checking CUDA visibility')
    if not torch.cuda.is_available():
        p.exit(1, 'CUDA unavailable. Check the NVIDIA driver, PyTorch CUDA build and device visibility.\n')
    count = torch.cuda.device_count()
    progress('Checking Gated DeltaNet packages')
    try:
        gpu_kernels.check_installed()
    except (RuntimeError, ImportError, OSError) as error:
        p.exit(1, f'{error}. {UV_SETUP_HINT}\n')
    if count > 1:
        modes = ', '.join(PARALLELISMS)
        print(f'Default training uses one GPU. For multi-GPU training, set --parallelism to {modes}.')
    completed('CUDA checks complete', 0, count, 'GPUs')
    for i in range(count):
        label = f'GPU {i + 1}/{count} (cuda:{i})'
        progress(f'{label}: checking memory and basic gradients')
        free, total = torch.cuda.mem_get_info(i)
        x = torch.ones((16, 16), device=f'cuda:{i}', requires_grad=True)
        (x @ x).mean().backward()
        if not torch.isfinite(x.grad).all().item() or x.grad.abs().sum().item() == 0:
            p.exit(1, f'cuda:{i}: backward check failed.\n')
        device = torch.device('cuda', i)
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(i)[0] >= 8 else torch.float16
        try:
            progress(f'{label}: checking SDPA gradients')
            qkv = torch.ones((1, 2, 16, 64), device=device, dtype=dtype, requires_grad=True)
            torch.nn.functional.scaled_dot_product_attention(qkv, qkv, qkv, is_causal=True).float().mean().backward()
            if qkv.grad is None or not torch.isfinite(qkv.grad).all().item() or not qkv.grad.abs().sum().item():
                raise RuntimeError('SDPA produced a missing, zero or non-finite gradient')
            if args.gdn_kernels != 'off':
                progress(f'{label}: probing Gated DeltaNet kernels (first run may compile kernels)')
            _, dispatch = acceleration.gdn_plan(torch, [device], dtype, mode=args.gdn_kernels,
                                                required=args.require_gdn_kernels)
        except (RuntimeError, OSError, ValueError) as error:
            p.exit(1, f'cuda:{i}: attention check failed: {error}\n')
        print(f'cuda:{i}: {torch.cuda.get_device_name(i)}, {free/2**30:.1f}/{total/2**30:.1f} GiB free, SDPA backward OK')
        acceleration.report_gdn(dispatch)
        completed('CUDA checks complete', i + 1, count, 'GPUs')

    requirements = [line.strip() for line in REQ.read_text(encoding='utf-8').splitlines()
                    if line.strip() and not line.lstrip().startswith('#')]
    completed('Pinned package versions', 0, len(requirements), 'packages')
    for i, requirement in enumerate(requirements, 1):
        name, expected = requirement.split('==')
        try:
            found = version(name)
        except PackageNotFoundError:
            found = 'missing'
        if found != expected:
            p.exit(1, f'{name}: expected {expected}, got {found}. {UV_SETUP_HINT}\n')
        completed('Pinned package versions', i, len(requirements), 'packages')
    progress('Checking Qwen and PEFT imports')
    try:
        from transformers import Qwen3_5ForCausalLM
        from peft import PeftModel
        from torch.optim import Adafactor
    except (ImportError, OSError, RuntimeError) as error:
        p.exit(1, f'Training import failed: {error}. {UV_SETUP_HINT}\n')
    if not hasattr(torch.optim, 'Muon'):
        print('Optional Muon unavailable in this PyTorch build; Adafactor and AdamW are available.')
    print('GPU environment checks passed. Training will recheck and select local kernels automatically. '
          'No model or data was downloaded.')
