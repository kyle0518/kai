"""GPU Linux setup and preflight. Never auto-install PyTorch or start jobs."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

REQ = Path(__file__).with_name('requirements-sft.txt')
UV_SETUP_HINT = 'From the KAI checkout, run bash training/setup-uv.sh, then source .venv/bin/activate.'


def check_python(parser):
    if sys.version_info[:2] < (3, 11):
        found = '.'.join(str(n) for n in sys.version_info[:3])
        parser.exit(1, f'Python {found} ({sys.executable}) is too old: the pinned training '
                       f'dependencies need Python 3.11 or newer. {UV_SETUP_HINT}\n')


def setup(argv):
    p = argparse.ArgumentParser(prog='kai setup', description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--wheelhouse', type=Path, help='install all dependencies from local wheels only')
    source.add_argument('--causal-wheel', type=Path, help='reuse a single prebuilt causal-conv1d wheel; keep the index for other packages')
    args = p.parse_args(argv)
    check_python(p)
    if args.causal_wheel is not None and not args.causal_wheel.is_file():
        p.error(f'No file at --causal-wheel path: {args.causal_wheel}')
    try:
        installed = version('torch')
        import torch
    except (PackageNotFoundError, ImportError, OSError) as error:
        p.exit(1, f'Cannot import the current Python environment’s PyTorch: {error}. Install CUDA-enabled PyTorch into the active Python environment.\n')
    if torch.version.cuda is None:
        p.exit(1, 'CPU-only PyTorch: install CUDA-enabled PyTorch in the active environment. Nothing was installed.\n')
    # pip can otherwise silently replace the image’s CUDA build while resolving training dependencies.
    with TemporaryDirectory(prefix='kai-install-') as tmp:
        constraint = Path(tmp) / 'torch.txt'
        constraint.write_text(f'torch==={installed}\n', encoding='utf-8')
        source = ['--no-index', '--find-links', str(args.wheelhouse)] if args.wheelhouse else []
        try:
            subprocess.run([sys.executable, '-m', 'pip', 'install', *source, '-c', str(constraint),
                            '-r', str(REQ)], check=True)
            gpu_flags = ['--wheelhouse', str(args.wheelhouse)] if args.wheelhouse else []
            if args.causal_wheel is not None:
                gpu_flags.extend(['--causal-wheel', str(args.causal_wheel.absolute())])
            subprocess.run([sys.executable, str(REQ.with_name('gpu_kernels.py')), *gpu_flags], check=True)
        except (subprocess.CalledProcessError, OSError) as exc:
            p.exit(1, f'Could not install the training packages with {sys.executable}: {exc}. '
                      f'{UV_SETUP_HINT}\n')
    print(f'Installed training dependencies; kept torch {installed}. Next: ./kai doctor')


def doctor(argv):
    from . import precision, qwen
    from .arguments import add_gdn_options, check_compile_workers
    from .arguments import add_token_batching_options, check_token_batching_args
    from .model_flags import add_loop_option, add_loop_layers_option, check_loop_layers
    from .progress_style import CommandProgress
    from kai_model import loss_config

    p = argparse.ArgumentParser(prog='kai doctor', description='Check the actual training Python and visible GPUs.')
    add_gdn_options(p)
    add_token_batching_options(p)
    from . import execution
    execution.add_options(p)
    loss_config.add_options(p)
    p.add_argument('--mixed-precision', choices=precision.MIXED, default='auto',
                   help='GPU probes use native BF16 when available, otherwise FP32. Use fp16 to test FP16 explicitly')
    p.add_argument('--check-ce', action='store_true',
                   help='check standard and chunked CE, then probe streamed, Liger and Cut CE when supported')
    add_loop_option(p, help='also probe the Loop gate and its configured schedule')
    add_loop_layers_option(p, allow_lora=False)
    p.add_argument('--model', default=qwen.MODEL_ID,
                   help='model whose native GDN shape to probe (default: pinned Qwen3.5-2B)')
    p.add_argument('--revision', help='Hub revision for --model; built-in Qwen pins are automatic')
    args = p.parse_args(argv)
    check_loop_layers(p, args)
    check_token_batching_args(p, args)
    execution.check(p, args)
    check_python(p)
    check_compile_workers(p, args)
    loss_config.check_args(p, args)
    if not args.check_ce and (args.loss_backend is not None or args.logit_chunk_size is not None):
        p.error('--loss-backend and --logit-chunk-size require --check-ce')
    if args.require_gdn_kernels and args.gdn_kernels == 'off':
        p.error('--require-gdn-kernels cannot be combined with --gdn-kernels off')
    try:
        with CommandProgress('Doctor', 4) as progress:
            check_environment(args, progress)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        p.exit(1, f'{error}\n')


def probe_dtype(torch, index, request):
    """Use the first CPT planning preference for each GPU. FP16 needs an explicit request."""
    from . import precision

    options = precision.plan_modes(precision.capable(torch, index), request, 'cpt', sharded=False)
    if not options:
        raise ValueError(f'cuda:{index} cannot run --mixed-precision {request}. Use auto or off.')
    return {'off': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[options[0]]


def check_environment(args, progress):
    from . import acceleration, gpu_kernels, triton_warmup
    from .arguments import PARALLELISMS

    def fail(message, detail):
        progress.finish(message, status='FAIL')
        raise RuntimeError(detail)

    print(f'Python: {sys.version.split()[0]} ({sys.executable})', flush=True)
    progress.stage(1, 'Python & CUDA', 'Importing PyTorch')
    try:
        import torch
    except (ImportError, OSError) as error:
        fail('PyTorch import failed.', f'Cannot import PyTorch: {error}. {UV_SETUP_HINT}')
    progress.clear()
    print(f'PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}', flush=True)
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        fail('Multiple worker processes detected.', 'Run doctor once before launching DDP workers.')
    progress.update('Looking for CUDA GPUs')
    if not torch.cuda.is_available() or not (count := torch.cuda.device_count()):
        fail('No visible CUDA GPUs.', 'CUDA unavailable. Check the NVIDIA driver, PyTorch CUDA build and device visibility.')
    progress.finish(f'{count} CUDA GPU{"s" if count != 1 else ""} visible.')

    progress.stage(2, 'GPU checks', 'Checking Gated DeltaNet packages')
    try:
        gpu_kernels.check_installed()
    except (RuntimeError, ImportError, OSError) as error:
        fail('Gated DeltaNet package check failed.', f'{error}. {UV_SETUP_HINT}')
    if count > 1:
        progress.clear()
        print(f'Default training uses one GPU. For multi-GPU training, set --parallelism to {", ".join(PARALLELISMS)}.',
              flush=True)
    for i in range(count):
        label = f'cuda:{i}'
        running = (i, count, 'GPUs')
        progress.update(f'{label}: Testing memory and gradients', count=running)
        try:
            free, total = torch.cuda.mem_get_info(i)
            x = torch.ones((16, 16), device=label, requires_grad=True)
            (x @ x).mean().backward()
            if not torch.isfinite(x.grad).all().item() or x.grad.abs().sum().item() == 0:
                raise RuntimeError('missing, zero or non-finite tensor gradient')
        except (RuntimeError, OSError, ValueError) as error:
            fail(f'{label} failed the basic GPU check.', f'{label}: backward check failed: {error}')
        device = torch.device('cuda', i)
        try:
            dtype = probe_dtype(torch, i, args.mixed_precision)
            if args.loss_backend == 'cut' and dtype != torch.bfloat16:
                raise ValueError('Cut CE requires native CUDA BF16')
            progress.update(f'{label}: Testing attention gradients (SDPA)', count=running, tty_only=True)
            qkv = torch.ones((1, 2, 16, 64), device=device, dtype=dtype, requires_grad=True)
            torch.nn.functional.scaled_dot_product_attention(qkv, qkv, qkv, is_causal=True).float().mean().backward()
            if qkv.grad is None or not torch.isfinite(qkv.grad).all().item() or not qkv.grad.abs().sum().item():
                raise RuntimeError('SDPA produced a missing, zero or non-finite gradient')
            if getattr(args, 'architecture', 'dense') in ('loop', 'dualloop'):
                from kai_model.dual_loop import PassGate

                first = torch.ones((1, 2, 16), device=device, dtype=dtype, requires_grad=True)
                gate = PassGate(16, 1e-6, device=device, dtype=torch.float32)
                out = gate(first, first + 1)
                out.float().mean().backward()
                if not torch.equal(out, first) or gate.bias.grad is None or not gate.bias.grad.abs().sum().item():
                    raise RuntimeError('Loop gate lost zero-init identity or gradient')
            _, dispatch, compile_report = triton_warmup.probe(
                torch, [device], dtype, args, lambda detail: progress.update(detail, count=running))
        except (RuntimeError, OSError, ValueError) as error:
            fail(f'{label} failed the attention or kernel check.', f'{label}: attention check failed: {error}')
        progress.clear()
        print(f'{label}: {torch.cuda.get_device_name(i)}, {free/2**30:.1f}/{total/2**30:.1f} GiB free, '
              f'SDPA backward OK | probe dtype {dtype}', flush=True)
        if compile_report.prepared:
            print(f'{label}: prepared {compile_report.prepared} Triton autotune candidates '
                  f'with up to {compile_report.workers} CPU workers.', flush=True)
        acceleration.report_gdn(dispatch)
        if getattr(args, 'packing', None) == 'bfd' or any(
                getattr(args, name, None) for name in ('varlen_gdn', 'varlen_attention')):
            from . import execution
            print(f'{label}: packed {execution.describe(execution.doctor_probe(args, device, dtype))}', flush=True)
        if getattr(args, 'check_ce', False):
            from kai_model import ce

            progress.update(f'{label}: Testing CE backends and gradients', count=running, tty_only=True)
            chunk = args.logit_chunk_size if type(args.logit_chunk_size) is int else 256
            ce_report = ce.probe(torch, device, dtype, requested=args.loss_backend, chunk_size=chunk)
            progress.clear()
            print(f'{label}: CE {ce.format_probe(ce_report)}', flush=True)
            if not ce_report['ok']:
                failed = ', '.join(f"{name}: {row.get('reason', row['status'])}"
                                   for name, row in ce_report['backends'].items() if row['status'] != 'ok')
                fail(f'{label} failed the CE check.', f'{label}: CE check failed ({failed})')
    progress.finish('All GPU probes finished.', count=(count, count, 'GPUs'))

    progress.stage(3, 'Package versions', 'Checking the pinned versions')
    requirements = [line.strip() for line in REQ.read_text(encoding='utf-8').splitlines()
                    if line.strip() and not line.lstrip().startswith('#')]
    for i, requirement in enumerate(requirements):
        name, expected = requirement.split('==')
        progress.update(f'Checking {name}', count=(i, len(requirements), 'packages'), tty_only=True)
        try:
            found = version(name)
        except PackageNotFoundError:
            found = 'missing'
        if found != expected:
            fail(f'{name} does not match the pinned version.', f'{name}: expected {expected}, got {found}. {UV_SETUP_HINT}')
    progress.finish('All pinned versions match.', count=(len(requirements), len(requirements), 'packages'))

    progress.stage(4, 'Training imports', 'Loading Qwen and optimizers')
    try:
        from transformers import Qwen3_5ForCausalLM
        from torch.optim import Adafactor
    except (ImportError, OSError, RuntimeError) as error:
        fail('Training import failed.', f'Training import failed: {error}. {UV_SETUP_HINT}')
    progress.finish('Training packages imported.')
    if getattr(args, 'architecture', 'dense') in ('loop', 'dualloop'):
        print('Loop gate backward OK. Two central groups run twice.')
    if not hasattr(torch.optim, 'Muon'):
        print('Optional Muon unavailable in this PyTorch build; Adafactor and AdamW are available.')
    print('GPU environment checks passed. Training will recheck and select local kernels automatically. '
          'No model or data was downloaded.')
    if getattr(args, 'check_ce', False):
        print('CE checks passed: native PyTorch standard/chunked parity; optional Liger status is shown above.')
