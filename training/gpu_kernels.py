"""Install the required CUDA Gated DeltaNet packages without replacing PyTorch."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


FLA = '0.6.2'
CAUSAL = '1.7.0'
PACKAGES = {'flash-linear-attention': FLA, 'causal-conv1d': CAUSAL}
RELEASES = 'https://github.com/Dao-AILab/causal-conv1d/releases/download'


def installed_release(name):
    try:
        return version(name).split('+', 1)[0]
    except PackageNotFoundError:
        return 'not installed'


def missing_packages():
    return [f'{name}=={wanted} ({present})' for name, wanted in PACKAGES.items()
            if (present := installed_release(name)) != wanted]


def check_installed():
    if missing := missing_packages():
        raise RuntimeError('Required CUDA packages missing or incompatible: ' + ', '.join(missing))
    # Check that the CUDA extension actually links against the installed PyTorch.
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

    if not all(map(callable, (causal_conv1d_fn, causal_conv1d_update,
                              chunk_gated_delta_rule, fused_recurrent_gated_delta_rule))):
        raise RuntimeError('CUDA Gated DeltaNet packages did not expose their expected entry points')


def upstream_wheel(torch, torch_release):
    match = re.match(r'(\d+\.\d+)', torch_release)
    machine = {'x86_64': 'x86_64', 'aarch64': 'aarch64', 'arm64': 'aarch64'}.get(platform.machine().lower())
    cuda_major = torch.version.cuda.split('.')[0]
    if not match or not machine or sys.implementation.name != 'cpython' or cuda_major not in {'11', '12', '13'}:
        return None
    build = os.environ.get('NVIDIA_PYTORCH_VERSION') if os.environ.get('NVIDIA_PRODUCT_NAME') == 'PyTorch' else None
    abitag = str(torch._C._GLIBCXX_USE_CXX11_ABI).upper()
    cpython = f'cp{sys.version_info.major}{sys.version_info.minor}'
    wheel = f'causal_conv1d-{CAUSAL}+cu{cuda_major}torch{build or match[1]}cxx11abi{abitag}'
    return f'{RELEASES}/v{CAUSAL}/{wheel}-{cpython}-{cpython}-linux_{machine}.whl'


def check_compiler(torch_cuda):
    from torch.utils.cpp_extension import CUDA_HOME

    if not CUDA_HOME or not (nvcc := Path(CUDA_HOME) / 'bin/nvcc').is_file():
        raise RuntimeError(f'No compatible causal-conv1d wheel was found for this PyTorch. Install a CUDA toolkit '
                           f'with nvcc matching PyTorch CUDA {torch_cuda}, or supply an ABI-matched --wheelhouse.')
    release = subprocess.check_output([str(nvcc), '--version'], text=True)
    found = re.search(r'\brelease (\d+)\.\d+', release)
    if not found or found[1] != torch_cuda.split('.')[0]:
        raise RuntimeError(f'CUDA compiler {nvcc} does not match PyTorch CUDA {torch_cuda}; '
                           'set CUDA_HOME to the matching toolkit before rerunning setup.')


def install(torch, *, uv=False, wheelhouse=None):
    if not torch.version.cuda:
        raise RuntimeError('CUDA-enabled PyTorch is required before installing CUDA training packages')
    installed = version('torch')
    if uv:
        command = ['uv', 'pip', 'install', '--python', sys.executable]
        if wheelhouse is None:
            command.append('--torch-backend=cu' + torch.version.cuda.replace('.', ''))
        binary, reinstall, no_cache = ['--only-binary=:all:'], ['--reinstall-package', 'causal-conv1d'], ['--no-cache']
    else:
        command = [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check']
        binary, reinstall, no_cache = ['--only-binary=:all:'], ['--force-reinstall'], ['--no-cache-dir']
    if wheelhouse is not None:
        command.extend(['--no-index', '--find-links', str(wheelhouse)])
    with TemporaryDirectory(prefix='lai-cuda-packages-') as tmp:
        constraint = Path(tmp) / 'torch.txt'
        constraint.write_text(f'torch==={installed}\n', encoding='utf-8')
        command.extend(['-c', str(constraint)])
        causal_ok = (installed_release('causal-conv1d') == CAUSAL and
                     subprocess.run([sys.executable, '-c', 'from causal_conv1d import causal_conv1d_fn'],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0)
        if not causal_ok:
            native = [*command, *reinstall, '--no-deps']
            if wheelhouse is not None:
                subprocess.run([*native, *binary, f'causal-conv1d=={CAUSAL}'], check=True)
            else:
                wheel = upstream_wheel(torch, installed)
                download_env = dict(os.environ, PIP_RETRIES='0', PIP_DEFAULT_TIMEOUT='8',
                                    UV_HTTP_RETRIES='0', UV_HTTP_TIMEOUT='8')
                if not wheel or subprocess.run([*native, wheel], env=download_env).returncode:
                    check_compiler(torch.version.cuda)
                    subprocess.run([*command, 'setuptools>=77.0.3', 'wheel', 'packaging', 'ninja'], check=True)
                    build_env = dict(os.environ, CAUSAL_CONV1D_FORCE_BUILD='TRUE', CAUSAL_CONV1D_SKIP_CUDA_BUILD='FALSE',
                                     CAUSAL_CONV1D_FORCE_CXX11_ABI='FALSE')
                    build_env.setdefault('MAX_JOBS', '2')
                    subprocess.run([*native, *no_cache, '--no-build-isolation', f'causal-conv1d=={CAUSAL}'],
                                   env=build_env, check=True)
        subprocess.run([*command, *(binary if wheelhouse is not None else ()),
                        f'flash-linear-attention[cuda]=={FLA}'], check=True)
    subprocess.run([sys.executable, __file__, '--check', '--expect-torch', installed], check=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--uv', action='store_true', help='install into the active uv environment')
    p.add_argument('--wheelhouse', type=Path, help='install only from local wheels')
    p.add_argument('--check', action='store_true', help='verify packages without installing')
    p.add_argument('--expect-torch', help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if not sys.platform.startswith('linux'):
        p.error('Lai CUDA setup requires Linux')
    try:
        if args.check:
            if args.expect_torch and version('torch') != args.expect_torch:
                raise RuntimeError('Package installation unexpectedly changed the PyTorch version')
            check_installed()
        else:
            import torch

            install(torch, uv=args.uv, wheelhouse=args.wheelhouse)
    except (RuntimeError, ImportError, OSError, subprocess.CalledProcessError) as exc:
        p.exit(1, f'Could not set up required CUDA Gated DeltaNet packages: {exc}\n')
    if args.check:
        print(f'CUDA packages ready: flash-linear-attention {FLA}, causal-conv1d {CAUSAL}. '
              'Run ./lai doctor to check the kernels on your GPU.', flush=True)


if __name__ == '__main__':
    main()
