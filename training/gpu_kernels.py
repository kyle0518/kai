"""Install the required CUDA Gated DeltaNet packages without replacing PyTorch."""
import argparse
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


FLA = '0.6.2'
CAUSAL = '1.7.0'
PACKAGES = {'flash-linear-attention': FLA, 'causal-conv1d': CAUSAL}
CAUSAL_BUILD_TOOLS = ('setuptools>=77.0.3', 'wheel', 'packaging', 'ninja')
RELEASES = 'https://github.com/Dao-AILab/causal-conv1d/releases/download'
RELEASE_API = 'https://api.github.com/repos/Dao-AILab/causal-conv1d/releases/tags'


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


def causal_build_tag(torch, torch_release):
    release = re.sub(r'[^a-z0-9]+', '.', torch_release.lower()).strip('.')
    cuda = torch.version.cuda.replace('.', '')
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    return f'cu{cuda}.torch{release}.abi{abi}'


def prebuilt_wheel(path, torch, torch_release):
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    from packaging.version import Version

    path = Path(path).absolute()
    if not path.is_file():
        raise ValueError(f'No prebuilt wheel found: {path}')
    name, release, _, tags = parse_wheel_filename(path.name)
    if name != 'causal-conv1d' or release.public != CAUSAL or tags.isdisjoint(sys_tags()):
        raise ValueError(f'{path.name} is not a causal-conv1d {CAUSAL} wheel for this Python and platform')
    expected = Version(f'{CAUSAL}+{causal_build_tag(torch, torch_release)}')
    official = upstream_wheel(torch, torch_release)
    if release != expected and (not official or path.name != official.rsplit('/', 1)[-1]):
        raise ValueError(f'{path.name} does not match PyTorch {torch_release}, CUDA {torch.version.cuda} '
                         'and the current C++ ABI. Use a wheel exported on a matching environment.')
    manifest = path.with_name(path.name + '.json')
    if manifest.is_file():
        info = json.loads(manifest.read_text(encoding='utf-8'))
        with path.open('rb') as wheel:
            digest = file_digest(wheel, 'sha256').hexdigest()
        if not isinstance(info, dict) or info.get('wheel') != path.name or info.get('sha256') != digest:
            raise ValueError(f'Wheel does not match the checksum in {manifest.name}')
    return path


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


def wheel_published(wheel):
    """True/False for a known release asset; None when the catalog is unavailable."""
    request = Request(f'{RELEASE_API}/v{CAUSAL}',
                      headers={'Accept': 'application/vnd.github+json', 'User-Agent': 'lai-cuda-setup'})
    try:
        with urlopen(request, timeout=5) as response:
            catalog = json.loads(response.read(512 * 1024 + 1))
    except (OSError, ValueError):
        return None
    if not isinstance(catalog, dict) or catalog.get('tag_name') != f'v{CAUSAL}':
        return None
    assets = catalog.get('assets')
    if not isinstance(assets, list):
        return None
    # Compare only asset names; use the fixed official release URL, not URLs from metadata.
    name = wheel.rsplit('/', 1)[-1]
    return any(isinstance(a, dict) and a.get('name') == name and a.get('state') == 'uploaded'
               for a in assets)


def check_compiler(torch_cuda):
    from torch.utils.cpp_extension import CUDA_HOME

    if not CUDA_HOME or not (nvcc := Path(CUDA_HOME) / 'bin/nvcc').is_file():
        raise RuntimeError(f'Building causal-conv1d from source requires a CUDA toolkit '
                           f'with nvcc matching PyTorch CUDA {torch_cuda}, or use --causal-wheel with a matching wheel.')
    release = subprocess.check_output([str(nvcc), '--version'], text=True)
    found = re.search(r'\brelease (\d+\.\d+)', release)
    if not found or found[1].split('.')[0] != torch_cuda.split('.')[0]:
        raise RuntimeError(f'CUDA compiler {nvcc} does not match PyTorch CUDA {torch_cuda}; '
                           'set CUDA_HOME to the matching toolkit before rerunning setup.')
    return found[1]


def causal_build_env():
    env = dict(os.environ, CAUSAL_CONV1D_FORCE_BUILD='TRUE', CAUSAL_CONV1D_SKIP_CUDA_BUILD='FALSE',
               CAUSAL_CONV1D_FORCE_CXX11_ABI='FALSE')
    env.setdefault('MAX_JOBS', '2')
    return env


def install(torch, *, uv=False, wheelhouse=None, causal_wheel=None):
    if not torch.version.cuda:
        raise RuntimeError('CUDA-enabled PyTorch is required before installing CUDA training packages')
    installed = version('torch')
    if causal_wheel is not None:
        if wheelhouse is not None:
            raise ValueError('Use --causal-wheel for one file or --wheelhouse for all offline dependencies, not both')
        causal_wheel = prebuilt_wheel(causal_wheel, torch, installed)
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
        # An explicit wheel is authoritative: never fetch another or start a source build here.
        native = [*command, *reinstall, '--no-deps']
        if causal_wheel is not None:
            print(f'Using prebuilt causal-conv1d wheel: {causal_wheel}', flush=True)
            subprocess.run([*native, str(causal_wheel)], check=True)
        elif not (installed_release('causal-conv1d') == CAUSAL and
                     subprocess.run([sys.executable, '-c', 'from causal_conv1d import causal_conv1d_fn'],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0):
            if wheelhouse is not None:
                subprocess.run([*native, *binary, f'causal-conv1d=={CAUSAL}'], check=True)
            else:
                wheel = upstream_wheel(torch, installed)
                status = wheel_published(wheel) if wheel else False
                if status is True:
                    download_env = dict(os.environ, PIP_RETRIES='0', PIP_DEFAULT_TIMEOUT='8',
                                        UV_HTTP_RETRIES='0', UV_HTTP_TIMEOUT='8')
                    build_causal = subprocess.run([*native, wheel], env=download_env).returncode != 0
                    reason = 'The published wheel could not be installed.'
                else:
                    build_causal = True
                    reason = ('Cannot verify the official wheel catalog.' if status is None else
                              f'No published wheel matches PyTorch {installed} on CUDA {torch.version.cuda}.')
                if build_causal:
                    print(f'causal-conv1d {CAUSAL}: {reason} Building from pinned source using local nvcc.',
                          flush=True)
                    print('To build on a compatible machine first, run this in a Lai checkout: '
                          'python -m training.build_causal_conv1d_wheel --output wheelhouse', flush=True)
                    check_compiler(torch.version.cuda)
                    subprocess.run([*command, *CAUSAL_BUILD_TOOLS], check=True)
                    subprocess.run([*native, *no_cache, '--no-build-isolation', f'causal-conv1d=={CAUSAL}'],
                                   env=causal_build_env(), check=True)
        subprocess.run([*command, *(binary if wheelhouse is not None else ()),
                        f'flash-linear-attention[cuda]=={FLA}'], check=True)
    subprocess.run([sys.executable, __file__, '--check', '--expect-torch', installed], check=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--uv', action='store_true', help='install into the active uv environment')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--wheelhouse', type=Path, help='install all dependencies from local wheels only')
    source.add_argument('--causal-wheel', type=Path, help='reuse a single compatible causal-conv1d wheel')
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

            install(torch, uv=args.uv, wheelhouse=args.wheelhouse, causal_wheel=args.causal_wheel)
    except (RuntimeError, ImportError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        p.exit(1, f'Could not set up required CUDA Gated DeltaNet packages: {exc}\n')
    if args.check:
        print(f'CUDA packages ready: flash-linear-attention {FLA}, causal-conv1d {CAUSAL}. '
              'Run ./lai doctor to check the kernels on your GPU.', flush=True)


if __name__ == '__main__':
    main()
