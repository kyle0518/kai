"""Precompile the pinned causal-conv1d source against the active CUDA PyTorch."""
import sys

UV_PREBUILD_HINT = (
    'For the standard KAI uv environment, run from the checkout:\n'
    '  bash training/setup-uv.sh --skip-kernels\n'
    '  .venv/bin/python -m training.build_causal_conv1d_wheel --output wheelhouse'
)

# Reject unsupported interpreters before importing the CUDA installer.
if sys.version_info[:2] < (3, 10):
    found = '.'.join(str(n) for n in sys.version_info[:3])
    message = (f'Python {found} ({sys.executable}) is too old: causal-conv1d export requires '
               f'Python 3.10 or newer. The standard KAI uv setup uses Python 3.12.\n{UV_PREBUILD_HINT}')
    if __name__ == '__main__':
        raise SystemExit(message)
    raise ImportError(message)

import argparse
from email.parser import BytesParser
from hashlib import sha256
from importlib.metadata import version
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

if __package__:
    from .stdlib_compat import file_digest
else:
    from stdlib_compat import file_digest

if __package__:
    from . import gpu_kernels, wheel_arch, setup_environment, cuda_toolchain
else:
    import gpu_kernels
    import wheel_arch
    import setup_environment
    import cuda_toolchain

SOURCE_NAME = f'causal_conv1d-{gpu_kernels.CAUSAL}'
SOURCE_URL = ('https://files.pythonhosted.org/packages/f4/d1/'
              'eba27735f31bd5527d39a3c7f693e6ded7b844cab275db719a15ad37b6cd/'
              + SOURCE_NAME + '.tar.gz')
SOURCE_SHA256 = '3202758494eaa7b597ce1c282dfa188889506bfcb92cad3c407d26736bfcd32b'


def extract_source(destination, archive=None):
    if archive is None:
        with urlopen(SOURCE_URL, timeout=30) as stream:
            data = stream.read(1024 * 1024)
    else:
        with archive.open('rb') as stream:
            data = stream.read(1024 * 1024)
    if sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError('Source archive does not match the pinned PyPI SHA-256')
    # PEP 706 extraction filters are backported to maintained 3.10 releases.
    # Never fall back to unfiltered tar extraction on unpatched interpreters.
    if not hasattr(tarfile, 'data_filter'):
        raise ValueError('Safe tar extraction is unavailable; update to a patched Python 3.10 or newer release.')
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as source:
        source.extractall(destination, filter='data')
    return destination / SOURCE_NAME


def wheel_metadata(wheel, expected):
    with ZipFile(wheel) as package:
        entries = package.namelist()
        metadata = [name for name in entries if name.endswith('.dist-info/METADATA')]
        if len(metadata) != 1 or not any(
                name.endswith('.so') and PurePosixPath(name).name.startswith('causal_conv1d_cuda')
                for name in entries):
            raise ValueError('The wheel does not contain a compiled causal_conv1d_cuda extension')
        headers = BytesParser().parsebytes(package.read(metadata[0]), headersonly=True)
        if headers.get('Name', '').replace('_', '-').lower() != 'causal-conv1d' or headers['Version'] != expected:
            raise ValueError('The wheel metadata does not match the expected package and ABI version')


def build(output, torch, *, archive=None, jobs=None):
    if not torch.version.cuda:
        raise ValueError(f'Activate the target CUDA-enabled PyTorch environment first.\n{UV_PREBUILD_HINT}')
    # In a setup-created image overlay, uv does not resolve inherited .pth
    # distributions. Use the active pip and preserve the entire native stack.
    image, profile = setup_environment.verify_image_overlay()
    installed = version('torch')
    if image is not None:
        actual = (torch.__version__, torch.version.cuda, int(torch._C._GLIBCXX_USE_CXX11_ABI),
                  str(Path(torch.__file__).resolve()), getattr(torch.version, 'git_version', None))
        expected_identity = tuple(image.get(k) for k in ('torch', 'cuda', 'abi', 'origin', 'git_version'))
        if actual != expected_identity or installed != image['torch']:
            raise ValueError('Active Python imported a different PyTorch than the protected image; '
                             'remove PYTHONPATH overrides and use the checkout .venv.')
    if not hasattr(tarfile, 'data_filter'):
        raise ValueError('Safe tar extraction is unavailable; update to a patched Python 3.10 or newer release.')
    compiler = gpu_kernels.check_compiler(torch.version.cuda)
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    build_tag = gpu_kernels.causal_build_tag(torch, installed)
    expected = f'{gpu_kernels.CAUSAL}+{build_tag}'
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix='.kai-wheel-build-') as tmp:
        tmp = Path(tmp)
        source = extract_source(tmp, archive)
        out = tmp / 'dist'
        out.mkdir()
        constraint = tmp / 'torch.txt'
        pins = (setup_environment.image_constraints(image, profile) if image is not None
                else {'torch': installed})
        constraint.write_text(''.join(f'{name}==={value}\n' for name, value in pins.items()), encoding='utf-8')
        uv = shutil.which('uv') if image is None else None
        if uv:
            installer = [uv, 'pip', 'install', '--python', sys.executable]
            builder = [uv, 'build', '--wheel', '--python', sys.executable, '--out-dir', str(out),
                       '--no-build-isolation', '--no-cache', str(source)]
        else:
            installer = [sys.executable, '-m', 'pip', 'install']
            builder = [sys.executable, '-m', 'pip', 'wheel', '--wheel-dir', str(out),
                       '--no-build-isolation', '--no-deps', '--no-cache-dir', str(source)]
        # An image install must never replace the source Torch/native ABI.
        options = {'env': setup_environment.clean_env()} if image is not None else {}
        no_deps = ['--no-deps'] if image is not None else []
        subprocess.run([*installer, '-c', str(constraint), *no_deps, *gpu_kernels.CAUSAL_BUILD_TOOLS], check=True, **options)
        if image is not None:
            setup_environment.same_image(image, setup_environment.inspect(sys.executable, require_gpu=False))
        env = gpu_kernels.causal_build_env(jobs=jobs)
        if image is not None:
            # Retain compiler flags but remove unsafe package/path overrides.
            for key in ('PYTHONPATH', 'PYTHONHOME', 'PIP_TARGET', 'PIP_PREFIX', 'PIP_USER', 'PIP_CONSTRAINT'):
                env.pop(key, None)
            env.update({k: v for k, v in setup_environment.clean_env().items() if k.startswith(('PIP_', 'PYTHON'))})
        env = cuda_toolchain.ninja_build_env(env, installer=installer)
        env['CAUSAL_CONV1D_LOCAL_VERSION'] = build_tag
        print(f'Building causal-conv1d {expected} with nvcc {compiler}. No training is launched.', flush=True)
        subprocess.run(builder, env=env, check=True)
        if image is not None:
            setup_environment.same_image(image, setup_environment.inspect(sys.executable, require_gpu=False))
        wheels = list(out.glob('*.whl'))
        if len(wheels) != 1:
            raise ValueError(f'Expected exactly one compiled wheel, got {len(wheels)}')
        wheel = wheels[0]
        wheel_metadata(wheel, expected)
        with wheel.open('rb') as stream:
            checksum = file_digest(stream, 'sha256').hexdigest()
        # Upstream v1.7.0 builds a toolkit-dependent multi-architecture
        # fatbin, not just the currently visible GPU. Record actual generic
        # cubins rather than guessing compatibility from Torch/CUDA ABI.
        arches = wheel_arch.cubin_arches(wheel)
        if arches is None:
            print('cuobjdump not found: exported wheel has unverified GPU architecture coverage; '
                  'the target setup must run its GPU convolution check.', flush=True)
        else:
            print(f'Exported generic CUDA cubins: SM {arches}', flush=True)
        metadata = dict(wheel=wheel.name, sha256=checksum, version=expected, torch=installed,
                        cuda_cubins=arches,
                        cuda=torch.version.cuda, nvcc=compiler, cxx11_abi=abi,
                        python=platform.python_version(), python_tag=sys.implementation.cache_tag,
                        machine=platform.machine(), source_sha256=SOURCE_SHA256)
        note = out / (wheel.name + '.json')
        note.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        destination = output / wheel.name
        os.link(wheel, destination)
        try:
            os.link(note, output / note.name)
        except OSError:
            destination.unlink()
            raise
    return destination


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, epilog=UV_PREBUILD_HINT,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', type=Path, default=Path('wheelhouse'), help='export directory (default: wheelhouse)')
    p.add_argument('--source-archive', type=Path, help='use a local copy of the exact pinned PyPI source archive')
    p.add_argument('--jobs', type=int, help='compiler jobs (default: auto from CPU quota/RAM; overrides MAX_JOBS)')
    args = p.parse_args(argv)
    if not sys.platform.startswith('linux'):
        p.error('causal-conv1d export requires Linux')
    if args.jobs is not None and args.jobs < 1:
        p.error('--jobs must be positive')
    try:
        import torch
    except (ImportError, OSError, RuntimeError) as exc:
        p.exit(1, f'Could not import the active Python environment’s PyTorch: {exc}\n{UV_PREBUILD_HINT}\n')
    try:
        wheel = build(args.output, torch, archive=args.source_archive, jobs=args.jobs)
    except FileExistsError as exc:
        p.exit(1, f'Export destination already exists; use another directory: {exc}\n')
    except (RuntimeError, ImportError, ValueError, OSError, tarfile.TarError, BadZipFile, subprocess.CalledProcessError) as exc:
        p.exit(1, f'Could not export causal-conv1d wheel: {exc}\n')
    print(f'Wheel: {wheel}\nBuild info: {wheel}.json')


if __name__ == '__main__':
    main()
