"""Select and prepare a pinned KAI environment from the actual CUDA/image stack."""
import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import site
import subprocess
import sys
import sysconfig

if __package__:
    from .dependency_profiles import PROFILES, profile_for_stack, profile_for_runtime
    from . import cuda_toolchain
else:
    from dependency_profiles import PROFILES, profile_for_stack, profile_for_runtime
    import cuda_toolchain

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / '.venv'
PYTHON = VENV / 'bin/python'
RECORD = VENV / 'kai-image.json'
BACKENDS = {'cu126': (12, 6), 'cu128': (12, 8), 'cu130': (13, 0)}
PRIMARY = PROFILES['primary']


def release(text):
    match = re.fullmatch(r'(\d+)\.(\d+)', text or '')
    if not match:
        raise ValueError(f'Invalid CUDA version: {text}')
    return tuple(map(int, match.groups()))


def driver_cuda():
    try:
        output = subprocess.run(['nvidia-smi'], check=True, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ, LC_ALL='C'), timeout=10).stdout
    except (OSError, subprocess.SubprocessError) as error:
        detail = getattr(error, 'stdout', None) or str(error)
        raise ValueError(f'Cannot see an NVIDIA GPU with nvidia-smi. Check GPU allocation and the driver. {detail}') from error
    match = re.search(r'CUDA\s+Version:\s*([0-9]+\.[0-9]+)', output)
    if not match:
        raise ValueError('nvidia-smi did not report a CUDA version. Check the NVIDIA driver.')
    version = release(match[1])
    if version < BACKENDS['cu126']:
        raise ValueError(f"nvidia-smi reports CUDA {match[1]}. KAI's pinned PyTorch needs a driver reporting CUDA 12.6 or newer.")
    return version


def toolkit_cuda():
    # Mirror the actual CUDA_HOME/PATH/default lookup used by cpp_extension.
    # An explicitly set but broken CUDA_HOME is not a different toolkit.
    root = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
    nvcc = Path(root) / 'bin/nvcc' if root else Path(shutil.which('nvcc') or '/usr/local/cuda/bin/nvcc')
    compiler, _ = cuda_toolchain.read_nvcc(nvcc)
    return compiler, str(nvcc)


def compatible_toolkit(backend, toolkit):
    return cuda_toolchain.compatible(BACKENDS[backend], toolkit)


def select_backend(driver, toolkit, profile, requested=None):
    available = [name for name in profile.cuda_backends if BACKENDS[name] <= driver]
    if requested:
        if requested not in profile.cuda_backends:
            raise ValueError(f'--cuda-backend {requested} is not supported by --profile {profile.name}. '
                             f'Choose one of {", ".join(profile.cuda_backends)}.')
        if requested not in available:
            raise ValueError(f'--cuda-backend {requested} is not supported by the driver CUDA {".".join(map(str, driver))}.')
        return requested
    if not available:
        raise ValueError(f'Driver CUDA {".".join(map(str, driver))} cannot support the '
                         f'{profile.name} profile ({", ".join(profile.cuda_backends)}).')
    # Actual nvcc, not the maximum driver API advertised by nvidia-smi,
    # determines the useful CUDA family for local native compilation.
    return next((name for name in available if compatible_toolkit(name, toolkit)), available[-1])


def requested_profile(args):
    explicit = PROFILES[args.profile] if args.profile != 'auto' else None
    if args.cuda_backend:
        backend_profile = next(p for p in PROFILES.values() if args.cuda_backend in p.cuda_backends)
        if explicit is not None and explicit != backend_profile:
            raise ValueError(f'--cuda-backend {args.cuda_backend} is not supported by --profile {explicit.name}.')
        return backend_profile
    return explicit


def probe(profile_name='auto', *, require_gpu=True):
    info = dict(python=sys.executable, prefix=sys.prefix, python_version=list(sys.version_info[:2]),
                sites=[], status='incompatible')
    supported = {v for profile in PROFILES.values() for v in profile.python_versions}
    if sys.implementation.name != 'cpython' or tuple(sys.version_info[:2]) not in supported:
        return dict(info, reason='KAI image reuse requires a supported CPython ABI (3.10, 3.11 or 3.12).')
    try:
        installed = metadata.version('torch')
    except metadata.PackageNotFoundError:
        return dict(info, status='missing', reason='PyTorch is not installed.')
    info['torch'] = installed
    profile = profile_for_stack(sys.version_info[:2], installed)
    if profile is None or (profile_name != 'auto' and profile.name != profile_name):
        wanted = PROFILES.get(profile_name)
        pins = wanted.torch if wanted else 'primary 2.12.0 or legacy 2.11.0'
        return dict(info, reason=f'PyTorch {installed} on this Python ABI is not the pinned {pins} stack.')
    info['profile'] = profile.name
    try:
        import torch
        cuda = torch.version.cuda
        backend = {'12.6': 'cu126', '12.8': 'cu128', '13.0': 'cu130', None: 'cpu'}.get(cuda)
        info.update(cuda=cuda, backend=backend, origin=str(Path(torch.__file__).resolve()),
                    abi=int(torch._C._GLIBCXX_USE_CXX11_ABI), git_version=getattr(torch.version, 'git_version', None))
        if backend not in ('cpu', *profile.cuda_backends) or getattr(torch.version, 'hip', None):
            return dict(info, reason=f'PyTorch CUDA build {cuda} is not one of the supported pinned builds.')
        if torch.__version__ != installed or installed not in (profile.torch, f'{profile.torch}+{backend}'):
            return dict(info, reason='Installed PyTorch metadata and binary build do not agree.')
        sites = [str(Path(p).resolve()) for p in site.getsitepackages() if Path(p).is_dir()]
        info['sites'] = list(dict.fromkeys(sites))
        if not any(Path(info['origin']).is_relative_to(p) for p in info['sites']):
            # For overlay validation the external torch must be discovered
            # through a known .pth path we created, not arbitrary PYTHONPATH.
            overlay = Path(sys.prefix) / 'kai-image.json'
            if not overlay.is_file():
                return dict(info, reason='PyTorch is not installed in a known Python site-packages directory.')
        if backend != 'cpu' and require_gpu:
            if not torch.cuda.is_available() or not torch.cuda.device_count():
                return dict(info, reason='Installed CUDA PyTorch cannot initialize a visible GPU.')
            # Validate the actual runtime and device kernel support, not just
            # an import or a driver banner. No model or training is started.
            for i in range(torch.cuda.device_count()):
                device = f'cuda:{i}'
                if (torch.ones(1, device=device) + 1).item() != 2:
                    raise RuntimeError(f'Unexpected CUDA arithmetic on {device}')
                torch.cuda.synchronize(i)
        # Preserve the native libraries supporting the selected Torch ABI.
        native = {}
        for package in metadata.distributions():
            name = (package.metadata.get('Name') or '').lower().replace('_', '-')
            if name.startswith('nvidia-') or name in ('triton', 'pytorch-triton'):
                # Distribution iteration follows interpreter search precedence.
                native.setdefault(name, package.version)
        info.update(status='ready', native=native)
        return info
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as error:
        return dict(info, reason=f'PyTorch runtime check failed: {error}')


def clean_env():
    env = dict(os.environ)
    # Never borrow an arbitrary user/site/PYTHONPATH package or redirect an
    # installer into the image; all writes must target the checkout venv.
    for key in ('PYTHONPATH', 'PYTHONHOME', 'PIP_TARGET', 'PIP_PREFIX', 'PIP_USER', 'PIP_CONSTRAINT'):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', PIP_REQUIRE_VIRTUALENV='1',
               PIP_CONFIG_FILE=os.devnull)
    return env


def inspect(python, profile_name='auto', *, require_gpu=True):
    try:
        flags = [] if require_gpu else ['--no-gpu-check']
        run = subprocess.run([str(python), __file__, '_probe', profile_name, *flags], check=True, text=True,
                             capture_output=True, env=clean_env())
        return json.loads(run.stdout.splitlines()[-1])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError) as error:
        return dict(status='incompatible', reason=f'Could not inspect Python {python}: {error}')


def argv(argv):
    parser = argparse.ArgumentParser(prog='bash training/setup-uv.sh', description=__doc__)
    parser.add_argument('--profile', choices=('auto', *PROFILES), default='auto',
                        help='auto reuses a compatible image, otherwise primary; legacy pins Transformers 5.20.2')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--cpu', action='store_true', help='install only the isolated CPU environment')
    mode.add_argument('--cuda-backend', choices=BACKENDS, help='explicitly choose the pinned CUDA wheel rather than detecting nvcc')
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument('--reuse-image', action='store_true', help='require reuse of a compatible installed image without falling back')
    reuse.add_argument('--no-reuse-image', action='store_true', help='use the isolated environment for the selected profile, not image packages')
    parser.add_argument('--image-python', help='interpreter to inspect (default active python/python3; useful from JupyterLab)')
    kernels = parser.add_mutually_exclusive_group()
    kernels.add_argument('--skip-kernels', action='store_true',
                         help='prepare pinned CUDA PyTorch only, then run .venv/bin/python -m training.build_causal_conv1d_wheel --output wheelhouse')
    kernels.add_argument('--causal-wheel', type=Path, help='reuse this wheel; install other packages normally')
    flash = parser.add_mutually_exclusive_group()
    flash.add_argument('--flash-wheel', type=Path, help='install this exact KAI FA2/FA3 wheel and manifest; no fallback')
    flash.add_argument('--flash-wheelhouse', type=Path,
                        help='look for/export FlashAttention 2/3 wheels here; other packages use normal install')
    args = parser.parse_args(argv)
    try:
        requested_profile(args)
    except ValueError as error:
        parser.error(str(error))
    if args.cpu and (args.skip_kernels or args.causal_wheel or args.flash_wheelhouse or args.flash_wheel or args.reuse_image or args.image_python):
        parser.error('--cpu is not compatible with --skip-kernels, --causal-wheel, --flash-wheel, --flash-wheelhouse, --reuse-image or --image-python')
    if args.no_reuse_image and args.image_python:
        parser.error('--image-python cannot be combined with --no-reuse-image')
    if args.causal_wheel:
        args.causal_wheel = args.causal_wheel.absolute()
        if not args.causal_wheel.is_file():
            parser.error(f'No file at --causal-wheel path: {args.causal_wheel}')
    if args.flash_wheel:
        args.flash_wheel = args.flash_wheel.absolute()
        if args.skip_kernels:
            parser.error('--flash-wheel cannot be combined with --skip-kernels')
        if not args.flash_wheel.is_file() or not args.flash_wheel.with_name(args.flash_wheel.name+'.json').is_file():
            parser.error('--flash-wheel requires a wheel and its matching .whl.json manifest')
    if args.flash_wheelhouse:
        args.flash_wheelhouse = args.flash_wheelhouse.absolute()
        if args.skip_kernels:
            parser.error('--flash-wheelhouse cannot be combined with --skip-kernels')
        if args.flash_wheelhouse.exists() and not args.flash_wheelhouse.is_dir():
            parser.error('--flash-wheelhouse must be a directory')
    if not shutil.which('uv'):
        parser.error('uv was not found. Install it first using the README.')
    return args


def run(command, *, extra_env=None, **kwargs):
    subprocess.run([str(v) for v in command], cwd=ROOT, check=True,
                   env={**clean_env(), **(extra_env or {})}, **kwargs)


def validate_prefix():
    if (VENV.is_symlink() or not PYTHON.is_file() or not (VENV/'bin/activate').is_file()
            or not (VENV/'pyvenv.cfg').is_file()):
        raise ValueError('Existing .venv is not a working checkout-local environment. Move it aside and rerun setup.')
    proc = subprocess.run([str(PYTHON), '-c',
                           'from pathlib import Path; import sys; sys.exit(not Path(sys.prefix).samefile(".venv"))'],
                          cwd=ROOT, env=clean_env())
    if proc.returncode:
        raise ValueError('Existing .venv is not a working checkout-local environment. Move it aside and rerun setup.')


def overlay(source, profile):
    # Do not symlink or modify the image's environment. A new local venv
    # takes missing packages first, and then imports the preinstalled
    # distributions from the source's known site directories via plain paths.
    run(['uv', 'venv', '--python', source['python'], '.venv'])
    validate_prefix()
    # Reuse CPython's bundled pip bootstrap first (works without network).
    # Some distro/conda interpreters omit ensurepip; only the small pip
    # package itself may be downloaded into this checkout if necessary.
    seeded = subprocess.run([str(PYTHON), '-m', 'ensurepip', '--upgrade'],
                            cwd=ROOT, env=clean_env(), check=False)
    if seeded.returncode:
        run(['uv', 'pip', 'install', '--python', '.venv/bin/python', 'pip'])
    paths = subprocess.check_output([str(PYTHON), '-c',
                        'import sysconfig; print(sysconfig.get_path("purelib"))'],
                        text=True, env=clean_env()).strip()
    local = Path(paths)
    if not local.is_relative_to(VENV):
        raise ValueError('Refusing to write image overlay outside .venv.')
    sites = source['sites']
    if not sites or any(not Path(p).is_absolute() or '\n' in p or '\r' in p for p in sites):
        raise ValueError('Invalid source image site-packages locations.')
    RECORD.write_text(json.dumps(source, indent=2)+'\n')
    (local/'kai-image.pth').write_text('\n'.join(sites)+'\n', encoding='utf-8')
    current = inspect(PYTHON, profile.name)
    same_image(source, current)
    return current


def same_image(source, current):
    if not isinstance(source, dict) or not isinstance(source.get('native'), dict):
        raise ValueError('Invalid image-backed .venv record. Move .venv aside and rerun setup.')
    if (current['status'] != 'ready'
            or any(current.get(k) != source.get(k) for k in ('torch', 'cuda', 'abi', 'origin', 'git_version'))
            or (source.get('profile') is not None and current.get('profile') != source['profile'])
            or any(current.get('native', {}).get(k) != value for k, value in source.get('native', {}).items())):
        raise ValueError('The image-backed .venv no longer imports the exact original PyTorch/CUDA/ABI. '
                         'Move .venv aside and rerun setup. No replacement PyTorch was requested. '
                         + current.get('reason', ''))


def validate_installed(current, profile, requested, driver, cpu, *, standard=False):
    if current['status'] != 'ready':
        raise ValueError('Existing .venv is incompatible: ' + current.get('reason', '') +
                         ' Move it aside and rerun setup; existing packages were not replaced.')
    if current.get('profile') != profile.name:
        raise ValueError(f'Existing .venv uses profile {current.get("profile")}, not {profile.name}. Move it aside; setup will not replace it.')
    backend = current['backend']
    if (cpu and backend != 'cpu' or not cpu and (
            backend not in profile.cuda_backends or BACKENDS[backend] > driver or requested and backend != requested)):
        raise ValueError(f'Existing .venv uses PyTorch {current["torch"]} ({backend}), not the requested CUDA/CPU environment. '
                         'Move it aside; setup will not change this installed PyTorch.')
    if standard and (tuple(current['python_version']) != tuple(map(int, profile.venv_python.split('.')))
                     or current['torch'] != f'{profile.torch}+{backend}'
                     or not Path(current['origin']).is_relative_to(VENV)):
        raise ValueError(f'Isolated {profile.name} setup requires Python {profile.venv_python} '
                         'and the official exact local wheel build. Move .venv aside.')
    return backend



def image_candidates(explicit):
    if explicit:
        return [explicit]
    # Prefer the active shell environment, then its PATH interpreters.
    # Keep their distinct venv paths (do not resolve symlinks to base Python).
    options = [Path(os.environ[key])/'bin/python' for key in ('VIRTUAL_ENV', 'CONDA_PREFIX')
               if os.environ.get(key)]
    options.extend(value for value in (shutil.which('python'), shutil.which('python3')) if value)
    return list(dict.fromkeys(str(Path(value).absolute()) for value in options if Path(value).is_file()))


def image_match(args, wanted, driver, toolkit):
    reasons = []
    for interpreter in image_candidates(args.image_python):
        current = inspect(interpreter, wanted.name if wanted else 'auto')
        profile = PROFILES.get(current.get('profile'))
        candidate = current.get('backend')
        okay = (current['status'] == 'ready' and profile is not None and candidate in profile.cuda_backends
                and BACKENDS[candidate] <= driver and (args.cuda_backend is None or candidate == args.cuda_backend))
        if okay:
            backend = select_backend(driver, toolkit, profile, args.cuda_backend)
            # --skip-kernels is also the prebuild path; do not pick a
            # conflicting image when a matching compiler family is available.
            if (not args.reuse_image and not args.cuda_backend and not args.causal_wheel
                    and compatible_toolkit(backend, toolkit) and candidate != backend):
                okay = False
                current['reason'] = f'Image uses {candidate}, but the installed toolkit matches {backend}.'
        if okay:
            return current, profile, None
        reasons.append(f'{interpreter}: ' + current.get('reason',
                      f'Image build {candidate} does not match the requested profile, CUDA backend or driver.'))
    return None, None, '; '.join(reasons) or 'No active Python interpreter was found.'


def image_constraints(source, profile):
    return {'torch': source['torch'], **source.get('native', {}), **profile.package_pins()}


def verify_image_overlay():
    # Only the setup-created overlay uses inherited image packages. Validate
    # identity in a fresh interpreter without requiring a visible GPU to compile.
    record = Path(sys.prefix)/'kai-image.json'
    if not record.is_file():
        if (Path(sysconfig.get_path('purelib'))/'kai-image.pth').is_file():
            raise ValueError('Image overlay record is missing; move .venv aside and rerun setup.')
        return None, None
    if record != RECORD:
        raise ValueError('Image-backed setup/build must use this checkout’s .venv/bin/python.')
    validate_prefix()
    source = json.loads(record.read_text())
    current = inspect(sys.executable, require_gpu=False)
    same_image(source, current)
    profile = PROFILES[current['profile']]
    return source, profile


def install_training_dependencies(profile, source, backend):
    """Install pinned requirements into the local environment, preserving image Torch."""
    if source is None:
        constraint = None
        print(f'Installing/checking pinned PyTorch {profile.torch} ({backend}) in .venv', flush=True)
        run(['uv', 'pip', 'install', '--python', '.venv/bin/python', f'--torch-backend={backend}',
             '-r', profile.root_requirements.relative_to(ROOT), f'torch=={profile.torch}+{backend}'])
    else:
        # uv deliberately does not resolve plain .pth-inherited distributions.
        # pip sees the image packages and installs only missing pinned
        # dependencies in the local venv, with original Torch constrained.
        print('Checking pinned training dependencies in the image-backed overlay (no Torch download).', flush=True)
        constraint = VENV/'kai-image-constraints.txt'
        constraints = image_constraints(source, profile)
        constraint.write_text(''.join(f'{name}==={value}\n' for name, value in constraints.items()))
        run([PYTHON, '-m', 'pip', 'install', '--disable-pip-version-check', '-c', constraint,
             '-r', profile.requirements])
        same_image(source, inspect(PYTHON, profile.name))
    return constraint


def prepare(args):
    wanted = requested_profile(args)
    profile = wanted
    driver = None if args.cpu else driver_cuda()
    toolkit, nvcc = (None, None) if args.cpu else toolkit_cuda()
    if not args.cpu:
        print(f'Driver CUDA: {".".join(map(str, driver))}; toolkit nvcc: '
              f'{(".".join(map(str, toolkit)) if toolkit else "not found/unknown")} ({nvcc})', flush=True)
    source = None
    backend = None
    if VENV.exists() or VENV.is_symlink():
        validate_prefix()
        if RECORD.is_file():
            if args.no_reuse_image or args.cpu:
                raise ValueError('Existing .venv is image-backed. Move it aside to use an isolated installation.')
            source = json.loads(RECORD.read_text())
        if args.reuse_image and source is None:
            raise ValueError('Existing .venv is isolated, not image-backed. Move it aside to reuse an image.')
        # Inspect an existing environment before choosing any installation
        # profile. Auto preserves it, and explicit changes fail closed.
        current = inspect(PYTHON)
        if current['status'] == 'ready':
            profile = PROFILES[current['profile']]
            if wanted is not None and profile != wanted:
                raise ValueError(f'Existing .venv uses profile {profile.name}, not {wanted.name}. '
                                 'Move it aside; setup will not replace the installed PyTorch.')
            if source is not None:
                same_image(source, current)
            backend = validate_installed(current, profile, args.cuda_backend, driver, args.cpu,
                                         standard=source is None)
            print(f'Reusing checkout PyTorch {current["torch"]} ({backend}).', flush=True)
        elif current['status'] != 'missing' or source is not None:
            raise ValueError('Existing .venv is incompatible: ' + current.get('reason', '') +
                             ' Move it aside and rerun setup; existing packages were not replaced.')
        elif args.reuse_image:
            raise ValueError('Existing .venv has no PyTorch. Move it aside to create an image-backed environment.')
        else:
            # An interrupted isolated setup has no Torch to identify it,
            # so use the exact ABI of its created interpreter.
            py = tuple(current.get('python_version', ()))
            profile = wanted or next((p for p in PROFILES.values()
                                      if py == tuple(map(int, p.venv_python.split('.')))), None)
            if profile is None or py != tuple(map(int, profile.venv_python.split('.'))):
                raise ValueError('Existing empty .venv has the wrong Python ABI for the selected profile. '
                                 'Move it aside and rerun setup.')
            print('Existing .venv has no Torch; continuing its isolated installation. '
                  'Move it aside first if you want to reuse the image.', flush=True)
    elif not args.cpu and not args.no_reuse_image:
        source, profile, why = image_match(args, wanted, driver, toolkit)
        if source is not None:
            backend = source['backend']
            print(f'Reusing image PyTorch {source["torch"]} from {source["python"]}; creating a local overlay.', flush=True)
            overlay(source, profile)
        else:
            if args.reuse_image:
                raise ValueError(f'Image reuse unavailable: {why} Use an isolated setup instead.')
            print(f'Image reuse unavailable: {why} Using the standard checkout-local environment; image Python is unchanged.', flush=True)
    profile = profile or wanted or PRIMARY
    if backend is None:
        backend = 'cpu' if args.cpu else select_backend(driver, toolkit, profile, args.cuda_backend)
    python_version = '.'.join(map(str, source['python_version'])) if source else profile.venv_python
    print(f'KAI profile: {profile.name} | PyTorch {profile.torch} | '
          f'Transformers {profile.transformers} | Python {python_version}', flush=True)
    if not VENV.exists():
        run(['uv', 'venv', '--python', profile.venv_python, '.venv'])
        validate_prefix()
    if not args.cpu and not compatible_toolkit(backend, toolkit):
        print(f'Warning: CUDA {BACKENDS[backend][0]}.{BACKENDS[backend][1]} PyTorch can use the driver/runtime, '
              'but the active nvcc is missing or does not match its toolkit. '
              'Native source builds may need a matching toolkit; use --skip-kernels or a compatible --causal-wheel. '
              'Run ./kai doctor --toolchain for build prerequisites.', flush=True)
    constraint = install_training_dependencies(profile, source, backend)
    current = inspect(PYTHON, profile.name)
    validate_installed(current, profile, None if args.cpu else backend, driver, args.cpu,
                       standard=source is None)
    run([PYTHON, __file__, '_verify-training', profile.name])
    if args.skip_kernels:
        print('CUDA base environment ready; GPU kernel setup was skipped. Native build readiness is not certified.\n'
              'Diagnose: ./kai doctor --toolchain\n'
              'Build the wheel: .venv/bin/python -m training.build_causal_conv1d_wheel --output wheelhouse\n'
              'Finish setup: bash training/setup-uv.sh --causal-wheel PATH_TO_WHEEL', flush=True)
    elif not args.cpu:
        flags = ['--uv'] if source is None else []
        if args.causal_wheel:
            flags += ['--causal-wheel', str(args.causal_wheel)]
        if args.flash_wheel:
            flags += ['--flash-wheel', str(args.flash_wheel)]
        if args.flash_wheelhouse:
            flags += ['--flash-wheelhouse', str(args.flash_wheelhouse)]
        run([PYTHON, '-m', 'training.gpu_kernels', *flags],
            extra_env={'PIP_CONSTRAINT': str(constraint)} if source else None)
        if source is not None:
            same_image(source, inspect(PYTHON, profile.name))
    print('Next in this terminal: source .venv/bin/activate', flush=True)


def verify_training(profile_name=None):
    # The shell wrapper executes a file inside training/. Avoid shadowing
    # third-party packages (notably Transformers' external "kernels") with
    # identically named KAI modules in that directory.
    if Path(sys.path[0]).absolute() == ROOT/'training':
        sys.path[0] = str(ROOT)
    profile = profile_for_runtime()
    if profile_name is not None and profile.name != profile_name:
        raise ValueError(f'Installed {profile.name} stack does not match requested {profile_name}.')
    for name, expected in profile.package_pins().items():
        if metadata.version(name) != expected:
            raise ValueError(f'{name} does not match pinned {profile.name} version {expected}.')
    from transformers import Qwen3_5ForCausalLM
    from torch.optim import Adafactor, Muon
    import accelerate
    import safetensors
    import tokenizers
    print('Pinned training dependencies and Qwen/optimizer APIs verified.', flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['_probe'] and (len(sys.argv) == 3 or sys.argv[3:] == ['--no-gpu-check']):
        print(json.dumps(probe(sys.argv[2], require_gpu=len(sys.argv) == 3)))
    elif len(sys.argv) in (2, 3) and sys.argv[1] == '_verify-training':
        verify_training(sys.argv[2] if len(sys.argv) == 3 else None)
    else:
        try:
            prepare(argv(sys.argv[1:]))
        except (ValueError, OSError, subprocess.CalledProcessError) as error:
            sys.exit(str(error))
