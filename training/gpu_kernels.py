"""Install KAI CUDA training kernels without replacing the active PyTorch."""
import argparse
from email.parser import BytesParser
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import re
from shlex import quote
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


FLA = '0.6.2'
CAUSAL = '1.7.0'
LIGER = '0.8.7'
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


def check_causal_installed():
    present = installed_release('causal-conv1d')
    if present != CAUSAL:
        raise RuntimeError(f'causal-conv1d=={CAUSAL} required by CUDA setup ({present})')
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update

    if not all(map(callable, (causal_conv1d_fn, causal_conv1d_update))):
        raise RuntimeError('causal-conv1d did not expose its expected convolution entry points')


def check_fla_installed():
    for name in ('flash-linear-attention', 'fla-core'):
        present = installed_release(name)
        if present != FLA:
            raise RuntimeError(f'{name}=={FLA} required by CUDA setup ({present})')
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

    if not all(map(callable, (chunk_gated_delta_rule, fused_recurrent_gated_delta_rule))):
        raise RuntimeError('FLA did not expose its expected Gated DeltaNet entry points')


def check_installed():
    if missing := missing_packages():
        raise RuntimeError('Required CUDA packages missing or incompatible: ' + ', '.join(missing))
    # Keep the public combined Doctor check while allowing setup to verify
    # each independent package after a partial installation.
    check_causal_installed()
    check_fla_installed()


def check_liger_installed():
    """Require the default CUDA setup's Liger pin and the APIs KAI actually uses.

    This is an installation/import check, not a GPU kernel execution or a
    requirement to select Liger in training. Native GDN preflight remains independent.
    """
    present = installed_release('liger-kernel')
    if present != LIGER:
        raise RuntimeError(f'liger-kernel=={LIGER} required by CUDA setup ({present})')
    from liger_kernel.ops import LigerRMSNormFunction, LigerSiLUMulFunction
    from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

    if not all(map(callable, (getattr(LigerRMSNormFunction, 'apply', None),
                              getattr(LigerSiLUMulFunction, 'apply', None),
                              LigerFusedLinearCrossEntropyLoss))):
        raise RuntimeError('Liger Kernel did not expose its expected training entry points')


def causal_build_tag(torch, torch_release):
    release = re.sub(r'[^a-z0-9]+', '.', torch_release.lower()).strip('.')
    cuda = torch.version.cuda.replace('.', '')
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    return f'cu{cuda}.torch{release}.abi{abi}'


def wheel_headers(archive, path):
    entries = [entry for entry in archive.infolist() if entry.filename == path]
    if len(entries) != 1 or entries[0].file_size > 1024 * 1024:
        raise ValueError(f'Expected one small {path} entry')
    return BytesParser().parsebytes(archive.read(entries[0]), headersonly=True)


def wheel_identity(wheel):
    """Read identity and the native compatibility tags without extracting the wheel."""
    from packaging.tags import parse_tag
    from packaging.utils import canonicalize_name
    from packaging.version import Version

    with ZipFile(wheel) as archive:
        entries = archive.namelist()
        metadata = [entry for entry in entries if re.fullmatch(r'[^/]+\.dist-info/METADATA', entry)]
        if len(metadata) != 1:
            raise ValueError('Expected one .dist-info/METADATA entry')
        dist_info = metadata[0].split('/', 1)[0]
        identity = wheel_headers(archive, metadata[0])
        name = canonicalize_name(identity.get('Name', ''))
        release = Version(identity.get('Version', ''))
        if name != 'causal-conv1d' or release.public != CAUSAL:
            raise ValueError(f'Expected causal-conv1d {CAUSAL} in METADATA, got {name} {release}')
        if dist_info != f'causal_conv1d-{release}.dist-info':
            raise ValueError('The .dist-info directory disagrees with METADATA')
        if not any(re.fullmatch(r'causal_conv1d_cuda(?:\.[^/]+)?\.so', entry) for entry in entries):
            raise ValueError('The wheel has no compiled causal_conv1d_cuda extension')
        header = wheel_headers(archive, dist_info + '/WHEEL')
        if header.get('Root-Is-Purelib', '').lower() != 'false':
            raise ValueError('Expected a native wheel (Root-Is-Purelib: false)')
        fields = header.get_all('Tag', [])
        if not fields or not all(re.fullmatch(r'[a-z0-9_]+-[a-z0-9_]+-[a-z0-9_]+', tag) for tag in fields):
            raise ValueError('Missing or invalid Python, ABI and platform tags in WHEEL')
        tags = frozenset(tag for field in fields for tag in parse_tag(field))
        if any(tag.platform == 'any' or tag.abi == 'none' for tag in tags):
            raise ValueError('The CUDA extension needs a platform-specific Python ABI tag')
        build = header.get('Build', '')
        if build and not re.fullmatch(r'[0-9][a-zA-Z0-9_]*', build):
            raise ValueError('Invalid wheel build number')
        return release, build, tags


def check_wheel_checksum(wheel, manifest):
    if not manifest.is_file():
        return
    try:
        info = json.loads(manifest.read_text(encoding='utf-8'))
    except ValueError as error:
        raise ValueError(f'Invalid checksum sidecar {manifest.name}') from error
    with wheel.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    # The wheel and sidecar may have been renamed; the digest associates them.
    if not isinstance(info, dict) or info.get('sha256') != digest:
        raise ValueError(f'Wheel does not match the checksum in {manifest.name}')


def prebuilt_wheel(path, torch, torch_release, staging):
    """Validate an explicit wheel and stage its unchanged bytes under a pip/uv filename."""
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    from packaging.version import Version

    path = Path(path).absolute()
    if not path.is_file():
        raise ValueError(f'No prebuilt wheel found: {path}')
    staged = staging / 'explicit-wheel.whl'
    copyfile(path, staged)
    supplied_manifest = path.with_name(path.name + '.json')
    check_wheel_checksum(staged, supplied_manifest)
    try:
        release, build, tags = wheel_identity(staged)
    except (BadZipFile, ValueError) as error:
        raise ValueError(f'{path.name}: invalid causal-conv1d wheel: {error}') from error
    if tags.isdisjoint(sys_tags()):
        raise ValueError(f'{path.name} is not a causal-conv1d {CAUSAL} wheel for this Python and platform')

    expected = Version(f'{CAUSAL}+{causal_build_tag(torch, torch_release)}')
    if release == expected:
        tag_string = '-'.join('.'.join(sorted({getattr(tag, part) for tag in tags}))
                              for part in ('interpreter', 'abi', 'platform'))
        build_string = f'-{build}' if build else ''
        filename = f'causal_conv1d-{release}{build_string}-{tag_string}.whl'
        if parse_wheel_filename(filename)[3] != tags:
            raise ValueError(f'{path.name}: wheel tags cannot be represented by a single filename')
    else:
        # Upstream v1.7.0 adds its CUDA/PyTorch/C++ ABI descriptor only to
        # the release asset name. Do not infer those details for a generic
        # 1.7.0 wheel that does not declare them in its metadata.
        official = upstream_wheel(torch, torch_release)
        filename = official.rsplit('/', 1)[-1] if official else ''
        if (release != Version(CAUSAL) or path.name != filename
                or parse_wheel_filename(filename)[3] != tags):
            raise ValueError(f'{path.name} does not match PyTorch {torch_release}, CUDA {torch.version.cuda} '
                             'and the current C++ ABI. Use a wheel exported on a matching environment, '
                             'or keep the original compatible upstream release filename.')

    canonical_manifest = path.with_name(filename + '.json')
    if canonical_manifest != supplied_manifest:
        check_wheel_checksum(staged, canonical_manifest)
    return staged.rename(staging / filename)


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
                      headers={'Accept': 'application/vnd.github+json', 'User-Agent': 'kai-cuda-setup'})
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

    # The NVIDIA driver may advertise CUDA 13 even when the host has no
    # toolkit or only a CUDA 12 nvcc. Check the toolkit picked by PyTorch.
    probe = ('import torch; from torch.utils.cpp_extension import CUDA_HOME; '
             'print("PyTorch CUDA:", torch.version.cuda); print("CUDA_HOME:", CUDA_HOME)')
    hint = (f'\nCUDA_HOME: {CUDA_HOME or "not found"}. '
            "nvidia-smi reports driver CUDA compatibility, not the installed CUDA toolkit or nvcc.\n"
            'Check the target environment and compiler:\n'
            '  nvidia-smi\n  command -v nvcc && nvcc --version\n'
            f'  {quote(sys.executable)} -c {quote(probe)}\n'
            f'Install a matching CUDA {torch_cuda} toolkit and C++ compiler, set CUDA_HOME to its actual '
            'installation directory, or use --causal-wheel with a matching prebuilt wheel.')
    if not CUDA_HOME or not (nvcc := Path(CUDA_HOME) / 'bin/nvcc').is_file():
        raise RuntimeError(f'Building causal-conv1d from source requires a CUDA toolkit '
                           f'with nvcc matching PyTorch CUDA {torch_cuda}.' + hint)
    try:
        release = subprocess.check_output([str(nvcc), '--version'], text=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f'Could not run CUDA compiler {nvcc} --version: {error}.' + hint) from error
    found = re.search(r'\brelease (\d+\.\d+)', release)
    if not found or found[1].split('.')[0] != torch_cuda.split('.')[0]:
        actual = found[1] if found else 'unknown version'
        raise RuntimeError(f'CUDA compiler {nvcc} ({actual}) does not match PyTorch CUDA {torch_cuda}.' + hint)
    return found[1]


def causal_build_env():
    env = dict(os.environ, CAUSAL_CONV1D_FORCE_BUILD='TRUE', CAUSAL_CONV1D_SKIP_CUDA_BUILD='FALSE',
               CAUSAL_CONV1D_FORCE_CXX11_ABI='FALSE')
    env.setdefault('MAX_JOBS', '2')
    return env


INSTALL_ERRORS = (RuntimeError, ImportError, ValueError, OSError, subprocess.CalledProcessError, BadZipFile)


def _install_causal(torch, installed, command, *, tmp, wheelhouse, causal_wheel, binary, reinstall, no_cache):
    # An explicit wheel is authoritative: never fetch another or start a source build here.
    native = [*command, *reinstall, '--no-deps']
    if causal_wheel is not None:
        staged = prebuilt_wheel(causal_wheel, torch, installed, tmp)
        print(f'Using prebuilt causal-conv1d wheel: {causal_wheel}', flush=True)
        subprocess.run([*native, str(staged)], check=True)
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
                print('To prebuild without automatic kernel installation, use '
                      'bash training/setup-uv.sh --skip-kernels, then '
                      '.venv/bin/python -m training.build_causal_conv1d_wheel --output wheelhouse '
                      'in the matching KAI uv environment. Finish with --causal-wheel PATH. '
                      'For a separate CUDA environment, use its active Python.', flush=True)
                check_compiler(torch.version.cuda)
                subprocess.run([*command, *CAUSAL_BUILD_TOOLS], check=True)
                subprocess.run([*native, *no_cache, '--no-build-isolation', f'causal-conv1d=={CAUSAL}'],
                               env=causal_build_env(), check=True)


def _protected_constraints(path, outcomes):
    """Constrain dependency resolution, not the list of packages to install.

    FLA 0.6.2's CUDA extra requires fla-core[cuda], Torch and Triton.
    Its causal-conv1d dependency belongs to the separately named conv1d
    extra, so [cuda] and plain Liger can install even if causal failed.
    Forbid any implicit causal reinstall after an unsuccessful explicit
    wheel/source attempt, and preserve the actual ABI-tagged wheel otherwise.
    """
    pins = [f'flash-linear-attention=={FLA}', f'fla-core=={FLA}', f'liger-kernel=={LIGER}']
    if outcomes['causal-conv1d'][0] == 'INSTALLED':
        try:
            actual = version('causal-conv1d')
            if actual.split('+', 1)[0] != CAUSAL:
                raise RuntimeError(f'Expected causal-conv1d {CAUSAL}, got {actual}')
            pins.append(f'causal-conv1d==={actual}')
        except INSTALL_ERRORS as error:
            outcomes['causal-conv1d'] = ('FAILED', str(error))
            pins.append('causal-conv1d<0')
    else:
        pins.append('causal-conv1d<0')
    for name in ('triton', 'pytorch-triton'):
        try:
            pins.append(f'{name}==={version(name)}')
        except PackageNotFoundError:
            pass
    path.write_text('\n'.join(pins) + '\n', encoding='utf-8')


def install(torch, *, uv=False, wheelhouse=None, causal_wheel=None):
    if not torch.version.cuda:
        raise RuntimeError('CUDA-enabled PyTorch is required before installing CUDA training packages')
    installed = version('torch')
    if causal_wheel is not None and wheelhouse is not None:
        raise ValueError('Use --causal-wheel for one file or --wheelhouse for all offline dependencies, not both')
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
    outcomes = {}

    def same_torch():
        try:
            return version('torch') == installed
        except PackageNotFoundError:
            return False

    def attempt(name, operation):
        # All three native packages depend on the original PyTorch. Ordinary
        # package/compilation failures must not abort independent operations,
        # but an unexpected change of this shared ABI must stop its dependents.
        if not same_torch():
            outcomes[name] = ('SKIPPED', 'the original pinned PyTorch is missing or changed')
        else:
            try:
                operation()
            except INSTALL_ERRORS as error:
                outcomes[name] = ('FAILED', str(error))
            else:
                outcomes[name] = ('INSTALLED', 'awaiting import verification')
        status, detail = outcomes[name]
        print(f'CUDA setup | {name} | {status}: {detail}', flush=True)

    with TemporaryDirectory(prefix='kai-cuda-packages-') as folder:
        tmp = Path(folder)
        constraint = tmp / 'torch.txt'
        constraint.write_text(f'torch==={installed}\n', encoding='utf-8')
        command.extend(['-c', str(constraint)])
        attempt('causal-conv1d', lambda: _install_causal(
            torch, installed, command, tmp=tmp, wheelhouse=wheelhouse, causal_wheel=causal_wheel,
            binary=binary, reinstall=reinstall, no_cache=no_cache))

        protected = tmp / 'required.txt'
        _protected_constraints(protected, outcomes)
        rest = [*command, '-c', str(protected), '-c', str(Path(__file__).with_name('requirements-sft.txt'))]
        package_command = [*rest, *(binary if wheelhouse is not None else ())]
        # The [cuda] FLA extra does not include the separate [conv1d] extra.
        # A failed causal build therefore never prevents installing FLA or
        # the plain Triton Liger package; neither can resolve a replacement
        # causal-conv1d wheel through the guarded dependency commands.
        attempt('flash-linear-attention', lambda: subprocess.run(
            [*package_command, f'flash-linear-attention[cuda]=={FLA}'], check=True))
        attempt('liger-kernel', lambda: subprocess.run(
            [*package_command, f'liger-kernel=={LIGER}'], check=True))

        # Optional attention backends also need the original PyTorch, not
        # a working GDN extension. Preserve already installed exact pins.
        if same_torch():
            try:
                if __package__:
                    from . import flash_setup
                else:
                    import flash_setup
                optional_constraint = tmp / 'optional.txt'
                pins = []
                for package in ('flash-linear-attention', 'fla-core', 'liger-kernel', 'triton', 'pytorch-triton'):
                    try:
                        pins.append(f'{package}==={version(package)}')
                    except PackageNotFoundError:
                        continue
                optional_constraint.write_text('\n'.join(pins) + '\n', encoding='utf-8')
                flash_setup.install_optional(torch, installed, [*rest, '-c', str(optional_constraint)],
                                             wheelhouse=wheelhouse, check_compiler=check_compiler)
            except INSTALL_ERRORS as error:
                print(f'FlashAttention | FAILED: {error}; keep SDPA.', flush=True)
        else:
            print('FlashAttention | SKIPPED: the original pinned PyTorch is missing or changed.', flush=True)

    # Use fresh interpreters after installation so cached imports cannot mask
    # an ABI/API failure. A failed install remains failed, even if an older
    # copy happens to import. Independently installed packages still get checked.
    for name, (status, _) in tuple(outcomes.items()):
        if status != 'INSTALLED':
            continue
        if not same_torch():
            outcomes[name] = ('FAILED', 'cannot verify against the changed PyTorch')
            continue
        try:
            subprocess.run([sys.executable, __file__, '--check-package', name,
                            '--expect-torch', installed], check=True)
        except INSTALL_ERRORS as error:
            outcomes[name] = ('FAILED', f'import/version verification: {error}')
        else:
            outcomes[name] = ('READY', 'installed pin and import API verified')

    print('CUDA package setup summary:', flush=True)
    for name, (status, detail) in outcomes.items():
        print(f'  {name}: {status} ({detail})', flush=True)
    failed = [name for name, (status, _) in outcomes.items() if status != 'READY']
    if failed:
        raise RuntimeError('CUDA setup incomplete: ' + ', '.join(failed)
                           + '. Successful packages were retained; fix the failed prerequisites and rerun setup.')
    print(f'CUDA packages ready: flash-linear-attention {FLA}, causal-conv1d {CAUSAL}, liger-kernel {LIGER}. '
          'Run ./kai doctor to check the kernels on your GPU, if desired.', flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--uv', action='store_true', help='install into the active uv environment')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--wheelhouse', type=Path, help='install all dependencies from local wheels only')
    source.add_argument('--causal-wheel', type=Path, help='reuse a single compatible causal-conv1d wheel')
    checks = p.add_mutually_exclusive_group()
    checks.add_argument('--check', action='store_true', help='verify packages without installing')
    checks.add_argument('--check-package', choices=('causal-conv1d', 'flash-linear-attention', 'liger-kernel'),
                        help=argparse.SUPPRESS)
    p.add_argument('--expect-torch', help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if not sys.platform.startswith('linux'):
        p.error('KAI CUDA setup requires Linux')
    try:
        if args.check or args.check_package:
            if args.expect_torch and version('torch') != args.expect_torch:
                raise RuntimeError('Package installation unexpectedly changed the PyTorch version')
            if args.check_package:
                {'causal-conv1d': check_causal_installed,
                 'flash-linear-attention': check_fla_installed,
                 'liger-kernel': check_liger_installed}[args.check_package]()
            else:
                check_installed()
                check_liger_installed()
        else:
            import torch

            install(torch, uv=args.uv, wheelhouse=args.wheelhouse, causal_wheel=args.causal_wheel)
    except (RuntimeError, ImportError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        p.exit(1, f'Could not set up CUDA training kernel packages: {exc}\n')
    if args.check:
        print(f'CUDA packages ready: flash-linear-attention {FLA}, causal-conv1d {CAUSAL}, liger-kernel {LIGER}. '
              'Run ./kai doctor to check the kernels on your GPU.', flush=True)


if __name__ == '__main__':
    main()
