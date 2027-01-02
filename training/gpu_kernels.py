"""Install KAI CUDA training kernels without replacing the active PyTorch."""
import argparse
from email.parser import BytesParser
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import re
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

if __package__:
    from .dependency_profiles import profile_for_runtime
    from . import cuda_toolchain
    from .stdlib_compat import file_digest
else:
    from dependency_profiles import profile_for_runtime
    import cuda_toolchain
    from stdlib_compat import file_digest


FLA = '0.6.2'
CAUSAL = '1.7.0'
LIGER = '0.8.7'
PACKAGES = {'flash-linear-attention': FLA, 'causal-conv1d': CAUSAL}
CAUSAL_BUILD_TOOLS = ('setuptools>=77.0.3', 'wheel', 'packaging')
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



def check_causal_runtime():
    """Witness actual forward, backward and cached update on every target GPU."""
    import torch
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update

    if not torch.cuda.is_available():
        print('No CUDA GPU visible: causal-conv1d import/ABI only; run ./kai doctor on the target GPU.', flush=True)
        return
    for i in range(torch.cuda.device_count()):
        device = f'cuda:{i}'
        try:
            x = torch.ones(1, 8, 4, device=device, requires_grad=True)
            w = torch.ones(8, 3, device=device, requires_grad=True)
            result = causal_conv1d_fn(x, w)
            expected = torch.tensor([1., 2., 3., 3.], device=device).expand_as(result)
            torch.testing.assert_close(result, expected)
            result.sum().backward()
            torch.testing.assert_close(x.grad, torch.tensor([3., 3., 2., 1.], device=device).expand_as(x))
            torch.testing.assert_close(w.grad, torch.tensor([2., 3., 4.], device=device).expand_as(w))
            with torch.no_grad():
                state = torch.zeros(1, 8, 3, device=device)
                output = causal_conv1d_update(x.detach()[..., 0].contiguous(), state, w.detach())
                torch.testing.assert_close(output, torch.ones_like(output))
                expected_state = torch.tensor([0., 0., 1.], device=device).expand_as(state)
                torch.testing.assert_close(state, expected_state)
            torch.cuda.synchronize(i)
        except (RuntimeError, AssertionError) as error:
            major, minor = torch.cuda.get_device_capability(i)
            raise RuntimeError(f'causal-conv1d execution failed on {device} SM{major}{minor}: {error}. '
                               'Check wheel CUDA architecture compatibility; use a target-compatible build.') from error
        print(f'causal-conv1d CUDA forward/backward/update verified on {device}', flush=True)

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
        return None
    try:
        info = json.loads(manifest.read_text(encoding='utf-8'))
    except ValueError as error:
        raise ValueError(f'Invalid checksum sidecar {manifest.name}') from error
    with wheel.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    # The wheel and sidecar may have been renamed; the digest associates them.
    if not isinstance(info, dict) or info.get('sha256') != digest:
        raise ValueError(f'Wheel does not match the checksum in {manifest.name}')
    return info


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
    manifest = check_wheel_checksum(staged, supplied_manifest)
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
    canonical_info = None
    if canonical_manifest != supplied_manifest:
        canonical_info = check_wheel_checksum(staged, canonical_manifest)
    if manifest is None:
        manifest = canonical_info
    elif canonical_info is not None:
        a, b = manifest.get('cuda_cubins'), canonical_info.get('cuda_cubins')
        if a is not None and b is not None and a != b:
            raise ValueError('Conflicting CUDA architecture evidence between wheel sidecars.')
        if a is None and b is not None:
            manifest = canonical_info
    if __package__:
        from . import wheel_arch
    else:
        import wheel_arch
    arches = (manifest or {}).get('cuda_cubins')
    # A locally inspected archive is stronger than a sidecar. Runtime-only
    # images may lack cuobjdump; they will still execute an actual GPU smoke.
    try:
        inspected = wheel_arch.cubin_arches(staged)
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        print(f'Could not inspect wheel cubins locally: {error}; target GPU execution is required.', flush=True)
        inspected = None
    if inspected is not None:
        if arches is not None and arches != inspected:
            raise ValueError('CUDA cubin architecture sidecar does not match the compiled wheel.')
        arches = inspected
    if arches is not None:
        wheel_arch.check_visible(torch, arches)
    else:
        print('CUDA wheel architecture evidence unavailable; ABI alone does not certify target GPU support. '
              'Running a target GPU convolution check after installation.', flush=True)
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

    return cuda_toolchain.check_compiler(torch_cuda, CUDA_HOME)


def causal_build_env(*, jobs=None):
    if __package__:
        from . import cpu_resources
    else:
        import cpu_resources

    env = dict(os.environ, CAUSAL_CONV1D_FORCE_BUILD='TRUE', CAUSAL_CONV1D_SKIP_CUDA_BUILD='FALSE',
               CAUSAL_CONV1D_FORCE_CXX11_ABI='FALSE')
    # The exact upstream CUDA source specifies its portable multiarch set.
    # A notebook's GPU-local Torch override must not narrow the wheel.
    env.pop('TORCH_CUDA_ARCH_LIST', None)
    count, reason = cpu_resources.causal_build_jobs(env, jobs=jobs)
    env['MAX_JOBS'] = str(count)
    print(reason, flush=True)
    return env


INSTALL_ERRORS = (RuntimeError, ImportError, ValueError, OSError, subprocess.CalledProcessError, BadZipFile)



def causal_runtime_ready(installed):
    """Test a previously installed wheel before choosing reuse vs rebuild."""
    return subprocess.run([sys.executable, '-m', 'training.gpu_kernels', '--check-package',
                           'causal-conv1d', '--expect-torch', installed],
                          cwd=Path(__file__).resolve().parents[1],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0

def _install_causal(torch, installed, command, *, tmp, wheelhouse, causal_wheel, binary, reinstall, no_cache):
    # An explicit wheel is authoritative: never fetch another or start a source build here.
    native = [*command, *reinstall, '--no-deps']
    if causal_wheel is not None:
        staged = prebuilt_wheel(causal_wheel, torch, installed, tmp)
        print(f'Using prebuilt causal-conv1d wheel: {causal_wheel}', flush=True)
        subprocess.run([*native, str(staged)], check=True)
    elif not (installed_release('causal-conv1d') == CAUSAL and causal_runtime_ready(installed)):
        if wheelhouse is not None:
            subprocess.run([*native, *binary, f'causal-conv1d=={CAUSAL}'], check=True)
        else:
            wheel = upstream_wheel(torch, installed)
            status = wheel_published(wheel) if wheel else False
            if status is True:
                download_env = dict(os.environ, PIP_RETRIES='0', PIP_DEFAULT_TIMEOUT='8',
                                    UV_HTTP_RETRIES='0', UV_HTTP_TIMEOUT='8')
                downloaded = subprocess.run([*native, wheel], env=download_env).returncode == 0
                build_causal = not (downloaded and causal_runtime_ready(installed))
                reason = ('The published wheel could not run on the visible GPU(s).' if downloaded
                          else 'The published wheel could not be installed.')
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
                               env=cuda_toolchain.ninja_build_env(causal_build_env(), installer=command), check=True)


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


def install(torch, *, uv=False, wheelhouse=None, causal_wheel=None, flash_wheelhouse=None, flash_wheel=None):
    if not torch.version.cuda:
        raise RuntimeError('CUDA-enabled PyTorch is required before installing CUDA training packages')
    installed = version('torch')
    # Select the exact supported Torch/Python profile before running any
    # installer. The legacy profile must never negotiate primary HF pins.
    profile = profile_for_runtime(torch_version=installed)
    if __package__:
        from . import setup_environment
    else:
        import setup_environment
    image, _ = setup_environment.verify_image_overlay()
    if image is not None:
        # Inherited .pth distributions are visible to pip, not uv. Carry the
        # same baseline constraints even when invoked directly via kai setup.
        uv = False
        print('CUDA setup: preserving the image-backed Torch/native packages.', flush=True)
    if flash_wheel is not None and (wheelhouse is not None or flash_wheelhouse is not None):
        raise ValueError('--flash-wheel cannot be combined with --wheelhouse or --flash-wheelhouse')
    if flash_wheelhouse is not None and wheelhouse is not None:
        raise ValueError('--flash-wheelhouse cannot be combined with offline --wheelhouse')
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
    explicit_error = None

    def same_torch():
        try:
            if version('torch') != installed:
                return False
            if image is not None:
                setup_environment.same_image(image, setup_environment.inspect(sys.executable, require_gpu=False))
            return True
        except (PackageNotFoundError, ValueError):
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
        explicit_flash = None
        if flash_wheel is not None:
            if __package__:
                from . import flash_setup
            else:
                import flash_setup
            explicit_flash = flash_setup.prepare_explicit(flash_wheel, torch, installed, tmp/'flash-wheel')
        constraint = tmp / 'torch.txt'
        pins = (setup_environment.image_constraints(image, profile) if image is not None
                else {'torch': installed})
        constraint.write_text(''.join(f'{name}==={value}\n' for name, value in pins.items()), encoding='utf-8')
        command.extend(['-c', str(constraint)])
        attempt('causal-conv1d', lambda: _install_causal(
            torch, installed, command, tmp=tmp, wheelhouse=wheelhouse, causal_wheel=causal_wheel,
            binary=binary, reinstall=reinstall, no_cache=no_cache))

        protected = tmp / 'required.txt'
        _protected_constraints(protected, outcomes)
        rest = [*command, '-c', str(protected), '-c', str(profile.requirements)]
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
                attention_command = [*rest, '-c', str(optional_constraint)]
                if explicit_flash is not None:
                    flash_setup.install_explicit(explicit_flash, torch, installed, attention_command)
                else:
                    flash_setup.install_optional(torch, installed, attention_command,
                                                 wheelhouse=wheelhouse, check_compiler=check_compiler,
                                                 **({'flash_wheelhouse': flash_wheelhouse} if flash_wheelhouse is not None else {}))
            except INSTALL_ERRORS as error:
                if explicit_flash is not None:
                    explicit_error = str(error)
                print(f'FlashAttention | FAILED: {error}; keep SDPA.', flush=True)
        else:
            if explicit_flash is not None:
                explicit_error = 'The original pinned PyTorch is missing or changed.'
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
            subprocess.run([sys.executable, '-m', 'training.gpu_kernels', '--check-package', name,
                            '--expect-torch', installed], check=True, cwd=Path(__file__).resolve().parents[1])
        except INSTALL_ERRORS as error:
            outcomes[name] = ('FAILED', f'import/version verification: {error}')
        else:
            outcomes[name] = ('READY', 'installed pin and import API verified')

    print('CUDA package setup summary:', flush=True)
    for name, (status, detail) in outcomes.items():
        print(f'  {name}: {status} ({detail})', flush=True)
    failed = [name for name, (status, _) in outcomes.items() if status != 'READY']
    if explicit_error is not None:
        required = (' Required packages also incomplete: ' + ', '.join(failed)) if failed else ''
        raise RuntimeError('Explicit FlashAttention wheel setup failed: ' + explicit_error
                           + '. No alternate FlashAttention backend or source build was attempted.' + required)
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
    flash = p.add_mutually_exclusive_group()
    flash.add_argument('--flash-wheel', type=Path, help='install this exact KAI FA2/FA3 wheel and manifest; no fallback')
    flash.add_argument('--flash-wheelhouse', type=Path, help='FlashAttention-only wheel cache/export directory')
    checks = p.add_mutually_exclusive_group()
    checks.add_argument('--check', action='store_true', help='verify packages without installing')
    checks.add_argument('--check-package', choices=('causal-conv1d', 'flash-linear-attention', 'liger-kernel'),
                        help=argparse.SUPPRESS)
    p.add_argument('--expect-torch', help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if not sys.platform.startswith('linux'):
        p.error('KAI CUDA setup requires Linux')
    if args.flash_wheel is not None and (args.check or args.check_package):
        p.error('--flash-wheel is an installation option, not a check')
    try:
        if args.check or args.check_package:
            if args.expect_torch and version('torch') != args.expect_torch:
                raise RuntimeError('Package installation unexpectedly changed the PyTorch version')
            if args.check_package:
                {'causal-conv1d': check_causal_installed,
                 'flash-linear-attention': check_fla_installed,
                 'liger-kernel': check_liger_installed}[args.check_package]()
                if args.check_package == 'causal-conv1d':
                    check_causal_runtime()
            else:
                check_installed()
                check_liger_installed()
        else:
            import torch

            install(torch, uv=args.uv, wheelhouse=args.wheelhouse, causal_wheel=args.causal_wheel,
                    flash_wheelhouse=args.flash_wheelhouse, flash_wheel=args.flash_wheel)
    except (RuntimeError, ImportError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        p.exit(1, f'Could not set up CUDA training kernel packages: {exc}\n')
    if args.check:
        print(f'CUDA packages ready: flash-linear-attention {FLA}, causal-conv1d {CAUSAL}, liger-kernel {LIGER}. '
              'Run ./kai doctor to check the kernels on your GPU.', flush=True)


if __name__ == '__main__':
    main()
