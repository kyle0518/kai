"""Best-effort installation of compatible, optional FlashAttention backends.

Only install for a visible GPU that the KAI/Transformers runtime can use.
Package/import success is not a performance or forward/backward certification.
"""
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.request import Request, urlopen
from zipfile import BadZipFile

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
from packaging.version import Version

if __package__:
    from . import cuda_toolchain, flash_wheel
else:
    import cuda_toolchain
    import flash_wheel

FA2 = '2.8.3.post2'
FA3 = '3.0.0b1'
FA4 = '4.0.0b45'
CUTLASS = '4.6.2'
SOURCE = '49774b31c8d1172a5b28f72e9aed0f322bf4ccba'  # official FA2 v2.8.3.post2 tag, includes FA3 hopper/
SOURCE_REPO = 'https://github.com/Dao-AILab/flash-attention'
BACKENDS = {2: ('flash-attn', FA2), 3: ('flash-attn-3', FA3), 4: ('flash-attn-4', FA4)}
BUILD_TOOLS = ('setuptools>=77.0.3', 'wheel', 'packaging', 'psutil')
# FA2's pinned distribution also contains flash_attn/cute; FA4 would overwrite
# those files and uninstalling/reinstalling either could break the other one.
SHARED_NAMESPACE = {2: 4, 4: 2}


def installed(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def visible_devices(torch):
    if not torch.cuda.is_available():
        return {}
    return {i: tuple(torch.cuda.get_device_capability(i))
            for i in range(torch.cuda.device_count())}


def driver_cuda():
    """The driver's supported CUDA version, not torch.version.cuda or nvcc's version."""
    try:
        output = subprocess.check_output(['nvidia-smi'], text=True, stderr=subprocess.DEVNULL,
                                         env=dict(os.environ, LC_ALL='C'), timeout=10)
        match = re.search(r'CUDA\s+Version:\s*(\d+)\.(\d+)', output)
        return tuple(map(int, match.groups())) if match else None
    except (OSError, subprocess.SubprocessError):
        return None


def compatible(number, capability, cuda, driver):
    major, minor = capability
    if number == 2:
        # The pinned FA2 release builds SM80/90 and, with CUDA >=12.8,
        # SM100/120. Do not infer support for future/unlisted architectures.
        return (cuda >= (12, 0) and (major in (8, 9) or
                (major in (10, 12) and minor == 0 and cuda >= (12, 8))))
    if number == 3:
        return capability == (9, 0) and cuda >= (12, 3)
    # FA4 is the CuTeDSL backend supported by the pinned Transformers matrix
    # on Hopper/Blackwell. CUTLASS 4.6.2 requires a driver supporting CUDA
    # 12.9 (plain wheel) or 13.1 (cu13 wheel); a Torch build alone is insufficient.
    cuda13_devices = {(10, 3), (11, 0), (12, 1)}
    return (capability in {(9, 0), (10, 0), (12, 0), *cuda13_devices}
            and cuda[0] in (12, 13)
            and (major == 9 or cuda >= (12, 8))
            and (capability not in cuda13_devices or cuda >= (13, 0))
            and driver is not None
            and driver >= ((13, 1) if cuda[0] >= 13 else (12, 9)))


def wheel_identity(number, filename, torch, torch_release):
    """Match Python/platform plus the upstream native CUDA/Torch/C++ ABI tag.

    A wheel named only flash_attn-<version>-cp312-... is not enough to infer
    which Torch/CUDA ABI it was compiled against.
    """
    name, wanted = BACKENDS[number]
    try:
        package, release, _, tags = parse_wheel_filename(filename)
    except ValueError:
        return False
    if package != name or release.public != wanted or tags.isdisjoint(set(sys_tags())):
        return False
    if number == 4:
        return release.local is None
    local = release.local or ''
    # Upstream FA2 uses cu12/cu13, FA3 historical assets use cu122.
    match = re.fullmatch(r'cu(\d+)torch(\d+\.\d+)cxx11abi(true|false)', local)
    if not match:
        return False
    cuda_major = torch.version.cuda.split('.')[0]
    if not (match[1] == cuda_major or (len(match[1]) == 3 and match[1].startswith(cuda_major))):
        return False
    torch_major, torch_minor = Version(torch_release).release[:2]
    return (match[2] == f'{torch_major}.{torch_minor}'
            and match[3] == str(torch._C._GLIBCXX_USE_CXX11_ABI).lower())


def published_fa2_wheel(torch, torch_release):
    """Look only in the official pinned release catalog; never guess an asset URL."""
    request = Request(f'https://api.github.com/repos/Dao-AILab/flash-attention/releases/tags/v{FA2}',
                      headers={'Accept': 'application/vnd.github+json', 'User-Agent': 'kai-cuda-setup'})
    try:
        with urlopen(request, timeout=8) as response:
            catalog = json.loads(response.read(1024 * 1024 + 1))
    except (OSError, ValueError):
        return None
    if not isinstance(catalog, dict) or catalog.get('tag_name') != f'v{FA2}':
        return None
    assets = catalog.get('assets')
    if not isinstance(assets, list):
        return None
    matches = sorted(item['name'] for item in assets
                     if isinstance(item, dict) and item.get('state') == 'uploaded'
                     and isinstance(item.get('name'), str)
                     and Path(item['name']).name == item['name']
                     and wheel_identity(2, item['name'], torch, torch_release))
    return f'{SOURCE_REPO}/releases/download/v{FA2}/{matches[0]}' if matches else None


def local_native_wheel(number, wheelhouse, torch, torch_release):
    matches = sorted(path for path in Path(wheelhouse).glob('*.whl')
                     if path.is_file() and wheel_identity(number, path.name, torch, torch_release))
    return matches[0] if matches else None


def import_probe(number):
    """Probe in a fresh Python after pip/uv; avoid cached package inventories."""
    # These are specifically the import paths used by pinned Transformers.
    imports = {
        2: 'from flash_attn import flash_attn_func, flash_attn_varlen_func, flash_attn_with_kvcache; '
           'from flash_attn.bert_padding import pad_input, unpad_input',
        3: 'from flash_attn_interface import flash_attn_func, flash_attn_varlen_func, flash_attn_with_kvcache',
        4: 'from flash_attn.cute import flash_attn_func, flash_attn_varlen_func',
    }
    code = ('from transformers.modeling_flash_attention_utils import FLASH_ATTENTION_COMPATIBILITY_MATRIX as m\n'
            f'if not (m[{number}]["pkg_availability_check"]() and '
            f'm[{number}]["general_availability_check"]()):\n'
            '    raise RuntimeError("Transformers cannot use this backend")\n'
            + imports[number] + '\nif not (callable(flash_attn_func) and callable(flash_attn_varlen_func)):\n'
            '    raise RuntimeError("FlashAttention training APIs are unavailable")')
    result = subprocess.run([sys.executable, '-c', code], text=True, capture_output=True, timeout=90)
    if result.returncode:
        # A package may be installed but still fail an ABI/API import check.
        detail = (result.stderr or result.stdout or 'import process failed').strip().splitlines()
        raise RuntimeError(detail[-1] if detail else 'import process failed')


def source_env(number, capabilities):
    env = dict(os.environ, BUILD_TARGET='cuda', FLASH_ATTENTION_FORCE_BUILD='TRUE',
               FLASH_ATTENTION_SKIP_CUDA_BUILD='FALSE', FLASH_ATTENTION_FORCE_CXX11_ABI='FALSE',
               FLASH_ATTENTION_TRITON_AMD_ENABLE='FALSE')
    if __package__:
        from . import cpu_resources
    else:
        import cpu_resources

    # FA2 targets the actual visible SM versions; FA3 uses Hopper.
    architectures = len({major for major, _ in capabilities}) if number == 2 else 1
    jobs, threads, reason = cpu_resources.flash_build_jobs(env, architectures=architectures)
    env.update(MAX_JOBS=str(jobs), NVCC_THREADS=str(threads))
    print(reason, flush=True)
    # Avoid environment overrides that silently compile a forward-only or
    # head-dimension-restricted training kernel. Keep the full upstream API.
    for key in list(env):
        if key.startswith('FLASH_ATTENTION_DISABLE_'):
            env.pop(key)
    if number == 2:
        env['FLASH_ATTN_CUDA_ARCHS'] = ';'.join(str(major * 10) for major in sorted(
            {cap[0] for cap in capabilities}))
    else:
        env['FLASH_ATTENTION_DISABLE_SM80'] = 'TRUE'  # FA3 in KAI is Hopper only.
    return env


def source_identity(number, torch, torch_release, capabilities):
    name, pin = BACKENDS[number]
    # PyPI FA3 is an empty yanked release; use the exact official hopper source.
    spec = (f'{name}=={pin}' if number == 2 else
            f'{name} @ git+{SOURCE_REPO}.git@{SOURCE}#subdirectory=hopper')
    return flash_wheel.identity(number, name, pin, spec, torch, torch_release, capabilities)


def prepare_explicit(path, torch, torch_release, staging):
    """Fail before any native package build when an explicit wheel mismatches."""
    flash_wheel._overlay_identity(torch, torch_release)
    number = flash_wheel.explicit_backend(path)
    if number in SHARED_NAMESPACE and installed(BACKENDS[SHARED_NAMESPACE[number]][0]):
        raise ValueError('Explicit FlashAttention 2 would overlap the installed FA4 namespace; '
                         'preserve it and use a separate environment instead.')
    devices = visible_devices(torch)
    cuda = tuple(map(int, torch.version.cuda.split('.')[:2]))
    driver = driver_cuda() if any(cap[0] >= 9 for cap in devices.values()) else None
    indices = [index for index, cap in devices.items() if compatible(number, cap, cuda, driver)]
    if not indices:
        raise ValueError(f'No visible GPU is eligible for the explicitly selected FlashAttention {number} wheel')
    info = source_identity(number, torch, torch_release, [devices[i] for i in indices])
    wheel = flash_wheel.explicit_artifact(path, info, staging)
    dependencies = flash_wheel.runtime_requirements(wheel, info)
    print(f'Explicit FlashAttention {number} wheel verified: {path}', flush=True)
    return number, wheel, indices, dependencies


def install_explicit(prepared, torch, torch_release, command):
    """Install precisely the staged artifact; never use an alternate backend/source."""
    number, wheel, indices, dependencies = prepared
    name, _ = BACKENDS[number]
    # Resolve only the known pinned distribution's runtime dependencies
    # normally, preserving the installer's original Torch/native constraints.
    # Then reinstall just the specified wheel, even if the same version is
    # already present. Do not force-reinstall its dependencies.
    if dependencies:
        subprocess.run([*command, '--only-binary=:all:', *dependencies], check=True)
    flash_wheel._overlay_identity(torch, torch_release)
    if installed('torch') != torch_release:
        raise RuntimeError('Original PyTorch changed before explicit FlashAttention wheel installation')
    reinstall = ['--reinstall-package', name] if command[0] == 'uv' else ['--force-reinstall']
    subprocess.run([*command, *reinstall, '--no-deps', '--only-binary=:all:', str(wheel)], check=True)
    flash_wheel._overlay_identity(torch, torch_release)
    if installed('torch') != torch_release:
        raise RuntimeError('Original PyTorch changed during explicit FlashAttention wheel installation')
    import_probe(number)
    flash_wheel.runtime_probe(number, indices)
    print(f'Explicit FlashAttention {number} wheel installed and GPU forward/backward verified; '
          'no alternate FlashAttention source or backend installed.', flush=True)


def prebuild_native(number, torch, torch_release, capabilities, command, *, output, check_compiler):
    if number not in (2, 3) or not capabilities:
        raise ValueError('Only FA2/FA3 on an eligible visible GPU support native wheel export')
    name, _ = BACKENDS[number]
    flash_wheel._overlay_identity(torch, torch_release)
    info = source_identity(number, torch, torch_release, capabilities)
    if cached := flash_wheel.matching(output, info):
        print(f'Reusing verified FlashAttention wheel: {cached}', flush=True)
        return cached
    try:
        compiler = check_compiler(torch.version.cuda)
    except (RuntimeError, OSError) as error:
        raise RuntimeError('no verified ABI-matched FlashAttention wheel and no suitable local nvcc; '
                           'use a compatible prebuilt wheel or matching CUDA toolkit') from error
    compiler_version = tuple(map(int, compiler.split('.')[:2]))
    if compiler_version < ((12, 3) if number == 3 else (12, 8)
                           if any(cap[0] >= 10 for cap in capabilities) else (12, 0)):
        raise RuntimeError('local nvcc is too old for this FlashAttention backend/device')
    print(f'{name}: building pinned official source into a reusable native wheel.', flush=True)
    return flash_wheel.export(output, info, torch, command, BUILD_TOOLS,
                              source_env(number, capabilities), compiler)


def install_one(number, torch, torch_release, capabilities, command, *, wheelhouse, check_compiler,
                flash_wheelhouse=None):
    name, pin = BACKENDS[number]
    if number == 4:
        # No native source build here: require published wheels for this
        # prerelease and its dependencies, with the matching CUDA extra.
        existing_cutlass = installed('nvidia-cutlass-dsl')
        if existing_cutlass is not None and Version(existing_cutlass).public != CUTLASS:
            raise RuntimeError(f'existing CUTLASS DSL {existing_cutlass} differs from setup pin {CUTLASS}; '
                               'not replacing it automatically')
        extra = '[cu13]' if torch.version.cuda.startswith('13.') else ''
        cutlass = f'nvidia-cutlass-dsl{extra}=={CUTLASS}'
        subprocess.run([*command, '--only-binary=:all:', f'{name}{extra}=={pin}', cutlass], check=True)
        return
    flash_wheel._overlay_identity(torch, torch_release)
    output = Path(wheelhouse or flash_wheelhouse or flash_wheel.DEFAULT_WHEELHOUSE)
    info = source_identity(number, torch, torch_release, capabilities)
    wheel = flash_wheel.matching(output, info)
    if wheel is not None:
        print(f'Using verified exported FlashAttention wheel: {wheel}', flush=True)
    else:
        wheel = local_native_wheel(number, output, torch, torch_release)
        if wheel is None and wheelhouse is None and number == 2:
            wheel = published_fa2_wheel(torch, torch_release)
    if wheel is None:
        if wheelhouse is not None:
            raise RuntimeError('no ABI-matched wheel in the offline wheelhouse; not using the network or building')
        wheel = prebuild_native(number, torch, torch_release, capabilities, command,
                                output=output, check_compiler=check_compiler)
    # A native source build now lands in wheelhouse before this separate
    # installation. Never launch a second source compilation to install it.
    subprocess.run([*command, '--only-binary=:all:', str(wheel)], check=True)


def install_optional(torch, torch_release, command, *, wheelhouse, check_compiler, flash_wheelhouse=None):
    """Install candidate kernels without enabling them or failing baseline setup."""
    try:
        devices = visible_devices(torch)
        cuda = tuple(map(int, torch.version.cuda.split('.')[:2]))
        if Version(torch_release) < Version('2.2') or not devices:
            print('FlashAttention | UNSUPPORTED: requires visible NVIDIA CUDA GPUs and PyTorch >= 2.2; keep SDPA.',
                  flush=True)
            return {}
    except (AttributeError, RuntimeError, ValueError, OSError) as error:
        print(f'FlashAttention | UNSUPPORTED: could not identify CUDA devices ({error}); keep SDPA.', flush=True)
        return {}
    driver = driver_cuda() if any(cap[0] >= 9 for cap in devices.values()) else None
    candidates = {n: [index for index, cap in devices.items() if compatible(n, cap, cuda, driver)]
                  for n in BACKENDS}
    result = {}
    # Install FA2 first when an SM8 card would otherwise lack an external
    # backend. On Hopper/Blackwell-only hosts prefer FA4's wheel over a slow
    # compiler build; FA3 has its own separate package namespace.
    order = (2, 3, 4) if any(cap[0] == 8 for cap in devices.values()) else (4, 3, 2)
    for number in order:
        name, pin = BACKENDS[number]
        indices = candidates[number]
        if not indices:
            detail = (f'no eligible visible GPUs (SMs: {", ".join(f"{a}.{b}" for a,b in devices.values())}, '
                      f'CUDA {torch.version.cuda}, driver CUDA {driver or "not verified"})')
            if all(cap[0] < 8 for cap in devices.values()):
                detail += '; Turing FA1/fork does not support KAI’s current FA2 API and 256-wide attention heads'
            result[name] = ('unsupported', detail)
        else:
            current = installed(name)
            try:
                if current is not None:
                    import_probe(number)
                    if number in (2, 3):
                        flash_wheel.runtime_probe(number, indices)
                        # A previously installed extension is usable, but
                        # installation alone does not recreate its wheel.
                        result[name] = ('available', f'existing {current}; GPU forward/backward verified; '
                                                     'installed files are not an exported wheel')
                    else:
                        result[name] = ('available', f'existing {current}; import verified; eligible GPUs {indices}')
                elif number in SHARED_NAMESPACE and installed(BACKENDS[SHARED_NAMESPACE[number]][0]):
                    result[name] = ('skipped', 'shared flash_attn/cute files with an installed backend; preserving it')
                else:
                    install_one(number, torch, torch_release, [devices[i] for i in indices], command,
                                wheelhouse=wheelhouse, check_compiler=check_compiler,
                                **({'flash_wheelhouse': flash_wheelhouse} if flash_wheelhouse is not None else {}))
                    import_probe(number)
                    if number in (2, 3):
                        flash_wheel.runtime_probe(number, indices)
                    detail = 'GPU forward/backward verified' if number in (2, 3) else 'import verified'
                    result[name] = ('available', f'{installed(name) or pin}; {detail}; eligible GPUs {indices}')
            except (OSError, RuntimeError, ValueError, BadZipFile, subprocess.SubprocessError) as error:
                result[name] = ('failed', str(error))
        status, detail = result[name]
        print(f'FlashAttention | {name} | {status.upper()}: {detail}', flush=True)
    print('FlashAttention is optional; SDPA remains the default. Benchmark GPU forward/backward before selecting it.',
          flush=True)
    return result
