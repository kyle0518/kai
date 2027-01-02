"""Build, persist and verify ABI-identified FA2/FA3 native wheels."""
from email.parser import BytesParser
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, BadZipFile

from packaging.requirements import Requirement
from packaging.tags import parse_tag, sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

if __package__:
    from . import cuda_toolchain, setup_environment, wheel_arch
    from .stdlib_compat import file_digest
else:
    import cuda_toolchain
    import setup_environment
    import wheel_arch
    from stdlib_compat import file_digest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WHEELHOUSE = ROOT/'wheelhouse'
SCHEMA = 'kai-flash-native-wheel-v1'


def identity(number, name, pin, source, torch, torch_release, capabilities):
    # Python patch release is provenance; wheel tags and CPython ABI
    # determine native compatibility across patch releases.
    arches = sorted({str(major*10) for major, _ in capabilities}) if number == 2 else ['90a']
    return {
        'backend': number, 'name': name, 'version': pin, 'source': source,
        'torch': torch_release, 'torch_git': getattr(torch.version, 'git_version', None),
        'cuda': torch.version.cuda, 'cxx11_abi': int(torch._C._GLIBCXX_USE_CXX11_ABI),
        'python_tag': sys.implementation.cache_tag, 'machine': platform.machine(),
        'system': platform.system(), 'requested_archs': arches,
    }


def local_version(info):
    # Pinned upstream supports FLASH_ATTN_LOCAL_VERSION; use a real native
    # metadata tag, not just a renamed filename. Disambiguate all ABI inputs.
    digest = sha256(json.dumps(info, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:16]
    cuda = info['cuda'].replace('.', '')
    return f'kai.cu{cuda}.abi{info["cxx11_abi"]}.h{digest}'


def expected_release(info):
    return Version(f'{info["version"]}+{local_version(info)}')


def _native_entry(number, entries):
    pattern = (r'flash_attn_2_cuda(?:\.[^/]+)?\.so' if number == 2 else
               r'flash_attn_3/_C(?:\.[^/]+)?\.so')
    matches = [entry for entry in entries if re.fullmatch(pattern, entry)]
    if len(matches) != 1:
        raise ValueError('Expected one compiled FlashAttention native extension in the wheel')
    return matches[0]


def _headers(archive, path):
    entries = [entry for entry in archive.infolist() if entry.filename == path]
    if len(entries) != 1 or entries[0].file_size > 1024*1024:
        raise ValueError(f'Expected one small {path} entry')
    return BytesParser().parsebytes(archive.read(entries[0]), headersonly=True)


def verify_structure(wheel, info):
    package, release, _, tags = parse_wheel_filename(wheel.name)
    if package != canonicalize_name(info['name']) or release != expected_release(info):
        raise ValueError('FlashAttention wheel filename does not match the exact build identity')
    if tags.isdisjoint(set(sys_tags())) or any(t.platform == 'any' or t.abi == 'none' for t in tags):
        raise ValueError('FlashAttention wheel has incompatible or non-native Python/platform tags')
    with ZipFile(wheel) as archive:
        entries = archive.namelist()
        _native_entry(info['backend'], entries)
        metadata = [entry for entry in entries if re.fullmatch(r'[^/]+\.dist-info/METADATA', entry)]
        if len(metadata) != 1:
            raise ValueError('Expected one FlashAttention wheel METADATA')
        folder = metadata[0].rsplit('/', 1)[0]
        name = info['name'].replace('-', '_')
        if folder != f'{name}-{release}.dist-info':
            raise ValueError('Wheel metadata directory does not match its native identity')
        headers = _headers(archive, metadata[0])
        if canonicalize_name(headers.get('Name', '')) != package or Version(headers.get('Version', '')) != release:
            raise ValueError('FlashAttention wheel METADATA disagrees with its filename')
        header = _headers(archive, folder+'/WHEEL')
        actual_tags = frozenset(t for value in header.get_all('Tag', []) for t in parse_tag(value))
        if header.get('Root-Is-Purelib', '').lower() != 'false' or tags != actual_tags:
            raise ValueError('FlashAttention wheel WHEEL tags disagree with its native filename')


def cubins(wheel, number):
    """Inspect generic and architecture-specific cubins (FA3 uses SM90a)."""
    tool = wheel_arch.cuda_objdump()
    if not tool:
        return None
    with TemporaryDirectory(prefix='kai-flash-arch-') as folder, ZipFile(wheel) as archive:
        entry = _native_entry(number, archive.namelist())
        native = Path(folder)/'native.so'
        with archive.open(entry) as source, native.open('wb') as destination:
            shutil.copyfileobj(source, destination)
        output = subprocess.check_output([tool, '--list-elf', str(native)], text=True,
                                         stderr=subprocess.STDOUT)
    codes = sorted(set(re.findall(r'\bsm_(\d+[af]?)(?![a-zA-Z0-9])', output)))
    if not codes:
        raise ValueError('cuobjdump did not identify any FlashAttention CUDA cubins')
    return codes


def arch_evidence(wheel, info):
    try:
        return cubins(wheel, info['backend'])
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        print(f'Could not inspect FlashAttention cubins: {error}; GPU execution must validate the artifact.',
              flush=True)
        return None


def _check_arches(info, codes):
    if codes is None:
        print('FlashAttention wheel cubin coverage unverified; target GPU execution is required.', flush=True)
        return
    if (not isinstance(codes, list) or not codes or
            any(not isinstance(code, str) or not re.fullmatch(r'\d+[af]?', code) for code in codes)):
        raise ValueError('Invalid FlashAttention cubin architecture evidence')
    if not set(info['requested_archs']) <= set(codes):
        raise ValueError(f'FlashAttention wheel cubins {codes} do not cover required {info["requested_archs"]}')


def _sha(wheel):
    with wheel.open('rb') as source:
        return file_digest(source, 'sha256').hexdigest()


def validate(wheel, info):
    wheel = Path(wheel)
    sidecar = wheel.with_name(wheel.name+'.json')
    if not sidecar.is_file():
        raise ValueError('Missing FlashAttention wheel SHA/ABI sidecar (.whl.json)')
    manifest = json.loads(sidecar.read_text(encoding='utf-8'))
    if (not isinstance(manifest, dict) or manifest.get('schema') != SCHEMA
            or manifest.get('identity') != info or manifest.get('wheel') != wheel.name):
        raise ValueError('FlashAttention wheel sidecar does not match the exact target identity')
    if manifest.get('sha256') != _sha(wheel):
        raise ValueError('FlashAttention wheel SHA-256 mismatch')
    verify_structure(wheel, info)
    recorded = manifest.get('cuda_cubins')
    _check_arches(info, recorded)
    actual = arch_evidence(wheel, info)
    if actual is not None:
        if recorded is not None and recorded != actual:
            raise ValueError('FlashAttention architecture sidecar disagrees with the compiled wheel')
        _check_arches(info, actual)
    return wheel


def matching(output, info):
    """Only accept an exact KAI native export plus its checksum/identity."""
    output = Path(output).absolute()
    tag = local_version(info)
    for wheel in sorted(output.glob(f'*+{tag}-*.whl')):
        try:
            return validate(wheel, info)
        except (ValueError, OSError, KeyError, BadZipFile) as error:
            print(f'Rejecting cached FlashAttention wheel {wheel}: {error}', flush=True)
    return None


def _metadata(wheel):
    with ZipFile(wheel) as archive:
        paths = [entry for entry in archive.namelist() if re.fullmatch(r'[^/]+\.dist-info/METADATA', entry)]
        if len(paths) != 1:
            raise ValueError('Expected exactly one native FlashAttention METADATA')
        return _headers(archive, paths[0])


def explicit_backend(wheel):
    """Select FA2/FA3 from actual archive metadata, not a guessed filename."""
    try:
        meta = _metadata(wheel)
    except BadZipFile as error:
        raise ValueError(f'Invalid FlashAttention wheel archive: {wheel}') from error
    backends = {'flash-attn': 2, 'flash-attn-3': 3}
    name = canonicalize_name(meta.get('Name', ''))
    if name not in backends:
        raise ValueError('--flash-wheel requires a native FA2 or FA3 export; FA4 is binary-only via normal setup')
    return backends[name]


def explicit_artifact(path, info, staging):
    """Stage immutable bytes under the verified original native filename."""
    path = Path(path).absolute()
    note = path.with_name(path.name+'.json')
    if not path.is_file() or not note.is_file():
        raise ValueError('--flash-wheel requires the wheel and its matching .whl.json SHA/ABI manifest')
    raw = note.read_bytes()
    data = json.loads(raw)
    original = data.get('wheel') if isinstance(data, dict) else None
    if (not isinstance(original, str) or Path(original).name != original or not original.endswith('.whl')
            or data.get('schema') != SCHEMA or data.get('identity') != info):
        raise ValueError('Explicit FlashAttention wheel manifest does not match the exact target ABI/architecture')
    if explicit_backend(path) != info['backend']:
        raise ValueError('Explicit FlashAttention wheel backend does not match its metadata')
    staging.mkdir(parents=True, exist_ok=False)
    target = staging/original
    shutil.copyfile(path, target)
    target.with_name(original+'.json').write_bytes(raw)
    try:
        return validate(target, info)
    except (BadZipFile, KeyError) as error:
        raise ValueError(f'Invalid explicit FlashAttention wheel: {error}') from error


def runtime_requirements(wheel, info):
    """Install only the pinned upstream's declared runtime dependencies.

    Torch itself is already verified and constrained. Do not let an explicit
    wheel request unexpected packages or direct URL dependencies.
    """
    allowed = {'torch', 'einops'} if info['backend'] == 2 else {'torch', 'einops', 'packaging', 'ninja'}
    dependencies = {}
    for line in _metadata(wheel).get_all('Requires-Dist', []):
        requirement = Requirement(line)
        name = canonicalize_name(requirement.name)
        if name not in allowed or requirement.url or requirement.extras:
            raise ValueError(f'Unexpected dependency in explicit FlashAttention wheel: {line}')
        if requirement.marker and not requirement.marker.evaluate():
            continue
        if name in dependencies:
            raise ValueError(f'Duplicate dependency in explicit FlashAttention wheel: {line}')
        dependencies[name] = requirement
    if set(dependencies) != allowed:
        raise ValueError('Explicit FlashAttention wheel is missing declared upstream runtime dependencies')
    if not dependencies['torch'].specifier.contains(info['torch'], prereleases=True):
        raise ValueError('Explicit FlashAttention wheel requires a different PyTorch build')
    return [str(dependencies[name]) for name in sorted(allowed-{'torch'})]


def _constraints(command):
    return [part for i, option in enumerate(command[:-1]) if option == '-c'
            for part in (option, command[i+1])]


def _overlay_identity(torch, torch_release):
    image, profile = setup_environment.verify_image_overlay()
    if image is not None:
        actual = (torch.__version__, torch.version.cuda, int(torch._C._GLIBCXX_USE_CXX11_ABI),
                  str(Path(torch.__file__).resolve()), getattr(torch.version, 'git_version', None))
        expected = tuple(image.get(key) for key in ('torch', 'cuda', 'abi', 'origin', 'git_version'))
        if actual != expected or torch_release != image['torch']:
            raise ValueError('Active PyTorch differs from the protected image; use the checkout .venv.')
    return image, profile


def _build_failure(name, env, error):
    jobs, threads = int(env['MAX_JOBS']), int(env['NVCC_THREADS'])
    lower = max(1, min(2, jobs // 2)) if jobs > 0 else 1
    retry = (f'If memory pressure is evident, retry with MAX_JOBS={lower} NVCC_THREADS=1.'
             if jobs != 1 or threads != 1 else
             'Already using a single job/thread; inspect compiler diagnostics and available RAM.')
    return RuntimeError(f'{name} source compilation failed (exit {error.returncode}) with '
                        f'MAX_JOBS={jobs}, NVCC_THREADS={threads}. '
                        'Check the actual compiler output and cgroup memory.events/peak against its limit; '
                        'a memory limit hit by itself does not prove an OOM kill. '
                        + retry + ' No automatic retry was started.')


def export(output, info, torch, command, build_tools, env, compiler):
    """Compile once to a persistent wheel; never install the source directly."""
    output = Path(output).absolute()
    image, profile = _overlay_identity(torch, info['torch'])
    if cached := matching(output, info):
        print(f'Reusing verified FlashAttention wheel: {cached}', flush=True)
        return cached
    if list(output.glob(f'*+{local_version(info)}-*.whl')):
        raise ValueError('An incompatible or damaged matching FlashAttention artifact already exists; '
                         'move that wheel/JSON aside or choose another output directory before rebuilding.')
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.kai-flash-wheel-', dir=output) as folder:
        tmp = Path(folder)
        dist = tmp/'dist'
        dist.mkdir()
        constraint = tmp/'torch.txt'
        pins = (setup_environment.image_constraints(image, profile) if image is not None
                else {'torch': info['torch']})
        constraint.write_text(''.join(f'{name}==={value}\n' for name,value in pins.items()), encoding='utf-8')
        # Preserve setup's original constraint stack. Overlay uses active pip
        # rather than uv's .pth-blind resolver.
        if image is not None:
            command = [sys.executable, '-m', 'pip', 'install', *_constraints(command)]
            for key in ('PYTHONPATH','PYTHONHOME','PIP_TARGET','PIP_PREFIX','PIP_USER','PIP_CONSTRAINT'):
                env.pop(key, None)
            env.update({k:v for k,v in setup_environment.clean_env().items() if k.startswith(('PIP_','PYTHON'))})
        command = [*command, '-c', str(constraint)]
        subprocess.run([*command, *(['--no-deps'] if image is not None else []), *build_tools], check=True, env=env)
        # uv lacks pip wheel; seed only pip into the active environment if needed.
        pip_check = subprocess.run([sys.executable, '-m', 'pip', '--version'],
                                   env=env, capture_output=True, text=True)
        if pip_check.returncode:
            subprocess.run([*command, '--no-deps', 'pip'], check=True, env=env)
        if image is not None:
            setup_environment.same_image(image, setup_environment.inspect(sys.executable, require_gpu=False))
        env = cuda_toolchain.ninja_build_env(env, installer=command)
        env['FLASH_ATTN_LOCAL_VERSION'] = local_version(info)
        builder = [sys.executable, '-m', 'pip', 'wheel', '--wheel-dir', str(dist),
                   '--no-build-isolation', '--no-deps', '--no-cache-dir', *_constraints(command)]
        if info['backend'] == 2:
            builder += [f'--no-binary={info["name"]}']
        builder += [info['source']]
        print(f'Building {info["name"]} {expected_release(info)} with nvcc {compiler}; '
              f'export destination: {output}. No training is launched.', flush=True)
        try:
            subprocess.run(builder, env=env, check=True)
        except subprocess.CalledProcessError as error:
            raise _build_failure(info['name'], env, error) from error
        if image is not None:
            setup_environment.same_image(image, setup_environment.inspect(sys.executable, require_gpu=False))
        wheels = list(dist.glob('*.whl'))
        if len(wheels) != 1:
            raise ValueError(f'Expected one compiled FlashAttention wheel, got {len(wheels)}')
        wheel = wheels[0]
        verify_structure(wheel, info)
        codes = arch_evidence(wheel, info)
        manifest = dict(schema=SCHEMA, identity=info, wheel=wheel.name, sha256=_sha(wheel),
                        python=platform.python_version(), nvcc=compiler, cuda_cubins=codes,
                        gpu_validation='not yet verified by target execution')
        note = dist/(wheel.name+'.json')
        note.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
        dest = output/wheel.name
        os.link(wheel, dest)
        try:
            os.link(note, output/note.name)
        except OSError:
            dest.unlink()
            raise
    print(f'FlashAttention wheel: {dest}\nBuild info: {dest}.json', flush=True)
    _check_arches(info, codes)
    return dest


def attention_smoke(torch, function, device):
    """Tiny deterministic 256-wide forward/backward, compared to FP32 math."""
    shape = (1, 16, 2, 256)
    base = torch.linspace(-1, 1, steps=8192, device=device, dtype=torch.float32).reshape(shape)
    inputs = [(base.roll(i, dims=-1)*0.5).to(torch.float16).detach().requires_grad_() for i in range(3)]
    reference = [value.detach().float().requires_grad_() for value in inputs]
    actual = function(*inputs, causal=True)
    if isinstance(actual, tuple):
        actual = actual[0]
    q, k, v = (value.transpose(1, 2) for value in reference)
    scores = q @ k.transpose(-2, -1) / 16
    mask = torch.ones((16,16), device=device, dtype=torch.bool).triu(1)
    expected = (scores.masked_fill(mask, float('-inf')).softmax(-1) @ v).transpose(1, 2)
    torch.testing.assert_close(actual.float(), expected, rtol=0.04, atol=0.04)
    actual.float().sum().backward()
    expected.sum().backward()
    for value, ref in zip(inputs, reference):
        torch.testing.assert_close(value.grad.float(), ref.grad, rtol=0.06, atol=0.06)


def check_runtime(number, indices):
    import torch
    if number == 2:
        from flash_attn import flash_attn_func
    else:
        from flash_attn_interface import flash_attn_func
    for index in indices:
        attention_smoke(torch, flash_attn_func, f'cuda:{index}')
        torch.cuda.synchronize(index)
        print(f'FlashAttention {number} GPU forward/backward verified on cuda:{index}', flush=True)


def runtime_probe(number, indices):
    code = ('from training.flash_wheel import check_runtime; '
            f'check_runtime({number}, {indices!r})')
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, text=True,
                            capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError('FlashAttention target GPU forward/backward failed: '
                           + (result.stderr or result.stdout or 'no child diagnostics').strip())
    if result.stdout:
        print(result.stdout.rstrip(), flush=True)
