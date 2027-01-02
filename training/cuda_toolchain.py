"""Read-only native build diagnostics. Never install or change OS packages."""
import argparse
import importlib
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
from tempfile import TemporaryDirectory

NINJA_PIN = "1.13.2"


def compatible(runtime, compiler):
    return compiler is not None and compiler[0] == runtime[0] and compiler >= runtime


def read_nvcc(path):
    if not path or not Path(path).is_file():
        return None, 'nvcc not found'
    try:
        output = subprocess.check_output([str(path), '--version'], text=True, stderr=subprocess.STDOUT,
                                         env=dict(os.environ, LC_ALL='C'), timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        return None, f'Could not run CUDA compiler {path} --version: {error}'
    match = re.search(r'\brelease (\d+)\.(\d+)', output)
    return (tuple(map(int, match.groups())), None) if match else (None, 'Unknown nvcc release')


def _ninja_probe(directory, env, scripts):
    executable = Path(directory)/'ninja'
    if not executable.is_file() or not os.access(executable, os.X_OK):
        return None
    # This exact environment goes to the native build's subprocess.
    paths = dict.fromkeys([str(executable.parent), *scripts, *env.get('PATH', os.defpath).split(os.pathsep)])
    build_env = dict(env, PATH=os.pathsep.join(p for p in paths if p))
    try:
        result = subprocess.run([str(executable), '--version'], env=build_env,
                                capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    version = result.stdout.strip()
    if result.returncode or not re.match(r'\d+\.\d+', version):
        return None
    return build_env, executable, version


def _report_ninja(result):
    build_env, executable, version = result
    target = executable.parent.parent
    if target.parent == _ninja_tools_root() and target.name.startswith('ninja-'):
        # FA2's setup_requires and FA3's install_requires reference Ninja
        # metadata. Expose only our no-deps tool target to the build child,
        # never add it to the active interpreter or write image site-packages.
        prior = build_env.get('PYTHONPATH')
        build_env['PYTHONPATH'] = os.pathsep.join([str(target), *([prior] if prior else [])])
    print(f'Ninja source build | {executable} ({version}) | '
          f'MAX_JOBS={build_env.get("MAX_JOBS", "auto")}, '
          f'NVCC_THREADS={build_env.get("NVCC_THREADS", "upstream default")}', flush=True)
    return build_env


def _ninja_tools_root():
    return Path(__file__).resolve().parents[1]/'.kai-build-tools'


def _install_ninja(env, scripts, installer, wheelhouse, root):
    # Never reinstall into the active image/venv: even if its Ninja metadata
    # exists but its executable is missing, a fresh target has no packages to
    # uninstall or replace. Publish only a verified, standalone tool.
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise RuntimeError(f'Unsafe Ninja tools directory: {root}')
    root.mkdir(mode=0o700, exist_ok=True)
    with TemporaryDirectory(prefix='.ninja-stage-', dir=root) as folder:
        staging = Path(folder)
        command = [*installer, '--target', str(staging), '--no-deps', '--only-binary=:all:']
        if wheelhouse is not None:
            command += ['--no-index', '--find-links', str(wheelhouse)]
        command.append(f'ninja=={NINJA_PIN}')
        clean = dict(env)
        # An explicit target is the only package destination. Do not consult
        # host pip config or inherited PYTHONPATH site packages.
        for key in ('PYTHONPATH', 'PYTHONHOME', 'PIP_TARGET', 'PIP_PREFIX', 'PIP_USER',
                    'UV_TARGET', 'UV_PREFIX', 'UV_SYSTEM_PYTHON'):
            clean.pop(key, None)
        clean.update(PIP_CONFIG_FILE=os.devnull, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
        print(f'No working Ninja found; installing only ninja=={NINJA_PIN} into {root} '
              '(no dependencies or image changes).', flush=True)
        try:
            subprocess.run(command, env=clean, check=True)
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError(f'Could not install project-local Ninja: {error}. '
                               'Provide a working Ninja or compatible offline wheel; no serial build started.') from error
        if _ninja_probe(staging/'bin', env, scripts) is None:
            raise RuntimeError('Ninja installation did not produce a working executable; '
                               'no serial build started. Check the wheel and build environment.')
        # Preserve existing cache entries (including broken ones); this unique
        # atomic directory rename also allows concurrent build invocations.
        target = root/f'ninja-{NINJA_PIN}-{staging.name.rsplit("-", 1)[-1]}'
        staging.rename(target)
    result = _ninja_probe(target/'bin', env, scripts)
    if result is None:
        raise RuntimeError('Project-local Ninja failed its final executable check; no serial build started.')
    return result


def ninja_build_env(env, *, installer=None, wheelhouse=None):
    """Find, install if necessary and expose a real Ninja executable.

    Package metadata is not sufficient: validate the actual executable, even
    if setup invoked an absolute .venv Python without activating its bin dir.
    Prefer already-installed active, inherited or system tools; otherwise use
    a private target-only installation. Never allow silent serial fallback.
    """
    scripts = [str(Path(sys.executable).absolute().parent), sysconfig.get_path('scripts')]
    candidates = list(scripts)
    try:
        importlib.invalidate_caches()
        package = importlib.import_module('ninja')
        if directory := getattr(package, 'BIN_DIR', None):
            candidates.append(str(directory))
    except (ImportError, OSError, RuntimeError, AttributeError):
        pass
    candidates.extend(env.get('PATH', os.defpath).split(os.pathsep))
    root = _ninja_tools_root()
    if root.is_dir() and not root.is_symlink():
        candidates.extend(str(folder/'bin') for folder in sorted(root.glob('ninja-*'))
                          if folder.is_dir() and not folder.is_symlink())
    checked = set()
    for candidate in candidates:
        if not candidate:
            continue
        directory = os.path.abspath(candidate)
        if directory in checked:
            continue
        checked.add(directory)
        if result := _ninja_probe(directory, env, scripts):
            return _report_ninja(result)
    if installer is not None:
        return _report_ninja(_install_ninja(env, scripts, installer, wheelhouse, root))
    raise RuntimeError(
        'No working Ninja executable found for the active Python or on PATH. '
        'An installed ninja Python package is not sufficient: its binary may be missing or broken. '
        'No serial build started; run a normal source setup to install a project-local Ninja.')


def installed_version(package):
    """Read the installed apt package version, never change apt state."""
    try:
        run = subprocess.run(['dpkg-query', '-W', '-f=${db:Status-Status} ${Version}', package],
                             capture_output=True, text=True, timeout=10, env=dict(os.environ, LC_ALL='C'))
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.fullmatch(r'installed (\S+)', run.stdout.strip())
    return match[1] if run.returncode == 0 and match else None


def apt_hint(torch_cuda):
    """NVIDIA Debian-package example based on the existing installed versions."""
    major, minor = torch_cuda.split('.')[:2]
    suffix = f'{major}-{minor}'
    packages = [f'cuda-nvcc-{suffix}', f'cuda-cudart-dev-{suffix}']
    runtime = [f'lib{name}-{suffix}' for name in ('cublas', 'cusparse', 'cusolver')]
    dev = [f'lib{name}-dev-{suffix}' for name in ('cublas', 'cusparse', 'cusolver')]
    # NVIDIA's runtime/dev library package versions generally match, but
    # only a successful dry-run may establish that these candidates exist.
    for name, library in zip(dev, runtime):
        current = installed_version(library)
        packages.append(f'{name}={current}' if current else name)
    show = shlex.join([*runtime, *dev, f'cuda-libraries-{suffix}'])
    plan = shlex.join(packages)
    return ('\nOn Ubuntu with the NVIDIA CUDA apt repository, inspect held packages and candidates first:\n'
            f'  apt-mark showhold\n  apt-cache policy {show}\n'
            'Try a read-only simulation for the missing development packages (not the full toolkit):\n'
            f'  LC_ALL=C apt-get -s install --no-install-recommends --no-remove {plan}\n'
            'If a pinned dev package is unavailable or the simulation is not zero upgrades/removals '
            '(including dependencies or downgrades), stop. Do not unhold, upgrade, replace drivers or remove '
            'packages. A dry-run is not proof of a successful compile. Use an ABI-matched prebuilt wheel '
            'or a separate compatible development environment if there is no safe plan.')


def compiler_hint(torch_cuda, cuda_home):
    code = ('import torch; from torch.utils.cpp_extension import CUDA_HOME; '
            'print("PyTorch CUDA:", torch.version.cuda); print("CUDA_HOME:", CUDA_HOME)')
    versioned = f'/usr/local/cuda-{torch_cuda}'
    hint = (f'\nCUDA_HOME: {cuda_home or "not found"}. '
            'nvidia-smi reports driver CUDA compatibility, not the installed CUDA toolkit or nvcc.\n'
            'Check the actual target environment and compiler:\n'
            '  nvidia-smi\n  command -v nvcc && nvcc --version\n'
            f'  {shlex.quote(sys.executable)} -c {shlex.quote(code)}\n'
            f'If {versioned}/bin/nvcc exists, select that toolkit with:\n'
            f'  export CUDA_HOME={versioned}\n  export PATH="$CUDA_HOME/bin:$PATH"\n'
            f'Use a matching CUDA {torch_cuda} toolkit and C++ compiler, '
            'or use --causal-wheel with a matching prebuilt wheel. '
            'Run ./kai doctor --toolchain for native build diagnostics.')
    if sys.platform.startswith('linux') and shutil.which('apt-get') and Path('/etc/os-release').is_file():
        try:
            ubuntu = re.search(r'^ID="?ubuntu"?$', Path('/etc/os-release').read_text(), re.M)
        except OSError:
            ubuntu = False
        if ubuntu:
            hint += apt_hint(torch_cuda)
    return hint


def check_compiler(torch_cuda, cuda_home):
    nvcc = Path(cuda_home)/'bin/nvcc' if cuda_home else None
    found, reason = read_nvcc(nvcc)
    needed = tuple(map(int, torch_cuda.split('.')[:2]))
    if not compatible(needed, found):
        detail = (f'CUDA compiler {nvcc} ({".".join(map(str, found))}) does not match PyTorch CUDA {torch_cuda}.'
                  if found else f'Building causal-conv1d from source requires a CUDA toolkit with nvcc '
                                f'matching PyTorch CUDA {torch_cuda}: {reason}.')
        raise RuntimeError(detail + compiler_hint(torch_cuda, cuda_home))
    return '.'.join(map(str, found))


def dev_probe(cuda_home):
    """Compile and link a tiny development probe; no GPU execution or package writes.

    This confirms selected headers/linker inputs, not the actual KAI wheel,
    PyTorch extension ABI or GPU execution. Keep it opt-in and bounded.
    """
    source = '''#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <cusolverDn.h>
int main() {
    cublasHandle_t b; cusparseHandle_t s; cusolverDnHandle_t d;
    return int(cudaFree(nullptr)) + int(cublasCreate(&b)) +
           int(cusparseCreate(&s)) + int(cusolverDnCreate(&d));
}
'''
    nvcc = str(Path(cuda_home)/'bin/nvcc')
    with TemporaryDirectory(prefix='kai-cuda-dev-') as folder:
        path = Path(folder)/'probe.cu'
        path.write_text(source, encoding='utf-8')
        command = [nvcc, str(path), '-o', str(Path(folder)/'probe'),
                   '-lcudart', '-lcublas', '-lcusparse', '-lcusolver']
        if os.environ.get('CC'):
            command += ['-ccbin', os.environ['CC']]
        try:
            run = subprocess.run(command, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError(f'CUDA header/link probe could not finish: {error}') from error
        if run.returncode:
            raise RuntimeError('CUDA header/link probe failed: ' + (run.stderr or run.stdout).strip())


def main(argv):
    """Independent toolchain Doctor route, including partially configured environments."""
    parser = argparse.ArgumentParser(prog='kai doctor', description=__doc__)
    parser.add_argument('--toolchain', action='store_true', required=True)
    parser.add_argument('--compile-probe', action='store_true',
                        help='also compile/link a tiny CUDA development probe (60s timeout, never run it)')
    parser.add_argument('--json', '--output', dest='output', type=Path, help='save diagnostic result')
    args = parser.parse_args(argv)
    report = dict(status='passed', environment={'python': {'version': sys.version.split()[0],
                                                          'executable': sys.executable}}, checks=[])
    def record(name, status, detail):
        report['checks'].append(dict(name=name, status=status, detail=detail))
        print(f'{name} | {status.upper()}: {detail}', flush=True)
        if status == 'failed':
            report['status'] = 'failed'
    try:
        import torch
        from .dependency_profiles import profile_for_runtime
        profile = profile_for_runtime(torch_version=torch.__version__)
        cuda = torch.version.cuda
        report['environment']['torch'] = dict(version=torch.__version__, cuda=cuda)
        if not cuda:
            raise RuntimeError('Active PyTorch is CPU-only.')
        backend = 'cu' + cuda.replace('.', '')
        if backend not in profile.cuda_backends or torch.__version__ not in (
                profile.torch, f'{profile.torch}+{backend}'):
            raise RuntimeError(f'PyTorch CUDA build {cuda} does not match the {profile.name} profile.')
        record('PyTorch CUDA build', 'passed', f'{torch.__version__} ({profile.name}), CUDA {cuda}')
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as error:
        record('PyTorch CUDA build', 'failed', str(error))
    else:
        try:
            from .setup_environment import driver_cuda
            driver = driver_cuda()
            reported = '.'.join(map(str, driver))
            if driver < tuple(map(int, cuda.split('.')[:2])):
                record('Driver API', 'failed', f'{reported} is below the setup requirement for CUDA {cuda}')
            else:
                record('Driver API', 'passed', reported)
        except ValueError as error:
            record('Driver API', 'skipped', str(error))
        try:
            from torch.utils.cpp_extension import CUDA_HOME
            compiler = check_compiler(cuda, CUDA_HOME)
            record('nvcc', 'passed', f'{CUDA_HOME}/bin/nvcc ({compiler}); '
                   'version compatible, not proof of a successful native build')
        except (RuntimeError, ImportError, OSError) as error:
            record('nvcc', 'failed', str(error))
        else:
            try:
                compiler_cmd = shlex.split(os.environ.get('CXX', 'c++'))
            except ValueError:
                compiler_cmd = []
            cxx = shutil.which(compiler_cmd[0]) if compiler_cmd else None
            record('Host C++', 'passed' if cxx else 'failed', cxx or 'C++ compiler not found; configure CXX')
            if args.compile_probe:
                try:
                    dev_probe(CUDA_HOME)
                    record('CUDA header/link probe', 'passed', 'development headers and linker passed; no GPU code was run')
                except RuntimeError as error:
                    record('CUDA header/link probe', 'failed', str(error) + compiler_hint(cuda, CUDA_HOME))
            else:
                record('CUDA header/link probe', 'skipped', 'use --compile-probe to check development headers/linker')
    record('Safe source extraction', 'passed' if hasattr(tarfile, 'data_filter') else 'failed',
           'tarfile.data_filter available' if hasattr(tarfile, 'data_filter')
           else 'update to a patched Python release (do not disable extraction protection)')
    record('Native wheel and GPU execution', 'skipped',
           'not checked by toolchain Doctor; complete setup with a matching wheel, then run normal Doctor')
    if report['status'] == 'passed' and any(c['status'] == 'skipped' for c in report['checks']):
        report['status'] = 'partial'
    if args.output:
        from .validation.report import atomic_json
        atomic_json(args.output, report)
    if report['status'] == 'failed':
        parser.exit(1, 'Native build prerequisites incomplete. A compatible prebuilt wheel may still work.\n')
    return report
