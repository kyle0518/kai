"""Exercise setup's real CLI without downloading GPU wheels or requiring a GPU."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import venv

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform == 'linux' and sys.version_info[:2] == (3, 12), 'Linux Python 3.12 setup')
class UVSetupTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(prefix='kai uv ')))
        (self.root/'training').mkdir()
        for name in ('setup-uv.sh', 'setup_environment.py', 'dependency_profiles.py', 'cuda_toolchain.py',
                     'requirements-sft.txt', 'requirements-sft-legacy.txt'):
            shutil.copy(ROOT/'training'/name, self.root/'training')
        for name in ('requirements.txt', 'requirements-legacy.txt'):
            shutil.copy(ROOT/name, self.root)
        self.bin = self.root/'bin'
        self.bin.mkdir()
        self.trace = self.root/'uv.log'
        (self.root/'training/gpu_kernels.py').write_text(
            'import os, pathlib, sys\nwith pathlib.Path(os.environ["TRACE"]).open("a") as out:\n'
            '    print("gpu-kernels", *sys.argv[1:], file=out)\n')
        self.fixture = ROOT/'tests/fixtures/setup_image.py'
        self.fake('uv', """printf '%s\\n' "$*" >> "$TRACE"
if [ "$1" = venv ]; then
    shift
    seeded=no
    if [ "$1" = --seed ]; then
        seeded=yes
        shift
    fi
    requested="$2"
    case "$requested" in
        3.12) executable="$TEST_PYTHON";;
        3.10) executable="$TEST_LEGACY_PYTHON";;
        *) executable="$requested";;
    esac
    if [ "$seeded" = yes ]; then
        "$executable" -m venv .venv
    else
        "$executable" -m venv --without-pip .venv
    fi
elif [ "$1" = pip ]; then
    for arg in "$@"; do last="$arg"; done
    .venv/bin/python "$TEST_FIXTURE" .venv "${last#torch==}"
fi
""")
        self.fake('nvidia-smi', """[ "${CUDA_RESULT:-}" != fail ] || exit 9
printf '| NVIDIA-SMI 570.00  Driver Version: 570.00 CUDA Version: %s |\\n' "$CUDA_RESULT"
""")
        self.fake('nvcc', """[ -n "${NVCC_RESULT:-}" ] || exit 9
printf 'Cuda compilation tools, release %s, V%s\\n' "$NVCC_RESULT" "$NVCC_RESULT"
""")
        self.env = {**os.environ, 'PATH': str(self.bin)+os.pathsep+os.environ['PATH'],
                    'TEST_PYTHON': sys.executable, 'TEST_FIXTURE': str(self.fixture),
                    'TRACE': str(self.trace), 'PIP_NO_INDEX': '1',
                    'CUDA_HOME': str(self.root/'fake-cuda')}
        (self.root/'fake-cuda/bin').mkdir(parents=True)
        shutil.copy(self.bin/'nvcc', self.root/'fake-cuda/bin/nvcc')

    def fake(self, name, body):
        path = self.bin/name
        path.write_text('#!/bin/sh\n'+body, encoding='utf-8')
        path.chmod(0o755)

    def run_setup(self, driver, *args):
        return subprocess.run(['bash', str(self.root/'training/setup-uv.sh'), *args],
                              cwd=self.bin, env={**self.env, 'CUDA_RESULT': driver},
                              text=True, capture_output=True)

    def legacy_python(self):
        python = os.environ.get('KAI_TEST_LEGACY_PYTHON') or shutil.which('python3.10')
        if not python:
            self.skipTest('requires an already installed CPython 3.10 (KAI_TEST_LEGACY_PYTHON)')
        self.assertEqual(subprocess.check_output(
            [python, '-c', 'import sys; print(sys.version_info[:2])'], text=True).strip(), '(3, 10)')
        self.env['TEST_LEGACY_PYTHON'] = str(python)
        return python

    def make_image(self, version, python=None):
        image = self.root/'image'
        python = python or sys.executable
        subprocess.run([python, '-m', 'venv', '--without-pip', str(image)], check=True)
        subprocess.run([python, str(self.fixture), str(image), version], check=True)
        return image/'bin/python'

    def test_picks_published_wheel_and_installs_into_the_checkout(self):
        for driver, backend, args in [('12.8', 'cu126', ()), ('12.9', 'cu126', ()),
                                      ('13.2', 'cu130', ()), ('fail', 'cpu', ('--cpu',))]:
            with self.subTest(driver=driver):
                result = self.run_setup(driver, '--no-reuse-image', *args)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                self.assertIn('source .venv/bin/activate', result.stdout)
                calls = self.trace.read_text().splitlines()
                last = [c for c in calls if c.startswith('pip install')][-1]
                self.assertEqual(calls[-1], 'gpu-kernels --uv' if backend != 'cpu' else last)
                self.assertIn(f'--python .venv/bin/python --torch-backend={backend}', last)
                self.assertTrue(last.endswith('+'+backend))
                if backend != 'cpu':
                    before = self.trace.read_text()
                    incompatible = self.run_setup(driver, '--cpu')
                    self.assertNotEqual(incompatible.returncode, 0)
                    self.assertIn('Move it aside', incompatible.stderr)
                    self.assertEqual(self.trace.read_text(), before)
                    shutil.rmtree(self.root/'.venv')
        self.assertEqual(self.trace.read_text().count('venv --python 3.12 .venv'), 4)
        activated = subprocess.check_output(
            ['bash', '-c', 'source .venv/bin/activate && python -c "import sys; print(sys.prefix)"'],
            cwd=self.root, env=self.env, text=True).strip()
        self.assertEqual(Path(activated), self.root/'.venv')

    def test_causal_wheel_passes_one_file_without_disabling_package_indexes(self):
        file = self.bin/'already built wheel'
        file.touch()
        result = self.run_setup('13.2', '--no-reuse-image', '--causal-wheel', file.name)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertTrue(self.trace.read_text().endswith(f'gpu-kernels --uv --causal-wheel {file}\n'))
        self.assertNotIn('--no-index', self.trace.read_text())
        before = self.trace.read_text()
        failed = self.run_setup('13.2', '--cpu', '--causal-wheel', file.name)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn('--cpu', failed.stderr)
        self.assertEqual(self.trace.read_text(), before)

    def test_cuda_base_then_explicit_wheel_reuses_identical_environment(self):
        wheel = self.bin/'my causal wheel.whl'
        wheel.touch()
        prepared = self.run_setup('13.2', '--no-reuse-image', '--skip-kernels')
        self.assertEqual(prepared.returncode, 0, prepared.stdout+prepared.stderr)
        self.assertIn('GPU kernel setup was skipped', prepared.stdout)
        self.assertIn('.venv/bin/python -m training.build_causal_conv1d_wheel', prepared.stdout)
        first = self.trace.read_text().splitlines()
        self.assertEqual(len(first), 2)
        self.assertEqual(first[0], 'venv --python 3.12 .venv')
        self.assertIn('--torch-backend=cu130', first[1])
        complete = self.run_setup('13.2', '--causal-wheel', wheel.name)
        self.assertEqual(complete.returncode, 0, complete.stdout+complete.stderr)
        self.assertEqual(self.trace.read_text().splitlines(),
                         [*first, first[1], f'gpu-kernels --uv --causal-wheel {wheel}'])

    def test_skip_kernels_conflicts_fail_before_install(self):
        wheel = self.bin/'ready.whl'
        wheel.touch()
        for flags in (('--cpu', '--skip-kernels'),
                      ('--skip-kernels', '--causal-wheel', wheel.name),
                      ('--causal-wheel', wheel.name, '--skip-kernels')):
            with self.subTest(flags=flags):
                result = self.run_setup('12.8', *flags)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('--skip-kernels', result.stderr)
                self.assertFalse(self.trace.exists())
        help_result = self.run_setup('fail', '--help')
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn('--skip-kernels', help_result.stdout)
        self.assertIn('.venv/bin/python -m training.build_causal_conv1d_wheel', help_result.stdout)

    def test_gpu_failures_and_broken_venv_do_not_install_anything(self):
        for driver, msg in [('12.5', 'CUDA 12.6 or newer'), ('N/A', 'did not report a CUDA version'),
                            ('fail', 'Cannot see an NVIDIA GPU')]:
            with self.subTest(driver=driver):
                result = self.run_setup(driver)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(msg, result.stderr)
        old = self.root/'.venv'
        old.mkdir()
        (old/'keep-me').touch()
        result = self.run_setup('12.8')
        self.assertIn('not a working checkout-local environment', result.stderr)
        self.assertTrue((old/'keep-me').exists())
        self.assertFalse(self.trace.exists())

    def test_public_launcher_prefers_checkout_venv_in_a_new_shell(self):
        shutil.copy(ROOT/'kai', self.root)
        (self.root/'training/cli.py').write_text('import sys\ndef main(**kwargs): print(sys.prefix)\n')
        venv.EnvBuilder(with_pip=False).create(self.root/'.venv')
        venv.EnvBuilder(with_pip=False).create(self.root/'external')
        env = {key: val for key, val in self.env.items() if key not in ('CONDA_PREFIX', 'VIRTUAL_ENV')}
        for python, expected in ((sys._base_executable, '.venv'),
                                 (str(self.root/'external/bin/python'), 'external')):
            with self.subTest(environment=expected):
                output = subprocess.check_output([python, str(self.root/'kai')], cwd=self.bin, env=env, text=True)
                self.assertEqual(Path(output.strip()), self.root/expected)

    def test_driver13_toolkit12_prefers_cu126_and_explicit_override(self):
        self.env['NVCC_RESULT'] = '12.8'
        result = self.run_setup('13.2', '--no-reuse-image', '--skip-kernels')
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertIn('--torch-backend=cu126', self.trace.read_text())
        self.assertIn('toolkit nvcc: 12.8', result.stdout)
        before = self.trace.read_text()
        denied = self.run_setup('13.2', '--cuda-backend', 'cu130')
        self.assertNotEqual(denied.returncode, 0)
        self.assertEqual(self.trace.read_text(), before)
        shutil.rmtree(self.root/'.venv')
        override = self.run_setup('13.2', '--cuda-backend', 'cu130', '--no-reuse-image', '--skip-kernels')
        self.assertEqual(override.returncode, 0, override.stdout+override.stderr)
        self.assertIn('Warning', override.stdout)
        self.assertIn('--torch-backend=cu130', self.trace.read_text())

    def test_compatible_image_overlay_reuses_imported_torch_and_keeps_source_pristine(self):
        source = self.make_image('2.12.0+cu126')
        self.env['NVCC_RESULT'] = '12.8'
        self.env['PATH'] = str(source.parent)+os.pathsep+self.env['PATH']
        self.env['VIRTUAL_ENV'] = str(source.parent.parent)
        result = self.run_setup('13.2', '--skip-kernels')
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        record = json.loads((self.root/'.venv/kai-image.json').read_text())
        self.assertEqual(record['torch'], '2.12.0+cu126')
        self.assertIn('Reusing image PyTorch', result.stdout)
        calls = self.trace.read_text().splitlines()
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0].startswith('venv --python '))
        self.assertNotIn('pip install', self.trace.read_text())
        origin = subprocess.check_output([str(self.root/'.venv/bin/python'), '-c',
                                         'import torch;print(torch.__file__)'], env=self.env, text=True).strip()
        self.assertTrue(Path(origin).is_relative_to(source.parent.parent))
        before = self.trace.read_text()
        again = self.run_setup('13.2', '--causal-wheel', str(self.bin/'wheel.whl'))
        self.assertNotEqual(again.returncode, 0)
        self.assertEqual(self.trace.read_text(), before)
        (self.bin/'wheel.whl').touch()
        again = self.run_setup('13.2', '--causal-wheel', str(self.bin/'wheel.whl'))
        self.assertEqual(again.returncode, 0, again.stdout+again.stderr)
        self.assertTrue(self.trace.read_text().endswith(f'gpu-kernels --causal-wheel {self.bin/"wheel.whl"}\n'))
        self.assertNotIn('gpu-kernels --uv', self.trace.read_text())
        shutil.copy(ROOT/'kai', self.root)
        (self.root/'training/cli.py').write_text('import sys\ndef main(**kwargs): print(sys.prefix)\n')
        observed = subprocess.check_output([str(source), str(self.root/'kai')], env=self.env, text=True).strip()
        self.assertEqual(Path(observed), self.root/'.venv')

    def test_incompatible_image_requires_isolated_fallback_and_never_changes_source(self):
        source = self.make_image('2.11.0+cu126')
        result = self.run_setup('13.2', '--reuse-image', '--image-python', str(source))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('not the pinned', result.stderr)
        self.assertFalse(self.trace.exists())
        fallback = self.run_setup('13.2', '--image-python', str(source), '--skip-kernels')
        self.assertEqual(fallback.returncode, 0, fallback.stdout+fallback.stderr)
        self.assertIn('image Python is unchanged', fallback.stdout)
        self.assertIn('torch==2.12.0+cu130', self.trace.read_text())
        version = subprocess.check_output([str(source), '-c', 'import torch;print(torch.__version__)'], text=True)
        self.assertEqual(version.strip(), '2.11.0+cu126')

    def test_prebuild_prefers_toolkit_over_incompatible_image_cuda_family(self):
        source = self.make_image('2.12.0+cu130')
        self.env['NVCC_RESULT'] = '12.8'
        result = self.run_setup('13.2', '--image-python', str(source), '--skip-kernels')
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertIn('installed toolkit matches cu126', result.stdout)
        self.assertIn('torch==2.12.0+cu126', self.trace.read_text())
        self.assertFalse((self.root/'.venv/kai-image.json').exists())

    def test_strict_reuse_preserves_compatible_image_with_mismatched_compiler(self):
        source = self.make_image('2.12.0+cu130')
        self.env['NVCC_RESULT'] = '12.8'
        result = self.run_setup('13.2', '--reuse-image', '--image-python', str(source), '--skip-kernels')
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertIn('Native build readiness is not certified', result.stdout)
        self.assertIn('active nvcc is missing or does not match', result.stdout)
        self.assertEqual(json.loads((self.root/'.venv/kai-image.json').read_text())['torch'], '2.12.0+cu130')
        self.assertNotIn('pip install', self.trace.read_text())

    def _export_after_reuse(self, python, version, compiler, transformer):
        import hashlib
        import tarfile
        import io
        from training import build_causal_conv1d_wheel as exporter
        source = self.make_image(version, python)
        sites = source.parent.parent / 'lib' / ('python3.10' if version.startswith('2.11') else 'python3.12') / 'site-packages'
        # Provide inherited native package metadata and the exact CUDA_HOME
        # selection of the fake Torch image. Do not touch actual Torch/GPU.
        for package, pin in (('nvidia_cublas_cu12', '12.8.4.1'), ('triton', '3.6.0')):
            info = sites/f'{package}-{pin}.dist-info'
            info.mkdir()
            (info/'METADATA').write_text(f'Name: {package.replace("_", "-")}\nVersion: {pin}\n')
        (sites/'torch/utils').mkdir()
        (sites/'torch/utils/__init__.py').touch()
        (sites/'torch/utils/cpp_extension.py').write_text('import os\nCUDA_HOME = os.environ.get("CUDA_HOME")\n')
        def snapshot():
            return {str(p.relative_to(sites)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sites.rglob('*') if p.is_file()}
        before = snapshot()
        prepared = self.run_setup('13.2', '--reuse-image', '--image-python', str(source), '--skip-kernels')
        self.assertEqual(prepared.returncode, 0, prepared.stdout+prepared.stderr)
        initial_trace = self.trace.read_text()
        self.assertNotIn('pip install', initial_trace)
        # Use the actual module entry point and an exact hash-pinned synthetic
        # source. Fake only the pip boundary/native output so no CUDA/index
        # access is necessary. Retain the actual overlay identity probes.
        for name in ('build_causal_conv1d_wheel.py', 'gpu_kernels.py', 'wheel_arch.py',
                     'stdlib_compat.py', 'cpu_resources.py'):
            shutil.copy(ROOT/'training'/name, self.root/'training')
        archive = self.root/'source.tar.gz'
        with tarfile.open(archive, 'w:gz') as tar:
            content = b'# source fixture'
            member = tarfile.TarInfo(exporter.SOURCE_NAME + '/setup.py')
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))
        path = self.root/'training/build_causal_conv1d_wheel.py'
        path.write_text(path.read_text().replace(exporter.SOURCE_SHA256,
                        hashlib.sha256(archive.read_bytes()).hexdigest()))
        overlay_sites = self.root/'.venv/lib'/sites.parent.name/'site-packages'
        # Broken metadata is present but its executable is absent; PATH is
        # isolated from the host Ninja. The real source entry point must
        # repair only a checkout-local target and preserve image identity.
        (overlay_sites/'ninja').mkdir()
        (overlay_sites/'ninja/__init__.py').write_text(f'BIN_DIR = {str(self.root/".venv/bin")!r}\n')
        (overlay_sites/'ninja-1.13.2.dist-info').mkdir()
        (overlay_sites/'ninja-1.13.2.dist-info/METADATA').write_text('Name: ninja\nVersion: 1.13.2\n')
        (overlay_sites/'pip/__main__.py').write_text(r"""import json, os, pathlib, subprocess, sys, zipfile
args = sys.argv[1:]
with open(os.environ["TRACE"], "a") as trace:
    trace.write("image-pip " + json.dumps(args) + "\n")
if args[0] == "install":
    assert "--no-deps" in args
    if "--target" in args:
        assert "--only-binary=:all:" in args
        assert args[-1] == "ninja==1.13.2"
        target = pathlib.Path(args[args.index("--target")+1])
        assert target.parent.name == ".kai-build-tools"
        (target / "bin").mkdir()
        binary = target / "bin/ninja"
        binary.write_text("#!/bin/sh\n echo 1.13.2\n")
        binary.chmod(0o755)
    else:
        assert "ninja" not in args
        path = pathlib.Path(args[args.index("-c")+1])
        with open(os.environ["TRACE"], "a") as trace:
            trace.write(path.read_text())
elif args[0] == "wheel":
    assert "--no-deps" in args and "--no-build-isolation" in args
    ninja_version = subprocess.check_output(["ninja", "--version"], text=True).strip()
    with open(os.environ["TRACE"], "a") as trace:
        trace.write("build ninja " + ninja_version + "\n")
    tag = "1.7.0+" + os.environ["CAUSAL_CONV1D_LOCAL_VERSION"]
    dest = pathlib.Path(args[args.index("--wheel-dir")+1])
    with zipfile.ZipFile(dest / ("causal_conv1d-" + tag + "-fixture.whl"), "w") as wheel:
        wheel.writestr("causal_conv1d_cuda.so", b"fixture")
        wheel.writestr("causal_conv1d-" + tag + ".dist-info/METADATA",
                       "Name: causal-conv1d\nVersion: " + tag + "\n")
else:
    raise RuntimeError("unexpected pip call")
""")
        exported = subprocess.run([str(self.root/'.venv/bin/python'), '-m',
                                   'training.build_causal_conv1d_wheel', '--source-archive', str(archive),
                                   '--output', 'wheelhouse', '--jobs', '1'],
                                  cwd=self.root, env={**self.env, 'NVCC_RESULT': compiler, 'PATH': str(self.bin),
                                                      'PYTHONDONTWRITEBYTECODE': '1'},
                                  text=True, capture_output=True)
        self.assertEqual(exported.returncode, 0, exported.stdout+exported.stderr)
        trace = self.trace.read_text()[len(initial_trace):]
        self.assertIn('image-pip ["install"', trace)
        self.assertIn('image-pip ["wheel"', trace)
        self.assertIn('torch==='+version, trace)
        self.assertIn('nvidia-cublas-cu12===12.8.4.1', trace)
        self.assertIn('triton===3.6.0', trace)
        self.assertIn('transformers==='+transformer, trace)
        self.assertIn('build ninja 1.13.2', trace)
        self.assertEqual(trace.count('"--target"'), 1)
        self.assertFalse((self.root/'.venv/bin/ninja').exists())
        self.assertTrue(any((self.root/'.kai-build-tools').glob('ninja-*/bin/ninja')))
        # Reuse a working system/PATH executable instead of repairing again,
        # even though the active Ninja package is still broken.
        self.fake('ninja', 'printf "1.11.1\\n"')
        start = self.trace.read_text()
        reused = subprocess.run([str(self.root/'.venv/bin/python'), '-m',
                                 'training.build_causal_conv1d_wheel', '--source-archive', str(archive),
                                 '--output', 'system-wheelhouse', '--jobs', '1'],
                                cwd=self.root, env={**self.env, 'NVCC_RESULT': compiler, 'PATH': str(self.bin),
                                                    'PYTHONDONTWRITEBYTECODE': '1'},
                                text=True, capture_output=True)
        self.assertEqual(reused.returncode, 0, reused.stdout+reused.stderr)
        extra = self.trace.read_text()[len(start):]
        self.assertIn('build ninja 1.11.1', extra)
        self.assertNotIn('"--target"', extra)
        self.assertNotIn('uv', trace.replace(str(self.root), ''))
        self.assertEqual(before, snapshot())
        info = json.loads(next((self.root/'wheelhouse').glob('*.whl.json')).read_text())
        self.assertEqual((info['torch'], info['nvcc']), (version, compiler))
        shadow = self.root/'shadow'
        (shadow/'torch').mkdir(parents=True)
        shutil.copy(sites/'torch/__init__.py', shadow/'torch/__init__.py')
        trace_before = self.trace.read_text()
        blocked = subprocess.run([str(self.root/'.venv/bin/python'), '-m',
                                  'training.build_causal_conv1d_wheel', '--source-archive', str(archive),
                                  '--output', 'blocked-wheelhouse'], cwd=self.root,
                                 env={**self.env, 'NVCC_RESULT': compiler, 'PYTHONPATH': str(shadow),
                                      'PYTHONDONTWRITEBYTECODE': '1'}, text=True, capture_output=True)
        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn('different PyTorch than the protected image', blocked.stderr)
        self.assertEqual(self.trace.read_text(), trace_before)
        self.assertFalse((self.root/'blocked-wheelhouse').exists())

    def test_primary_image_overlay_exports_via_inherited_pip(self):
        self._export_after_reuse(sys.executable, '2.12.0+cu130', '13.0', '5.27.1')

    def test_legacy_image_overlay_exports_via_inherited_pip(self):
        self._export_after_reuse(self.legacy_python(), '2.11.0+cu128', '12.8', '5.20.2')

    def _flash_export_after_reuse(self, python, version, backend, compiler, cap):
        import hashlib
        import packaging
        source = self.make_image(version, python)
        sites = source.parent.parent/'lib'/('python3.10' if version.startswith('2.11') else 'python3.12')/'site-packages'
        shutil.copytree(Path(packaging.__file__).parent, sites/'packaging')
        with (sites/'torch/__init__.py').open('a') as file:
            file.write(f'cuda.get_device_capability = lambda index: {cap!r}\n')
        (sites/'torch/utils').mkdir()
        (sites/'torch/utils/__init__.py').touch()
        (sites/'torch/utils/cpp_extension.py').write_text('import os\nCUDA_HOME = os.environ.get("CUDA_HOME")\n')
        for package,pin in (('nvidia_cublas_cu12','12.8.4.1'),('triton','3.6.0')):
            info=sites/f'{package}-{pin}.dist-info'
            info.mkdir()
            (info/'METADATA').write_text(f'Name: {package.replace("_","-")}\nVersion: {pin}\n')
        def snapshot():
            return {str(p.relative_to(sites)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sites.rglob('*') if p.is_file()}
        before=snapshot()
        prepared=self.run_setup('13.2','--reuse-image','--image-python',str(source),'--skip-kernels')
        self.assertEqual(prepared.returncode,0,prepared.stdout+prepared.stderr)
        gpu_stub = (self.root/'training/gpu_kernels.py').read_text()
        for name in ('build_flash_attention_wheel.py','flash_setup.py','flash_wheel.py','gpu_kernels.py',
                     'wheel_arch.py','stdlib_compat.py','cpu_resources.py'):
            shutil.copy(ROOT/'training'/name,self.root/'training')
        overlay=self.root/'.venv/lib'/sites.parent.name/'site-packages'
        (overlay/'pip/__main__.py').write_text(r"""import json, os, pathlib, sys, zipfile, subprocess
args=sys.argv[1:]
with open(os.environ["TRACE"],"a") as trace:
    trace.write("flash-pip "+json.dumps(args)+"\n")
if "--version" in args:
    print("pip fixture")
elif args[0]=="install":
    wheel=args[-1]
    if wheel.endswith(".whl"):
        assert "--only-binary=:all:" in args
    elif "--only-binary=:all:" in args and wheel in ("einops","ninja","packaging"):
        pass
    else:
        if wheel not in ("flash-linear-attention[cuda]==0.6.2","liger-kernel==0.8.7") and "-r" not in args:
            assert "--no-deps" in args
        constraint=pathlib.Path(args[args.index("-c")+1])
        with open(os.environ["TRACE"],"a") as trace:
            trace.write(constraint.read_text())
elif args[0]=="wheel":
    assert "--no-build-isolation" in args and "--no-deps" in args
    assert subprocess.check_output(["ninja","--version"],text=True).strip()=="1.13.2"
    number=3 if "subdirectory=hopper" in args[-1] else 2
    package="flash_attn_3" if number==3 else "flash_attn"
    pin="3.0.0b1" if number==3 else "2.8.3.post2"
    ver=pin+"+"+os.environ["FLASH_ATTN_LOCAL_VERSION"]
    interp="cp"+str(sys.version_info.major)+str(sys.version_info.minor)
    tag="cp39-abi3-linux_x86_64" if number==3 else interp+"-"+interp+"-linux_x86_64"
    folder=package+"-"+ver+".dist-info"
    path=pathlib.Path(args[args.index("--wheel-dir")+1])/(package+"-"+ver+"-"+tag+".whl")
    with zipfile.ZipFile(path,"w") as wheel:
        wheel.writestr("flash_attn_3/_C.abi3.so" if number==3 else "flash_attn_2_cuda.so",b"fixture")
        deps=["torch","einops"]+(["packaging","ninja"] if number==3 else [])
        wheel.writestr(folder+"/METADATA","Name: "+package.replace("_","-")+"\nVersion: "+ver+"\n"
                       +"".join("Requires-Dist: "+dep+"\n" for dep in deps))
        wheel.writestr(folder+"/WHEEL","Root-Is-Purelib: false\nTag: "+tag+"\n")
else:
    raise RuntimeError("unexpected pip call")
""")
        self.fake('ninja','printf "1.13.2\\n"')
        env={**self.env,'PATH':str(self.bin),'NVCC_RESULT':compiler,'CUDA_RESULT':'13.2',
             'MAX_JOBS':'1','NVCC_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
        command=[str(self.root/'.venv/bin/python'),'-m','training.build_flash_attention_wheel',
                 '--backend',backend,'--output','wheelhouse']
        result=subprocess.run(command,cwd=self.root,env=env,text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        wheel=next((self.root/'wheelhouse').glob('*.whl'))
        info=json.loads((wheel.parent/(wheel.name+'.json')).read_text())
        self.assertEqual(info['identity']['torch'],version)
        self.assertEqual(info['identity']['backend'],int(backend[-1]))
        self.assertEqual(info['sha256'],hashlib.sha256(wheel.read_bytes()).hexdigest())
        trace=self.trace.read_text()
        self.assertEqual(trace.count('flash-pip ["wheel"'),1)
        self.assertIn('nvidia-cublas-cu12===12.8.4.1',trace)
        self.assertIn('triton===3.6.0',trace)
        # No nvcc is needed to reuse the exact stored artifact.
        again=subprocess.run(command,cwd=self.root,env={**env,'NVCC_RESULT':''},
                             text=True,capture_output=True)
        self.assertEqual(again.returncode,0,again.stdout+again.stderr)
        self.assertIn('Reusing verified FlashAttention wheel',again.stdout)
        self.assertEqual(self.trace.read_text(),trace)
        # Automatic setup's same cache path installs the verified wheel and
        # cannot start a compile or fetch a different release.
        code=f"""import torch, sys
from pathlib import Path
from training import flash_setup
def fail(*args): raise RuntimeError("compiler called despite matching cache")
flash_setup.install_one({int(backend[-1])},torch,{version!r},[{cap!r}],
                        [sys.executable,"-m","pip","install"],wheelhouse=None,
                        flash_wheelhouse=Path("wheelhouse"),check_compiler=fail)
"""
        install=subprocess.run([command[0],'-c',code],cwd=self.root,env={**env,'NVCC_RESULT':''},
                               text=True,capture_output=True)
        self.assertEqual(install.returncode,0,install.stdout+install.stderr)
        self.assertIn(wheel.name,self.trace.read_text())
        self.assertEqual(self.trace.read_text().count('flash-pip ["wheel"'),1)
        # Run the actual gpu_kernels parser/installer using fake GPU and package
        # witness boundaries, but real explicit artifact/metadata/SHA checks.
        explicit_code=r'''import sys, subprocess
from types import SimpleNamespace
from training import gpu_kernels as k, flash_setup as f
from importlib.metadata import version
known={"causal-conv1d":k.CAUSAL,"flash-linear-attention":k.FLA,"fla-core":k.FLA,"liger-kernel":k.LIGER}
k.version=lambda name: known[name] if name in known else version(name)
k._install_causal=lambda *a,**kw: None
f.import_probe=lambda n: print("fixture import",n)
f.flash_wheel.runtime_probe=lambda n,idx: print("fixture GPU probe",n,idx)
def fail(*a,**kw): raise RuntimeError("automatic FlashAttention fallback called")
f.install_optional=fail
run=subprocess.run
def invoke(command,**kwargs):
    if "--check-package" in command:
        return SimpleNamespace(returncode=0)
    return run(command,**kwargs)
k.subprocess.run=invoke
k.main(["--flash-wheel",sys.argv[1]])
'''
        explicit=subprocess.run([command[0],'-c',explicit_code,str(wheel)],cwd=self.root,
                                env={**env,'NVCC_RESULT':''},text=True,capture_output=True)
        self.assertEqual(explicit.returncode,0,explicit.stdout+explicit.stderr)
        self.assertIn('Explicit FlashAttention',explicit.stdout)
        self.assertIn('fixture GPU probe '+backend[-1],explicit.stdout)
        self.assertIn('--force-reinstall',self.trace.read_text())
        self.assertEqual(self.trace.read_text().count('flash-pip ["wheel"'),1)
        corrupted=self.root/'bad-flash.whl'
        shutil.copyfile(wheel,corrupted)
        info_copy=json.loads((wheel.parent/(wheel.name+'.json')).read_text())
        info_copy['sha256']='0'*64
        corrupted.with_name(corrupted.name+'.json').write_text(json.dumps(info_copy))
        trace_before=self.trace.read_text()
        rejected=subprocess.run([command[0],'-c',explicit_code,str(corrupted)],cwd=self.root,
                                env={**env,'NVCC_RESULT':''},text=True,capture_output=True)
        self.assertNotEqual(rejected.returncode,0)
        self.assertIn('SHA-256 mismatch',rejected.stderr)
        self.assertEqual(self.trace.read_text(),trace_before)
        # Actual shell setup forwards both explicit files on this profile;
        # replace only the kernel entrypoint with the existing trace fixture
        # so it does not attempt training or a real CUDA extension installation.
        (self.root/'training/gpu_kernels.py').write_text(gpu_stub)
        causal=self.root/'causal.whl'
        causal.touch()
        finish=self.run_setup('13.2','--reuse-image','--causal-wheel',str(causal),'--flash-wheel',str(wheel))
        self.assertEqual(finish.returncode,0,finish.stdout+finish.stderr)
        self.assertIn(f'gpu-kernels --causal-wheel {causal} --flash-wheel {wheel}',self.trace.read_text())
        self.assertEqual(before,snapshot())

    def test_flash2_legacy_overlay_exports_and_reuses_exact_wheel(self):
        self._flash_export_after_reuse(self.legacy_python(),'2.11.0+cu128','fa2','12.8',(8,0))

    def test_flash3_primary_overlay_exports_and_reuses_exact_wheel(self):
        self._flash_export_after_reuse(sys.executable,'2.12.0+cu130','fa3','13.0',(9,0))

    def test_explicit_flash_wheelhouse_forwarded_by_setup(self):
        result=self.run_setup('13.2','--no-reuse-image','--flash-wheelhouse','native wheels')
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertIn('gpu-kernels --uv --flash-wheelhouse '+str(self.bin/'native wheels'),self.trace.read_text())

    def test_unsupported_explicit_backend_and_unusable_image_fail_before_install(self):
        denied = self.run_setup('12.8', '--cuda-backend', 'cu130')
        self.assertNotEqual(denied.returncode, 0)
        self.assertIn('not supported by the driver', denied.stderr)
        source = self.make_image('2.12.0+cu126')
        torch_module = source.parent.parent/'lib/python3.12/site-packages/torch/__init__.py'
        torch_module.write_text(torch_module.read_text().replace('is_available=lambda: True', 'is_available=lambda: False'))
        denied = self.run_setup('13.2', '--reuse-image', '--image-python', str(source))
        self.assertNotEqual(denied.returncode, 0)
        self.assertIn('cannot initialize a visible GPU', denied.stderr)
        self.assertFalse(self.trace.exists())

    def test_exact_legacy_cu128_image_is_auto_selected_without_torch_download(self):
        from hashlib import sha256
        source = self.make_image('2.11.0+cu128', self.legacy_python())
        self.env['PATH'] = str(source.parent)+os.pathsep+self.env['PATH']
        self.env['VIRTUAL_ENV'] = str(source.parent.parent)
        def image_files():
            return {str(path.relative_to(source.parent.parent)): sha256(path.read_bytes()).hexdigest()
                    for path in (source.parent.parent/'lib/python3.10/site-packages').rglob('*')
                    if path.is_file()}
        before = image_files()
        result = self.run_setup('13.0', '--reuse-image', '--skip-kernels')
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertIn('KAI profile: legacy', result.stdout)
        self.assertIn('Transformers 5.20.2', result.stdout)
        self.assertIn('not found/unknown', result.stdout)
        record = json.loads((self.root/'.venv/kai-image.json').read_text())
        self.assertEqual((record['profile'],record['torch'],record['python_version']),
                         ('legacy','2.11.0+cu128',[3,10]))
        self.assertEqual(len(self.trace.read_text().splitlines()), 1)
        self.assertNotIn('pip install', self.trace.read_text())
        self.assertEqual(image_files(), before)
        versions = subprocess.check_output(
            [str(self.root/'.venv/bin/python'), '-c',
             'import sys, torch, transformers, accelerate; print(sys.version_info[:2], torch.__version__, transformers.__version__ if hasattr(transformers,"__version__") else "fixture")'],
            env={**self.env, 'PYTHONDONTWRITEBYTECODE': '1'}, text=True)
        self.assertIn('2.11.0+cu128',versions)
        wheel = self.bin/'legacy wheel.whl'
        wheel.touch()
        again = self.run_setup('13.0','--causal-wheel',wheel.name)
        self.assertEqual(again.returncode,0,again.stdout+again.stderr)
        self.assertTrue(self.trace.read_text().endswith(f'gpu-kernels --causal-wheel {wheel}\n'))
        prior_trace = self.trace.read_text()
        for flags in (('--profile','primary'),('--cuda-backend','cu130')):
            denied = self.run_setup('13.0',*flags,'--skip-kernels')
            self.assertNotEqual(denied.returncode,0)
            self.assertIn('Move it aside',denied.stderr)
            self.assertEqual(self.trace.read_text(),prior_trace)
        self.assertEqual(image_files(),before)

    def test_legacy_isolated_profile_pins_python_torch_and_requirements(self):
        self.legacy_python()
        for driver,backend,flags in (
            ('12.8','cu128',('--profile','legacy','--no-reuse-image','--skip-kernels')),
            ('13.0','cu128',('--cuda-backend','cu128','--no-reuse-image','--skip-kernels')),
            ('fail','cpu',('--profile','legacy','--cpu')),
        ):
            with self.subTest(backend=backend,flags=flags):
                result=self.run_setup(driver,*flags)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                self.assertIn('KAI profile: legacy',result.stdout)
                calls=self.trace.read_text().splitlines()
                self.assertEqual(calls[-2],'venv --python 3.10 .venv')
                self.assertIn(f'--torch-backend={backend}',calls[-1])
                self.assertIn('-r requirements-legacy.txt',calls[-1])
                self.assertTrue(calls[-1].endswith(f'torch==2.11.0+{backend}'))
                shutil.rmtree(self.root/'.venv')

    def test_profile_and_driver_mismatch_refuse_before_install(self):
        for driver,flags in (
            ('13.0',('--profile','primary','--cuda-backend','cu128')),
            ('13.0',('--profile','legacy','--cuda-backend','cu130')),
            ('12.6',('--profile','legacy','--no-reuse-image')),
        ):
            result=self.run_setup(driver,*flags,'--skip-kernels')
            self.assertNotEqual(result.returncode,0)
            self.assertFalse(self.trace.exists())
        # Exact Torch but the wrong Python ABI is not a legacy image.
        source=self.make_image('2.11.0+cu128')
        denied=self.run_setup('13.0','--profile','legacy','--reuse-image','--image-python',str(source),'--skip-kernels')
        self.assertNotEqual(denied.returncode,0)
        self.assertIn('not the pinned',denied.stderr)
        self.assertFalse(self.trace.exists())
        fallback=self.run_setup('13.0','--image-python',str(source),'--skip-kernels')
        self.assertEqual(fallback.returncode,0,fallback.stdout+fallback.stderr)
        self.assertIn('KAI profile: primary',fallback.stdout)
        self.assertIn('torch==2.12.0+cu130',self.trace.read_text())
