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
        for name in ('setup-uv.sh', 'setup_environment.py', 'dependency_profiles.py',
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
