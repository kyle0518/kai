"""Cover the README setup plumbing without downloading a wheel or requiring a GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import venv

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform == 'linux', 'Linux setup')
class UVSetupTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(prefix='kai uv ')))
        (self.root / 'training').mkdir()
        shutil.copy(ROOT / 'training/setup-uv.sh', self.root / 'training')
        shutil.copy(ROOT / 'requirements.txt', self.root)
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.trace = self.root / 'uv.log'
        (self.root / 'training/gpu_kernels.py').write_text(
            'import os, pathlib, sys\nwith pathlib.Path(os.environ["TRACE"]).open("a") as out:\n'
            '    print("gpu-kernels", *sys.argv[1:], file=out)\n')
        self.fake('uv', """printf '%s\\n' "$*" >> "$TRACE"
if [ "$1" = venv ]; then "$TEST_PYTHON" -m venv --without-pip "$4"; fi
""")
        self.fake('nvidia-smi', """[ "${CUDA_RESULT:-}" != fail ] || exit 9
printf '| NVIDIA-SMI 570.00  Driver Version: 570.00   CUDA Version: %s |\\n' "$CUDA_RESULT"
""")
        self.env = {**os.environ, 'PATH': str(self.bin) + os.pathsep + os.environ['PATH'],
                    'TEST_PYTHON': sys.executable, 'TRACE': str(self.trace)}

    def fake(self, name, body):
        path = self.bin / name
        path.write_text('#!/bin/sh\n' + body, encoding='utf-8')
        path.chmod(0o755)

    def run_setup(self, driver, *args):
        return subprocess.run(['bash', str(self.root / 'training/setup-uv.sh'), *args],
                              cwd=self.bin, env={**self.env, 'CUDA_RESULT': driver},
                              text=True, capture_output=True)

    @unittest.skipUnless(sys.version_info[:2] == (3, 12), 'installer targets Python 3.12')
    def test_picks_published_wheel_and_installs_into_the_checkout(self):
        for driver, backend, args in [('12.8', 'cu126', ()), ('12.9', 'cu126', ()),
                                      ('13.2', 'cu130', ()), ('fail', 'cpu', ('--cpu',))]:
            with self.subTest(driver=driver):
                result = self.run_setup(driver, *args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('source .venv/bin/activate', result.stdout)
                calls = self.trace.read_text().splitlines()
                last = [c for c in calls if c.startswith('pip install')][-1]
                self.assertEqual(calls[-1], 'gpu-kernels --uv' if backend != 'cpu' else last)
                self.assertIn(f'--python .venv/bin/python --torch-backend={backend}', last)
                self.assertTrue(last.endswith('+' + backend))
        self.assertEqual(self.trace.read_text().count('venv --python 3.12 .venv'), 1)
        activated = subprocess.check_output(
            ['bash', '-c', 'source .venv/bin/activate && python -c "import sys; print(sys.prefix)"'],
            cwd=self.root, env=self.env, text=True).strip()
        self.assertEqual(Path(activated), self.root / '.venv')

    @unittest.skipUnless(sys.version_info[:2] == (3, 12), 'installer targets Python 3.12')
    def test_causal_wheel_passes_one_file_without_disabling_package_indexes(self):
        file = self.bin / 'already built wheel'
        file.touch()
        result = self.run_setup('13.2', '--causal-wheel', file.name)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.trace.read_text().endswith(f'gpu-kernels --uv --causal-wheel {file}\n'))
        self.assertNotIn('--no-index', self.trace.read_text())
        before = self.trace.read_text()
        failed = self.run_setup('13.2', '--cpu', '--causal-wheel', file.name)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn('not --cpu', failed.stderr)
        self.assertEqual(self.trace.read_text(), before)

    @unittest.skipUnless(sys.version_info[:2] == (3, 12), 'installer targets Python 3.12')
    def test_cuda_base_then_explicit_wheel_reuses_identical_environment(self):
        wheel = self.bin / 'my causal wheel.whl'
        wheel.touch()
        prepared = self.run_setup('13.2', '--skip-kernels')
        self.assertEqual(prepared.returncode, 0, prepared.stderr)
        self.assertIn('GPU kernel setup was skipped', prepared.stdout)
        self.assertIn('.venv/bin/python -m training.build_causal_conv1d_wheel', prepared.stdout)
        first = self.trace.read_text().splitlines()
        self.assertEqual(len(first), 2)
        self.assertEqual(first[0], 'venv --python 3.12 .venv')
        self.assertIn('--torch-backend=cu130', first[1])
        self.assertTrue(first[1].endswith('+cu130'))
        self.assertFalse(any('gpu-kernels' in line for line in first))
        complete = self.run_setup('13.2', '--causal-wheel', wheel.name)
        self.assertEqual(complete.returncode, 0, complete.stderr)
        calls = self.trace.read_text().splitlines()
        self.assertEqual(calls[:2], first)
        self.assertEqual(calls[2], first[1])
        self.assertEqual(calls[3], f'gpu-kernels --uv --causal-wheel {wheel}')
        self.assertEqual(len(calls), 4)
        self.assertEqual(self.trace.read_text().count('venv --python 3.12 .venv'), 1)

    def test_skip_kernels_conflicts_fail_before_install(self):
        wheel = self.bin / 'ready.whl'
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
        old = self.root / '.venv'
        old.mkdir()
        (old / 'keep-me').touch()
        result = self.run_setup('12.8')
        self.assertIn('not a working Python 3.12 environment', result.stderr)
        self.assertTrue((old / 'keep-me').exists())
        self.assertFalse(self.trace.exists())

    def test_public_launcher_prefers_checkout_venv_in_a_new_shell(self):
        shutil.copy(ROOT / 'kai', self.root)
        (self.root / 'training/cli.py').write_text(
            'import sys\ndef main(**kwargs): print(sys.prefix)\n', encoding='utf-8')
        venv.EnvBuilder(with_pip=False).create(self.root / '.venv')
        venv.EnvBuilder(with_pip=False).create(self.root / 'external')
        env = {key: val for key, val in self.env.items() if key not in ('CONDA_PREFIX', 'VIRTUAL_ENV')}
        for python, expected in ((sys._base_executable, '.venv'),
                                 (str(self.root / 'external/bin/python'), 'external')):
            with self.subTest(environment=expected):
                output = subprocess.check_output([python, str(self.root / 'kai')], cwd=self.bin,
                                                 env=env, text=True)
                self.assertEqual(Path(output.strip()), self.root / expected)
