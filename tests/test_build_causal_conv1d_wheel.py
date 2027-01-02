"""Test wheel export without CUDA or a package-index connection."""
from hashlib import sha256
import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from training import build_causal_conv1d_wheel as export


class WheelExportTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.torch = SimpleNamespace(version=SimpleNamespace(cuda='13.0'),
                                     _C=SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True))
        self.version = '1.7.0+cu130.torch2.12.0.cu130.abi1'
        self.ninja = self.enterContext(patch.object(export.cuda_toolchain, 'ninja_build_env',
                                                     side_effect=lambda env, **_: env))

    def archive(self):
        archive = self.root / 'causal-source.tar.gz'
        with tarfile.open(archive, 'w:gz') as source:
            text = b'# fixture'
            entry = tarfile.TarInfo(export.SOURCE_NAME + '/setup.py')
            entry.size = len(text)
            source.addfile(entry, io.BytesIO(text))
        return archive

    def test_unsupported_python_exits_before_importing_cuda_installer(self):
        # Exercise the actual module entry point and force the 3.9 version
        # guard without requiring a second interpreter on every CPU CI runner.
        code = ("import runpy, sys; sys.version_info = (3, 9, 19); "
                "sys.argv = ['training.build_causal_conv1d_wheel', '--output', 'unused']; "
                "runpy.run_module('training.build_causal_conv1d_wheel', run_name='__main__')")
        result = subprocess.run([sys.executable, '-c', code],
                                cwd=Path(__file__).resolve().parents[1],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn('Python 3.9.19', result.stderr)
        self.assertIn('Python 3.10 or newer', result.stderr)
        self.assertIn('Python 3.12', result.stderr)
        self.assertIn('bash training/setup-uv.sh --skip-kernels', result.stderr)
        self.assertIn('.venv/bin/python -m training.build_causal_conv1d_wheel', result.stderr)
        self.assertNotIn('Traceback', result.stderr)
        self.assertNotIn('file_digest', result.stderr)

    def test_module_help_shows_the_two_stage_workflow(self):
        result = subprocess.run([sys.executable, '-m', 'training.build_causal_conv1d_wheel', '--help'],
                                cwd=Path(__file__).resolve().parents[1],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--source-archive', result.stdout)
        self.assertIn('--skip-kernels', result.stdout)
        self.assertIn('.venv/bin/python -m training.build_causal_conv1d_wheel', result.stdout)

    def test_pinned_archive_is_checked_before_extraction(self):
        archive = self.archive()
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            export.extract_source(self.root, archive)
        self.assertFalse((self.root / export.SOURCE_NAME).exists())
        with patch.object(export, 'SOURCE_SHA256', sha256(archive.read_bytes()).hexdigest()):
            source = export.extract_source(self.root, archive)
        self.assertTrue((source / 'setup.py').is_file())

    def test_pinned_archive_rejects_escape(self):
        archive = self.root / 'bad.tar.gz'
        destination = self.root / 'destination'
        destination.mkdir()
        with tarfile.open(archive, 'w:gz') as source:
            entry = tarfile.TarInfo('../escaped')
            entry.size = 1
            source.addfile(entry, io.BytesIO(b'x'))
        with patch.object(export, 'SOURCE_SHA256', sha256(archive.read_bytes()).hexdigest()):
            with self.assertRaises(tarfile.TarError):
                export.extract_source(destination, archive)
        self.assertFalse((self.root / 'escaped').exists())

    def test_export_is_abi_tagged_and_keeps_the_original_torch(self):
        out = self.root / 'exports'
        calls = []

        def invoke(argv, **opts):
            calls.append(argv)
            self.assertTrue(opts['check'])
            if '-c' in argv:
                self.assertEqual(Path(argv[argv.index('-c') + 1]).read_text(), 'torch===2.12.0+cu130\n')
                return
            self.assertIn('--no-build-isolation', argv)
            env = opts['env']
            self.assertEqual(env['CAUSAL_CONV1D_FORCE_BUILD'], 'TRUE')
            self.assertEqual(env['CAUSAL_CONV1D_SKIP_CUDA_BUILD'], 'FALSE')
            self.assertEqual(env['CAUSAL_CONV1D_LOCAL_VERSION'], self.version.split('+')[1])
            self.assertEqual(env['MAX_JOBS'], '3')
            flag = '--out-dir' if '--out-dir' in argv else '--wheel-dir'
            target = Path(argv[argv.index(flag) + 1])
            wheel = target / f'causal_conv1d-{self.version}-cp312-cp312-linux_x86_64.whl'
            with ZipFile(wheel, 'w') as package:
                package.writestr('causal_conv1d_cuda.cpython-312-x86_64-linux-gnu.so', 'fake native test stub')
                package.writestr(f'causal_conv1d-{self.version}.dist-info/METADATA',
                                 f'Name: causal-conv1d\nVersion: {self.version}\n')

        archive = self.archive()
        digest = sha256(archive.read_bytes()).hexdigest()
        for uv in ('/bin/uv', None):
            with (self.subTest(uv=uv),
                  patch.object(export, 'SOURCE_SHA256', digest),
                  patch.object(export, 'version', return_value='2.12.0+cu130'),
                  patch.object(export.gpu_kernels, 'check_compiler', return_value='13.0'),
                  patch.object(export.wheel_arch, 'cubin_arches', return_value=[75, 80, 90, 100, 120]),
                  patch.object(export.shutil, 'which', return_value=uv),
                  patch.object(export.subprocess, 'run', side_effect=invoke)):
                dest = out / ('uv' if uv else 'pip')
                wheel = export.build(dest, self.torch, archive=archive, jobs=3)
                info = json.loads((dest / (wheel.name + '.json')).read_text())
                self.assertEqual(info['torch'], '2.12.0+cu130')
                self.assertEqual(info['cxx11_abi'], 1)
                self.assertEqual(info['cuda_cubins'], [75, 80, 90, 100, 120])
                self.assertEqual(info['sha256'], sha256(wheel.read_bytes()).hexdigest())
                self.assertEqual(len(list(dest.iterdir())), 2)
                with self.assertRaises(FileExistsError):
                    export.build(dest, self.torch, archive=archive, jobs=3)
                self.assertEqual(info['sha256'], sha256(wheel.read_bytes()).hexdigest())
        self.assertEqual(len(calls), 8)
        self.assertEqual(self.ninja.call_count, 4)

    def test_empty_wheel_is_not_a_successful_cuda_build(self):
        wheel = self.root / 'cpu.whl'
        with ZipFile(wheel, 'w') as package:
            package.writestr('causal_conv1d-1.7.0.dist-info/METADATA',
                             'Name: causal-conv1d\nVersion: 1.7.0\n')
        with self.assertRaisesRegex(ValueError, 'compiled'):
            export.wheel_metadata(wheel, self.version)

    def test_cpu_torch_fails_before_creating_output(self):
        dest = self.root / 'export'
        with self.assertRaisesRegex(ValueError, 'CUDA-enabled PyTorch'):
            export.build(dest, SimpleNamespace(version=SimpleNamespace(cuda=None)))
        self.assertFalse(dest.exists())
