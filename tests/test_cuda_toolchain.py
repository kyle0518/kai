"""Toolchain checks are independent of GPU jobs and OS package mutations."""
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import cuda_toolchain as tools


class ToolchainTests(unittest.TestCase):
    def test_runtime_family_compatibility(self):
        self.assertTrue(tools.compatible((12, 8), (12, 8)))
        self.assertTrue(tools.compatible((12, 6), (12, 8)))
        self.assertFalse(tools.compatible((12, 8), (12, 6)))
        self.assertFalse(tools.compatible((12, 8), (13, 0)))
        self.assertFalse(tools.compatible((13, 0), None))

    def test_missing_and_mismatched_compilers(self):
        with patch.object(tools, 'read_nvcc', return_value=(None, 'nvcc not found')), \
             patch.object(tools, 'apt_hint', return_value=''):
            with self.assertRaisesRegex(RuntimeError, 'CUDA_HOME: not found'):
                tools.check_compiler('12.8', None)
        with patch.object(tools, 'read_nvcc', return_value=((12, 6), None)):
            with self.assertRaisesRegex(RuntimeError, '12.6.*does not match PyTorch CUDA 12.8'):
                tools.check_compiler('12.8', '/fixture')
            self.assertEqual(tools.check_compiler('12.6', '/fixture'), '12.6')

    def test_apt_hints_preserve_installed_runtime_and_hold(self):
        with patch.object(tools, 'installed_version', side_effect=lambda p:
                          '12.8.4.1-1' if p == 'libcublas-12-8' else None):
            hint = tools.apt_hint('12.8')
        self.assertIn('apt-mark showhold', hint)
        self.assertIn('libcublas-dev-12-8=12.8.4.1-1', hint)
        self.assertIn('apt-get -s install --no-install-recommends --no-remove', hint)
        self.assertIn('zero upgrades/removals', hint)
        self.assertNotIn('sudo', hint)
        with patch.object(tools.subprocess, 'run', return_value=SimpleNamespace(
                stdout='installed 12.8.4.1-1', returncode=0)) as run:
            self.assertEqual(tools.installed_version('libcublas-12-8'), '12.8.4.1-1')
        self.assertEqual(run.call_args.args[0][0], 'dpkg-query')

    def test_compile_probe_only_compiles_and_links(self):
        with patch.object(tools.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run:
            tools.dev_probe('/cuda')
            command = run.call_args.args[0]
            self.assertEqual(command[0], '/cuda/bin/nvcc')
            self.assertTrue({'-lcudart', '-lcublas', '-lcusparse', '-lcusolver'} <= set(command))
            self.assertEqual(run.call_args.kwargs['timeout'], 60)
            run.assert_called_once()
        with patch.object(tools.subprocess, 'run', return_value=SimpleNamespace(
                returncode=1, stderr='missing header', stdout='')):
            with self.assertRaisesRegex(RuntimeError, 'missing header'):
                tools.dev_probe('/cuda')
        with patch.object(tools.subprocess, 'run', side_effect=subprocess.TimeoutExpired('nvcc', 60)):
            with self.assertRaisesRegex(RuntimeError, 'could not finish'):
                tools.dev_probe('/cuda')

    def test_doctor_entrypoint_does_not_start_training(self):
        from training import container_runtime
        fake = SimpleNamespace(__version__='2.11.0+cu128', version=SimpleNamespace(cuda='12.8'))
        extension = SimpleNamespace(CUDA_HOME='/cuda')
        with (patch.dict(sys.modules, {'torch': fake, 'torch.utils.cpp_extension': extension}),
              patch.object(sys, 'version_info', (3, 10)),
              patch.object(tools, 'check_compiler', return_value='12.8'),
              patch.object(tools, 'dev_probe') as compile_probe,
              patch.object(container_runtime, 'check_environment') as train,
              patch('training.setup_environment.driver_cuda', return_value=(13, 0))):
            result = container_runtime.doctor(['--toolchain'])
            self.assertEqual(result['status'], 'partial')
            self.assertEqual(result['environment']['torch']['cuda'], '12.8')
            train.assert_not_called()
            compile_probe.assert_not_called()


class NinjaTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.scripts = self.root/'venv/bin'
        self.system = self.root/'system-bin'
        self.shared = self.root/'image-bin'
        self.cache = self.root/'.kai-build-tools'
        for directory in (self.scripts, self.system, self.shared):
            directory.mkdir(parents=True)
        self.enterContext(patch.object(tools.sys, 'executable', str(self.scripts/'python')))
        self.enterContext(patch.object(tools.sysconfig, 'get_path', return_value=str(self.scripts)))
        self.enterContext(patch.object(tools, '_ninja_tools_root', return_value=self.cache))
        self.module = SimpleNamespace(BIN_DIR=str(self.scripts))
        self.enterContext(patch.object(tools.importlib, 'import_module', return_value=self.module))
        self.env = {'PATH': str(self.system), 'MAX_JOBS':'8', 'NVCC_THREADS':'1'}

    def binary(self, directory, version='1.13.2', *, fail=False):
        binary = directory/'ninja'
        binary.write_text('#!/bin/sh\n' + ('exit 1\n' if fail else f'echo {version}\n'))
        binary.chmod(0o755)
        return binary

    def check_path(self, env, binary, version):
        self.assertEqual(env['PATH'].split(os.pathsep)[0], str(binary.parent))
        self.assertEqual(subprocess.check_output(['ninja','--version'], text=True, env=env).strip(), version)
        self.assertEqual((env['MAX_JOBS'],env['NVCC_THREADS']),('8','1'))

    def test_active_and_inherited_scripts_need_no_reinstall(self):
        binary = self.binary(self.scripts)
        result = tools.ninja_build_env(self.env, installer=['never-install'])
        self.check_path(result, binary, '1.13.2')
        binary.unlink()
        inherited = self.binary(self.shared, '1.12.1')
        self.module.BIN_DIR = str(self.shared)
        result = tools.ninja_build_env(self.env, installer=['never-install'])
        self.check_path(result, inherited, '1.12.1')
        self.assertFalse(self.cache.exists())

    def test_broken_active_script_uses_existing_system_without_reinstall(self):
        self.binary(self.scripts, fail=True)
        system = self.binary(self.system, '1.10.2')
        result = tools.ninja_build_env(self.env, installer=['never-install'])
        self.check_path(result, system, '1.10.2')
        self.assertFalse(self.cache.exists())

    def test_metadata_without_binary_is_repaired_in_private_target_and_reused(self):
        real_run = subprocess.run
        installs = []
        def run(command, **kwargs):
            if command[0] != 'fixture-installer':
                return real_run(command, **kwargs)
            installs.append((command, kwargs))
            self.assertIn('--no-deps', command)
            self.assertIn('--only-binary=:all:', command)
            self.assertIn('--no-index', command)
            self.assertIn('--find-links', command)
            self.assertEqual(command[-1], 'ninja==1.13.2')
            target = Path(command[command.index('--target')+1])
            self.assertEqual(target.parent, self.cache)
            (target/'bin').mkdir()
            self.binary(target/'bin')
            self.assertNotIn('PIP_TARGET', kwargs['env'])
            return subprocess.CompletedProcess(command, 0)
        with patch.object(tools.subprocess, 'run', side_effect=run):
            result = tools.ninja_build_env({**self.env, 'PIP_TARGET':'/do-not-touch'},
                                           installer=['fixture-installer'], wheelhouse=self.root/'wheels')
            binary = next(self.cache.glob('ninja-*/bin/ninja'))
            self.check_path(result, binary, '1.13.2')
            self.assertEqual(result['PYTHONPATH'], str(binary.parent.parent))
            self.assertFalse((self.scripts/'ninja').exists())
            result = tools.ninja_build_env(self.env, installer=['fixture-installer'])
            self.check_path(result, binary, '1.13.2')
        self.assertEqual(len(installs),1)

    def test_successful_metadata_install_without_binary_refuses_serial_build(self):
        with patch.object(tools.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0)) as call:
            with self.assertRaisesRegex(RuntimeError, 'did not produce a working executable'):
                tools.ninja_build_env(self.env, installer=['fixture-installer'])
            call.assert_called_once()
        self.assertFalse(list(self.cache.glob('ninja-*')))
