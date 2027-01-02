"""Toolchain checks are independent of GPU jobs and OS package mutations."""
from pathlib import Path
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
