"""Profile choices in installer and planner entry points, with no GPU/index access."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import PackageNotFoundError
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import cli, container_runtime, dependency_profiles, gpu_kernels, plan_benchmark


STACKS = (
    ((3, 10), '2.11.0+cu128', '12.8', 'legacy'),
    ((3, 12), '2.12.0+cu130', '13.0', 'primary'),
)


class ProfileEntryTests(unittest.TestCase):
    def test_cli_setup_reuses_exact_active_torch_and_profile_requirements(self):
        for py, installed, cuda, name in STACKS:
            with self.subTest(profile=name):
                profile = dependency_profiles.PROFILES[name]
                torch = SimpleNamespace(version=SimpleNamespace(cuda=cuda))
                calls = []

                def run(command, *, check):
                    calls.append(command)
                    self.assertTrue(check)
                    if '-c' in command:
                        self.assertEqual(Path(command[command.index('-c') + 1]).read_text(),
                                         f'torch==={installed}\n')
                        self.assertEqual(command[-2:], ['-r', str(profile.requirements)])
                    return SimpleNamespace(returncode=0)

                with (patch.object(sys, 'version_info', py),
                      patch.dict(sys.modules, torch=torch),
                      patch.object(container_runtime, 'version', return_value=installed),
                      patch.object(container_runtime.subprocess, 'run', side_effect=run),
                      redirect_stdout(io.StringIO())):
                    cli.main(['setup', '--wheelhouse', '/mnt/wheels'])
                self.assertEqual(len(calls), 2)
                self.assertIn('--no-index', calls[0])
                self.assertEqual(calls[1][-2:], ['--wheelhouse', '/mnt/wheels'])
                self.assertTrue(calls[1][1].endswith('/gpu_kernels.py'))

    def test_kernel_uv_installer_constrains_all_resolvers_to_active_profile(self):
        for py, installed, cuda, name in STACKS:
            with self.subTest(profile=name):
                profile = dependency_profiles.PROFILES[name]
                torch = SimpleNamespace(version=SimpleNamespace(cuda=cuda))
                versions = {
                    'torch': installed,
                    'causal-conv1d': gpu_kernels.CAUSAL,
                    'triton': '3.6.0' if name == 'legacy' else '3.7.0',
                }
                calls = []

                def release(package):
                    if package not in versions:
                        raise PackageNotFoundError(package)
                    return versions[package]

                def assert_constraints(command):
                    constraints = [Path(command[i+1]) for i, v in enumerate(command) if v == '-c']
                    self.assertEqual(constraints[0].read_text(), f'torch==={installed}\n')
                    self.assertIn(profile.requirements, constraints)
                    for candidate in dependency_profiles.PROFILES.values():
                        if candidate != profile:
                            self.assertNotIn(candidate.requirements, constraints)
                    self.assertIn(f'--torch-backend=cu{cuda.replace(".", "")}', command)

                def run(command, **kwargs):
                    calls.append(command)
                    if 'install' in command:
                        assert_constraints(command)
                    return SimpleNamespace(returncode=0)

                def optional(_torch, exact_torch, command, **kwargs):
                    self.assertEqual(exact_torch, installed)
                    assert_constraints(command)

                optional_module = SimpleNamespace(install_optional=optional)
                with (patch.object(sys, 'version_info', py),
                      patch.dict(sys.modules, {'training.flash_setup': optional_module}),
                      patch('training.flash_setup', optional_module, create=True),
                      patch.object(gpu_kernels, 'version', side_effect=release),
                      patch.object(gpu_kernels, '_install_causal'),
                      patch.object(gpu_kernels.subprocess, 'run', side_effect=run),
                      redirect_stdout(io.StringIO())):
                    gpu_kernels.install(torch, uv=True)
                self.assertEqual(len(calls), 5)
                self.assertTrue(all(c[-1] == installed for c in calls if '--check-package' in c))

    def test_unsupported_stack_refuses_before_install(self):
        torch = SimpleNamespace(version=SimpleNamespace(cuda='12.8'))
        # A primary Torch wheel on Python 3.10 is not a supported pair.
        with (patch.object(sys, 'version_info', (3, 10)),
              patch.dict(sys.modules, torch=torch),
              patch.object(container_runtime, 'version', return_value='2.12.0+cu126'),
              patch.object(gpu_kernels, 'version', return_value='2.12.0+cu126'),
              patch.object(container_runtime.subprocess, 'run') as run,
              redirect_stderr(io.StringIO()) as error):
            with self.assertRaises(SystemExit):
                cli.main(['setup'])
            with self.assertRaisesRegex(ValueError, 'Unsupported KAI dependency stack'):
                gpu_kernels.install(torch, uv=True)
            run.assert_not_called()
            self.assertIn('Nothing was installed', error.getvalue())

    def test_worker_diagnostic_reflects_actual_profile(self):
        for py, installed, _, name in STACKS:
            profile = dependency_profiles.PROFILES[name]
            with (self.subTest(profile=name),
                  patch.object(sys, 'version_info', py),
                  patch.object(dependency_profiles.metadata, 'version', return_value=installed),
                  patch.object(plan_benchmark, 'version', return_value='5.99.0')):
                self.assertEqual(plan_benchmark.expected_transformers(), profile.transformers)
                error = TypeError('fixture training failure')
                detail = plan_benchmark.exception_diagnostic(error, 'Running warm-up update')['detail']
                self.assertIn(f'Transformers: 5.99.0 (KAI pins {profile.transformers})', detail)
                self.assertIn('Use the pinned environment:', detail)
