"""Focused CPU-only setup policy and installer tests (no real GPU or downloads)."""
from contextlib import redirect_stdout
import io
import json
import subprocess
from pathlib import Path
from importlib.metadata import PackageNotFoundError
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from training import flash_setup as flash, gpu_kernels as kernels


def fake_torch(*caps, cuda='12.6'):
    return NS(version=NS(cuda=cuda), _C=NS(_GLIBCXX_USE_CXX11_ABI=True),
              cuda=NS(is_available=lambda: bool(caps), device_count=lambda: len(caps),
                      get_device_capability=lambda index: caps[index]))


class FlashSetupTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.ninja = self.enterContext(patch.object(flash.cuda_toolchain, 'ninja_build_env',
                                                     side_effect=lambda env, **_: env))

    def test_capability_and_driver_policy(self):
        cuda = (12, 6)
        for number in flash.BACKENDS:
            self.assertFalse(flash.compatible(number, (7, 5), cuda, (13, 1)))
        self.assertTrue(flash.compatible(2, (8, 9), cuda, None))
        self.assertFalse(flash.compatible(3, (8, 9), cuda, None))
        self.assertTrue(flash.compatible(3, (9, 0), cuda, None))
        self.assertFalse(flash.compatible(4, (9, 0), cuda, (12, 8)))
        self.assertTrue(flash.compatible(4, (9, 0), cuda, (12, 9)))
        self.assertFalse(flash.compatible(4, (10, 0), (13, 0), (13, 0)))
        self.assertTrue(flash.compatible(4, (10, 0), (13, 0), (13, 1)))
        self.assertFalse(flash.compatible(4, (8, 0), cuda, (13, 1)))
        self.assertFalse(flash.compatible(4, (10, 7), (13, 0), (13, 1)))

    def test_only_exact_abi_release_asset_or_offline_wheel_is_selected(self):
        import sys
        tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
        wheel = f'flash_attn-{flash.FA2}+cu12torch2.12cxx11abiTRUE-{tag}-{tag}-linux_x86_64.whl'
        torch = fake_torch((8, 0))
        assets = [{'name': wheel.replace('torch2.12', 'torch2.8'), 'state': 'uploaded'},
                  {'name': wheel, 'state': 'uploaded'}]
        with patch.object(flash, 'urlopen', return_value=io.BytesIO(json.dumps(
                {'tag_name': f'v{flash.FA2}', 'assets': assets}).encode())):
            self.assertTrue(flash.published_fa2_wheel(torch, '2.12.0+cu126').endswith('/' + wheel))
        with TemporaryDirectory() as root:
            root = Path(root)
            (root / wheel.replace('torch2.12', 'torch2.8')).touch()
            (root / wheel.replace('+cu12torch2.12cxx11abiTRUE', '')).touch()
            self.assertIsNone(flash.local_native_wheel(2, root, torch, '2.12.0+cu126'))
            (root / wheel).touch()
            self.assertEqual(flash.local_native_wheel(2, root, torch, '2.12.0+cu126'), root / wheel)

    def test_unsupported_turing_only_and_mixed_machine_preserve_sdpa(self):
        present = {}
        def install_one(number, *_args, **_kwargs):
            present[flash.BACKENDS[number][0]] = flash.BACKENDS[number][1]

        with (patch.object(flash, 'installed', side_effect=present.get),
              patch.object(flash, 'install_one', side_effect=install_one) as installer,
              patch.object(flash, 'import_probe') as probe):
            t4 = flash.install_optional(fake_torch((7, 5), (7, 5)), '2.12.0+cu126', ['pip'],
                                        wheelhouse=None, check_compiler=None)
            self.assertTrue(all(status == 'unsupported' for status, _ in t4.values()))
            installer.assert_not_called()
            probe.assert_not_called()
            mixed = flash.install_optional(fake_torch((7, 5), (8, 6)), '2.12.0+cu126', ['pip'],
                                           wheelhouse=None, check_compiler=None)
            self.assertEqual(mixed['flash-attn'][0], 'available')
            self.assertIn('eligible GPUs [1]', mixed['flash-attn'][1])
            self.assertEqual(installer.call_count, 1)
            probe.assert_called_once_with(2)

    def test_hopper_gets_fa4_and_fa3_without_overwriting_fa4_files(self):
        present = {}
        def install_one(number, *_args, **_kwargs):
            present[flash.BACKENDS[number][0]] = flash.BACKENDS[number][1]

        with (patch.object(flash, 'installed', side_effect=present.get),
              patch.object(flash, 'install_one', side_effect=install_one) as installer,
              patch.object(flash, 'import_probe'),
              patch.object(flash, 'driver_cuda', return_value=(13, 1))):
            result = flash.install_optional(fake_torch((9, 0), cuda='13.0'), '2.12.0+cu130', ['pip'],
                                            wheelhouse=None, check_compiler=None)
        self.assertEqual([call.args[0] for call in installer.call_args_list], [4, 3])
        self.assertEqual(result['flash-attn'][0], 'skipped')
        self.assertEqual(result['flash-attn-3'][0], 'available')
        self.assertEqual(result['flash-attn-4'][0], 'available')

    def test_offline_never_builds_or_fetches_and_source_is_pinned(self):
        torch = fake_torch((9, 0))
        command = ['uv', 'pip', 'install', '-c', 'torch.txt']
        with (patch.object(flash, 'local_native_wheel', return_value=None),
              patch.object(flash, 'published_fa2_wheel', return_value=None) as online,
              patch.object(flash.subprocess, 'run') as run):
            with self.assertRaisesRegex(RuntimeError, 'offline wheelhouse'):
                flash.install_one(2, torch, '2.12.0+cu126', [(9, 0)], command,
                                  wheelhouse='/offline', check_compiler=lambda _: self.fail('compiler'))
            online.assert_not_called()
            run.assert_not_called()
            self.ninja.assert_not_called()
            flash.install_one(3, torch, '2.12.0+cu126', [(9, 0)], command,
                              wheelhouse=None, check_compiler=lambda _: '12.6')
            source = run.call_args.args[0]
            self.assertIn(f'flash-attn-3 @ git+{flash.SOURCE_REPO}.git@{flash.SOURCE}#subdirectory=hopper', source)
            self.assertNotIn('flash-attn-3==0.0.0', source)
            self.assertIn('--no-build-isolation', source)
            self.assertIn('-c', source)
            self.assertEqual(run.call_args.kwargs['env']['FLASH_ATTENTION_FORCE_BUILD'], 'TRUE')
            self.assertEqual(run.call_args.kwargs['env']['FLASH_ATTENTION_DISABLE_SM80'], 'TRUE')

            flash.install_one(2, torch, '2.12.0+cu126', [(9, 0)], command,
                              wheelhouse=None, check_compiler=lambda _: '12.6')
            source = run.call_args.args[0]
            self.assertIn(f'flash-attn=={flash.FA2}', source)
            self.assertIn('--no-binary=flash-attn', source)
            self.assertIn('--no-cache', source)
            self.assertEqual(run.call_args.kwargs['env']['FLASH_ATTN_CUDA_ARCHS'], '90')
            for cuda, extra in [('12.6', ''), ('13.0', '[cu13]')]:
                with patch.object(flash, 'installed', return_value=None):
                    flash.install_one(4, fake_torch((9, 0), cuda=cuda), '2.12.0', [(9, 0)], command,
                                      wheelhouse='/offline', check_compiler=lambda _: self.fail('compiler'))
                self.assertIn('--only-binary=:all:', run.call_args.args[0])
                self.assertIn(f'flash-attn-4{extra}=={flash.FA4}', run.call_args.args[0])
                self.assertIn(f'nvidia-cutlass-dsl{extra}=={flash.CUTLASS}', run.call_args.args[0])

    def test_failed_ninja_repair_never_starts_source_build(self):
        self.ninja.side_effect = RuntimeError('Ninja repair failed')
        with (patch.object(flash, 'published_fa2_wheel', return_value=None),
              patch.object(flash.subprocess, 'run') as run):
            with self.assertRaisesRegex(RuntimeError, 'Ninja repair failed'):
                flash.install_one(2, fake_torch((8, 0)), '2.12.0+cu126', [(8, 0)], ['pip', 'install'],
                                  wheelhouse=None, check_compiler=lambda _: '12.6')
            run.assert_called_once()
            self.assertNotIn('--no-build-isolation', run.call_args.args[0])

    def test_source_failure_explains_memory_pressure_without_automatic_retry(self):
        torch = fake_torch((8, 0))
        with (patch.object(flash, 'published_fa2_wheel', return_value=None),
              patch.object(flash, 'source_env', return_value={'MAX_JOBS':'8','NVCC_THREADS':'1'}),
              patch.object(flash.subprocess, 'run', side_effect=[None, subprocess.CalledProcessError(1, 'build')]) as run):
            with self.assertRaisesRegex(RuntimeError, 'memory limit hit by itself does not prove an OOM kill') as failure:
                flash.install_one(2, torch, '2.12.0+cu126', [(8, 0)], ['pip', 'install'],
                                  wheelhouse=None, check_compiler=lambda _: '12.6')
            self.assertIn('MAX_JOBS=2 NVCC_THREADS=1', str(failure.exception))
            self.assertIn('No automatic retry', str(failure.exception))
            self.assertEqual(run.call_count, 2)

    def test_shared_cuda_installer_uses_same_pinned_torch_and_offline_mode(self):
        torch = fake_torch((8, 0))
        known = {'torch': '2.12.0+cu126', 'flash-linear-attention': kernels.FLA,
                 'causal-conv1d': kernels.CAUSAL, 'liger-kernel': kernels.LIGER,
                 'triton': '3.7.0'}

        def version(name):
            if name in known:
                return known[name]
            raise PackageNotFoundError(name)

        calls = []
        wheel = Path('/offline/abi-matched-flash.whl')
        def run(argv, **kwargs):
            calls.append(argv)
            if str(wheel) in argv:
                constraints = [Path(argv[i+1]).read_text() for i, token in enumerate(argv) if token == '-c']
                self.assertIn('torch===2.12.0+cu126', constraints[0])
                self.assertIn('triton===3.7.0', constraints[1])
                self.assertIn('causal-conv1d===1.7.0', constraints[1])
                self.assertIn('fla-core==0.6.2', constraints[1])
                self.assertIn('transformers==5.27.1', constraints[2])
                self.assertIn('--no-index', argv)
                self.assertIn('--only-binary=:all:', argv)
            return NS(returncode=0)

        with (patch.object(kernels, 'version', side_effect=version),
              patch.object(kernels.subprocess, 'run', side_effect=run),
              patch.object(flash, 'installed', return_value=None),
              patch.object(flash, 'local_native_wheel', return_value=wheel),
              patch.object(flash, 'import_probe') as probe,
              patch.object(flash, 'published_fa2_wheel') as online):
            kernels.install(torch, uv=True, wheelhouse=Path('/offline'))
        self.assertEqual(sum(str(wheel) in call for call in calls), 1)
        # An already installed causal wheel is target-executed before
        # deciding it can be reused; the final package checks still verify
        # all three after the remaining dependencies were installed.
        checks = [cmd[-4:] for cmd in calls if '--check-package' in cmd]
        self.assertEqual(checks, [
            ['--check-package', name, '--expect-torch', '2.12.0+cu126']
            for name in ('causal-conv1d', 'causal-conv1d', 'flash-linear-attention', 'liger-kernel')])
        early = next(i for i, cmd in enumerate(calls) if '--check-package' in cmd)
        fla = next(i for i, cmd in enumerate(calls) if 'flash-linear-attention[cuda]==0.6.2' in cmd)
        self.assertLess(early, fla)
        probe.assert_called_once_with(2)
        online.assert_not_called()

    def test_optional_failure_does_not_block_other_backends(self):
        with (patch.object(flash, 'installed', return_value=None),
              patch.object(flash, 'install_one', side_effect=[RuntimeError('no wheel'), RuntimeError('no nvcc'),
                                                             RuntimeError('no compiler')]) as install,
              patch.object(flash, 'driver_cuda', return_value=(13, 1))):
            result = flash.install_optional(fake_torch((9, 0), cuda='13.0'), '2.12.0+cu130', ['pip'],
                                            wheelhouse=None, check_compiler=None)
        self.assertEqual(install.call_count, 3)
        self.assertTrue(all(status == 'failed' for status, _ in result.values()))


if __name__ == '__main__':
    unittest.main()
