"""Test required CUDA package installation without contacting indexes or starting CUDA."""
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import gpu_kernels as kernels


class KernelInstallTests(unittest.TestCase):
    torch = SimpleNamespace(version=SimpleNamespace(cuda='12.6'))

    def calls(self, *, wheelhouse=None, wheel='https://official.example/package.whl', uv=False,
              published=False, download_returncode=0):
        calls = []

        def fake_run(argv, **kwargs):
            calls.append((list(argv), kwargs))
            if '-c' in argv:
                self.assertEqual(Path(argv[argv.index('-c') + 1]).read_text(), 'torch===2.12.0+cu126\n')
            return SimpleNamespace(returncode=download_returncode if wheel in argv else 0)

        with (patch.object(kernels, 'version', return_value='2.12.0+cu126'),
              patch.object(kernels, 'upstream_wheel', return_value=wheel) as upstream,
              patch.object(kernels, 'wheel_published', return_value=published) as catalog,
              patch.object(kernels.subprocess, 'run', side_effect=fake_run),
              patch.object(kernels, 'check_compiler') as compiler):
            kernels.install(self.torch, wheelhouse=wheelhouse, uv=uv)
        return calls, upstream, compiler, catalog

    def test_online_uses_exact_active_torch_and_builds_when_official_wheel_is_missing(self):
        wheel = ('https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/'
                 'causal_conv1d-1.7.0+cu13torch2.12cxx11abiTRUE-cp312-cp312-linux_x86_64.whl')
        calls, upstream, compiler, catalog = self.calls(uv=True, wheel=wheel)
        catalog.assert_called_once_with(wheel)
        self.assertFalse(any(wheel in cmd for cmd, _ in calls))
        upstream.assert_called_once_with(self.torch, '2.12.0+cu126')
        compiler.assert_called_once_with('12.6')
        self.assertTrue(all('--torch-backend=cu126' in cmd for cmd, _ in calls[:-1]))
        builds = [(cmd, kwargs) for cmd, kwargs in calls if '--no-build-isolation' in cmd]
        self.assertEqual(len(builds), 1)
        cmd, kwargs = builds[0]
        self.assertIn('causal-conv1d==1.7.0', cmd)
        self.assertIn('--no-deps', cmd)
        self.assertIn('--no-cache', cmd)
        self.assertEqual(kwargs['env']['CAUSAL_CONV1D_FORCE_BUILD'], 'TRUE')
        self.assertEqual(kwargs['env']['CAUSAL_CONV1D_SKIP_CUDA_BUILD'], 'FALSE')
        self.assertIn('flash-linear-attention[cuda]==0.6.2', calls[-2][0])
        self.assertEqual(calls[-1][0][-3:], ['--check', '--expect-torch', '2.12.0+cu126'])

    def test_wheelhouse_has_no_network_or_source_fallback(self):
        calls, upstream, compiler, catalog = self.calls(wheelhouse=Path('/staged/wheels'))
        upstream.assert_not_called()
        catalog.assert_not_called()
        compiler.assert_not_called()
        for cmd, kwargs in calls[:-1]:
            self.assertIn('--no-index', cmd)
            self.assertIn('/staged/wheels', cmd)
            self.assertIn('--only-binary=:all:', cmd)
            self.assertNotIn('--no-build-isolation', cmd)
            self.assertTrue(kwargs['check'])
        self.assertIn('causal-conv1d==1.7.0', calls[0][0])
        self.assertIn('flash-linear-attention[cuda]==0.6.2', calls[1][0])

    def test_only_a_published_wheel_is_fetched_and_success_skips_compilation(self):
        for download_code in (0, 1):
            with self.subTest(download_code=download_code):
                calls, _, compiler, _ = self.calls(published=True, download_returncode=download_code)
                self.assertTrue(any('https://official.example/package.whl' in cmd for cmd, _ in calls))
                if download_code:
                    compiler.assert_called_once()
                else:
                    compiler.assert_not_called()
                self.assertEqual(any('--no-build-isolation' in cmd for cmd, _ in calls), bool(download_code))

    def test_catalog_failure_does_not_send_an_unverified_url(self):
        calls, _, compiler, catalog = self.calls(published=None)
        catalog.assert_called_once()
        compiler.assert_called_once()
        self.assertFalse(any('https://official.example/package.whl' in cmd for cmd, _ in calls))

    def test_catalog_matches_exact_uploaded_asset_name(self):
        candidate = 'causal_conv1d-1.7.0+cu13torch2.12cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
        url = kernels.RELEASES + '/v1.7.0/' + candidate
        other = candidate.replace('torch2.12', 'torch2.10')
        for asset, expected in [({'name': other, 'state': 'uploaded'}, False),
                                ({'name': candidate, 'state': 'open'}, False),
                                ({'name': candidate, 'state': 'uploaded'}, True)]:
            payload = json.dumps({'tag_name': 'v1.7.0', 'assets': [asset]}).encode()
            with patch.object(kernels, 'urlopen', return_value=io.BytesIO(payload)) as get:
                self.assertIs(kernels.wheel_published(url), expected)
                self.assertTrue(get.call_args.args[0].full_url.endswith('/releases/tags/v1.7.0'))
        with patch.object(kernels, 'urlopen', side_effect=TimeoutError):
            self.assertIsNone(kernels.wheel_published(url))

    def test_cpu_cannot_install_cuda_requirements(self):
        with (patch.object(kernels.subprocess, 'run') as run,
              self.assertRaisesRegex(RuntimeError, 'CUDA-enabled PyTorch')):
            kernels.install(SimpleNamespace(version=SimpleNamespace(cuda=None)))
        run.assert_not_called()

    def test_upstream_wheel_includes_active_versions_and_abi(self):
        torch = SimpleNamespace(version=SimpleNamespace(cuda='12.6'),
                                _C=SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True))
        with patch.object(kernels.platform, 'machine', return_value='x86_64'):
            self.assertIn('/v1.7.0/causal_conv1d-1.7.0+cu12torch2.12cxx11abiTRUE-',
                          kernels.upstream_wheel(torch, '2.12.0+cu126'))

    def test_missing_required_packages_cannot_pass_preflight(self):
        with (patch.object(kernels, 'missing_packages', return_value=['causal-conv1d==1.7.0']),
              self.assertRaisesRegex(RuntimeError, 'Required CUDA packages')):
            kernels.check_installed()
