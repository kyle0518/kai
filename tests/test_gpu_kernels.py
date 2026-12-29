"""Test required CUDA package installation without contacting indexes or starting CUDA."""
from base64 import urlsafe_b64encode
from contextlib import redirect_stderr
from hashlib import sha256
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from training import gpu_kernels as kernels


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
        self.assertIn('liger-kernel==0.8.7', calls[-2][0])
        self.assertFalse(any('liger-kernel[' in arg or 'liger-cute-kernels' in arg
                             for cmd, _ in calls for arg in cmd))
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
        self.assertIn('liger-kernel==0.8.7', calls[1][0])
        self.assertEqual(calls[-1][0][-3:], ['--check', '--expect-torch', '2.12.0+cu126'])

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

    def fixture_wheel(self, torch, installed, *, basename=None, release=None, tag=None,
                      native=True, name='causal-conv1d'):
        from packaging.tags import sys_tags

        root = Path(self.enterContext(TemporaryDirectory(prefix='kai prebuilt ')))
        tag = tag or str(next(sys_tags()))
        release = release or f'{kernels.CAUSAL}+{kernels.causal_build_tag(torch, installed)}'
        canonical = f'causal_conv1d-{release}-{tag}.whl'
        wheel = root / (basename or canonical)
        dist_info = f'causal_conv1d-{release}.dist-info'
        files = {
            f'{dist_info}/METADATA': f'Metadata-Version: 2.1\nName: {name}\nVersion: {release}\n'.encode(),
            f'{dist_info}/WHEEL': f'Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: {tag}\n'.encode(),
            'causal_conv1d/__init__.py': b'# Safe metadata-only fixture; no native code is loaded.\n',
        }
        if native:
            files['causal_conv1d_cuda.so'] = b'test fixture; not an executable CUDA extension'
        record = f'{dist_info}/RECORD'
        checksums = []
        for path, data in files.items():
            digest = urlsafe_b64encode(sha256(data).digest()).decode().rstrip('=')
            checksums.append(f'{path},sha256={digest},{len(data)}')
        files[record] = ('\n'.join([*checksums, f'{record},,']) + '\n').encode()
        with ZipFile(wheel, 'w') as archive:
            for path, data in files.items():
                archive.writestr(path, data)
        return wheel, canonical

    def test_one_exported_wheel_uses_normal_index_for_other_dependencies(self):
        from packaging.tags import sys_tags

        torch = SimpleNamespace(version=SimpleNamespace(cuda='13.0'),
                                _C=SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True))
        installed = '2.12.0+cu130'
        tag = str(next(sys_tags()))
        renamed = f'causal_conv1d-1.7.0cu130.torch2.12.0.cu130.abi1-{tag}.whl'
        wheel, canonical = self.fixture_wheel(torch, installed, basename=renamed)
        source_bytes = wheel.read_bytes()
        wheel.chmod(0o444)
        wheel.parent.chmod(0o555)
        self.addCleanup(wheel.parent.chmod, 0o755)
        staged = None

        def run(argv, **_):
            nonlocal staged
            if '--reinstall-package' in argv:
                staged = Path(argv[-1])
                self.assertEqual(staged.name, canonical)
                self.assertNotEqual(staged.parent, wheel.parent)
                self.assertEqual(staged.read_bytes(), source_bytes)
            return SimpleNamespace(returncode=0)

        with (patch.object(kernels, 'version', return_value=installed),
              patch.object(kernels, 'wheel_published') as catalog,
              patch.object(kernels, 'check_compiler') as compiler,
              patch.object(kernels.subprocess, 'run', side_effect=run) as installer):
            kernels.install(torch, uv=True, causal_wheel=wheel)
        catalog.assert_not_called()
        compiler.assert_not_called()
        calls = [c.args[0] for c in installer.call_args_list]
        self.assertEqual(len(calls), 3)
        self.assertIn('--no-deps', calls[0])
        self.assertIn('flash-linear-attention[cuda]==0.6.2', calls[1])
        self.assertIn('liger-kernel==0.8.7', calls[1])
        self.assertTrue(all('--no-index' not in c and '--no-build-isolation' not in c for c in calls))
        self.assertFalse(staged.exists())
        self.assertEqual(list(wheel.parent.iterdir()), [wheel])
        self.assertEqual(wheel.read_bytes(), source_bytes)
        self.assertEqual(wheel.stat().st_mode & 0o777, 0o444)

    def test_renamed_prebuilt_wheel_checks_target_abi_and_optional_checksum(self):
        torch = SimpleNamespace(version=SimpleNamespace(cuda='13.0'),
                                _C=SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True))
        installed = '2.12.0+cu130'
        wheel, canonical = self.fixture_wheel(torch, installed, basename='a file with no extension')
        staging = Path(self.enterContext(TemporaryDirectory()))
        digest = sha256(wheel.read_bytes()).hexdigest()
        self.assertEqual(kernels.prebuilt_wheel(wheel, torch, installed, staging).name, canonical)
        original_manifest = wheel.with_name(canonical + '.json')
        original_manifest.write_text(json.dumps({'wheel': canonical, 'sha256': digest}))
        self.assertEqual(kernels.prebuilt_wheel(wheel, torch, installed, staging).name, canonical)
        original_manifest.write_text(json.dumps({'wheel': canonical, 'sha256': '0' * 64}))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            kernels.prebuilt_wheel(wheel, torch, installed, staging)
        original_manifest.rename(wheel.with_name(wheel.name + '.json'))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            kernels.prebuilt_wheel(wheel, torch, installed, staging)
        wheel.with_name(wheel.name + '.json').write_text(json.dumps({'wheel': canonical, 'sha256': digest}))
        self.assertEqual(kernels.prebuilt_wheel(wheel, torch, installed, staging).name, canonical)
        for release, cuda, abi in ((installed, '13.0', False),
                                   ('2.12.1+cu130', '13.0', True),
                                   ('2.12.0+cu126', '12.6', True)):
            with self.subTest(release=release, cuda=cuda, abi=abi):
                torch.version.cuda = cuda
                torch._C._GLIBCXX_USE_CXX11_ABI = abi
                with self.assertRaisesRegex(ValueError, 'does not match PyTorch'):
                    kernels.prebuilt_wheel(wheel, torch, release, staging)
        wheel.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            kernels.prebuilt_wheel(wheel, torch, installed, staging)

    def test_filename_cannot_override_bad_wheel_contents(self):
        torch = SimpleNamespace(version=SimpleNamespace(cuda='13.0'),
                                _C=SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True))
        installed = '2.12.0+cu130'
        staging = Path(self.enterContext(TemporaryDirectory()))
        good, canonical = self.fixture_wheel(torch, installed)
        for options, error in (({'tag': 'cp39-cp39-linux_x86_64'}, 'this Python and platform'),
                               ({'tag': 'cp312-cp312-win_amd64'}, 'this Python and platform'),
                               ({'name': 'wrong-project'}, 'Expected causal-conv1d'),
                               ({'native': False}, 'no compiled')):
            with self.subTest(options=options):
                path, _ = self.fixture_wheel(torch, installed, basename=canonical, **options)
                with self.assertRaisesRegex(ValueError, error):
                    kernels.prebuilt_wheel(path, torch, installed, staging)
        good.write_bytes(b'not a wheel')
        with self.assertRaisesRegex(ValueError, 'invalid causal-conv1d wheel'):
            kernels.prebuilt_wheel(good, torch, installed, staging)

    def test_legacy_official_wheel_requires_its_environment_bearing_asset_name(self):
        torch = SimpleNamespace(version=SimpleNamespace(cuda='13.0'),
                                _C=SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True))
        installed = '2.12.0+cu130'
        official = kernels.upstream_wheel(torch, installed).rsplit('/', 1)[-1]
        tag = official.removesuffix('.whl').split('-', 2)[2]
        wheel, _ = self.fixture_wheel(torch, installed, basename=official, release=kernels.CAUSAL, tag=tag)
        staging = Path(self.enterContext(TemporaryDirectory()))
        self.assertEqual(kernels.prebuilt_wheel(wheel, torch, installed, staging).name, official)
        renamed = wheel.rename(wheel.with_name('unknown release wheel.whl'))
        with self.assertRaisesRegex(ValueError, 'original compatible upstream release filename'):
            kernels.prebuilt_wheel(renamed, torch, installed, staging)

    def test_a_failed_explicit_wheel_install_does_not_compile(self):
        torch = SimpleNamespace(version=SimpleNamespace(cuda='13.0'),
                                _C=SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True))
        installed = '2.12.0+cu130'
        wheel, _ = self.fixture_wheel(torch, installed)
        with (patch.object(kernels, 'version', return_value=installed),
              patch.object(kernels, 'wheel_published') as catalog,
              patch.object(kernels, 'check_compiler') as compiler,
              patch.object(kernels.subprocess, 'run', side_effect=kernels.subprocess.CalledProcessError(1, 'pip')) as run,
              self.assertRaises(kernels.subprocess.CalledProcessError)):
            kernels.install(torch, causal_wheel=wheel)
        run.assert_called_once()
        compiler.assert_not_called()
        catalog.assert_not_called()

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

    def test_setup_check_requires_pinned_liger_and_its_training_apis(self):
        apply = SimpleNamespace(apply=lambda *args: None)
        with (patch.object(kernels, 'check_installed') as gdn,
              patch.dict(sys.modules, {
                  'liger_kernel.ops': SimpleNamespace(LigerRMSNormFunction=apply,
                                                       LigerSiLUMulFunction=apply),
                  'liger_kernel.transformers.fused_linear_cross_entropy':
                      SimpleNamespace(LigerFusedLinearCrossEntropyLoss=lambda *args: None),
              }),
              patch.object(kernels, 'installed_release', return_value='0.8.7') as release,
              patch('builtins.print') as output):
            kernels.main(['--check'])
            release.assert_called_once_with('liger-kernel')
            gdn.assert_called_once()
            self.assertIn('liger-kernel 0.8.7', output.call_args.args[0])
            for bad in ('not installed', '0.8.6'):
                release.return_value = bad
                with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stopped:
                    kernels.main(['--check'])
                self.assertEqual(stopped.exception.code, 1)
                self.assertIn('liger-kernel==0.8.7', err.getvalue())
            release.return_value = '0.8.7'
            with patch.dict(sys.modules, {'liger_kernel.ops': None}), self.assertRaises(ImportError):
                kernels.check_liger_installed()

    def test_missing_required_packages_cannot_pass_preflight(self):
        with (patch.object(kernels, 'missing_packages', return_value=['causal-conv1d==1.7.0']),
              self.assertRaisesRegex(RuntimeError, 'Required CUDA packages')):
            kernels.check_installed()
