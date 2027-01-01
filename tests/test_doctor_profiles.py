"""Doctor dependency checks for both supported runtime profiles, without GPU imports."""
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from training import container_runtime, dependency_profiles


class DoctorProfileTests(unittest.TestCase):
    def check(self, profile, found):
        report = {'packages': {}}
        with patch.object(container_runtime, 'version', side_effect=found):
            container_runtime._check_packages(Mock(), report, profile)
        return report['packages']

    def test_both_profiles_check_exact_expected_packages(self):
        for name, py, torch in (('primary', (3, 12), '2.12.0+cu130'),
                                ('legacy', (3, 10), '2.11.0+cu128')):
            profile = dependency_profiles.profile_for_runtime(python_version=py, torch_version=torch)
            self.assertEqual(profile.name, name)
            pins = profile.package_pins()
            self.assertEqual(self.check(profile, pins.__getitem__), {
                package: {'expected': expected, 'found': expected} for package, expected in pins.items()
            })

    def test_primary_transformers_not_accepted_as_legacy(self):
        legacy = dependency_profiles.PROFILES['legacy']
        pins = legacy.package_pins()
        pins['transformers'] = '5.27.1'
        with self.assertRaisesRegex(RuntimeError, r'legacy profile expects 5\.20\.2, got 5\.27\.1'):
            self.check(legacy, pins.__getitem__)

    def test_missing_legacy_hub_dependency_is_reported(self):
        legacy = dependency_profiles.PROFILES['legacy']
        def found(name):
            if name == 'huggingface-hub':
                raise PackageNotFoundError(name)
            return legacy.package_pins()[name]
        with self.assertRaisesRegex(RuntimeError, r'huggingface-hub: legacy profile expects 2\.9\.0, got missing'):
            self.check(legacy, found)

    def test_unsupported_runtime_fails_before_cuda_or_package_probe(self):
        fake_torch = SimpleNamespace(__version__='2.11.0+cu128',
                                     version=SimpleNamespace(cuda='12.8', hip=None))
        with (patch.dict('sys.modules', {'torch': fake_torch}),
              patch.object(dependency_profiles.sys, 'version_info', (3, 12)),
              patch.object(container_runtime, '_check_packages') as package_check,
              patch.object(container_runtime, '_check_training_imports') as imports):
            report = {}
            with self.assertRaisesRegex(RuntimeError, r'Unsupported KAI dependency stack'):
                container_runtime.check_environment(SimpleNamespace(device='cuda'), Mock(), report=report)
            self.assertEqual(report['environment']['torch']['version'], '2.11.0+cu128')
            package_check.assert_not_called()
            imports.assert_not_called()


if __name__ == '__main__':
    unittest.main()
