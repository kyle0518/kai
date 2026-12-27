"""Offline acceptance coverage for the portable ``kai doctor`` smoke check."""
from importlib.util import find_spec
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from training import acceptance


class Progress:
    def update(self, *_args, **_kwargs):
        pass

    def finish(self, *_args, **_kwargs):
        pass

    def clear(self):
        pass


class AcceptanceTests(unittest.TestCase):
    def test_report_records_failure_and_is_atomic_json(self):
        args = SimpleNamespace(device='cpu', gpu_smoke='tiny', mixed_precision='off', check_ce=False)
        report = acceptance.new_report(args, ['--device', 'cpu', '--gpu-smoke', 'tiny'])
        acceptance.record_failure(report, RuntimeError('fixture failure'))
        acceptance.finish(report, 'failed')
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / 'nested' / 'doctor.json'
            acceptance.write_report(path, report)
            loaded = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(loaded['schema'], acceptance.SCHEMA)
        self.assertEqual(loaded['status'], 'failed')
        self.assertEqual(loaded['error'], {'type': 'RuntimeError', 'message': 'fixture failure'})
        self.assertEqual(loaded['checks'][-1]['status'], 'failed')
        self.assertGreaterEqual(loaded['duration_seconds'], 0.)

    @unittest.skipUnless(all(find_spec(name) for name in ('torch', 'transformers')), 'requires training stack')
    def test_tiny_config_is_local_hybrid_and_deterministic_examples(self):
        config = acceptance.tiny_config()
        self.assertEqual(config.model_type, 'qwen3_5_text')
        self.assertEqual(config.num_hidden_layers, 24)
        self.assertEqual(config.layer_types, (['linear_attention'] * 3 + ['full_attention']) * 6)
        self.assertTrue(config.tie_word_embeddings)
        self.assertFalse(config.use_cache)
        examples = acceptance.backbone.examples()
        self.assertEqual(len(examples), 2)
        self.assertEqual(examples, acceptance.backbone.examples())
        self.assertTrue(all(example.prompt and example.target for example in examples))
        self.assertLess(max(max(example.prompt + example.target) for example in examples), config.vocab_size)

    @unittest.skipUnless(all(find_spec(name) for name in ('torch', 'transformers')), 'requires training stack')
    def test_cpu_tiny_update_and_resume_parity(self):
        import torch

        args = SimpleNamespace(device='cpu', gpu_smoke='resume', mixed_precision='off', check_ce=False)
        report = acceptance.new_report(args, ['--device', 'cpu', '--gpu-smoke'])
        environment = {'device': 'cpu', 'gpus': [{'index': None, 'name': 'CPU', 'dtype': 'float32'}]}
        acceptance.set_environment(report, environment)
        acceptance.environment_passed(report)
        acceptance.run(args, environment, Progress(), report)
        acceptance.finish(report, 'passed')

        self.assertEqual(report['status'], 'passed')
        self.assertEqual([row['name'] for row in report['checks']],
                         ['environment', 'cpu.tiny_update'])
        check = report['checks'][-1]
        self.assertEqual(check['status'], 'passed')
        self.assertGreater(check['changed_parameters'], 0)
        self.assertGreater(check['max_parameter_delta'], 0.)
        self.assertTrue(math.isfinite(check['validation_loss']))
        self.assertTrue(math.isfinite(check['loss']))
        self.assertTrue(math.isfinite(check['gradient_norm']))
        self.assertEqual(check['model']['optimizer'], 'mix')
        self.assertEqual(check['model']['architecture']['lastkv_chunk_size'], 4)
        self.assertEqual(check['model']['ple']['groups'], [1, 3, 5])
        self.assertEqual(check['objectives']['mtp_depth'], 2)
        self.assertGreater(check['second_update']['objectives']['mtp_loss'], 0.)
        self.assertEqual(set(check['feature_gradient_norms']),
                         {'loop', 'loop_lora', 'loop_norm', 's0', 'block_attnres', 'esc',
                          'gated_residual', 'ple', 'mtp', 'lastkv'})
        self.assertTrue(all(math.isfinite(x) and x > 0 for x in check['feature_gradient_norms'].values()))
        self.assertEqual(check['resume']['status'], 'passed')
        self.assertEqual(check['resume']['restored_step'], 1)
        self.assertTrue(all(value == 0. for value in
                            check['resume']['checkpoint_round_trip_max_abs_delta'].values()))

        expected = {'full': {'weight': torch.tensor([1., 2.])}}
        actual = {'full': {'weight': torch.tensor([1., 2.])}}
        self.assertEqual(acceptance._compare_tree(
            torch, expected, actual, exact=True, device=torch.device('cpu')), {'state': 0.})
        actual['full']['weight'][1] = 3.
        with self.assertRaisesRegex(AssertionError, 'tensors differ'):
            acceptance._compare_tree(torch, expected, actual, exact=True, device=torch.device('cpu'))


if __name__ == '__main__':
    unittest.main()
