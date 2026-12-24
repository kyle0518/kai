"""Offline Dense-only tests for configurable Loop and PLE layouts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from importlib.util import find_spec

if not all(find_spec(p) for p in ('torch', 'transformers')):
    raise unittest.SkipTest('Install the training dependencies to check Qwen3.5')

import torch

from kai_model import ple_config
from kai_model.architecture import compose_model
from kai_model.architecture_config import architecture_settings
from training import plan_training, qwen


class DenseFamilyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_dense_pinned_plans(self):
        layouts = {24: (8, [0, 8, 16]), 32: (12, [0, 12, 20]), 64: (28, [0, 28, 36])}
        dense_sizes = {'0.8B', '2B', '4B', '9B', '27B'}
        for name, pin in qwen.REVISIONS.items():
            if qwen.size_key(name) not in dense_sizes:
                continue
            with self.subTest(name=name):
                self.assertEqual(qwen.revision_for(name), pin)
                args = SimpleNamespace(model=name, revision=None, architecture='loop', gated_residual=True,
                                       ple=True, ple_groups=None, mtp=True, mtp_depth=1,
                                       optimizer='adafactor', max_length=256)
                revision, spec = plan_training.model_budget(args, torch)
                self.assertEqual(revision, pin)
                shape = spec['shape']
                n = len(shape.layer_types)
                self.assertIn(n, layouts)
                first, readers = layouts[n]
                self.assertEqual(sum(shape.dual_cores, ()), tuple(range(first, first + 8)))
                self.assertEqual(list(shape.ple_layers), readers)
                self.assertEqual(len(shape.checkpoint_groups), n + 8)
                self.assertEqual(len(set(shape.checkpoint_groups)), n)

    def test_dense_custom_width_plans(self):
        cases = (('Qwen/Qwen3.5-0.8B', 12, 4, [0, 4, 16]),
                 ('Qwen/Qwen3.5-4B', 16, 8, [0, 8, 24]),
                 ('Qwen/Qwen3.5-27B', 16, 24, [0, 24, 40]))
        for name, width, first, readers in cases:
            with self.subTest(name=name):
                args = SimpleNamespace(model=name, revision=None, architecture='loop', loop_layers=width,
                                       gated_residual=False, ple=True, ple_groups=None, mtp=False,
                                       optimizer='adafactor', max_length=256)
                _, spec = plan_training.model_budget(args, torch)
                shape = spec['shape']
                self.assertEqual(sum(shape.dual_cores, ()), tuple(range(first, first + width)))
                self.assertEqual(list(shape.ple_layers), readers)
                self.assertEqual(len(shape.checkpoint_groups), len(shape.layer_types) + width)

    def test_dense_64_round_trip(self):
        from .test_sft import tiny_model

        n = 64
        layers = (['linear_attention'] * 3 + ['full_attention']) * (n // 4)
        with TemporaryDirectory() as folder:
            tiny_model(Path(folder), layers)
            model = qwen.load_model(folder, dtype=torch.float32).eval()
            ids = torch.tensor([[5, 7, 19, 28, 11]])
            with torch.no_grad():
                expected = model(ids, use_cache=False).logits
            settings = architecture_settings('loop', gated_residual=True, depth=n)
            idx = dict(version=2, groups=list(ple_config.default_dense_groups(n)), bigram=[], trigram=[], excluded=[])
            with patch.dict(ple_config.ROWS_BY_VERSION, {2: 8}):
                compose_model(model, settings, ple_index=idx)
            self.assertEqual(model.model.cores, (tuple(range(28, 32)), tuple(range(32, 36))))
            self.assertEqual(model.model.schedule, (
                *range(28), *range(28, 32), *range(28, 32),
                *range(32, 36), *range(32, 36), *range(36, 64)))
            self.assertEqual(tuple(model.model.kai_ple.readers), ('0', '28', '36'))
            with torch.no_grad():
                torch.testing.assert_close(model(ids, use_cache=False).logits, expected)
                for gate in model.model.loop_gates:
                    gate.bias.fill_(.2)
                expected = model(ids, use_cache=False).logits
                prompt = model(ids[:, :-1], use_cache=True)
                self.assertEqual(len(prompt.cache.layers), n + 8)
                next_token = model(ids[:, -1:], cache=prompt.cache, use_cache=True)
                torch.testing.assert_close(next_token.logits[:, -1], expected[:, -1], atol=1e-5, rtol=1e-4)
            model.train()
            result = model(ids, labels=ids, use_cache=False)
            torch.testing.assert_close(result.logits, expected)
            result.loss.backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()))
