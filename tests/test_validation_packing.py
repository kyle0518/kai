"""Regression coverage for validation-only padding-free packing integration."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import prepare_sft, qwen, sft, train
from training.variable import VariableLengthBatch


HAS_VALIDATION = find_spec('training.validation') is not None
HAS_TORCH = find_spec('torch') is not None
HAS_TRAINING_DEPS = all(find_spec(name) for name in ('torch', 'transformers', 'tokenizers', 'yaml'))


@unittest.skipUnless(HAS_VALIDATION and HAS_TORCH, 'requires validation engine and PyTorch')
class ValidationExecutorPackingTests(unittest.TestCase):
    def test_padding_free_full_logit_flag_reaches_loss_fn_with_a_packed_batch(self):
        import torch
        from training.validation.config import DatasetSpec, ValidationConfig
        from training.validation.executor import ValidationExecutor

        rows = [SimpleNamespace(prompt=[1, 2], target=[3, 4]),
                SimpleNamespace(prompt=[5], target=[6, 7, 8])]
        config = ValidationConfig(
            datasets=(DatasetSpec('target', Path('unused.jsonl'), role='target'),),
            batch_size=2, token_budget=16, inference_mode=False,
            padding_free=True, selective_logits=False)
        calls = []

        def loss_fn(_model, batch, _pad, _device, *, selective_logits=True):
            calls.append((batch, selective_logits))
            return torch.tensor(0., dtype=torch.float64)

        executor = ValidationExecutor(object(), pad=0, device=torch.device('cpu'),
                                      config=config, loss_fn=loss_fn)
        executor._loss(rows)
        self.assertEqual(len(calls), 1)
        batch, selective = calls[0]
        self.assertIsInstance(batch, VariableLengthBatch)
        self.assertFalse(selective)
        self.assertEqual(batch.num_tokens, sum(len(row.prompt) + len(row.target) - 1 for row in rows))


@unittest.skipUnless(HAS_VALIDATION and HAS_TRAINING_DEPS,
                     'requires validation engine and training dependencies')
class ValidationOnlyPackingSignatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from .test_sft import tiny_model

        env = patch.dict(os.environ, {'HF_HUB_OFFLINE': '1'})
        env.start()
        cls.addClassCleanup(env.stop)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory(prefix='kai validation packing ')
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.snapshot = cls.root / 'tiny'
        tiny_model(cls.snapshot)
        cls.data = cls.root / 'data'
        source = cls.root / 'dialogs.json'
        dialogs = [dict(instruction=question, output=answer) for question, answer in (
            ('你好', '你好！'), ('早安', '早安！'), ('明天見', '再見。'),
            ('今天？', '今天！'), ('晚安！', '晚安。'), ('我想問你', '你好。'))]
        source.write_text(json.dumps(dialogs, ensure_ascii=False), encoding='utf-8')
        with redirect_stdout(io.StringIO()):
            prepare_sft.main(['--input', str(source), '--reviewed', '--output', str(cls.data)])
        cls.config = cls.root / 'validation.yaml'
        cls.config.write_text(
            'datasets:\n  - name: target\n    path: data/validation.jsonl\n'
            '    role: target\n    kind: sft\n'
            'quick:\n  max_rows: 1\n'
            'batch_size: 2\ntoken_budget: 16\npadding_free: true\n'
            'selective_logits: false\nbaseline_full: false\nfinal_full: false\n'
            'scheduler:\n  mode: "off"\nselection:\n  objective: target\n',
            encoding='utf-8')
        cls.output = cls.root / 'run'
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            sft.main([
                '--model', str(cls.snapshot), '--data', str(cls.data), '--device', 'cpu',
                '--max-length', '128', '--batch-size', '2', '--gradient-accumulation', '1',
                '--max-steps', '1', '--eval-every', '0', '--save-every', '1',
                '--validation-config', str(cls.config), '--no-hf-upload', '--no-wandb',
                '--output', str(cls.output)])
        cls.checkpoint = cls.output / 'checkpoint.pt'
        cls.signature = torch.load(cls.checkpoint, map_location='cpu', weights_only=True)['signature']

    def test_validation_only_packing_pins_varlen_sources_and_capabilities(self):
        self.assertNotIn('batching', self.signature)
        self.assertTrue(self.signature['validation']['config']['padding_free'])
        self.assertIn('variable.py', self.signature['source_sha256'])
        self.assertIn('plan_storage.py', self.signature['source_sha256'])
        self.assertIn('varlen.py', self.signature['source_sha256'])
        self.assertTrue(self.signature['packed_execution'])

    def test_resume_rejects_changed_validation_packing_sources(self):
        for name in ('variable.py', 'plan_storage.py', 'varlen.py'):
            with self.subTest(source=name):
                changed = deepcopy(self.signature)
                changed['source_sha256'][name] = '0' * 64
                with self.assertRaisesRegex(ValueError, 'Resume mismatch'):
                    train.resume(self.checkpoint, changed, None, None, None)


if __name__ == '__main__':
    unittest.main()
