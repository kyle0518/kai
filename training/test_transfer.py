"""Offline smoke through real hybrid Qwen, including a nonzero CPT -> SFT transfer."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import cpt, prepare_sft, prepare_stage, sft
from .test_sft import tiny_model


class CorpusTests(unittest.TestCase):
    def test_supervises_every_token_exactly_once(self):
        for limit in (2, 3, 5, 16):
            tokens = [0, 1, 2, 3, 4, 5, 0]
            chunks = list(cpt.windows(tokens, limit))
            self.assertTrue(all(2 <= len(c) <= limit for c in chunks))
            self.assertEqual([t for chunk in chunks for t in chunk[1:]], tokens[1:])
            for a, b in zip(chunks[:-1], chunks[1:]):
                self.assertEqual(a[-1], b[0])


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers', 'peft')),
                     'install training/requirements-sft.txt plus PyTorch')
class TransferTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.enterContext(patch.dict(os.environ, {'HF_HUB_OFFLINE': '1'}))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.snapshot = self.root / 'snapshot'
        tiny_model(self.snapshot)
        prepare_stage.prepare('cpt', self.root / 'cpt')
        prepare_sft.main(['--output', str(self.root / 'sft')])
        self.common = ['--model', str(self.snapshot), '--device', 'cpu', '--batch-size', '1',
                       '--gradient-accumulation', '1', '--method', 'rslora', '--rank', '4', '--max-steps', '1']

    def run_stage(self, stage, name, *args):
        folder = self.root / ('cpt' if stage == 'cpt' else 'sft')
        return sft.main([*self.common, '--stage', stage, '--train', str(folder / 'train.jsonl'),
                         '--validation', str(folder / 'validation.jsonl'), '--output', str(self.root / name),
                         *args])

    def test_cpt_sft_lineage(self):
        import torch
        from peft import PeftModel
        from . import qwen

        parent = self.run_stage('cpt', 'first', '--max-length', '32')
        path = self.root / 'first/adapter'
        child = self.run_stage('sft', 'second', '--init-adapter', str(path))
        info = json.loads((self.root / 'second/run.json').read_text())['signature']
        self.assertEqual(info['parent']['adapter_sha256'], parent['adapter_sha256'])
        self.assertNotEqual(parent['adapter_sha256'], child['adapter_sha256'])
        base = qwen.load_model(str(self.snapshot), dtype=torch.float32)
        model = PeftModel.from_pretrained(base, str(path))
        tok = qwen.load_tokenizer(str(self.snapshot))
        valid = sft.read_split(self.root / 'sft/validation.jsonl', tok, 512)
        before = sft.validate(model, valid, 1, tok.pad_token_id, torch.device('cpu'))
        self.assertAlmostEqual(child['validation_loss_before'], before, places=5)
        with self.assertRaisesRegex(ValueError, 'same rank'):
            self.run_stage('sft', 'wrong-rank', '--init-adapter', str(path), '--rank', '8', '--dry-run')
        with self.assertRaisesRegex(ValueError, 'Cannot initialize'):
            self.run_stage('sft', 'wrong-origin', '--init-adapter', str(self.root / 'second/adapter'))
        with (path / 'adapter_model.safetensors').open('ab') as f:
            f.write(b'x')
        with self.assertRaisesRegex(ValueError, 'adapter changed'):
            self.run_stage('sft', 'changed', '--init-adapter', str(path))
