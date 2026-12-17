"""Regression checks for local, bounded edits on an offline tiny Qwen."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import edit, prepare_sft, sft
from .test_sft import tiny_model


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers', 'peft')),
                     'install training/requirements-sft.txt plus PyTorch')
class EditTests(unittest.TestCase):
    def test_projection_and_radius(self):
        import torch
        x = torch.eye(4)[:2]
        span = edit.protected_span(x, 2)
        changed = edit.bounded_change(torch.ones(7, 4), span, .05)
        torch.testing.assert_close(changed @ x.T, torch.zeros(7, 2))
        self.assertLessEqual(changed.norm().item(), .050001)
        with self.assertRaises(ValueError):
            edit.protected_span(torch.zeros(2, 4), 1)

    def test_only_one_output_delta_changes_and_is_reversible(self):
        import torch
        from safetensors.torch import load_file

        self.enterContext(patch.dict(os.environ, {'HF_HUB_OFFLINE': '1'}))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        root = Path(self.enterContext(TemporaryDirectory()))
        model, base = root / 'model', root / 'sft'
        tiny_model(model)
        for name, prompts, target in [
                ('fix', ['星期一有開嗎？', '週一能入館嗎？', '禮拜一能參觀嗎？', '星期一休館嗎？'], '週一休館。'),
                ('keep', ['幫我打招呼。', '你好嗎？', '嗨！', '早安！'], '你好！')]:
            path = root / f'{name}.jsonl'
            path.write_text(''.join(json.dumps(dict(instruction=q, output=target)) + '\n' for q in prompts))
            prepare_sft.main(['--input', str(path), '--confirm-rights', '--license', 'test', '--reviewed',
                              '--output', str(root / name)])
        common = ['--model', str(model), '--device', 'cpu']
        sft.main([*common, '--method', 'rslora', '--train', str(root / 'keep/train.jsonl'), '--validation',
                  str(root / 'keep/validation.jsonl'), '--max-steps', '1', '--output', str(base)])
        source = base / 'adapter/adapter_model.safetensors'
        digest = prepare_sft.file_hash(source)
        args = [*common, '--init-adapter', str(base / 'adapter'), '--layer', '1',
                '--data', str(root / 'fix'), '--output', str(root / 'candidate')]
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            edit.main([*args, '--retain', str(root / 'fix')])
        summary = edit.main([*args, '--retain', str(root / 'keep')])
        self.assertTrue(summary['accepted'])
        self.assertLessEqual(summary['relative_change'], .050001)
        self.assertEqual(summary['validation_before'], summary['validation_ablated'])
        self.assertEqual(prepare_sft.file_hash(source), digest)
        old = load_file(source)
        new = load_file(root / 'candidate/adapter/adapter_model.safetensors')
        self.assertEqual(set(old), set(new))
        changed = [k for k in old if not torch.equal(old[k], new[k])]
        self.assertEqual(len(changed), 1)
        self.assertIn('layers.1.self_attn.o_proj.lora_B', changed[0])
