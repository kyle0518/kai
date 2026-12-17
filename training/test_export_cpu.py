"""Offline export tests; set KAI_LLAMA_DIR and KAI_TINY_QWEN for native integration."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import export_cpu as export, prepare_sft, sft
from .test_sft import tiny_model


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_q4_recipe_and_no_gpu(self):
        hf, out = self.root / 'hf', self.root / 'export'
        hf.mkdir()
        out.mkdir()
        calls = []

        def fake(command, *, capture=False):
            calls.append(command)
            if 'llama-quantize' in str(command[0]):
                Path(command[-3]).write_bytes(b'GGUF' + b'\0' * 1024)
            if 'llama-completion' in str(command[0]):
                self.assertEqual(command[command.index('-ngl') + 1], 0)
                self.assertEqual(command[-1], '對話範本')
                return '哈囉！'
            if 'llama-bench' in str(command[0]):
                return '[{"avg_ts":1.0}]'
        with patch.object(export, 'invoke', side_effect=fake):
            results = export.convert(hf, out, self.root, 2, '對話範本', bench=True, compare_q8=True)
        self.assertIn('--no-mtp', calls[0])
        self.assertIn('--pure', calls[1])
        self.assertIn('--token-embedding-type', calls[1])
        self.assertTrue(results['q4_0']['visible_response'])
        self.assertEqual(set(results), {'q4_0', 'q8_0'})
        self.assertTrue((out / 'bench-q4_0.json').is_file())

    def test_empty_cpu_decode_does_not_publish_export(self):
        llama, out = self.root / 'llama', self.root / 'published'
        for path in ('convert_hf_to_gguf.py', 'build/bin/llama-quantize', 'build/bin/llama-completion'):
            target = llama / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()

        def fake(command, *, capture=False):
            if 'llama-quantize' in str(command[0]):
                Path(command[-3]).write_bytes(b'GGUF' + b'\0' * 1024)
            if 'llama-completion' in str(command[0]):
                return ' \n\t'

        with patch.object(export, 'export_full', return_value=('prompt', {})), \
                patch.object(export, 'invoke', side_effect=fake):
            with self.assertRaisesRegex(ValueError, 'produced no visible text'):
                export.run(SimpleNamespace(output=out, llama_dir=llama, full_run=self.root / 'run',
                                           bench=False, compare_q8=False, keep_f16=False, keep_hf=False,
                                           model=None, revision=None, merge_dtype='float32', threads=2))
        self.assertFalse(out.exists())

    @unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers', 'peft')),
                         'install training/requirements-sft.txt plus PyTorch')
    def test_merge_reload_and_optional_gguf(self):
        import torch
        from . import qwen

        self.enterContext(patch.dict(os.environ, {'HF_HUB_OFFLINE': '1'}))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        if os.getenv('KAI_TINY_QWEN'):
            model = os.environ['KAI_TINY_QWEN']
        else:
            model = str(self.root / 'tiny')
            tiny_model(Path(model))
        data, run = self.root / 'data', self.root / 'run'
        prepare_sft.main(['--output', str(data)])
        sft.main(['--method', 'rslora', '--model', model, '--device', 'cpu', '--train', str(data / 'train.jsonl'),
                  '--validation', str(data / 'validation.jsonl'), '--gradient-accumulation', '1',
                  '--max-steps', '1', '--output', str(run)])
        hf = self.root / 'merged'
        _, info = export.merge(run / 'adapter', model, None, hf, 'float32')
        self.assertLess(info['relative_rms_logit_error'], .002)
        self.assertEqual(qwen.load_tokenizer(str(hf)).eos_token, '<|im_end|>')
        reloaded = qwen.load_model(str(hf), dtype=torch.float32)
        self.assertTrue(torch.isfinite(reloaded(torch.tensor([[1, 2]])).logits).all())
        if os.getenv('KAI_TINY_QWEN') and os.getenv('KAI_LLAMA_DIR'):
            # The default byte-only unit-test tokenizer isn't a llama.cpp Qwen tokenizer.
            out = self.root / 'cpu'
            export.main(['--adapter', str(run / 'adapter'), '--model', model, '--output', str(out),
                         '--llama-dir', os.environ['KAI_LLAMA_DIR'], '--threads', '2', '--bench'])
            self.assertTrue((out / 'kai-q4_0.gguf').is_file())
            self.assertTrue(json.loads((out / 'bench-q4_0.json').read_text()))
            self.assertFalse((out / 'kai-f16.gguf').exists())

    @unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers', 'peft')),
                         'install training/requirements-sft.txt plus PyTorch')
    def test_full_loop_unroll_cache_and_optional_gguf(self):
        import torch
        from . import qwen

        self.enterContext(patch.dict(os.environ, {'HF_HUB_OFFLINE': '1'}))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        model = os.getenv('KAI_TINY_QWEN') or str(self.root / 'tiny')
        if not os.getenv('KAI_TINY_QWEN'):
            tiny_model(Path(model))
        data, run, hf = self.root / 'data', self.root / 'full', self.root / 'hf'
        prepare_sft.main(['--output', str(data)])
        sft.main(['--model', model, '--device', 'cpu', '--method', 'full',
                  '--architecture', 'loop', '--architecture-layers', '0,1',
                  '--train', str(data / 'train.jsonl'), '--validation', str(data / 'validation.jsonl'),
                  '--gradient-accumulation', '1', '--max-steps', '1', '--output', str(run)])
        _, info = export.export_full(run, model, None, hf, 'float32')
        self.assertEqual(info['schedule'], (0, 1, 0, 1))
        self.assertLessEqual(info['relative_rms_logit_error'], 1e-5)
        reloaded = qwen.load_model(str(hf), dtype=torch.float32).eval()
        layers = reloaded.model.layers
        self.assertEqual(len(layers), 4)
        self.assertEqual([layers[0].linear_attn.layer_idx, layers[1].self_attn.layer_idx,
                          layers[2].linear_attn.layer_idx, layers[3].self_attn.layer_idx], [0, 1, 2, 3])
        self.assertIsNot(layers[0].mlp.down_proj.weight, layers[2].mlp.down_proj.weight)
        torch.testing.assert_close(layers[0].mlp.down_proj.weight, layers[2].mlp.down_proj.weight)
        ids = torch.tensor([[20, 5, 22, 3, 10, 11, 12]])
        with torch.no_grad():
            expected = reloaded(ids, use_cache=False, logits_to_keep=1).logits
            prefill = reloaded(ids[:, :-1], use_cache=True, logits_to_keep=1)
            continued = reloaded(ids[:, -1:], past_key_values=prefill.past_key_values,
                                 use_cache=True, logits_to_keep=1)
            torch.testing.assert_close(continued.logits, expected, atol=1e-5, rtol=1e-5)
        if os.getenv('KAI_TINY_QWEN') and os.getenv('KAI_LLAMA_DIR'):
            out = self.root / 'cpu'
            result = export.main(['--full-run', str(run), '--model', model, '--output', str(out),
                                  '--llama-dir', os.environ['KAI_LLAMA_DIR'], '--threads', '2', '--bench'])
            self.assertEqual(result['exported_layers'], 4)
            self.assertGreater(result['files']['q4_0']['bytes'], 1024)
            self.assertTrue(json.loads((out / 'bench-q4_0.json').read_text()))
