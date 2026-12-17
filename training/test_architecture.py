"""Offline contracts and tiny Qwen3.5 round trips for structure experiments."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .architecture_config import ARCHITECTURE_FILE, architecture_settings, read_architecture


class ArchitectureSettingsTests(unittest.TestCase):
    def test_defaults_and_rejections(self):
        self.assertEqual(architecture_settings()['layers'], [])
        self.assertEqual(architecture_settings('loop')['layers'], [8, 9, 10, 11])
        self.assertEqual(architecture_settings('moe', '0, 2')['experts'], 2)
        for args in [('dense', [0]), ('loop', [0, 2]), ('moe', [1, 1]),
                     ('loop', [0], True), ('loop', [0], 5), ('moe', [0], None, 1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                architecture_settings(*args)

    def test_adapter_metadata_legacy_and_schema(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(read_architecture(folder), architecture_settings())
            path = folder / ARCHITECTURE_FILE
            expected = architecture_settings('moe', [0])
            path.write_text(json.dumps(expected), encoding='utf-8')
            self.assertEqual(read_architecture(folder), expected)
            path.write_text(json.dumps({**expected, 'version': True}), encoding='utf-8')
            with self.assertRaises(ValueError):
                read_architecture(folder)


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers', 'peft')),
                     'install SFT dependencies and PyTorch to exercise the architecture')
class ArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from . import prepare_sft
        from .test_sft import tiny_model

        env = patch.dict(os.environ, {'HF_HUB_OFFLINE': '1'})
        env.start()
        cls.addClassCleanup(env.stop)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.snapshot = cls.root / 'tiny'
        tiny_model(cls.snapshot)
        cls.data = cls.root / 'sft-data'
        source = cls.root / 'dialogs.json'
        source.write_text(json.dumps([dict(instruction=q, output=a) for q, a in [
            ('你好', '你好！'), ('早安', '早安！'), ('明天見', '再見。'),
            ('今天？', '今天！'), ('晚安！', '晚安。'), ('我想問你', '你好。')]]), encoding='utf-8')
        with redirect_stdout(io.StringIO()):
            prepare_sft.main(['--input', str(source), '--license', 'test fixture',
                              '--confirm-rights', '--reviewed', '--output', str(cls.data)])
        cls.sft_argv = ['--model', str(cls.snapshot), '--train', str(cls.data / 'train.jsonl'),
                        '--validation', str(cls.data / 'validation.jsonl'), '--device', 'cpu',
                        '--batch-size', '2', '--gradient-accumulation', '1', '--method', 'rslora', '--rank', '4',
                        '--max-steps', '1']

    def base(self):
        import torch

        from .qwen import load_model

        return load_model(str(self.snapshot), dtype=torch.float32).eval()

    def tokens(self):
        import torch

        return torch.tensor([[4, 7, 17, 27, 35, 67], [44, 45, 52, 73, 64, 70]])

    def test_loop_matches_at_r1_and_executes_shared_layers_at_r2(self):
        import torch

        from .architecture import apply_architecture, loop_schedule

        tokens = self.tokens()
        dense = self.base()
        with torch.no_grad():
            expected = dense(tokens, use_cache=False).logits
            loop = self.base()
            before = dict(loop.named_parameters())
            apply_architecture(loop, 'loop', [0, 1], repeats=1)
            self.assertEqual(set(before), set(dict(loop.named_parameters())))
            for name, p in loop.named_parameters():
                self.assertIs(p, before[name])
            torch.testing.assert_close(loop(tokens, use_cache=False).logits, expected)
            loop = apply_architecture(self.base(), 'loop', [0, 1], repeats=2)
            hits = []
            for i, layer in enumerate(loop.model.layers):
                layer.register_forward_pre_hook(lambda _m, _inp, i=i: hits.append(i))
            actual = loop(tokens, use_cache=False).logits
            self.assertEqual(hits, [0, 1, 0, 1])
            self.assertFalse(torch.allclose(actual, expected))
            self.assertEqual(len(loop_schedule(24, [8, 9, 10, 11], 2)), 28)
            with self.assertRaisesRegex(ValueError, 'use_cache=False'):
                loop(tokens, use_cache=True)
            result = loop.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                   max_new_tokens=2, do_sample=False, pad_token_id=0,
                                   eos_token_id=None)
            self.assertEqual(result.shape[1], tokens.shape[1] + 2)

    def test_moe_initial_equivalence_and_padding_statistics(self):
        import torch

        from .architecture import apply_architecture, capture_routes, routing_balance

        tokens = self.tokens()
        mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]])
        dense, moe = self.base(), self.base()
        before = sum(p.numel() for p in dense.parameters())
        apply_architecture(moe, 'moe', [0, 1], experts=2)
        added_ffns = 2 * 3 * 32 * 64
        added_routers = 2 * 32 * 2
        self.assertEqual(sum(p.numel() for p in moe.parameters()), before + added_ffns + added_routers)
        with torch.no_grad(), capture_routes() as routes:
            logits = moe(tokens, attention_mask=mask, use_cache=False).logits
            loss, counts = routing_balance(routes, mask)
        torch.testing.assert_close(logits, dense(tokens, attention_mask=mask, use_cache=False).logits,
                                   atol=2e-6, rtol=2e-6)
        self.assertTrue(torch.isfinite(loss))
        torch.testing.assert_close(counts.sum(-1), torch.ones(2) * mask.sum())

    def test_route_objective_updates_router_with_checkpointing(self):
        import torch

        from . import qwen, sft

        settings = architecture_settings('moe', [0])
        from types import SimpleNamespace
        args = SimpleNamespace(model=str(self.snapshot), revision=None, rank=4, alpha=8,
                               method='rslora', architecture_config=settings)
        model = sft.create_model(args, torch.float32, torch.device('cpu'), {})
        tok = qwen.load_tokenizer(str(self.snapshot))
        rows = sft.read_split(self.data / 'train.jsonl', tok, 512)[:2]
        trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
        router = next(p for k, p in trainable.items() if '.kai_router.modules_to_save.' in k)
        old = router.detach().clone()
        model.train()
        ce, aux, counts = sft.moe_terms(model, rows, tok.pad_token_id, torch.device('cpu'))
        (ce + aux).backward()
        self.assertIsNotNone(router.grad)
        self.assertTrue(torch.isfinite(router.grad).all())
        self.assertGreater(router.grad.abs().sum().item(), 0)
        opt = torch.optim.AdamW(trainable.values(), lr=1e-4, foreach=False)
        opt.step()
        self.assertFalse(torch.equal(old, router))
        self.assertIn('.mlp.experts.', next(k for k in trainable if 'mlp.experts' in k))
        self.assertEqual(counts.shape, (1, 2))

    def test_train_export_and_reload_both_variants(self):
        import torch
        from peft import PeftModel
        from safetensors.torch import load_file

        from . import qwen, sft
        from .architecture import apply_architecture

        for mode in ('loop', 'moe'):
            with self.subTest(mode=mode):
                out = self.root / mode
                with redirect_stdout(io.StringIO()):
                    actual = sft.main(self.sft_argv + ['--architecture', mode,
                                                      '--architecture-layers', '0,1',
                                                      '--output', str(out)])
                self.assertEqual(actual['step'], 1)
                config = read_architecture(out / 'adapter')
                self.assertEqual(config['architecture'], mode)
                signature = json.loads((out / 'run.json').read_text())['signature']
                self.assertEqual(signature['architecture'], config)
                adapter = load_file(out / 'adapter/adapter_model.safetensors')
                self.assertEqual(any('kai_router' in k for k in adapter), mode == 'moe')
                self.assertEqual(any('.mlp.experts.' in k for k in adapter), mode == 'moe')
                metric = json.loads((out / 'metrics.jsonl').read_text())
                self.assertEqual('routing' in metric, mode == 'moe')
                if mode == 'moe':
                    self.assertTrue(math.isfinite(metric['router_balance_loss']))
                    self.assertEqual(set(metric['routing']), {'0', '1'})
                base = apply_architecture(self.base(), mode, config['layers'],
                                          config['repeats'], config['experts'])
                model = PeftModel.from_pretrained(base, str(out / 'adapter'))
                tok = qwen.load_tokenizer(str(self.snapshot))
                val = sft.read_split(self.data / 'validation.jsonl', tok, 512)
                loss = sft.validate(model, val, 2, tok.pad_token_id, torch.device('cpu'))
                self.assertAlmostEqual(actual['validation_loss_after'], loss, places=6)
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'Resume mismatch'):
            sft.main(self.sft_argv + ['--architecture', 'loop', '--architecture-layers', '0,1',
                                     '--output', str(self.root / 'mismatch'),
                                     '--resume', str(self.root / 'moe/checkpoint.pt')])
        with self.assertRaisesRegex(ValueError, 'not TPU'):
            sft.main(self.sft_argv + ['--architecture', 'moe', '--device', 'tpu',
                                     '--output', str(self.root / 'tpu')])


if __name__ == '__main__':
    unittest.main()
