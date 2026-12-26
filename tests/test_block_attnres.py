"""Boundary attention on tiny Qwen3.5, offline and CPU only."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from kai_model.architecture import apply_architecture
from kai_model.architecture_config import architecture_settings
from training import cli, plan_training, qwen
from .test_sft import tiny_model


class BlockAttnResTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.source = Path(cls.enterClassContext(TemporaryDirectory())) / 'tiny'
        tiny_model(cls.source, (('linear_attention',) * 3 + ('full_attention',)) * 6)
        cls.stock = qwen.load_model(str(cls.source), dtype=torch.float32).eval()
        cls.ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

    def test_identity_and_gradient_replay(self):
        self.assertNotIn('block_attnres', architecture_settings())
        with self.assertRaises(ValueError):
            architecture_settings(block_attnres=1)
        reference = deepcopy(self.stock)
        model = apply_architecture(deepcopy(reference), block_attnres=True)
        reader = model.model.kai_block_attnres
        original = reference(self.ids, use_cache=False).logits
        actual = model(self.ids, use_cache=False).logits
        torch.testing.assert_close(actual, original, atol=0, rtol=0)
        for y in (original, actual):
            y.square().mean().backward()
        params = dict(model.named_parameters())
        for key, p in reference.named_parameters():
            torch.testing.assert_close(params[key].grad, p.grad, atol=0, rtol=0)
        self.assertTrue(reader.gate.grad.ne(0).all())
        self.assertTrue(reader.query.grad.eq(0).all())
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            reader.gate.fill_(.3)
            reader.query.normal_(std=.1)
        replay = deepcopy(model).train()
        replay.activation_checkpointing_enable(activation_checkpointing_kwargs={'use_reentrant': False})
        for m in (model, replay):
            m(self.ids, use_cache=False).logits.square().mean().backward()
        self.assertTrue(reader.query.grad.abs().sum(1).ne(0).all())
        for key, p in replay.named_parameters():
            torch.testing.assert_close(p.grad, params[key].grad, atol=1e-7, rtol=1e-5)

    @torch.inference_mode()
    def test_depth_weights_and_merged_sources(self):
        model = apply_architecture(deepcopy(self.stock), 'loop', block_attnres=True, loop_lora=True)
        decoder = model.model
        reader = decoder.kai_block_attnres
        reader.query.normal_(std=.05)
        reader.gate.fill_(.1)
        for gate in decoder.loop_gates:
            gate.bias.fill_(.3)
        reads, merged = [], []
        def collect(module, args, out):
            hidden, index, *sources = args
            self.assertEqual(index, len(reads))
            self.assertEqual(len(sources), index + 2)
            start = reads[-1][1] if reads else decoder.embed_tokens(self.ids)
            torch.testing.assert_close(sources[-1], hidden - start)
            keys = [F.rms_norm(s, (s.size(-1),), eps=reader.eps) for s in sources]
            scores = torch.stack([k @ reader.query[index] for k in keys], 0)
            mix = sum(w.unsqueeze(-1) * s for w, s in zip(scores.softmax(0), sources))
            torch.testing.assert_close(out, hidden + mix * reader.gate[index].tanh())
            reads.append((hidden, out))

        hooks = [g.register_forward_hook(lambda m, a, out: merged.append(out)) for g in decoder.loop_gates]
        hooks.append(reader.register_forward_hook(collect))
        model(self.ids, use_cache=False)
        for h in hooks:
            h.remove()
        self.assertEqual(len(reads), 5)
        self.assertIs(reads[2][0], merged[0])
        self.assertIs(reads[3][0], merged[1])

    @torch.inference_mode()
    def test_cache_is_token_local_and_request_local(self):
        for arch, options in [('dense', {}), ('loop', dict(loop_layers=12, esc=True, gated_residual=True))]:
            model = apply_architecture(deepcopy(self.stock), arch, block_attnres=True, **options)
            decoder = model.model
            decoder.kai_block_attnres.gate.fill_(.4)
            decoder.kai_block_attnres.query.normal_(std=.1)
            for gate in getattr(decoder, 'loop_gates', []):
                gate.bias.fill_(.2)
            expected = model(self.ids, use_cache=False).logits
            prefix = model(self.ids[:, :-2], use_cache=True)
            self.assertEqual(len(prefix.cache.layers), 24 if arch == 'dense' else 36)
            model(self.ids.flip(1), use_cache=True)
            last = model(self.ids[:, -2:], cache=prefix.cache, use_cache=True).logits
            torch.testing.assert_close(last, expected[:, -2:], atol=2e-5, rtol=1e-4)

    def test_plan_counts(self):
        from .test_plan_training import card
        for size, boundaries, params in [('0.8B', 5, 5125), ('4B', 7, 17927)]:
            opts = SimpleNamespace(model=f'Qwen/Qwen3.5-{size}', revision=None, architecture='loop',
                                   optimizer='adafactor', max_length=128, loop_lora=True)
            _, base = plan_training.model_budget(opts, torch)
            opts.block_attnres = True
            _, adapted = plan_training.model_budget(opts, torch)
            self.assertEqual(adapted['parameters'] - base['parameters'], params)
            self.assertTrue(adapted['shape'].block_attnres)
            self.assertEqual(adapted['shape'].checkpoint_groups, base['shape'].checkpoint_groups)
            with (patch.object(plan_training, 'detect', return_value=([card(0, 80)], 1, False, [])),
                  redirect_stdout(io.StringIO())):
                report = cli.main(['plan', 'cpt', '--model', f'Qwen/Qwen3.5-{size}', '--loop', '--loop-lora',
                                   '--block-attnres', '--max-length', '128', '--no-benchmark', '--json'])
            self.assertEqual(report['block_attnres'], dict(boundaries=boundaries, parameters=params))
            self.assertIn('--block-attnres', report['recommended_usage'])
