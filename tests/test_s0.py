"""Learned GDN starts, independent of sequence length and Loop cache slots."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from kai_model.architecture import apply_architecture
from kai_model.architecture_config import architecture_settings
from kai_model.s0 import parameter_names
from training import cli, full, lineage, plan_training, prepare_stage, prepare_sft, qwen
from .test_sft import tiny_model


class InitialStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.source = cls.root / 'tiny'
        tiny_model(cls.source, (('linear_attention',) * 3 + ('full_attention',)) * 6)
        cls.stock = qwen.load_model(str(cls.source), dtype=torch.float32).eval()
        cls.ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

    def test_zero_identity_and_backward(self):
        self.assertNotIn('s0', architecture_settings())
        with self.assertRaises(ValueError):
            architecture_settings(s0=1)
        reference = deepcopy(self.stock)
        model = apply_architecture(deepcopy(reference), s0=True)
        names = parameter_names(model.model)
        self.assertEqual(len(names), 18)
        self.assertEqual(set(model.state_dict()) - set(reference.state_dict()), names)
        ids = torch.cat((self.ids, self.ids.flip(1)))
        for m in (model, reference):
            m.train()
            m.activation_checkpointing_enable(activation_checkpointing_kwargs={'use_reentrant': False})
        stock = reference(ids, use_cache=False).logits
        learned = model(ids, use_cache=False).logits
        torch.testing.assert_close(learned, stock, atol=0, rtol=0)
        for out in (stock, learned):
            out.square().mean().backward()
        params = dict(model.named_parameters())
        for name, p in reference.named_parameters():
            # A differentiable initial state adds a backward path. FP32
            # reduction order may change even with bit-identical logits.
            torch.testing.assert_close(p.grad, params[name].grad, atol=1e-10, rtol=1e-5)
        for name in names:
            state = params[name]
            self.assertEqual(state.shape, (2, 8, 8))
            self.assertTrue(state.eq(0).all())
            self.assertTrue(state.grad.isfinite().all() and state.grad.ne(0).any())

    @torch.inference_mode()
    def test_nonzero_starts_are_local_to_each_request_and_visit(self):
        for arch in ('dense', 'loop'):
            model = apply_architecture(deepcopy(self.stock), arch, s0=True, loop_lora=arch == 'loop',
                                       block_attnres=True, gated_residual=True, esc=True)
            for gate in getattr(model.model, 'loop_gates', ()):
                gate.bias.fill_(.3)
            zero = model(self.ids, use_cache=False).logits
            starts = [p for name, p in model.named_parameters() if name.endswith('.kai_s0')]
            self.assertEqual(len(starts), 18)
            for p in starts:
                p.normal_(std=.3)
            saved = [p.clone() for p in starts]
            expected = model(self.ids, use_cache=False).logits
            self.assertFalse(torch.equal(zero, expected))
            first = model(self.ids[:, :1], use_cache=True)
            cache = first.cache
            self.assertEqual(len(cache.layers), 32 if arch == 'loop' else 24)
            if arch == 'loop':
                a = cache.get_recurrent_state(8)
                b = cache.get_recurrent_state(24)
                self.assertNotEqual(a.data_ptr(), b.data_ptr())
                self.assertFalse(torch.equal(a, b))
            model(self.ids.flip(1), use_cache=True)
            parts = [first.logits]
            for lo, hi in [(1, 6), (6, 7), (7, 8)]:
                parts.append(model(self.ids[:, lo:hi], cache=cache, use_cache=True).logits)
            torch.testing.assert_close(torch.cat(parts, 1), expected, atol=2e-5, rtol=1e-4)
            torch.testing.assert_close(starts, saved, atol=0, rtol=0)
            torch.testing.assert_close(model(self.ids, use_cache=True).logits, expected, atol=2e-5, rtol=1e-4)

    @torch.inference_mode()
    def test_left_padding_does_not_decay_start(self):
        model = apply_architecture(deepcopy(self.stock), s0=True)
        for name, p in model.named_parameters():
            if name.endswith('.kai_s0'):
                p.normal_(std=.3)
        ids = torch.cat((self.ids, torch.tensor([[0, 0, 0, 4, 5, 6, 7, 8]])))
        mask = ids.ne(0).long()
        result = model(ids, attention_mask=mask, use_cache=True)
        expected = model(ids[1:, 3:], use_cache=False)
        torch.testing.assert_close(result.logits[1:, 3:], expected.logits, atol=2e-5, rtol=1e-4)

    @torch.inference_mode()
    def test_cached_continuation_ignores_later_changes_to_s0(self):
        model = apply_architecture(deepcopy(self.stock), s0=True)
        ids = self.ids.repeat(1, 9)
        for name, p in model.named_parameters():
            if name.endswith('.kai_s0'):
                p.normal_(std=.2)
        expected = model(ids, use_cache=False).logits
        prefix = model(ids[:, :-2], use_cache=True)
        for name, p in model.named_parameters():
            if name.endswith('.kai_s0'):
                p.fill_(10)
        result = model(ids[:, -2:], cache=prefix.cache, use_cache=True)
        torch.testing.assert_close(result.logits, expected[:, -2:], atol=2e-5, rtol=1e-4)
        self.assertFalse(torch.equal(model(ids, use_cache=False).logits, expected))

    def test_budget_and_plan(self):
        from .test_plan_training import card
        for size, layers, count in [('0.8B', 18, 4718592), ('4B', 24, 12582912)]:
            model = f'Qwen/Qwen3.5-{size}'
            opts = SimpleNamespace(model=model, revision=None, architecture='loop', optimizer='adafactor',
                                   max_length=128, loop_lora=True)
            _, base = plan_training.model_budget(opts, torch)
            opts.s0 = True
            _, spec = plan_training.model_budget(opts, torch)
            self.assertEqual(spec['parameters'] - base['parameters'], count)
            self.assertEqual(spec['shape'].checkpoint_groups, base['shape'].checkpoint_groups)
            with (patch.object(plan_training, 'detect', return_value=([card(0, 80)], 1, False, [])),
                  redirect_stdout(io.StringIO())):
                report = cli.main(['plan', 'cpt', '--model', model, '--loop', '--s0', '--max-length', '128',
                                   '--no-benchmark', '--json'])
            self.assertEqual(report['s0'], dict(layers=layers, parameters=count))
            self.assertIn('--s0', report['recommended_usage'])

    def test_training_resume_transfer_and_eval(self):
        def run(stage, name, *flags, steps=1):
            output = self.root / name
            cli.main(['train', stage, '--model', str(self.source), '--device', 'cpu',
                      '--data', str(self.root / stage), '--output', str(output),
                      '--gradient-accumulation', '1', '--max-length', '24' if stage == 'cpt' else '1024',
                      '--no-data-cache', '--no-hf-upload', '--no-wandb', '--max-steps', str(steps), *flags])
            return output

        def load(path):
            return torch.load(path / 'checkpoint.pt', weights_only=True, map_location='cpu')['full']

        with redirect_stdout(io.StringIO()):
            prepare_stage.prepare('cpt', self.root / 'cpt')
            prepare_sft.main(['--output', str(self.root / 'sft')])
            flags = ('--loop', '--loop-lora', '--s0')
            first = run('cpt', 'one', *flags)
            key = 'model.layers.0.linear_attn.kai_s0'
            self.assertTrue(load(first)[key].ne(0).any())
            info = json.loads((first / 'run.json').read_text())
            self.assertEqual(info['hardware']['s0_parameters'], 18 * 2 * 8 * 8)
            self.assertIn('s0.py', info['signature']['source_sha256'])
            resume = ('--resume', str(first / 'checkpoint.pt'))
            with self.assertRaisesRegex(ValueError, 'same model switches.*--s0'):
                run('cpt', 'wrong', *flags[:-1], *resume, steps=2)
            resumed = run('cpt', 'resumed', *flags, *resume, steps=2)
            direct = run('cpt', 'direct', *flags, steps=2)
            torch.testing.assert_close(load(resumed), load(direct), atol=0, rtol=0)
            kept = run('sft', 'kept', '--s0', '--init-full', str(first))
            self.assertIn(key, load(kept))
            ev = cli.main(['eval', '--model', str(self.source), '--device', 'cpu', '--full-run', str(kept),
                           '--output', str(self.root / 'eval'), '--max-new-tokens', '1'])
            self.assertTrue(ev['architecture']['s0'])
            with self.assertRaisesRegex(ValueError, 'S0'):
                full.inspect(kept, 'export', str(self.source), None, qwen.load_tokenizer(str(self.source)),
                             lineage.snapshot(str(self.source)))
            dropped = run('sft', 'dropped', '--init-full', str(first))
            self.assertNotIn(key, load(dropped))
            stock = run('cpt', 'stock')
            added = run('sft', 'added', '--init-full', str(stock), '--s0')
            self.assertTrue(load(added)[key].ne(0).any())
            self.assertTrue(json.loads((added / 'run.json').read_text())['signature']['parent']['initializes_s0'])
