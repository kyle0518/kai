"""Offline tests for embedding skips on stock, repeated and PLE-enabled Qwen3.5."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from kai_model.architecture import apply_architecture, compose_model
from kai_model.architecture_config import architecture_settings
from kai_model.ple_config import build, DEFAULT_GROUPS
from training import cli, full, lineage, plan_training, prepare_sft, prepare_stage, qwen, train
from .test_sft import tiny_model


class EmbeddingSkipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.source = cls.root / 'tiny'
        tiny_model(cls.source, (('linear_attention',) * 3 + ('full_attention',)) * 6)
        cls.ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        cls.stock = qwen.load_model(str(cls.source), dtype=torch.float32).eval()

    def test_identity_and_gradients(self):
        self.assertNotIn('esc', architecture_settings())
        with self.assertRaises(ValueError):
            architecture_settings(esc=1)
        original = deepcopy(self.stock)
        model = apply_architecture(deepcopy(original), esc=True)
        self.assertEqual(model.model.kai_esc.shape, (24,))
        self.assertIs(model.model.embed_tokens.weight, model.lm_head.weight)
        self.assertEqual(set(model.state_dict()) - set(original.state_dict()), {'model.kai_esc'})
        reference = original(self.ids, use_cache=False).logits
        candidate = model(self.ids, use_cache=False).logits
        torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
        reference.square().mean().backward()
        candidate.square().mean().backward()
        self.assertTrue(torch.isfinite(model.model.kai_esc.grad).all())
        self.assertTrue(model.model.kai_esc.grad.ne(0).all())
        params = dict(model.named_parameters())
        for name, p in original.named_parameters():
            torch.testing.assert_close(params[name].grad, p.grad, rtol=0, atol=0)

    @torch.no_grad()
    def test_first_visit_only_and_ple_order(self):
        row = train.Example([1, 2], [3, 4, 5, 6, 7, 8, 9])
        index = build([row], SimpleNamespace(eos_token_id=0, pad_token_id=0), DEFAULT_GROUPS)
        model = compose_model(deepcopy(self.stock), architecture_settings('loop', esc=True, gated_residual=True),
                              ple_index=index).eval()
        decoder = model.model
        torch.testing.assert_close(model(self.ids, use_cache=False).logits,
                                   self.stock(self.ids, use_cache=False).logits, rtol=0, atol=0)
        decoder.kai_esc.copy_(torch.linspace(.001, .024, 24))
        for gate in decoder.loop_gates:
            gate.bias.fill_(.2)
        for reader in decoder.kai_ple.readers.values():
            reader.writeback.weight.normal_(std=.05)
        embedding = decoder.embed_tokens(self.ids)
        normalized = F.rms_norm(embedding, (embedding.size(-1),), eps=decoder.config.rms_norm_eps)
        # Observe actual layer inputs, including the second pass and PLE writes.
        current = embedding
        visits = []

        def capture(module, args, result):
            nonlocal current
            current = result

        def check(index, args):
            expected = current
            if index not in visits:
                expected = current + normalized * decoder.kai_esc[index]
            torch.testing.assert_close(args[0], expected, atol=1e-7, rtol=1e-6)
            visits.append(index)

        handles = [layer.register_forward_pre_hook(lambda _, args, i=i: check(i, args))
                   for i, layer in enumerate(decoder.layers)]
        handles.extend(m.register_forward_hook(capture)
                       for m in (*decoder.layers, *decoder.loop_gates, *decoder.kai_ple.readers.values()))
        y = model(self.ids, use_cache=False).logits
        for handle in handles:
            handle.remove()
        self.assertEqual(tuple(visits), decoder.schedule)
        from evaluation.sft import probe_writes

        probe = probe_writes(decoder, self.ids)
        self.assertEqual(set(probe['ple_rms']), set(decoder.kai_ple.readers))
        self.assertTrue(all(value > 0 for value in probe['ple_rms'].values()))
        torch.testing.assert_close(torch.tensor(probe['esc_rms']),
                                   decoder.kai_esc.abs() * normalized.square().mean().sqrt())
        self.assertTrue(all(not reader._forward_hooks for reader in decoder.kai_ple.readers.values()))
        prefix = model(self.ids[:, :-1], use_cache=True)
        last = model(self.ids[:, -1:], cache=prefix.cache, use_cache=True).logits
        torch.testing.assert_close(last[:, -1], y[:, -1], atol=2e-5, rtol=1e-4)

    @torch.no_grad()
    def test_dense_cache_is_request_local(self):
        model = apply_architecture(deepcopy(self.stock), esc=True).eval()
        model.model.kai_esc.fill_(.01)
        expected = model(self.ids, use_cache=False).logits
        self.assertFalse(torch.equal(expected, self.stock(self.ids, use_cache=False).logits))
        prefix = model(self.ids[:, :-2], use_cache=True)
        model(self.ids.flip(1), use_cache=True)
        last = model(self.ids[:, -2:], cache=prefix.cache, use_cache=True).logits
        torch.testing.assert_close(last, expected[:, -2:], atol=2e-5, rtol=1e-4)

    def test_meta_budgets(self):
        for size, depth in [('0.8B', 24), ('4B', 32)]:
            opts = SimpleNamespace(model=f'Qwen/Qwen3.5-{size}', revision=None, architecture='loop',
                                   optimizer='adafactor', max_length=128)
            _, off = plan_training.model_budget(opts, torch)
            opts.esc = True
            _, on = plan_training.model_budget(opts, torch)
            self.assertEqual(on['parameters'] - off['parameters'], depth)
            self.assertTrue(on['shape'].esc)
            self.assertTrue(on['architecture']['esc'])

    def test_cli_resume_transfer_and_eval(self):
        def run(stage, name, *flags, steps=1):
            output = self.root / name
            cli.main(['train', stage, '--model', str(self.source), '--device', 'cpu',
                      '--data', str(self.root / stage), '--output', str(output),
                      '--gradient-accumulation', '1', '--max-length', '24' if stage == 'cpt' else '1024',
                      '--no-data-cache', '--no-hf-upload', '--max-steps', str(steps), *flags])
            return output

        def load(path):
            return torch.load(path / 'checkpoint.pt', weights_only=True, map_location='cpu')['full']

        with redirect_stdout(io.StringIO()):
            prepare_stage.prepare('cpt', self.root / 'cpt')
            prepare_sft.main(['--output', str(self.root / 'sft')])
            flags = ('--esc', '--loop')
            first = run('cpt', 'one', *flags)
            self.assertTrue(load(first)['model.kai_esc'].abs().sum() > 0)
            resume = ('--resume', str(first / 'checkpoint.pt'))
            with self.assertRaisesRegex(ValueError, 'same model switches.*--esc'):
                run('cpt', 'wrong', '--loop', *resume, steps=2)
            resumed = run('cpt', 'resumed', *flags, *resume, steps=2)
            direct = run('cpt', 'direct', *flags, steps=2)
            torch.testing.assert_close(load(resumed), load(direct), atol=0, rtol=0)
            kept = run('sft', 'kept', '--esc', '--init-full', str(first))
            self.assertIn('model.kai_esc', load(kept))
            ev = cli.main(['eval', '--model', str(self.source), '--device', 'cpu', '--full-run', str(kept),
                           '--output', str(self.root / 'eval'), '--max-new-tokens', '1', '--probe-writes'])
            writes = json.loads((self.root / 'eval/full/writes.json').read_text())
            self.assertEqual(len(writes['esc_rms']), 24)
            self.assertNotIn('ple_rms', writes)
            self.assertTrue(ev['architecture']['esc'])
            with self.assertRaisesRegex(ValueError, 'ESC'):
                full.inspect(kept, 'export', str(self.source), None, qwen.load_tokenizer(str(self.source)),
                             lineage.snapshot(str(self.source)))
            dropped = run('sft', 'dropped', '--init-full', str(first))
            self.assertNotIn('model.kai_esc', load(dropped))
            stock = run('cpt', 'stock')
            added = run('sft', 'added', '--init-full', str(stock), '--esc')
            self.assertTrue(json.loads((added / 'run.json').read_text())['signature']['parent']['initializes_esc'])
