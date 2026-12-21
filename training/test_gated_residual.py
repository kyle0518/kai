"""Gated Residual parity and real Lai entry points on an offline 24-layer Qwen."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import cli, full, lineage, prepare_sft, prepare_stage, qwen
from .architecture import apply_architecture
from .architecture_config import architecture_settings
from .gated_residual import ResidualGate, parameter_names
from .test_sft import tiny_model


class GatedResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.enterClassContext(patch.dict(os.environ, HF_HUB_OFFLINE='1'))
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.source = cls.root / 'tiny'
        tiny_model(cls.source, (('linear_attention',) * 3 + ('full_attention',)) * 6)
        with redirect_stdout(io.StringIO()):
            prepare_stage.prepare('cpt', cls.root / 'cpt')
            prepare_sft.main(['--output', str(cls.root / 'sft')])

    def model(self, architecture, gated_residual, dtype):
        return apply_architecture(qwen.load_model(str(self.source), dtype=dtype), architecture,
                                  gated_residual=gated_residual)

    def test_gate_algebra_exact_in_fp32_bf16_and_fp16(self):
        import torch

        torch.manual_seed(8)
        gate = ResidualGate(torch.zeros(8))
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            skip = torch.randn(2, 3, 8, dtype=dtype)
            update = torch.randn_like(skip)
            torch.testing.assert_close(gate(skip, skip, update), skip + update, rtol=0, atol=0)
        with torch.no_grad():
            gate.gain.fill_(1)
        high = gate(torch.zeros((1, 8)), torch.ones((1, 8)), torch.ones((1, 8)))
        low = gate(torch.zeros((1, 8)), -torch.ones((1, 8)), torch.ones((1, 8)))
        self.assertTrue((high > 1).all() and (low < 1).all())

    def test_initial_logits_gradients_cache_and_actual_generation(self):
        import torch
        from transformers import GenerationConfig

        ids = torch.tensor([[1, 6, 8, 2, 19, 7], [0, 0, 7, 3, 9, 6]])
        mask = (ids != 0).long()
        opts = dict(input_ids=ids, attention_mask=mask)
        config = GenerationConfig(do_sample=False, max_new_tokens=3, eos_token_id=None,
                                  pad_token_id=0, use_cache=True)
        for kind in ('dense', 'dualloop'):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(kind=kind, dtype=dtype):
                    baseline, gated = (self.model(kind, setting, dtype).eval() for setting in (False, True))
                    named = dict(gated.named_parameters())
                    new = parameter_names(named)
                    self.assertEqual(len(new), 96)
                    self.assertEqual(sum(named[key].numel() for key in new), 96 * gated.config.hidden_size)
                    previous = dict(baseline.named_parameters())
                    self.assertEqual(named.keys() - new, previous.keys())
                    self.assertIs(gated.lm_head.weight, gated.model.embed_tokens.weight)
                    with torch.no_grad():
                        for cache in (False, True):
                            p = baseline(**opts, use_cache=cache).logits
                            q = gated(**opts, use_cache=cache).logits
                            self.assertTrue(torch.isfinite(q).all())
                            torch.testing.assert_close(q, p, rtol=0, atol=0)
                        torch.testing.assert_close(gated.generate(**opts, generation_config=config),
                                                   baseline.generate(**opts, generation_config=config),
                                                   rtol=0, atol=0)
                    if dtype == torch.float32:
                        for model in (baseline, gated):
                            model.train()
                            model.activation_checkpointing_enable(activation_checkpointing_kwargs={'use_reentrant': False})
                            model(**opts, use_cache=False).logits.square().mean().backward()
                        for key, p in previous.items():
                            torch.testing.assert_close(named[key].grad, p.grad, rtol=0, atol=0, msg=key)
                        for key in new:
                            grad = named[key].grad
                            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0, key)
                        gated.eval()
                        with torch.no_grad():
                            gated.model.layers[0].lai_attn_residual.gain.fill_(0.6)
                            gated.model.layers[-1].lai_mlp_residual.bias.fill_(0.5)
                            q = gated(**opts, use_cache=False).logits
                            self.assertFalse(torch.equal(q, p))
                            stepped = gated(ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True)
                            continuation = gated(ids[:, -1:], attention_mask=mask, cache=stepped.cache,
                                                 use_cache=True).logits
                            torch.testing.assert_close(continuation[:, -1], q[:, -1], rtol=1e-4, atol=2e-5)

    def train(self, stage, output, *flags):
        with redirect_stdout(io.StringIO()):
            return cli.main(['train', stage, '--model', str(self.source), '--device', 'cpu',
                             '--data', str(self.root / stage), '--output', str(output),
                             '--gradient-accumulation', '1', '--max-length', '48' if stage == 'cpt' else '1024',
                             '--no-data-cache', '--no-hf-upload', '--max-steps', '1', *flags])

    def test_cli_train_resume_transfer_and_eval(self):
        import torch

        work = self.root / 'train-artifacts'
        stock, gated, resumed, uninterrupted, sft, converted = (
            work / name for name in ('stock', 'gated', 'resumed', 'two', 'sft', 'converted'))
        self.train('cpt', stock)
        self.train('cpt', gated, '--architecture', 'dualloop', '--gated-residual')
        run = json.loads((gated / 'run.json').read_text())
        self.assertEqual(run['hardware']['gated_residual_modules'], 48)
        self.assertEqual(run['hardware']['gated_residual_parameters'], 3072)
        self.assertIn('gated_residual.py', run['signature']['source_sha256'])
        ckpt = gated / 'checkpoint.pt'

        from .hub_resume import _defaults

        restored_flags = _defaults(ckpt, 'cpt', [])
        self.assertIn('--gated-residual', restored_flags)
        self.assertIn('dualloop', restored_flags)

        self.train('cpt', resumed, '--architecture', 'dualloop', '--gated-residual',
                   '--resume', str(ckpt), '--max-steps', '2')
        self.train('cpt', uninterrupted, '--architecture', 'dualloop', '--gated-residual', '--max-steps', '2')
        load = lambda path: torch.load(path / 'checkpoint.pt', map_location='cpu', weights_only=True)['full']
        torch.testing.assert_close(load(resumed), load(uninterrupted), rtol=0, atol=0)
        trained = load(gated)
        self.assertTrue(all(trained[name].abs().sum() > 0 for name in parameter_names(trained)))
        with self.assertRaisesRegex(ValueError, 'Resume mismatch'):
            self.train('cpt', work / 'wrong', '--architecture', 'dualloop',
                       '--resume', str(ckpt), '--max-steps', '2')

        self.train('sft', converted, '--init-full', str(stock), '--gated-residual')
        transfer = json.loads((converted / 'run.json').read_text())['signature']
        self.assertTrue(transfer['parent']['initializes_gated_residual'])
        self.train('sft', sft, '--init-full', str(resumed))
        self.assertEqual(load(resumed).keys(), load(sft).keys())
        with redirect_stdout(io.StringIO()):
            evaluated = cli.main(['eval', '--model', str(self.source), '--device', 'cpu',
                                  '--full-run', str(sft), '--output', str(work / 'eval'), '--max-new-tokens', '1'])
        self.assertTrue(evaluated['architecture']['gated_residual'])
        self.assertEqual(set(evaluated['metrics']), {'base', 'full'})
        tok = qwen.load_tokenizer(str(self.source))
        with self.assertRaisesRegex(ValueError, 'stock GGUF'):
            full.inspect(sft, 'export', str(self.source), None, tok, lineage.snapshot(str(self.source)))

    def test_plan_shape_vram_command_benchmark_and_legacy_checkpoint_metadata(self):
        import torch
        from . import plan_training
        from .data_cache_compat import GATED_RESIDUAL_OFF, pre_cpt_tokens_match

        options = SimpleNamespace(model=str(self.source), revision=None, architecture='dense',
                                  optimizer='adafactor', max_length=64, gated_residual=False)
        _, off = plan_training.model_budget(options, torch)
        options.gated_residual = True
        _, on = plan_training.model_budget(options, torch)
        self.assertEqual(on['parameters'] - off['parameters'], 3072)
        self.assertGreater(sum(on['single']), sum(off['single']))
        self.assertTrue(on['shape'].gated_residual)
        from . import plan_benchmark
        from .test_plan_training import card
        from shlex import split

        with (patch.object(plan_training, 'detect', return_value=([card(0, 64), card(1, 64)], 2, True, [])),
              patch.object(plan_benchmark, 'worker_command',
                           return_value=dict(status='passed', tokens_per_second=100.)) as worker,
              redirect_stdout(io.StringIO())):
            plan = cli.main(['plan', 'cpt', '--architecture', 'dense', '--gated-residual',
                             '--model', str(self.source), '--optimizer', 'adafactor', '--max-length', '64',
                             '--no-benchmark', '--json', '--output', str(self.root/'planned')])
            self.assertIn('--gated-residual', split(plan['recommended_usage']))
            self.assertEqual(plan['gated_residual'], dict(modules=48, parameters=3072))
            cli.main(['plan', 'cpt', '--architecture', 'dense', '--gated-residual',
                      '--model', str(self.source), '--optimizer', 'adafactor', '--max-length', '64',
                      '--goal', 'throughput', '--json', '--output', str(self.root/'timed-plan')])
        self.assertTrue(worker.called)
        self.assertTrue(all(c.kwargs['payload']['gated_residual'] for c in worker.call_args_list))
        with self.assertRaisesRegex(ValueError, '24 stock'):
            wrong = self.root / 'short-backbone'
            tiny_model(wrong)
            options.model = str(wrong)
            plan_training.model_budget(options, torch)
        with self.assertRaisesRegex(ValueError, 'not LoopRes'):
            architecture_settings('loopres', gated_residual=True)

        old = dict(stage='cpt', architecture=architecture_settings(), batch_size=1,
                   source_sha256={n: before for n, (before, _) in GATED_RESIDUAL_OFF.items()})
        current = dict(old, source_sha256={n: after for n, (_, after) in GATED_RESIDUAL_OFF.items()})
        self.assertTrue(pre_cpt_tokens_match(old, current))
        self.assertFalse(pre_cpt_tokens_match(old, dict(current, batch_size=2)))
        self.assertFalse(pre_cpt_tokens_match(old, dict(current,
                         architecture=architecture_settings(gated_residual=True))))
        for name, (_, after) in GATED_RESIDUAL_OFF.items():
            self.assertEqual(prepare_sft.file_hash(Path(__file__).with_name(name)), after)

        outfile = self.root / 'benchmark.json'
        with redirect_stdout(io.StringIO()):
            cli.main(['bench-train', '--device', 'cpu', '--model', str(self.source),
                      '--architecture', 'dense', '--baseline-architecture', 'dense',
                      '--gated-residual', '--max-length', '8', '--gradient-accumulation', '1',
                      '--warmup', '1', '--repeats', '1', '--json', str(outfile)])
        sample = json.loads(outfile.read_text())
        self.assertFalse(sample['baseline']['gated_residual'])
        self.assertTrue(sample['candidate']['gated_residual'])
        self.assertEqual(sample['candidate']['effective_tokens_per_update'],
                         sample['baseline']['effective_tokens_per_update'])
