"""Second-visit LoRA on a real, tiny Qwen3.5 model with no downloads."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from kai_model.architecture import apply_architecture, compose_model
from kai_model.architecture_config import architecture_settings
from kai_model.loop_lora import norm_sources, parameter_names
from training import cli, plan_training, prepare_stage, prepare_sft, qwen
from .test_sft import tiny_model


class LoopLoRATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.source = cls.root / 'tiny'
        tiny_model(cls.source, (('linear_attention',) * 3 + ('full_attention',)) * 6)
        cls.stock = qwen.load_model(str(cls.source), dtype=torch.float32).eval()
        cls.ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

    def make(self, **kwargs):
        return apply_architecture(deepcopy(self.stock), 'loop', loop_lora=True, **kwargs)

    def test_second_visit_only_cache_and_wider_cores(self):
        model = self.make(loop_layers=12, gated_residual=True, esc=True).eval()
        decoder = model.model
        self.assertEqual(decoder.loop_lora_layers, tuple(range(4, 16)))
        self.assertEqual(set(model.state_dict()) - set(apply_architecture(
            deepcopy(self.stock), 'loop', loop_layers=12, gated_residual=True, esc=True).state_dict()),
            parameter_names(model._kai_architecture) | norm_sources(model._kai_architecture).keys())
        with torch.inference_mode():
            for gate in decoder.loop_gates:
                gate.bias.fill_(.5)
            before = model(self.ids, use_cache=False).logits
            seen = {}
            def check(proj, args, result):
                x, = args
                expected = F.linear(x, proj.weight, proj.bias)
                if proj in seen:
                    expected = expected + F.linear(F.linear(x, proj.kai_lora_a.weight), proj.kai_lora_b.weight)
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
                seen[proj] = seen.get(proj, 0) + 1

            handles = []
            for proj in decoder.modules():
                if hasattr(proj, 'kai_lora_b'):
                    proj.kai_lora_b.weight.normal_(std=.1)
                    handles.append(proj.register_forward_hook(check))
            after = model(self.ids, use_cache=False).logits
            for handle in handles:
                handle.remove()
            self.assertEqual(list(seen.values()), [2] * 66)
            self.assertFalse(torch.equal(before, after))
            prefix = model(self.ids[:, :-1], use_cache=True)
            from kai_model.hf_compat import cache_kw, output_cache
            last = model(self.ids[:, -1:], use_cache=True, **cache_kw(output_cache(prefix))).logits
            torch.testing.assert_close(last[:, -1], after[:, -1], atol=2e-5, rtol=1e-4)

    def test_closed_gate_then_open_gate_checkpoint_replay(self):
        model = self.make().train()
        self.assertEqual(model.model.loop_lora_layers, tuple(range(8, 16)))
        self.assertEqual(set(dict(model.named_parameters())) - set(dict(self.stock.named_parameters())) -
                         {k for k in model.state_dict() if k.startswith('model.loop_gates.')},
                         parameter_names(model._kai_architecture) | norm_sources(model._kai_architecture).keys())
        params = dict(model.named_parameters())
        names = parameter_names(model._kai_architecture) | norm_sources(model._kai_architecture).keys()
        for i, layer in enumerate(model.model.layers):
            actual = {name for name, m in layer.named_modules() if hasattr(m, 'kai_lora_a')}
            expected = set()
            if i in range(8, 16):
                expected = {'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'}
                expected |= ({'self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj'}
                             if i % 4 == 3 else {'linear_attn.in_proj_qkv', 'linear_attn.out_proj'})
            self.assertEqual(actual, expected)
        output = model(self.ids, use_cache=False).logits
        torch.testing.assert_close(output, self.stock(self.ids, use_cache=False).logits, atol=0, rtol=0)
        output.square().mean().backward()
        for k in names:
            self.assertTrue(params[k].grad.eq(0).all())
        with torch.no_grad():
            for gate in model.model.loop_gates:
                self.assertTrue(gate.bias.grad.ne(0).any())
                gate.bias.fill_(.5)
        model.zero_grad(set_to_none=True)
        control = apply_architecture(deepcopy(self.stock), 'loop')
        control.model.loop_gates.load_state_dict(model.model.loop_gates.state_dict())
        torch.testing.assert_close(model(self.ids, use_cache=False).logits,
                                   control(self.ids, use_cache=False).logits, atol=0, rtol=0)
        model(self.ids, use_cache=False).logits.square().mean().backward()
        for k in names:
            self.assertEqual(params[k].grad.ne(0).any().item(), 'kai_lora_a' not in k)
            if 'kai_lora_b' in k:
                with torch.no_grad():
                    params[k].normal_(std=.1)
        model.zero_grad(set_to_none=True)
        replay = deepcopy(model)
        from kai_model.hf_compat import enable_checkpointing
        enable_checkpointing(replay)
        for m in (model, replay):
            m(self.ids, use_cache=False).logits.square().mean().backward()
        for name, p in replay.named_parameters():
            torch.testing.assert_close(p.grad, params[name].grad)
            if name in names:
                self.assertTrue(p.grad.ne(0).any())

    @torch.no_grad()
    def test_rmsnorm_copies_trained_weights_and_switches_only_on_second_visit(self):
        stock = deepcopy(self.stock)
        paths = ('input_layernorm', 'post_attention_layernorm')
        for layer in stock.model.layers:
            for name in paths:
                getattr(layer, name).weight.uniform_(-.3, .3)
        model = apply_architecture(deepcopy(stock), 'loop', loop_lora=True, gated_residual=True)
        shared = apply_architecture(stock, 'loop', loop_lora=True, loop_lora_version=2, gated_residual=True)
        for m in (model, shared):
            for gate in m.model.loop_gates:
                gate.bias.fill_(.5)
        reference = shared(self.ids, use_cache=False).logits
        torch.testing.assert_close(model(self.ids, use_cache=False).logits, reference, rtol=0, atol=0)
        seen = {}
        def check(norm, args, result):
            calls = seen.get(norm, 0)
            weight = norm.weight if calls == 0 else norm.kai_second_norm.weight
            expected = norm._norm(args[0].float()) * (1 + weight.float())
            torch.testing.assert_close(result, expected.type_as(result), atol=0, rtol=0)
            seen[norm] = calls + 1

        handles = []
        for i, layer in enumerate(model.model.layers):
            for name in paths:
                norm = getattr(layer, name)
                self.assertEqual(hasattr(norm, 'kai_second_norm'), i in range(8, 16))
                if i in range(8, 16):
                    weight = norm.kai_second_norm.weight
                    self.assertNotEqual(weight.data_ptr(), norm.weight.data_ptr())
                    torch.testing.assert_close(weight, norm.weight, atol=0, rtol=0)
                    weight.add_(.25)
                    handles.append(norm.register_forward_hook(check))
        changed = model(self.ids, use_cache=False).logits
        for handle in handles:
            handle.remove()
        self.assertEqual(list(seen.values()), [2] * 16)
        self.assertFalse(torch.equal(changed, reference))
        prefix = model(self.ids[:, :-1], use_cache=True)
        from kai_model.hf_compat import cache_kw, output_cache
        last = model(self.ids[:, -1:], use_cache=True, **cache_kw(output_cache(prefix))).logits
        torch.testing.assert_close(last[:, -1], changed[:, -1], atol=2e-5, rtol=1e-4)

    def test_v2_has_all_projections_but_shared_norms(self):
        settings = architecture_settings('loop', loop_lora=True, loop_lora_version=2)
        model = compose_model(deepcopy(self.stock), settings)
        self.assertEqual(model._kai_architecture['loop_lora_version'], 2)
        self.assertEqual(len(parameter_names(settings)), 88)
        self.assertEqual(set(model.state_dict()) - set(self.stock.state_dict()) -
                         {k for k in model.state_dict() if k.startswith('model.loop_gates.')},
                         parameter_names(settings))
        self.assertFalse(norm_sources(settings))

    def test_legacy_weights_restore_only_the_original_two_sites(self):
        settings = architecture_settings('loop', loop_lora=True)
        self.assertEqual(settings.pop('loop_lora_version'), 3)
        model = compose_model(deepcopy(self.stock), settings)
        self.assertEqual(model.model.loop_lora_layers, (11, 15))
        self.assertEqual(model._kai_architecture, settings)
        self.assertEqual(parameter_names(settings),
                         {f'model.layers.{i}.self_attn.o_proj.kai_lora_{factor}.weight'
                          for i in (11, 15) for factor in ('a', 'b')})
        with self.assertRaisesRegex(ValueError, 'version'):
            architecture_settings('loop', loop_lora=True, loop_lora_version=4)

    def test_shapes_and_rank(self):
        self.assertNotIn('loop_lora', architecture_settings('loop'))
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                architecture_settings('loop', loop_lora=True, loop_lora_rank=invalid)
        with self.assertRaisesRegex(ValueError, 'requires --loop'):
            architecture_settings(loop_lora=True)
        with self.assertRaisesRegex(ValueError, 'requires --loop-lora'):
            architecture_settings('loop', loop_lora_rank=16)
        for size, sites, count in [('0.8B', tuple(range(8, 16)), 1556480),
                                   ('4B', tuple(range(12, 20)), 3489792)]:
            opts = SimpleNamespace(model=f'Qwen/Qwen3.5-{size}', revision=None, architecture='loop',
                                   optimizer='adafactor', max_length=128)
            _, base = plan_training.model_budget(opts, torch)
            opts.loop_lora = True
            for rank in (8, 16, 32):
                opts.loop_lora_rank = None if rank == 8 else rank
                _, spec = plan_training.model_budget(opts, torch)
                self.assertEqual(spec['architecture']['loop_lora_rank'], rank)
                self.assertEqual(spec['shape'].loop_lora_layers, sites)
                norms = 16384 if size == '0.8B' else 40960
                self.assertEqual(spec['shape'].loop_rmsnorm_parameters, norms)
                self.assertEqual(spec['parameters'] - base['parameters'], count * rank // 8 + norms)
                self.assertEqual(spec['shape'].checkpoint_groups, base['shape'].checkpoint_groups)

    def test_public_plan_emits_matching_loop_flags(self):
        from training import checkpoint_storage
        from training.planning.hardware import GPU

        # This is a synthetic 4B Plan fixture, not a disk-capacity test.
        # Use the public GPU record without the Python 3.11-only test helper.
        card = GPU(0, 'fixture', 80 << 30, 81 << 30, True)
        for rank in (None, 16):
            extra = ['--loop-lora-rank', str(rank)] if rank else []
            with (patch.object(plan_training, 'detect', return_value=([card], 1, False, [])),
                  patch.object(checkpoint_storage.shutil, 'disk_usage', return_value=SimpleNamespace(free=256 << 30)),
                  redirect_stdout(io.StringIO())):
                report = cli.main(['plan', 'cpt', '--model', 'Qwen/Qwen3.5-4B', '--loop', '--loop-lora',
                                   '--max-length', '128', '--no-benchmark', '--json', *extra])
            self.assertEqual(report['loop_lora'], dict(rank=rank or 8, layers=list(range(12, 20)),
                                                       parameters=6979584 if rank else 3489792))
            self.assertEqual(report['loop_rmsnorm'], dict(modules=16, parameters=40960))
            args = shlex.split(report['recommended_usage'])
            self.assertIn('--loop', args)
            self.assertIn('--loop-lora', args)
            if rank:
                self.assertEqual(args[args.index('--loop-lora-rank') + 1], str(rank))

    def test_default_rank_matched_loop_benchmark(self):
        out = self.root / 'rank8.json'
        with redirect_stdout(io.StringIO()):
            cli.main(['bench-train', '--model', str(self.source), '--device', 'cpu', '--cpu-threads', '1',
                      '--baseline-loop', '--loop', '--loop-lora', '--block-attnres', '--max-length', '12',
                      '--gradient-accumulation', '1', '--warmup', '1', '--repeats', '1', '--json', str(out)])
        report = json.loads(out.read_text())
        a, b = report['baseline'], report['candidate']
        self.assertFalse(a['block_attnres'])
        self.assertTrue(b['block_attnres'])
        self.assertFalse(a['loop_lora'])
        self.assertEqual(b['loop_lora_rank'], 8)
        self.assertEqual(b['hardware']['loop_lora_parameters'], 28672)
        self.assertEqual(b['hardware']['loop_rmsnorm_parameters'], 16 * self.stock.config.hidden_size)
        self.assertEqual(a['hardware']['logical_layers'], b['hardware']['logical_layers'])

    def test_real_updates_resume_and_stage_transfer(self):
        def run(stage, name, *flags, steps=1):
            path = self.root / name
            cli.main(['train', stage, '--model', str(self.source), '--device', 'cpu',
                      '--data', str(self.root / stage), '--output', str(path),
                      '--gradient-accumulation', '1', '--max-length', '24' if stage == 'cpt' else '1024',
                      '--no-data-cache', '--no-hf-upload', '--no-wandb', '--max-steps', str(steps), *flags])
            return path

        def load(path):
            return torch.load(path / 'checkpoint.pt', weights_only=True, map_location='cpu')['full']

        with redirect_stdout(io.StringIO()):
            prepare_stage.prepare('cpt', self.root / 'cpt')
            prepare_sft.main(['--output', str(self.root / 'sft')])
            flags = ('--loop', '--loop-lora', '--block-attnres')
            rank = ('--loop-lora-rank', '16')
            first = run('cpt', 'first', *flags, *rank)
            resume = ('--resume', str(first / 'checkpoint.pt'))
            with self.assertRaisesRegex(ValueError, 'same model switches.*--loop-lora'):
                run('cpt', 'missing', '--loop', *resume, steps=2)
            with self.assertRaisesRegex(ValueError, 'same model switches.*--block-attnres'):
                run('cpt', 'missing_block', '--loop', '--loop-lora', *resume, steps=2)
            with self.assertRaisesRegex(ValueError, 'rank on resume'):
                run('cpt', 'wrong', *flags, '--loop-lora-rank', '8', *resume, steps=2)
            resumed = run('cpt', 'resumed', *flags, *resume, steps=3)
            direct = run('cpt', 'direct', *flags, *rank, steps=3)
            trained = load(resumed)
            torch.testing.assert_close(trained, load(direct), atol=0, rtol=0)
            block = 'model.kai_block_attnres.'
            self.assertTrue(trained[block+'gate'].ne(0).any())
            self.assertTrue(trained[block+'query'].ne(0).any())
            norms = norm_sources(architecture_settings('loop', loop_lora=True))
            self.assertEqual(len(norms), 16)
            for second, first_norm in norms.items():
                self.assertFalse(torch.equal(trained[second], trained[first_norm]))
            base = 'model.layers.11.self_attn.o_proj.kai_lora_'
            self.assertTrue(load(first)[base+'b.weight'].eq(0).all())
            self.assertEqual(trained[base+'a.weight'].shape[0], 16)
            self.assertTrue(trained[base+'b.weight'].ne(0).any())
            self.assertFalse(torch.equal(trained[base+'a.weight'], load(first)[base+'a.weight']))
            parent = ('--init-full', str(resumed))
            with self.assertRaisesRegex(ValueError, 'rank during stage transfer'):
                run('sft', 'badtransfer', *flags, '--loop-lora-rank', '8', *parent)
            kept = run('sft', 'kept', *flags, *parent)
            self.assertEqual(load(kept)[base+'a.weight'].shape[0], 16)
            self.assertTrue(norms.keys() <= load(kept).keys())
            evaluation = cli.main(['eval', '--model', str(self.source), '--device', 'cpu', '--full-run', str(kept),
                                   '--output', str(self.root / 'eval'), '--max-new-tokens', '1'])
            self.assertEqual(evaluation['architecture']['loop_lora_rank'], 16)
            self.assertTrue(evaluation['architecture']['block_attnres'])
            for variant in ([], ['--loop']):
                dropped = run('sft', f'drop{len(variant)}', *variant, *parent)
                self.assertFalse(any('kai_lora_' in key or 'kai_second_norm' in key or key.startswith(block)
                                     for key in load(dropped)))
            stock = run('cpt', 'stock')
            added = run('sft', 'added', *flags, '--init-full', str(stock))
            # The new Loop gates are closed on step 1. Norms still equal the CPT trunk.
            added_params, stock_params = load(added), load(stock)
            for second, first_norm in norms.items():
                torch.testing.assert_close(added_params[second], stock_params[first_norm], atol=0, rtol=0)
            self.assertTrue(added_params[block+'query'].eq(0).all())
            self.assertTrue(load(added)[base+'a.weight'].ne(0).any())
            self.assertTrue(load(added)[base+'b.weight'].eq(0).all())
            self.assertTrue(json.loads((added / 'run.json').read_text())['signature']['parent']['initializes_loop_lora'])
