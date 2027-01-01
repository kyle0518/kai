"""Offline routing, independent updates, scheduling and mixed optimizer resume."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import optimizer_mix as rules

ENTRY = Path(__file__).resolve().parents[1] / 'kai'


def legacy_config():
    config = rules.load()
    config['version'] = 1
    config['groups'] = {name: config['groups'][name] for name in rules.LEGACY_ROLES}
    config['groups']['ple_readers']['learning_rate'] = dict(cpt=2e-5, sft=1e-5)
    return rules.validate(config)


class MixConfig(unittest.TestCase):
    def test_defaults_and_validation(self):
        config = rules.load()
        self.assertEqual(config['version'], 2)
        groups = config['groups']
        for name in ('attention', 'mlp', 'mtp'):
            self.assertEqual(groups[name], dict(optimizer='muon', weight_decay=.1,
                                                learning_rate=dict(cpt=2e-5, sft=1e-5)))
        for name in ('ple_readers', 'loop_adapters'):
            self.assertEqual(groups[name]['optimizer'], 'muon')
            self.assertEqual(groups[name]['weight_decay'], .1)
            self.assertEqual(groups[name]['learning_rate']['cpt'], 1e-4)
            self.assertEqual(groups[name]['learning_rate']['sft'], 5e-5)
        for name in set(rules.ROLES) - set(rules.MATRIX_ROLES):
            self.assertEqual((groups[name]['optimizer'], groups[name]['weight_decay']), ('lion', 0.))
        self.assertEqual(groups['gates_norm_bias']['learning_rate'], dict(cpt=5e-6, sft=3e-6))
        for name in ('architecture_gates', 's0_state'):
            self.assertEqual(groups[name]['learning_rate']['cpt'], 1e-4)
            self.assertEqual(groups[name]['learning_rate']['sft'], 5e-5)
        self.assertEqual(groups['lastkv_gates']['learning_rate'], dict(cpt=3e-4, sft=1e-4, qat=3e-5))
        for mutation in (
            lambda c: c['groups'].pop('attention'),
            lambda c: c['groups']['conv1d'].update(optimizer='muon'),
            lambda c: c['groups']['mlp'].update(weight_decay=float('nan')),
            lambda c: c['groups']['mlp'].update(learning_rate={'sft': -1}),
            lambda c: c['groups']['mlp'].update(trained_learning_rate={'sft': 1e-5}),
        ):
            with self.subTest(mutation=mutation):
                config = rules.load()
                mutation(config)
                with self.assertRaises(ValueError):
                    rules.validate(config)
        custom = rules.load()
        custom['groups']['attention']['optimizer'] = 'adamw'
        self.assertTrue(rules.requires_muon('mix', rules.validate(custom)))
        for name in rules.MATRIX_ROLES:
            custom['groups'][name]['optimizer'] = 'lion'
        self.assertFalse(rules.requires_muon('mix', rules.validate(custom)))
        legacy = legacy_config()
        self.assertEqual(tuple(legacy['groups']), rules.LEGACY_ROLES)
        self.assertEqual(rules.roles_for(legacy), rules.LEGACY_ROLES)
        for bad in (dict(legacy, version=2), dict(config, version=1), dict(config, version=True)):
            with self.assertRaises(ValueError):
                rules.validate(bad)

    def test_legacy_compatibility_checks_exact_sources_and_config(self):
        from training import data_cache_compat as compat
        pins = compat.MIX_ADAPTATION_RATES
        latest = {name: pair[1] for name, pair in pins.items()}
        old = {name: pair[0] for name, pair in pins.items()}
        current = dict(stage='cpt', optimizer=rules.ID, optimizer_mix=legacy_config(), source_sha256=latest)
        previous = dict(current, source_sha256=old)
        self.assertTrue(compat.pre_cpt_tokens_match(previous, current))
        for name in latest:
            self.assertFalse(compat.pre_cpt_tokens_match(previous, dict(current, source_sha256={**latest, name: 'unknown'})))
            self.assertFalse(compat.pre_cpt_tokens_match(dict(previous, source_sha256={**old, name: 'unknown'}), current))
        self.assertFalse(compat.pre_cpt_tokens_match(previous, dict(current, optimizer_mix=rules.load())))
        changed_config = legacy_config()
        changed_config['groups']['gates_norm_bias']['learning_rate']['cpt'] = 3e-4
        self.assertFalse(compat.pre_cpt_tokens_match(previous, dict(current, optimizer_mix=changed_config)))


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers')), 'requires training dependencies')
class MixedOptimizerTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                                     KAI_LOG_FORMAT='json'))
        if not hasattr(torch.optim, 'Muon'):
            self.skipTest('requires PyTorch native Muon')

    def test_all_roles_tied_weights_and_wsd(self):
        import torch
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        from kai_model import architecture, mtp, ple_config
        from kai_model.architecture_config import architecture_settings
        from training import full, plan_memory, wsd
        from training.lion import Lion

        config = Qwen3_5TextConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                                  num_hidden_layers=24, num_attention_heads=2, num_key_value_heads=1,
                                  head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                                  linear_num_key_heads=2, linear_num_value_heads=2,
                                  layer_types=(['linear_attention']*3 + ['full_attention'])*6,
                                  tie_word_embeddings=True, mtp_num_hidden_layers=1,
                                  mtp_use_dedicated_embeddings=False)
        settings = architecture_settings('dualloop', gated_residual=True, esc=True, s0=True,
                                         loop_lora=True, block_attnres=True, lastkv_chunk_size=4)
        index = dict(version=ple_config.VERSION, groups=[1, 3, 5], excluded=[], bigram=[], trigram=[])
        with patch.dict(ple_config.ROWS_BY_VERSION, {ple_config.VERSION: 16}):
            model = Qwen3_5ForCausalLM(config)
            model.tie_weights()
            model.mtp = mtp.Predictor(config)
            architecture.compose_model(model, settings, ple_index=index)
        opt = full.optimizer(model, 2e-5, 'mix', stage='cpt')
        roles = rules.parameter_roles(model)
        names = dict(model.named_parameters())
        for name, role in {
                'model.embed_tokens.weight': 'token_embedding_head',
                'model.layers.0.linear_attn.conv1d.weight': 'conv1d',
                'model.layers.0.linear_attn.in_proj_qkv.weight': 'attention',
                'model.layers.0.linear_attn.A_log': 'gates_norm_bias',
                'model.layers.3.self_attn.q_proj.weight': 'attention',
                'model.layers.0.mlp.gate_proj.weight': 'mlp',
                'model.layers.0.kai_attn_residual.gain': 'architecture_gates',
                'model.loop_gates.0.bias': 'architecture_gates',
                'model.kai_esc': 'architecture_gates',
                'model.kai_block_attnres.query': 'architecture_gates',
                'model.layers.3.kai_lastkv_gate': 'lastkv_gates',
                'model.layers.0.linear_attn.kai_s0': 's0_state',
                'model.layers.8.linear_attn.in_proj_qkv.kai_lora_b.weight': 'loop_adapters',
                'model.layers.8.input_layernorm.kai_second_norm.weight': 'gates_norm_bias',
                'model.kai_ple.readers.0.gate.weight': 'ple_readers',
                'model.kai_ple.readers.0.writeback.weight': 'ple_readers',
                'model.kai_ple.bigram.weight': 'ple_ngrams',
                'model.kai_ple.trigram.weight': 'ple_ngrams',
                'mtp.fc.weight': 'mtp', 'mtp.norm.weight': 'gates_norm_bias'}.items():
            self.assertEqual(roles[id(names[name])], role, name)
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        assigned = [id(p) for g in opt.param_groups for p in g['params']]
        self.assertEqual(set(assigned), set(roles))
        self.assertEqual(len(assigned), len(roles))
        self.assertEqual(set(g['kai_role'] for g in opt.param_groups), set(rules.ROLES))

        grouped = {g['kai_role']: g for g in opt.param_groups}
        self.assertEqual(grouped['ple_ngrams']['lr'], 2.5e-5)
        self.assertEqual(grouped['gates_norm_bias']['lr'], 5e-6)
        self.assertEqual(grouped['architecture_gates']['lr'], 1e-4)
        self.assertEqual(grouped['s0_state']['lr'], 1e-4)
        self.assertEqual(grouped['lastkv_gates']['lr'], 3e-4)
        self.assertEqual(grouped['loop_adapters']['lr'], 1e-4)
        self.assertEqual(grouped['ple_readers']['lr'], 1e-4)
        legacy = full.optimizer(model, 2e-5, 'mix', stage='cpt', mix_config=legacy_config())
        legacy_roles = rules.parameter_roles(model, version=1)
        for key in ('model.layers.0.kai_attn_residual.gain', 'model.loop_gates.0.bias',
                    'model.kai_esc', 'model.kai_block_attnres.query', 'model.layers.3.kai_lastkv_gate',
                    'model.layers.0.linear_attn.kai_s0'):
            self.assertEqual(legacy_roles[id(names[key])], 'gates_norm_bias')
        self.assertEqual(legacy_roles[id(names['model.layers.8.linear_attn.in_proj_qkv.kai_lora_b.weight'])], 'attention')
        self.assertEqual([g['kai_role'] for g in legacy.param_groups], list(rules.LEGACY_ROLES))
        self.assertEqual(next(g['lr'] for g in legacy.param_groups if g['kai_role'] == 'gates_norm_bias'), 5e-6)
        transferred = full.optimizer(model, 2e-5, 'mix', stage='sft', pretrained_ple=True)
        self.assertEqual(next(g['lr'] for g in transferred.param_groups if g['kai_role'] == 'ple_ngrams'), 6e-6)
        self.assertEqual(next(g['lr'] for g in transferred.param_groups if g['kai_role'] == 'lastkv_gates'), 2e-4)
        schedule = wsd.plan(10)
        rules.apply_schedule(opt, 2e-5, schedule, 0)
        for group in opt.param_groups:
            self.assertAlmostEqual(group['lr'], group['kai_peak_lr'] / 2)
        rules.apply_schedule(opt, 2e-5, schedule, 9)
        for group in opt.param_groups:
            self.assertAlmostEqual(group['lr'], group['kai_peak_lr'] / 10)

        # Compare one real mixed step to independent optimizers on identical parameters.
        ref = []
        for g in opt.param_groups:
            p = g['params'][0]
            duplicate = torch.nn.Parameter(p.detach().clone())
            p.grad = torch.randn_like(p)
            duplicate.grad = p.grad.detach().clone()
            cls = torch.optim.Muon if g['kai_update'] == 'muon' else Lion
            kwargs = dict(adjust_lr_fn='match_rms_adamw') if cls is torch.optim.Muon else {}
            independent = cls([duplicate], lr=g['lr'], weight_decay=g['weight_decay'], **kwargs)
            independent.step()
            ref.append((p, duplicate, independent))
        opt.step()
        for p, duplicate, independent in ref:
            torch.testing.assert_close(p, duplicate, rtol=0, atol=0)
            for key, value in independent.state[duplicate].items():
                torch.testing.assert_close(opt.state[p][key], value, rtol=0, atol=0)
        _, states = full.plan(model, 1, settings, 'mix')
        self.assertEqual(states[0][0], 12 * sum(p.numel() for p in model.parameters()))
        self.assertEqual(plan_memory.fsdp_state(((12, 8), (4, 3)), 2, 'mix',
                                               optimizer_methods=('muon', 'lion'))[0], 12 * (48+6))

    def test_public_cpt_sft_stage_rate_and_exact_resume(self):
        import torch
        from training import cli, train
        from kai_model import ple_config
        from .test_sft import tiny_model

        tiny_model(self.root / 'model', (('linear_attention',)*3 + ('full_attention',))*6)
        config = rules.load()
        config['groups']['attention']['learning_rate']['cpt'] = 7e-5
        config['groups']['conv1d']['optimizer'] = 'adamw'
        settings = self.root / 'custom.json'
        settings.write_text(json.dumps(config))
        command = lambda *args: cli.main(list(map(str, args)))
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            command('prepare', 'cpt', '--smoke', '--output', self.root/'cpt')
            command('prepare', 'sft', '--output', self.root/'sft')
        flags = ['--model', self.root/'model', '--device', 'cpu', '--max-length', '128',
                 '--gradient-accumulation', '1', '--no-data-cache', '--no-hf-upload', '--no-wandb',
                 '--ple', '--loop', '--gated-residual', '--save-every', '1']
        main = ['train', 'cpt', '--data', self.root/'cpt', '--max-steps', '4', '--epochs', '4', *flags]
        midway = self.root / 'midway.pt'
        original_checkpoint = train.checkpoint

        def checkpoint(path, signature, step, *args, **kwargs):
            original_checkpoint(path, signature, step, *args, **kwargs)
            if step == 2:
                shutil.copyfile(path, midway)

        with (patch.dict(ple_config.ROWS_BY_VERSION, {ple_config.VERSION: 256}),
              redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            with patch.object(train, 'checkpoint', checkpoint):
                command(*main, '--wsd', '--optimizer', 'mix', '--optimizer-config', settings,
                        '--output', self.root/'whole')
            original_settings = settings.read_bytes()
            settings.unlink()
            command(*main, '--resume', midway, '--output', self.root/'resumed')
            config['groups']['attention']['weight_decay'] = 0
            settings.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'does not match'):
                command(*main, '--resume', midway, '--output', self.root/'mismatch',
                        '--optimizer', 'mix', '--optimizer-config', settings)
            command('train', 'sft', '--data', self.root/'sft', '--init-full', self.root/'whole',
                    '--max-steps', '1', '--optimizer', 'mix', '--output', self.root/'sft_out', *flags,
                    '--max-length', '384')

        def read(name):
            return torch.load(self.root/name/'checkpoint.pt', map_location='cpu', weights_only=True)

        whole, resumed = read('whole'), read('resumed')
        self.assertEqual(whole['signature'], resumed['signature'])
        self.assertEqual(whole['signature']['optimizer_mix'], json.loads(original_settings))
        self.assertFalse(whole['signature']['optimizer_mix_ple_pretrained'])
        self.assertEqual(whole['step'], resumed['step'])
        for key, value in whole['full'].items():
            torch.testing.assert_close(value, resumed['full'][key], rtol=0, atol=0)
        for key, values in whole['optimizer']['state'].items():
            for k, value in values.items():
                torch.testing.assert_close(value, resumed['optimizer']['state'][key][k], rtol=0, atol=0)
        cpt = {g['kai_role']: g for g in whole['optimizer']['param_groups']}
        self.assertEqual(cpt['attention']['kai_peak_lr'], 7e-5)
        self.assertAlmostEqual(cpt['attention']['lr'], 7e-6)
        self.assertEqual(cpt['ple_ngrams']['kai_peak_lr'], 2.5e-5)
        sft = read('sft_out')
        self.assertTrue(sft['signature']['optimizer_mix_ple_pretrained'])
        g = next(g for g in sft['optimizer']['param_groups'] if g['kai_role'] == 'ple_ngrams')
        self.assertEqual(g['kai_peak_lr'], 3e-6)

    def test_bench_and_planner_keep_custom_mix_config(self):
        from types import SimpleNamespace
        from training import cli, plan_training
        from .test_plan_training import card
        from .test_sft import tiny_model
        import torch

        tiny_model(self.root / 'tiny')
        config = rules.load()
        for name in rules.MATRIX_ROLES:
            config['groups'][name]['optimizer'] = 'lion'
        path = self.root / 'my config.json'
        path.write_text(json.dumps(config))
        report_path = self.root / 'bench.json'
        args = ['--optimizer', 'mix', '--optimizer-config', str(path)]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cli.main(['bench-train', '--model', str(self.root/'tiny'), '--device', 'cpu',
                      '--gradient-accumulation', '1', '--max-length', '8', '--warmup', '1',
                      '--repeats', '1', '--json', str(report_path), *args])
        self.assertEqual(json.loads(report_path.read_text())['optimizer_mix'], config)
        options = SimpleNamespace(stage='cpt', architecture='dense', model=str(self.root/'tiny'),
                                  optimizer='mix', optimizer_mix=config, optimizer_config=path,
                                  max_length=64, batch_size=1, data=None, output=None, revision=None)
        revision, budget = plan_training.model_budget(options, torch)
        self.assertFalse(budget['requires_muon'])
        self.assertEqual(set(budget['optimizer_methods']), {'lion'})
        gpu = card(0, 16, bf16=False)
        layouts = list(plan_training.layouts([gpu], budget, goal='fit', optimizer='mix',
                                              batch_size=1, max_length=64, nccl=False))
        self.assertTrue(layouts)
        command = plan_training.command(options, revision, layouts[0], 1, None)
        self.assertIn(f"--optimizer-config '{path}'", command)


    def test_sharded_update_keeps_both_momenta_as_dtensors(self):
        import torch
        from torch import distributed as dist, nn
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Shard, distribute_tensor
        from torch.testing._internal.distributed.fake_pg import FakeStore
        from training import fsdp2, full

        # Exercise the DTensor optimizers and portable checkpoint without side effects
        # on a socket. The separate two-rank test covers Gloo collectives.
        dist.init_process_group('fake', rank=0, world_size=1, store=FakeStore())
        self.addCleanup(dist.destroy_process_group)
        mesh = init_device_mesh('cpu', (1,))

        def model_and_optimizer():
            model = nn.Module()
            model.model = nn.Module()
            model.model.layers = nn.ModuleList([nn.Module()])
            model.model.layers[0].mlp = nn.Sequential(nn.Linear(4, 4))
            model.model.embed_tokens = nn.Embedding(4, 4)
            for module in (model.model.layers[0].mlp[0], model.model.embed_tokens):
                for name, param in list(module.named_parameters(recurse=False)):
                    setattr(module, name, nn.Parameter(distribute_tensor(param, mesh, [Shard(0)])))
            model._kai_fsdp2 = True
            return model, full.optimizer(model, 2e-5, 'mix', stage='cpt')

        model, optimizer = model_and_optimizer()
        for param in model.parameters():
            param.grad = torch.ones_like(param)
        optimizer.step()
        self.assertTrue(all(isinstance(v, DTensor) for state in optimizer.state.values() for v in state.values()))
        weights, optimizer_state = fsdp2.portable_state(model, optimizer, True)
        restored, new_optimizer = model_and_optimizer()
        fsdp2.restore_state(restored, new_optimizer, dict(full=weights, optimizer=optimizer_state), True)
        rw, rs = fsdp2.portable_state(restored, new_optimizer, True)
        # DCP broadcasts tuple hyperparameters as JSON-compatible lists.
        self.assertEqual(json.dumps(rs['param_groups'], sort_keys=True),
                         json.dumps(optimizer_state['param_groups'], sort_keys=True))
        for name, weight in rw.items():
            torch.testing.assert_close(weight, weights[name], rtol=0, atol=0)
        for param, state in rs['state'].items():
            for key, value in state.items():
                torch.testing.assert_close(value, optimizer_state['state'][param][key], rtol=0, atol=0)
        for net, opt in ((model, optimizer), (restored, new_optimizer)):
            for param in net.parameters():
                param.grad = torch.full_like(param, .5)
            opt.step()
        for expected, actual in zip(model.parameters(), restored.parameters(), strict=True):
            torch.testing.assert_close(actual.to_local(), expected.to_local(), rtol=0, atol=0)

    def test_real_two_rank_fsdp2_and_resume(self):
        import torch
        from .test_sft import tiny_model

        tiny_model(self.root/'tiny')
        def command(*args):
            result = subprocess.run([sys.executable, str(ENTRY), *args], cwd=self.root, capture_output=True,
                                    text=True, timeout=90)
            if result.returncode and 'gloo/transport/tcp/device.cc' in result.stderr and (
                    'Operation not permitted' in result.stderr):
                self.skipTest('Environment disallows local Gloo sockets')
            self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-7000:])

        command('prepare', 'cpt', '--smoke', '--output', 'books')
        train = ('train', 'cpt', '--model', 'tiny', '--data', 'books', '--device', 'cpu',
                 '--parallelism', 'fsdp2', '--max-length', '32', '--gradient-accumulation', '1',
                 '--no-data-cache', '--no-hf-upload', '--no-wandb')
        command(*train, '--optimizer', 'mix', '--max-steps', '1', '--output', 'one')
        command(*train, '--resume', 'one/checkpoint.pt', '--max-steps', '2', '--output', 'resumed')
        saved = torch.load(self.root/'resumed/checkpoint.pt', map_location='cpu', weights_only=True)
        self.assertEqual(saved['signature']['optimizer'], rules.ID)
        self.assertEqual(saved['signature']['distribution'], 'fsdp2')
        self.assertEqual(saved['step'], 2)
        self.assertEqual({g['kai_update'] for g in saved['optimizer']['param_groups']}, {'muon', 'lion'})
