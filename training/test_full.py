"""Real tiny hybrid Qwen updates; no network, GPU, or model downloads."""
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import full, prepare_sft, prepare_stage, qwen, sft
from .test_sft import tiny_model


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers', 'peft')), 'install training dependencies')
class FullTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE='1'))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.model = self.root / 'tiny'
        tiny_model(self.model)
        prepare_stage.prepare('cpt', self.root / 'cpt')
        prepare_sft.main(['--output', str(self.root / 'sft')])
        self.loop = ['--architecture', 'loop', '--architecture-layers', '0,1']

    def train(self, stage, name, *args):
        data = self.root / ('cpt' if stage == 'cpt' else 'sft')
        return sft.main(['--model', str(self.model), '--device', 'cpu',
                         '--stage', stage, '--train', str(data / 'train.jsonl'),
                         '--validation', str(data / 'validation.jsonl'), '--max-steps', '1',
                         '--batch-size', '1', '--gradient-accumulation', '1',
                         '--output', str(self.root / name), *args])

    def load(self, name):
        import torch
        return torch.load(self.root / name / 'checkpoint.pt', weights_only=True)

    def test_all_text_parameters_and_exact_resume(self):
        import torch
        self.train('sft', 'a')
        info = json.loads((self.root / 'a/run.json').read_text())
        hw = info['hardware']
        initial = qwen.load_model(str(self.model), dtype=torch.float32)
        self.assertEqual(hw['trainable_parameters'], sum(p.numel() for p in initial.parameters()))
        self.assertEqual(hw['total_parameters'], hw['trainable_parameters'])
        self.assertFalse((self.root / 'a/adapter').exists())
        saved = self.load('a')
        self.assertNotIn('adapter', saved)
        self.assertEqual(set(saved['full']), set(dict(initial.named_parameters())))
        self.assertEqual(len(saved['optimizer']['state']), len(saved['full']))
        for key in ('model.embed_tokens.weight', 'model.layers.0.linear_attn.out_proj.weight',
                    'model.layers.1.self_attn.q_proj.weight', 'model.layers.0.mlp.down_proj.weight',
                    'model.norm.weight'):
            self.assertFalse(torch.equal(saved['full'][key], initial.state_dict()[key]), key)
        self.train('sft', 'resumed', '--resume', str(self.root / 'a/checkpoint.pt'), '--max-steps', '2')
        self.train('sft', 'two', '--max-steps', '2')
        torch.testing.assert_close(self.load('resumed')['full'], self.load('two')['full'], rtol=0, atol=0)

    def test_gpu_placement_count_does_not_split_by_device_visibility(self):
        import torch

        with patch.object(torch.cuda, 'device_count', return_value=4) as visible:
            self.assertEqual(full.placement_count(torch.device('cuda')), 1)
            self.assertEqual(full.placement_count(torch.device('cuda', 1)), 1)
            visible.assert_not_called()
            self.assertEqual(full.placement_count(torch.device('cuda'), split_model=True), 2)
        with patch.object(torch.cuda, 'device_count', return_value=1):
            with self.assertRaisesRegex(ValueError, 'two visible CUDA GPUs'):
                full.placement_count(torch.device('cuda'), split_model=True)
        for device in (torch.device('cpu'), torch.device('cuda', 1)):
            with self.assertRaisesRegex(ValueError, 'single CUDA process'):
                full.placement_count(device, split_model=True)

    def test_damping_and_two_device_plan(self):
        import torch
        from .architecture import apply_architecture, damp_loop
        net = qwen.load_model(str(self.model), dtype=torch.float32)
        original = {k: p.clone() for k, p in net.named_parameters()}
        apply_architecture(net, 'loop', [0, 1], repeats=2)
        damp_loop(net)
        for key, p in net.named_parameters():
            scale = .5 if key.endswith(('out_proj.weight', 'o_proj.weight', 'down_proj.weight')) else 1.
            torch.testing.assert_close(p, original[key] * scale)
        with self.assertRaisesRegex(ValueError, 'fresh'):
            damp_loop(net)
        split, pieces = full.plan(net, 2, net._kai_architecture)
        self.assertEqual(split, 1)
        self.assertEqual(sum(n for n, _ in pieces), sum(full.cost(p) for p in net.parameters()))

    def test_loop_transfer_resume_and_tamper(self):
        import torch
        from .architecture import apply_architecture
        origin = self.train('cpt', 'a', *self.loop)
        src = self.root / 'a'
        result = self.train('sft', 'b', '--init-full', str(src))
        expected = self.load('a')
        sig = self.load('b')['signature']
        self.assertEqual(sig['parent']['checkpoint_sha256'], origin['checkpoint_sha256'])
        self.assertEqual(sig['architecture'], expected['signature']['architecture'])
        self.assertEqual(sig['loop_init'], 'damped')
        net = apply_architecture(qwen.load_model(str(self.model), dtype=torch.float32), 'loop', [0, 1])
        full.initialize(net, src, sig['parent'])
        tok = qwen.load_tokenizer(str(self.model))
        rows = sft.read_split(self.root / 'sft/validation.jsonl', tok, 512)
        score = sft.validate(net, rows, 1, tok.pad_token_id, torch.device('cpu'))
        self.assertEqual(score, result['validation_loss_before'])
        self.train('cpt', 'two', *self.loop, '--max-steps', '2')
        self.train('cpt', 'resumed', *self.loop, '--resume', str(src / 'checkpoint.pt'), '--max-steps', '2')
        torch.testing.assert_close(self.load('resumed')['full'], self.load('two')['full'], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, 'Architecture mismatch'):
            self.train('sft', 'wrong', '--init-full', str(src), '--architecture', 'dense')
        with (src / 'checkpoint.pt').open('ab') as f:
            f.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'checkpoint changed'):
            self.train('sft', 'bad', '--init-full', str(src))

    def test_sampled_rl_and_full_qat_inherit_loop(self):
        import torch
        from . import rl
        from .test_kaggle_chain import two_answer_snapshot

        two_answer_snapshot(self.model)
        prepare_stage.prepare('rl', self.root / 'rl')
        self.train('sft', 'teacher', *self.loop)
        args = ['--device', 'cpu', '--model', str(self.model), '--init-full', str(self.root / 'teacher'),
                '--data', str(self.root / 'rl'), '--max-new-tokens', '6', '--group-size', '64',
                '--max-steps', '1']
        result = rl.main([*args, '--output', str(self.root / 'student')])
        self.assertGreater(result['policy_tokens_this_run'], 0)
        a, b = self.load('teacher'), self.load('student')
        self.assertEqual(a['signature']['architecture'], b['signature']['architecture'])
        self.assertNotIn('adapter', b)
        self.assertTrue(any(not torch.equal(v, b['full'][k]) for k, v in a['full'].items()))
        self.train('qat', 'quant', '--init-full', str(self.root / 'student'))
        c = self.load('quant')
        self.assertEqual(c['signature']['architecture'], a['signature']['architecture'])
        self.assertEqual(c['signature']['parent']['checkpoint_sha256'], result['checkpoint_sha256'])
        self.assertEqual(c['signature']['quantization']['frozen'], 0)
        self.assertEqual(len(c['optimizer']['state']), len(c['full']))
        self.assertIn('layers.0.mlp.down_proj', c['signature']['quantization']['projections'])
        self.assertFalse(torch.equal(b['full']['model.layers.0.mlp.down_proj.weight'],
                                     c['full']['model.layers.0.mlp.down_proj.weight']))

    def test_paired_evaluation_full_weights(self):
        from evaluation import sft as evaluate
        for name, flags in (('dense', []), ('loop', self.loop)):
            self.train('sft', name, *flags)
            out = self.root / (name + '-evaluation')
            result = evaluate.main(['--device', 'cpu', '--model', str(self.model),
                                    '--full-run', str(self.root / name), '--max-new-tokens', '1',
                                    '--output', str(out)])
            self.assertEqual(set(result['metrics']), {'base', 'full'})
            self.assertEqual(result['architecture']['architecture'], name)
            self.assertEqual(result['generation_use_cache'], name == 'dense')
            self.assertEqual(len(list((out / 'full/cases').glob('*.json'))), 24)
            self.assertIn('reviewed_transitions', result)
