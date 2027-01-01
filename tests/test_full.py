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

from training import full, prepare_sft, prepare_stage, qwen, sft
from .test_sft import tiny_model, two_answer_snapshot


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers')), 'install training dependencies')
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

    def test_dense_two_device_plan(self):
        import torch
        net = qwen.load_model(str(self.model), dtype=torch.float32)
        split, pieces = full.plan(net, 2, full.architecture_settings())
        self.assertEqual(split, 1)
        self.assertEqual(sum(n for n, _ in pieces), sum(full.cost(p) for p in net.parameters()))

    def test_dense_transfer_resume_and_tamper(self):
        import torch
        origin = self.train('cpt', 'a')
        src = self.root / 'a'
        result = self.train('sft', 'b', '--init-full', str(src))
        expected = self.load('a')
        sig = self.load('b')['signature']
        self.assertEqual(sig['parent']['checkpoint_sha256'], origin['checkpoint_sha256'])
        self.assertEqual(sig['architecture'], expected['signature']['architecture'])
        self.assertIsNone(sig['loop_init'])
        net = qwen.load_model(str(self.model), dtype=torch.float32)
        full.initialize(net, src, sig['parent'])
        tok = qwen.load_tokenizer(str(self.model))
        rows = sft.read_split(self.root / 'sft/validation.jsonl', tok, 512)
        score = sft.validate(net, rows, 1, tok.pad_token_id, torch.device('cpu'))
        self.assertEqual(score, result['validation_loss_before'])
        self.train('cpt', 'two', '--max-steps', '2')
        self.train('cpt', 'resumed', '--resume', str(src / 'checkpoint.pt'), '--max-steps', '2')
        torch.testing.assert_close(self.load('resumed')['full'], self.load('two')['full'], rtol=0, atol=0)
        with self.assertRaises(SystemExit):
            self.train('sft', 'wrong', '--init-full', str(src), '--architecture', 'loopres')
        with (src / 'checkpoint.pt').open('ab') as f:
            f.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'checkpoint changed'):
            self.train('sft', 'bad', '--init-full', str(src))

    def test_retired_loop_checkpoint_fails_closed(self):
        self.train('sft', 'dense')
        folder = self.root / 'dense'
        path = folder / 'run.json'
        run = json.loads(path.read_text())
        run['signature']['architecture']['architecture'] = 'loop'
        path.write_text(json.dumps(run))
        tok = qwen.load_tokenizer(str(self.model))
        from training import lineage
        with self.assertRaisesRegex(ValueError, 'Invalid full run architecture'):
            full.inspect(folder, 'eval', str(self.model), None, tok, lineage.snapshot(str(self.model)))

    def test_sampled_rl_and_full_qat_inherit_dense(self):
        import torch
        from training import rl

        two_answer_snapshot(self.model)
        prepare_stage.prepare('rl', self.root / 'rl')
        self.train('sft', 'teacher')
        args = ['--device', 'cpu', '--model', str(self.model), '--init-full', str(self.root / 'teacher'),
                '--data', str(self.root / 'rl'), '--max-new-tokens', '6', '--group-size', '64',
                '--max-steps', '1']
        import sys
        from .test_wandb import FakeWandb

        fake = FakeWandb()
        with patch.dict(sys.modules, wandb=fake):
            result = rl.main([*args, '--output', str(self.root / 'student'),
                              '--wandb-project', 'test-rl-qat'])
        rl_rows = [json.loads(line) for line in (self.root/'student/metrics.jsonl').read_text().splitlines()]
        successful = [row for row in rl_rows if 'policy_loss' in row]
        self.assertEqual(len(successful), 1)
        self.assertEqual(successful[0]['learning_rate'], full.LR['rl'])
        self.assertEqual([row['learning_rate'] for _,_,row in fake.events], [full.LR['rl']])
        self.assertTrue(all('learning_rate' not in row for row in rl_rows if 'policy_loss' not in row))
        self.assertGreater(result['policy_tokens_this_run'], 0)
        a, b = self.load('teacher'), self.load('student')
        self.assertEqual(a['signature']['architecture'], b['signature']['architecture'])
        self.assertNotIn('adapter', b)
        self.assertTrue(any(not torch.equal(v, b['full'][k]) for k, v in a['full'].items()))
        with patch.dict(sys.modules, wandb=fake):
            self.train('qat', 'quant', '--init-full', str(self.root / 'student'),
                       '--wandb-project', 'test-rl-qat')
        qat_rows = [json.loads(line) for line in (self.root/'quant/metrics.jsonl').read_text().splitlines()]
        self.assertEqual([row['learning_rate'] for row in qat_rows], [full.LR['qat']])
        self.assertEqual(fake.events[-1][2]['learning_rate'], full.LR['qat'])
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
        for name, flags in (('dense', []),):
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
