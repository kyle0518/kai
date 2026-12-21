"""Test the real rank launcher, portable checkpoint and full-state optimizer resume."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from .test_sft import tiny_model

ENTRY = Path(__file__).resolve().parents[1] / 'lai'


@unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers')), 'requires training dependencies')
class FSDP2Tests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory()))

    def command(self, *flags):
        result = subprocess.run([sys.executable, str(ENTRY), *flags], cwd=self.work, text=True,
            env={**os.environ, 'HF_HUB_OFFLINE': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'},
            capture_output=True, timeout=150)
        self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-8500:])
        return result

    def test_two_rank_dualloop_cpt_checkpoints_and_resumes(self):
        root = self.work
        for optimizer in ('adamw', 'adafactor', 'muon'):
            with self.subTest(optimizer=optimizer):
                self.work = root / optimizer
                self.work.mkdir()
                self.verify_two_rank_dualloop_cpt(optimizer)

    def verify_two_rank_dualloop_cpt(self, optimizer):
        import torch
        from training.full import OPTIMIZER_IDS

        tiny_model(self.work / 'tiny', (('linear_attention',) * 3 + ('full_attention',)) * 6)
        self.command('prepare', 'cpt', '--smoke', '--output', 'books', '--tokenizer', 'tiny')
        root = ['train','cpt','--data','books','--device','cpu',
                '--nproc','2','--fsdp2','--optimizer',optimizer,'--architecture','dualloop','--max-length','32',
                '--validation-windows','2','--gradient-accumulation','2',
                '--data-cache-dir','unexpected-window-cache','--no-hf-upload','--no-wandb']
        first = self.command(*root, '--model','tiny','--max-steps','1','--output','one')
        self.assertIn('FSDP2: parameters, gradients and optimizer state are sharded', first.stderr)
        self.assertTrue((self.work/'books/cpt-tokens/manifest.json').is_file())
        self.assertFalse((self.work/'unexpected-window-cache').exists())
        self.command(*root, '--model','tiny','--max-steps','2','--output','both')
        self.command(*root, '--resume','one/checkpoint.pt','--max-steps','2','--output','resumed')
        def load(name):
            return torch.load(self.work/name/'checkpoint.pt', weights_only=True, map_location='cpu')
        whole, resumed = load('both'), load('resumed')
        self.assertEqual(resumed['signature']['optimizer'], OPTIMIZER_IDS[optimizer])
        self.assertEqual(resumed['signature']['distribution'], 'fsdp2')
        self.assertEqual(resumed['signature']['world_size'], 2)
        self.assertEqual(whole['step'], resumed['step'])
        self.assertEqual(set(whole['full']), set(resumed['full']))
        self.assertGreater(whole['full']['model.loop_gates.0.bias'].abs().sum().item(), 0)
        for key in whole['full']:
            torch.testing.assert_close(whole['full'][key], resumed['full'][key], rtol=0, atol=0)
        hardware = json.loads((self.work/'both/run.json').read_text())['hardware']
        self.assertEqual(hardware['logical_layers'], 32)
        self.assertTrue(all(0 < n < hardware['total_parameters'] for n in hardware['sharded_parameters_per_rank']))
        self.assertEqual(sum(hardware['sharded_parameters_per_rank']), hardware['total_parameters'])

    def test_two_rank_dualloop_checkpoint(self):
        import torch

        tiny_model(self.work / 'tiny', (('linear_attention',) * 3 + ('full_attention',)) * 6)
        self.command('prepare', 'cpt', '--smoke', '--output', 'books', '--tokenizer', 'tiny')
        flags = ['train','cpt','--architecture','dualloop','--device','cpu','--parallelism','fsdp2',
                 '--model','tiny','--data','books','--max-length','32','--gradient-accumulation','2',
                 '--validation-windows','1','--no-hf-upload','--no-wandb']
        self.command(*flags, '--output','dual-first','--max-steps','1')
        self.command(*flags, '--resume','dual-first/checkpoint.pt','--output','dual-resume','--max-steps','2')
        saved = torch.load(self.work/'dual-resume/checkpoint.pt', map_location='cpu', weights_only=True)
        self.assertEqual(saved['step'], 2)
        self.assertEqual(saved['signature']['distribution'], 'fsdp2')
        self.assertEqual(saved['signature']['architecture']['architecture'], 'dualloop')
        self.assertGreater(saved['full']['model.loop_gates.0.bias'].abs().sum().item(), 0)
        self.assertGreater(saved['full']['model.loop_gates.1.bias'].abs().sum().item(), 0)

    def test_two_rank_dense_sft_matches_ddp(self):
        import torch

        tiny_model(self.work / 'tiny')
        self.command('prepare','sft','--output','talk')
        base = ['train','sft','--model','tiny','--data','talk','--device','cpu',
                '--nproc','2','--max-steps','1',
                '--gradient-accumulation','1','--no-hf-upload','--no-wandb']
        for optimizer in ('adamw', 'adafactor', 'muon'):
            with self.subTest(optimizer=optimizer):
                self.command(*base,'--optimizer',optimizer,'--parallelism','fsdp2','--output','shard-'+optimizer)
                self.command(*base,'--optimizer',optimizer,'--parallelism','ddp','--output','replica-'+optimizer)
                def load(name):
                    return torch.load(self.work/(name+'-'+optimizer)/'checkpoint.pt',
                                      weights_only=True, map_location='cpu')['full']
                shard, replica = load('shard'), load('replica')
                self.assertEqual(set(shard), set(replica))
                for key in shard:
                    torch.testing.assert_close(shard[key], replica[key], rtol=1e-4, atol=2e-5)
