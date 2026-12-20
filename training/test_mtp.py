"""Offline real Qwen3.5 MTP update, stage transfer, resume and causal-label tests."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from importlib.util import find_spec


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers', 'peft')), 'install training dependencies')
class MTPTests(unittest.TestCase):
    def test_causality_checkpoint_and_switch(self):
        import json
        import subprocess
        import sys
        import torch
        from safetensors.torch import load_file, save_file
        from training import qwen, mtp, train
        from training.test_sft import tiny_model

        with TemporaryDirectory() as td:
            root = Path(td)
            src = root / 'tiny'
            tiny_model(src)
            config_file = src / 'config.json'
            config = json.loads(config_file.read_text())
            config['text_config'].update(mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False)
            config_file.write_text(json.dumps(config))
            initial = qwen.load_model(str(src), dtype=torch.float32)
            torch.manual_seed(6)
            official = mtp.Predictor(initial.config)
            params = {'mtp.' + k: v.contiguous() for k, v in official.state_dict().items()}
            shard = next(src.glob('*.safetensors'))
            tensors = load_file(shard)
            save_file({**tensors, **params}, shard, metadata={'format': 'pt'})
            initial = qwen.load_model(str(src), dtype=torch.float32)
            mtp.enable(initial, str(src), None, 0.3)
            initial.eval()
            e1 = train.Example([1, 8], [10, 13, 11, 2])
            e2 = train.Example([1, 8], [10, 20, 11, 2])
            inputs, labels = train.collate([e1, e2], 0, torch.device('cpu'))
            pos, aux_labels = mtp.positions_and_labels(inputs, labels)
            self.assertEqual(aux_labels.tolist(), [[13, 11, 2], [20, 11, 2]])
            a, b = initial(**inputs, mtp_positions=pos)
            torch.testing.assert_close(b[0, 0], b[1, 0])
            self.assertFalse(torch.equal(b[0, 1], b[1, 1]))
            torch.testing.assert_close(a, initial(**inputs).logits, atol=0, rtol=0)
            initial.train()
            loss = train.loss_sum(initial, [e1, e2], 0, torch.device('cpu'))
            loss.backward()
            self.assertTrue(all(p.grad is not None for p in initial.mtp.parameters()))
            self.assertGreater(initial.mtp.fc.weight.grad.abs().sum().item(), 0.)
            initial.zero_grad()
            # No auxiliary supervision for a single target; still connected, zero gradient.
            train.loss_sum(initial, [train.Example([1], [2])], 0, torch.device('cpu')).backward()
            self.assertTrue(all(p.grad is not None and p.grad.abs().sum().item() == 0
                                for p in initial.mtp.parameters()))
            entry = str(Path(__file__).resolve().parents[1] / 'lai')

            def command(*args, success=True):
                r = subprocess.run([sys.executable, entry, *args], cwd=root, text=True,
                                   env={**os.environ, 'HF_HUB_OFFLINE': '1', 'OMP_NUM_THREADS': '1'},
                                   capture_output=True, timeout=120)
                self.assertEqual(r.returncode == 0, success, (r.stdout + r.stderr)[-4000:])

            command('prepare', 'sft', '--output', 'dialogs')
            command('prepare', 'cpt', '--smoke', '--output', 'books')
            base = ['--model', 'tiny', '--device', 'cpu', '--gradient-accumulation', '1']
            command('train', 'cpt', '--data', 'books', '--output', 'cpt', '--mtp', '--max-steps', '1', *base)
            command('train', 'sft', '--data', 'dialogs', '--init-full', 'cpt', '--output', 'one',
                    '--mtp', '--max-steps', '1', *base)
            command('train', 'sft', '--data', 'dialogs', '--init-full', 'cpt', '--output', 'two',
                    '--mtp', '--max-steps', '2', *base)
            command('train', 'sft', '--data', 'dialogs', '--init-full', 'cpt', '--output', 'resume',
                    '--mtp', '--resume', 'one/checkpoint.pt', '--max-steps', '2', *base)
            command('train', 'sft', '--data', 'dialogs', '--init-full', 'cpt', '--output', 'bad',
                    '--no-mtp', '--resume', 'one/checkpoint.pt', '--max-steps', '2', *base, success=False)
            command('train', 'sft', '--data', 'dialogs', '--init-full', 'cpt', '--output', 'off',
                    '--no-mtp', '--max-steps', '1', *base)
            command('train', 'qat', '--data', 'dialogs', '--init-full', 'off', '--output', 'qat',
                    '--mtp', '--max-steps', '1', *base)

            def ckpt(name):
                return torch.load(root/name/'checkpoint.pt', weights_only=True, map_location='cpu')

            one = ckpt('one')
            self.assertEqual(one['signature']['mtp']['weight'], .3)
            self.assertTrue(all(k in one['full'] for k in params))
            self.assertFalse(torch.equal(one['full']['mtp.fc.weight'], params['mtp.fc.weight']))
            torch.testing.assert_close(ckpt('two')['full'], ckpt('resume')['full'], atol=0, rtol=0)
            self.assertFalse(any(k.startswith('mtp.') for k in ckpt('off')['full']))
            self.assertIn('mtp.fc.weight', ckpt('qat')['full'])
            command('train', 'cpt', '--data', 'books', '--output', 'muon',
                    '--mtp', '--optimizer', 'muon', '--max-steps', '1', *base)
            muon = ckpt('muon')
            self.assertEqual(muon['signature']['optimizer'], 'torch-muon-adamw-rms-fp32-v1')
            self.assertFalse(torch.equal(muon['full']['mtp.fc.weight'], params['mtp.fc.weight']))
            if os.getenv('GITHUB_ACTIONS') == 'true' or os.getenv('LAI_TEST_MTP_DDP') == '1':
                # The hosted CI runner has Gloo sockets, unlike the restricted Dot.
                # Exercise MTP through the real distributed wrapper on two ranks.
                command('train', 'sft', '--data', 'dialogs', '--init-full', 'cpt',
                        '--output', 'ddp', '--mtp', '--nproc', '2', '--max-steps', '1', *base)
                command('train', 'sft', '--data', 'dialogs', '--init-full', 'cpt',
                        '--output', 'serial', '--mtp', '--max-steps', '1',
                        *base[:-1], '2')
                rank = ckpt('ddp')
                self.assertEqual(rank['signature']['world_size'], 2)
                torch.testing.assert_close(rank['full'], ckpt('serial')['full'],
                                           atol=1e-5, rtol=1e-4)

            # Existing ordinary inference/export initialization must ignore the MTP branch.
            from training import full, lineage
            tok = qwen.load_tokenizer(str(src))
            parent = full.inspect(root/'one', 'eval', str(src), None, tok, lineage.snapshot(src))
            stock = qwen.load_model(str(src), dtype=torch.float32)
            full.initialize(stock, root/'one', parent)
            for key, value in full.weights(stock).items():
                torch.testing.assert_close(value, one['full'][key], atol=0, rtol=0)
