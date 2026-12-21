"""Offline real Qwen3.5 MTP update, stage transfer, resume and causal-label tests."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from importlib.util import find_spec


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers')), 'install training dependencies')
class MTPTests(unittest.TestCase):
    def test_causality_checkpoint_and_switch(self):
        import json
        import subprocess
        import sys
        import torch
        from unittest.mock import patch
        from safetensors.torch import load_file, save_file
        from training import qwen, train
        from lai_model import mtp
        from tests.test_sft import tiny_model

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
            mtp.enable(initial, str(src), None, 0.3, depth=2)
            initial.eval()
            e1 = train.Example([1, 8], [10, 13, 11, 2])
            e2 = train.Example([1, 8], [10, 20, 11, 2])
            e3 = train.Example([1, 8], [10, 13, 22, 2])
            inputs, labels = train.collate([e1, e2, e3], 0, torch.device('cpu'))
            pos, aux_labels = mtp.positions_and_labels(inputs, labels, 2)
            self.assertEqual(aux_labels[0].tolist(), [[13, 11, 2], [20, 11, 2], [13, 22, 2]])
            self.assertEqual(aux_labels[1].tolist(), [[11, 2], [11, 2], [22, 2]])
            a, (b, c) = initial(**inputs, mtp_positions=pos)
            torch.testing.assert_close(b[0, 0], b[1, 0])
            torch.testing.assert_close(c[0, 0], c[2, 0])
            self.assertFalse(torch.equal(b[0, 1], b[1, 1]))
            self.assertFalse(torch.equal(c[0, 0], c[1, 0]))
            torch.testing.assert_close(a, initial(**inputs).logits, atol=0, rtol=0)
            initial.train()
            expected = train.cross_entropy_sum(a, labels) + .15 * (
                train.cross_entropy_sum(b, aux_labels[0]) + train.cross_entropy_sum(c, aux_labels[1]))
            with patch.object(mtp, 'LOGIT_CHUNK', 2):
                loss, parts = train.loss_sum(initial, [e1, e2, e3], 0, torch.device('cpu'), track_components=True)
                torch.testing.assert_close(loss, expected)
                self.assertFalse(parts.requires_grad)
                torch.testing.assert_close(parts, torch.stack((
                    train.cross_entropy_sum(a, labels),
                    train.cross_entropy_sum(b, aux_labels[0]) + train.cross_entropy_sum(c, aux_labels[1]))))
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
                return r

            command('prepare', 'sft', '--output', 'dialogs')
            command('prepare', 'cpt', '--smoke', '--output', 'books')
            base = ['--model', 'tiny', '--device', 'cpu', '--gradient-accumulation', '1']
            display = command('train', 'cpt', '--data', 'books', '--output', 'cpt', '--mtp', '--max-steps', '1',
                              '--log-format', 'text', *base)
            for field in ('NTP loss', 'MTP loss', 'total loss', 'validation NTP loss'):
                self.assertIn(field, display.stdout)
            structured = command('train', 'sft', '--data', 'dialogs', '--init-full', 'cpt', '--output', 'one',
                                 '--mtp', '--mtp-depth', '2', '--max-steps', '1', '--log-format', 'json', *base)
            command('train', 'sft', '--data', 'dialogs', '--init-full', 'cpt', '--output', 'two',
                    '--mtp', '--mtp-depth', '2', '--max-steps', '2', *base)
            command('train', 'sft', '--data', 'dialogs', '--init-full', 'cpt', '--output', 'resume',
                    '--mtp', '--resume', 'one/checkpoint.pt', '--max-steps', '2', *base)
            command('train', 'sft', '--data', 'dialogs', '--init-full', 'cpt', '--output', 'bad',
                    '--resume', 'one/checkpoint.pt', '--max-steps', '2', *base, success=False)
            command('train', 'sft', '--data', 'dialogs', '--init-full', 'cpt', '--output', 'bad-depth',
                    '--mtp', '--mtp-depth','1','--resume','one/checkpoint.pt','--max-steps','2', *base, success=False)
            command('train', 'sft', '--data', 'dialogs', '--init-full', 'cpt', '--output', 'off',
                    '--max-steps', '1', *base)
            command('train', 'qat', '--data', 'dialogs', '--init-full', 'off', '--output', 'qat',
                    '--mtp', '--max-steps', '1', *base)

            def ckpt(name):
                return torch.load(root/name/'checkpoint.pt', weights_only=True, map_location='cpu')

            def first_loss(name):
                return json.loads((root/name/'metrics.jsonl').read_text().splitlines()[0])

            for name in ('cpt', 'one', 'resume', 'qat'):
                row = first_loss(name)
                self.assertGreater(row['ntp_loss'], 0)
                self.assertGreaterEqual(row['mtp_loss'], 0)
                self.assertAlmostEqual(row['loss'], row['ntp_loss'] + .3 * row['mtp_loss'], places=5)
            self.assertIn(json.dumps(first_loss('one')), structured.stdout)
            self.assertNotIn('ntp_loss', first_loss('off'))
            self.assertNotIn('mtp_loss', first_loss('off'))

            one = ckpt('one')
            self.assertEqual(one['signature']['mtp']['weight'], .3)
            self.assertEqual(one['signature']['mtp']['depth'], 2)
            self.assertEqual(ckpt('resume')['signature']['mtp']['depth'], 2)
            for fresh in ('cpt', 'qat'):
                signature = ckpt(fresh)['signature']['mtp']
                self.assertEqual((signature['min_depth'], signature['depth'], signature['weight']), (1, 2, .3))
                self.assertEqual(signature['sampling'], 'uniform-update-v1')
            command('train', 'cpt', '--data', 'books', '--output', 'sampled',
                    '--mtp', '--epochs', '2', '--max-steps', '4', *base)
            command('train', 'cpt', '--data', 'books', '--output', 'sampled-resumed',
                    '--mtp', '--epochs', '2', '--max-steps', '4', '--resume', 'cpt/checkpoint.pt', *base)
            from lai_model.mtp_config import depth_at
            def depths(name):
                return [json.loads(line)['mtp_depth'] for line in (root/name/'metrics.jsonl').read_text().splitlines()]
            sampled = [depth_at(42, step, 1, 2) for step in range(4)]
            self.assertEqual(depths('sampled'), sampled)
            self.assertEqual(depths('sampled-resumed'), sampled[1:])
            for key in ('full', 'optimizer'):
                torch.testing.assert_close(ckpt('sampled')[key], ckpt('sampled-resumed')[key], atol=0, rtol=0)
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
                        '--output', 'ddp', '--mtp', '--parallelism', 'ddp', '--nproc', '2', '--max-steps', '1', *base)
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


    def test_two_rank_metric_reduction_with_an_empty_tail(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch

        import torch
        from training import distributed, train

        variable = torch.tensor(1., requires_grad=True)
        batch = [object()]
        rank = SimpleNamespace(size=2)
        wrapper = SimpleNamespace(no_sync=nullcontext)
        scaler = SimpleNamespace(scale=lambda loss: loss)

        def fake_loss(*_args, track_components, mtp_depth):
            self.assertTrue(track_components)
            self.assertEqual(mtp_depth, 2)
            return variable * 9, torch.tensor([6., 20.])

        def other_rank(reduced):
            self.assertEqual(reduced.shape, (3,))
            reduced.add_(torch.tensor([3., 2., 20.]) * 2 / 5)

        with (patch.object(train, 'loss_sum', side_effect=fake_loss),
              patch('torch.distributed.all_reduce', side_effect=other_rank) as reduce):
            total, components = distributed.backward(wrapper, [batch, []], object(), rank, 5, scaler,
                                                     0, torch.device('cpu'), track_components=True, mtp_depth=2)
        reduce.assert_called_once()
        torch.testing.assert_close(total, torch.tensor(12. / 5))
        torch.testing.assert_close(components, torch.tensor([8. / 5, 40. / 5]))
        torch.testing.assert_close(variable.grad, torch.tensor(9. * 2 / 5))

    def test_sampling_is_independent_of_rng_and_supports_custom_bounds(self):
        from argparse import ArgumentParser
        from random import Random, getstate
        from types import SimpleNamespace

        from lai_model import mtp_config

        parser = ArgumentParser()
        mtp_config.add_options(parser)
        custom = parser.parse_args(['--mtp', '--mtp-min-depth', '2', '--mtp-max-depth', '3'])
        mtp_config.check_args(parser, custom)
        custom.seed = 81
        start = getstate()
        sampled = [mtp_config.sample_depth(custom, step) for step in range(30)]
        self.assertEqual(set(sampled), {2, 3})
        self.assertEqual(getstate(), start)
        expected = [Random(f'lai-mtp-depth:81:{step}').randint(2, 3) for step in range(30)]
        self.assertEqual(sampled, expected)
        self.assertEqual(mtp_config.from_args(custom)['min_depth'], 2)
        legacy = SimpleNamespace(mtp=True, mtp_depth=2, mtp_min_depth=1, _mtp_depth_defaulted=True,
                                 max_length=4, seed=42)
        mtp_config.inherit_resume_depth(legacy, {'mtp': mtp_config.signature(2, .3)})
        self.assertEqual(mtp_config.sample_depth(legacy, 0), 2)
        self.assertEqual(mtp_config.sample_depth(legacy, 100), 2)

    def test_loss_reporting_preserves_reviewed_resume_fingerprints(self):
        from pathlib import Path
        from lai_model import mtp
        from training import data_cache_compat as compat, distributed, prepare_sft, train

        for name, module in (('train.py', train), ('distributed.py', distributed), ('mtp.py', mtp)):
            pair = (compat.MODEL_FEATURE_DEFAULTS.get(name) or compat.AUTO_LR_WARMUP.get(name)
                    or compat.LR_WARMUP.get(name) or compat.MTP_LOSS_METRICS[name])
            self.assertEqual(prepare_sft.file_hash(Path(module.__file__)), pair[1])
        for distribution in (None, 'ddp', 'fsdp2'):
            for enabled in (False, True):
                used = ['train.py'] + (['mtp.py'] if enabled else []) + (['distributed.py'] if distribution else [])
                current = dict(stage='cpt', distribution=distribution, data={'validation': 'unchanged'},
                               source_sha256={name: compat.MTP_LOSS_METRICS[name][1] for name in used})
                if enabled:
                    current['mtp'] = {'depth': 2, 'weight': .3}
                previous = dict(current, source_sha256={name: compat.MTP_LOSS_METRICS[name][0]
                                                        for name in used})
                self.assertTrue(compat.pre_cpt_tokens_match(previous, current))
                self.assertFalse(compat.pre_cpt_tokens_match(dict(previous, mtp={'depth': 1}), current))
                self.assertFalse(compat.pre_cpt_tokens_match(dict(previous, source_sha256={
                    **previous['source_sha256'], 'train.py': 'unreviewed'}), current))

    def test_dualloop_trains_and_fsdp2_can_resume_recurrent_mtp(self):
        import json
        import subprocess
        import sys

        import torch
        from safetensors.torch import load_file, save_file
        from training import qwen
        from lai_model import mtp
        from .test_sft import tiny_model

        with TemporaryDirectory() as td:
            root = Path(td)
            src = root / 'tiny'
            tiny_model(src, (('linear_attention',) * 3 + ('full_attention',)) * 6)
            config_path = src / 'config.json'
            cfg = json.loads(config_path.read_text())
            cfg['text_config'].update(mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False)
            config_path.write_text(json.dumps(cfg))
            native = mtp.Predictor(qwen.load_model(str(src), dtype=torch.float32).config)
            tensors = {f'mtp.{k}': v.contiguous() for k, v in native.state_dict().items()}
            shard = next(src.glob('*.safetensors'))
            save_file({**load_file(shard), **tensors}, shard, metadata={'format': 'pt'})
            launch = [sys.executable, str(Path(__file__).resolve().parents[1] / 'lai')]

            def command(*args):
                completed = subprocess.run([*launch, *args], cwd=root,
                    env={**os.environ, 'HF_HUB_OFFLINE': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'},
                    text=True, capture_output=True, timeout=135)
                self.assertEqual(completed.returncode, 0, (completed.stdout + completed.stderr)[-7500:])

            command('prepare', 'cpt', '--smoke', '--output', 'books')
            base = ['train','cpt','--model','tiny','--device','cpu','--data','books','--loop',
                    '--max-length','24','--validation-windows','2','--gradient-accumulation','1',
                    '--mtp','--mtp-depth','3','--no-hf-upload','--no-wandb']

            def read(run):
                return torch.load(root / run / 'checkpoint.pt', weights_only=True, map_location='cpu')

            command(*base, '--max-steps','1','--output','loop')
            serial = read('loop')
            self.assertEqual(serial['signature']['mtp']['depth'], 3)
            self.assertEqual(serial['signature']['architecture']['architecture'], 'dualloop')
            self.assertFalse(torch.equal(serial['full']['mtp.fc.weight'], tensors['mtp.fc.weight']))
            # The flags affect different parts of the same real forward/loss.
            command(*base, '--gated-residual', '--ple', '--max-steps','1','--output','all-features')
            combined = read('all-features')
            self.assertEqual(combined['signature']['ple']['groups'], [1, 3, 5])
            self.assertTrue(combined['signature']['architecture']['gated_residual'])
            self.assertEqual(combined['signature']['architecture']['architecture'], 'dualloop')
            self.assertEqual(combined['signature']['mtp']['depth'], 3)
            self.assertTrue(any('lai_ple' in k for k in combined['full']))
            self.assertTrue(any('lai_attn_residual' in k for k in combined['full']))
            self.assertTrue(any('loop_gates' in k for k in combined['full']))
            self.assertFalse(torch.equal(combined['full']['mtp.fc.weight'], tensors['mtp.fc.weight']))
            command('prepare', 'sft', '--output', 'dialogs')
            command('train', 'sft', '--model', 'tiny', '--device', 'cpu', '--data', 'dialogs',
                    '--init-full', 'all-features', '--output', 'all-off',
                    '--gradient-accumulation', '1', '--max-steps', '1')
            off = read('all-off')
            self.assertEqual(off['signature']['architecture']['architecture'], 'dense')
            self.assertNotIn('gated_residual', off['signature']['architecture'])
            self.assertNotIn('mtp', off['signature'])
            self.assertNotIn('ple', off['signature'])
            self.assertFalse(any(any(part in k for part in ('mtp.', 'lai_ple', 'loop_gates', 'lai_attn_residual'))
                                 for k in off['full']))
            expected_off = {k for k in combined['full']
                            if not any(part in k for part in ('mtp.', 'lai_ple', 'loop_gates',
                                                             'lai_attn_residual', 'lai_mlp_residual'))}
            self.assertEqual(set(off['full']), expected_off)
            if os.getenv('GITHUB_ACTIONS') == 'true' or os.getenv('LAI_TEST_MTP_DDP') == '1':
                fsdp = [*base, '--parallelism','fsdp2','--nproc','2','--optimizer','adafactor']
                command(*fsdp, '--max-steps','1','--output','fsdp-one')
                command(*fsdp, '--max-steps','2','--output','fsdp-two')
                command(*fsdp, '--max-steps','2','--output','fsdp-resumed','--resume','fsdp-one/checkpoint.pt')
                self.assertEqual(read('fsdp-two')['signature']['distribution'], 'fsdp2')
                torch.testing.assert_close(read('fsdp-two')['full'], read('fsdp-resumed')['full'], atol=0, rtol=0)
