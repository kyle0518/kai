"""Hardware boundary tests. CPU/BF16 is NOT a TPU or a TPU performance benchmark."""
import io
import json
import os
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import kaggle_cli, kaggle_job, prepare_sft, prepare_stage


class BuildTPUTests(unittest.TestCase):
    def test_build_all_four_stages_dense_and_loop(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        root = Path(self.enterContext(TemporaryDirectory()))
        for arch in ('dense', 'loop'):
            prev = None
            for stage in ('cpt', 'sft', 'rl', 'qat'):
                out = root / f'{arch}-{stage}'
                args = ['build', '--kernel', f'owner/kai-{arch}-{stage}', '--device', 'tpu',
                        '--stage', stage, '--output', str(out), '--mode', 'train',
                        '--from-dataset', f'owner/data-{stage}']
                args.extend(['--from-kernel', prev] if prev else ['--architecture', arch, '--model', kaggle_job.MODEL_ID])
                cfg = kaggle_cli.main(args)
                plan = json.loads((out / 'kai-plan.json').read_text())
                self.assertEqual((cfg['enable_gpu'], cfg['enable_tpu']), ('false', 'true'))
                self.assertEqual(plan['job']['method'], 'full')
                self.assertEqual(plan['job']['architecture'], None if prev else arch)
                self.assertEqual(plan['job']['from_kernel'], prev)
                self.assertEqual(kaggle_job.normalize_settings(plan['job']), plan['job'])
                prev = cfg['id']

    def test_download_free_probe_and_rejection_of_other_devices(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        root = Path(self.enterContext(TemporaryDirectory()))
        out = root/'notebook'
        kaggle_cli.main(['build', '--kernel', 'owner/kai-tpu-probe', '--device', 'tpu', '--mode', 'probe',
                         '--architecture', 'loop', '--offline', '--no-install', '--output', str(out)])
        cfg = json.loads((out/'kai-plan.json').read_text())['job']
        self.assertEqual(kaggle_job.normalize_settings(cfg), cfg)
        self.assertEqual(cfg['architecture_layers'], [0,1])
        self.assertIn('training/tpu_probe.py', json.loads((out/'kai-plan.json').read_text())['code_files'])
        for override in ({'device':'cuda'}, {'architecture_layers':[0]}, {'method':'rslora'}, {'max_steps': 2}):
            with self.assertRaises(ValueError): kaggle_job.normalize_settings({**cfg, **override})
        cfg['output'] = str(root/'working/probe')
        (root/'working').mkdir()
        seen = []
        def execute(argv, env):
            self.assertIn('training.tpu_probe', argv)
            self.assertEqual(env['HF_HUB_OFFLINE'], '1')
            seen.append(argv)
            Path(argv[-1]).write_text(json.dumps(dict(synthetic=True, update_steps=1, device='cpu',
                                                       architecture='loop', grad_norm=1, checkpoint_bytes=2)))
        with patch.object(kaggle_job, 'preflight'), patch.object(kaggle_job, 'execute', side_effect=execute):
            with self.assertRaisesRegex(RuntimeError, 'native TPU'):
                kaggle_job.run(cfg, root)
        self.assertEqual(len(seen), 1)
        self.assertEqual(json.loads((Path(cfg['output'])/'job.json').read_text())['status'], 'failed')


@unittest.skipUnless(all(find_spec(x) for x in ('torch', 'transformers', 'peft')), 'install training dependencies')
class HostUpdateTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE='1'))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        if os.environ.get('KAI_TEST_REAL_TPU') != '1':
            # Only substitute hardware selection. The same full FP32 master/replica,
            # checkpoint, optimizer, quantization and rollout code all still run.
            choice = (torch.device('cpu'), torch.bfloat16, {'name': 'CPU BF16 test double'})
            self.enterContext(patch('training.train.configure_device', return_value=choice))
            self.enterContext(patch('training.sft.configure_device', return_value=choice))
        self.snap = self.root / 'model'

    def train(self, stage, name, *extra):
        from . import train
        folder = self.root / ('cpt' if stage == 'cpt' else 'sft')
        return train.main(['--device', 'tpu', '--method', 'full', '--model', str(self.snap),
                           '--stage', stage, '--train', str(folder/'train.jsonl'),
                           '--validation', str(folder/'validation.jsonl'), '--output', str(self.root/name),
                           '--batch-size', '1', '--gradient-accumulation', '1', '--max-length', '512',
                           '--max-steps', '1', *extra])

    def test_synthetic_two_attention_probe(self):
        from . import train, tpu_probe
        device, dtype, hw = train.configure_device('tpu')
        for arch in ('dense', 'loop'):
            result = tpu_probe.probe(self.root/f'{arch}.json', arch, device, dtype, dict(hw))
            self.assertEqual(result['update_steps'], 1)
            self.assertEqual(result['layers'], ['linear_attention', 'full_attention'])
            self.assertGreaterEqual(len(result['verified_changed_weights']), 4)
            self.assertGreater(result['checkpoint_bytes'], 0)
            self.assertGreater(result['grad_norm'], 0)

    def test_real_gradients_resume_and_cross_stage_transfer(self):
        import torch
        from . import full, qwen, rl
        from .test_kaggle_chain import two_answer_snapshot
        two_answer_snapshot(self.snap)
        prepare_stage.prepare('cpt', self.root / 'cpt')
        prepare_sft.main(['--output', str(self.root/'sft')])
        prepare_stage.prepare('rl', self.root/'rl')
        loop = ['--architecture', 'loop', '--architecture-layers', '0,1']
        self.train('cpt', 'c1', *loop)
        checkpoint = lambda folder: torch.load(self.root/folder/'checkpoint.pt', map_location='cpu', weights_only=True)
        one = checkpoint('c1')
        self.assertEqual(one['signature']['placement'], 'bf16-replica-fp32-host-v1')
        hw = json.loads((self.root/'c1/run.json').read_text())['hardware']
        self.assertEqual(hw['total_parameters'], hw['trainable_parameters'])
        self.assertEqual(hw['optimizer_device'], 'cpu')
        self.assertEqual(set(one['full']), set(dict(qwen.load_model(str(self.snap), dtype=torch.float32).named_parameters())))
        self.assertTrue(all(x.dtype == torch.float32 for x in one['full'].values()))
        self.assertEqual(len(one['optimizer']['state']), len(one['full']))
        self.train('cpt', 'resumed', *loop, '--resume', str(self.root/'c1/checkpoint.pt'), '--max-steps', '2')
        self.train('cpt', 'two', *loop, '--max-steps', '2')
        torch.testing.assert_close(checkpoint('two')['full'], checkpoint('resumed')['full'], rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(v,checkpoint('two')['full'][k]) for k,v in one['full'].items()))
        # The loop schedule and full FP32 weights must survive the whole Kaggle stage order.
        self.train('sft','s1','--init-full',str(self.root/'c1'))
        summary = rl.main(['--device','tpu','--model',str(self.snap),'--data',str(self.root/'rl'),
                           '--init-full',str(self.root/'s1'),'--group-size','64','--max-new-tokens','6',
                           '--max-steps','1','--output',str(self.root/'r1')])
        self.assertGreater(summary['policy_tokens_this_run'], 0)
        self.train('qat', 'q1', '--init-full', str(self.root/'r1'))
        quant = checkpoint('q1')
        self.assertEqual(quant['signature']['parent']['stage'], 'rl')
        self.assertEqual(quant['signature']['architecture']['architecture'], 'loop')
        self.assertIn('layers.0.mlp.down_proj', quant['signature']['quantization']['projections'])
        self.assertFalse(torch.equal(quant['full']['model.layers.0.mlp.down_proj.weight'],
                                     checkpoint('r1')['full']['model.layers.0.mlp.down_proj.weight']))
        # CPU consumers must not need torch_tpu to load a TPU-produced checkpoint.
        model = qwen.load_model(str(self.snap),dtype=torch.float32)
        from .architecture import apply_architecture
        apply_architecture(model,'loop',[0,1])
        # inspect() is the real CPU export/eval handoff.
        from . import lineage
        parent=full.inspect(self.root/'q1','eval',str(self.snap),None,qwen.load_tokenizer(str(self.snap)),lineage.snapshot(str(self.snap)))
        full.initialize(model,self.root/'q1',parent)
        for k,p in model.named_parameters(): torch.testing.assert_close(p,quant['full'][k],rtol=0,atol=0)

    def test_bucketed_decode_matches_unpadded_greedy(self):
        import torch
        from . import qwen, rl, train
        from .test_kaggle_chain import two_answer_snapshot
        two_answer_snapshot(self.snap)
        tokenizer = qwen.load_tokenizer(str(self.snap))
        device, dtype, _ = train.configure_device('tpu')
        model = qwen.load_model(str(self.snap), dtype=dtype).to(device)
        model._kai_no_cache = True
        for length in (3, 64, 65):
            prompt = [tokenizer.pad_token_id + 4] * length
            stock = rl.rollout(model, tokenizer, prompt, device, 3, sample=False)
            self.assertEqual(rl.bucketed_rollout(model, tokenizer, prompt, device, 3, sample=False), stock)

    def test_qat_publishes_exact_grid_and_fails_if_one_chip_is_too_small(self):
        import torch
        from . import tpu_full, qat, full
        from .test_sft import tiny_model
        from . import qwen
        tiny_model(self.snap)
        m = qwen.load_model(str(self.snap), dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, 'exceed'):
            tpu_full.place(m, torch.device('cpu'), {'total_bytes': 1})
        tpu_full.place(m, torch.device('cpu'), {})
        m._kai_full = True
        qat.enable_full(m)
        key = 'model.layers.0.mlp.down_proj.weight'
        master = full.weights(m)[key]; replica = dict(m.named_parameters())[key]
        self.assertEqual(master.dtype, torch.float32)
        self.assertTrue(torch.equal(replica, qat.q4_0(master).bfloat16()))
        self.assertFalse(torch.equal(replica, master.bfloat16()))
        self.assertIs(m.lm_head.weight, m.model.embed_tokens.weight)


if __name__ == '__main__':
    unittest.main()

