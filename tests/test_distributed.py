"""Real torchrun with two Gloo ranks, no CUDA, network, or downloaded fixtures."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from tempfile import TemporaryDirectory
import unittest

from .test_sft import tiny_model

ENTRY = Path(__file__).resolve().parents[1] / 'kai'


@unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers')), 'requires training dependencies')
class DDPTests(unittest.TestCase):
    def test_two_ranks_match_global_batch_and_resume_through_empty_tail(self):
        import torch
        root = Path(self.enterContext(TemporaryDirectory()))
        tiny_model(root / 'tiny')
        def command(*args):
            result = subprocess.run([sys.executable, str(ENTRY), *args], cwd=root, text=True,
                env={**os.environ, 'HF_HUB_OFFLINE':'1', 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'},
                capture_output=True, timeout=180)
            self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-5000:])
        rows = [dict(instruction=q, output=a) for q,a in [
            ('你好', '你好！'), ('早安', '早安，祝你有美好的一天！'), ('明天見', '再見。'),
            ('今天？', '今天！'), ('晚安！', '晚安，明天見。'), ('我想問你', '你好。')]]
        (root/'dialogs.json').write_text(json.dumps(rows), encoding='utf-8')
        command('prepare','sft','--input','dialogs.json','--reviewed','--output','split')
        inherited = ['train','sft','--data','split','--device','cpu','--batch-size','1']
        base = [*inherited, '--model','tiny']
        ddp = ['--nproc','2','--gradient-accumulation','2']
        command(*base, *ddp, '--max-steps','1','--output','one')
        first = root / 'one/checkpoint.pt'
        first_bytes = first.read_bytes()
        command(*base, *ddp, '--max-steps','2','--output','one')
        command(*inherited, *ddp, '--max-steps','2','--resume','one/checkpoint.pt','--output','one')
        self.assertEqual(first.read_bytes(), first_bytes)
        both, resumed = 'one/run-0001', 'one/resume-0001'
        command(*base, '--max-steps','2','--gradient-accumulation','4','--output','single')
        def log(name):
            return [json.loads(s) for s in (root/name/'metrics.jsonl').read_text().splitlines()]
        a,b=log(both),log('single')
        self.assertEqual(len(a),2)
        self.assertTrue(all(x > 0 for x in a[0]['supervised_tokens_per_rank']))
        self.assertGreater(a[1]['supervised_tokens_per_rank'][0],0)
        self.assertEqual(a[1]['supervised_tokens_per_rank'][1],0)
        for sharded, serial in zip(a,b,strict=True):
            self.assertEqual(sum(sharded['supervised_tokens_per_rank']),serial['supervised_tokens'])
            self.assertAlmostEqual(sharded['loss'],serial['loss'],places=4)
        def weights(name):
            return torch.load(root/name/'checkpoint.pt',weights_only=True,map_location='cpu')['full']
        reference,continued,single=weights(both),weights(resumed),weights('single')
        for key in reference:
            torch.testing.assert_close(reference[key],continued[key],atol=0,rtol=0)
            torch.testing.assert_close(reference[key],single[key],atol=2e-5,rtol=1e-4)
        self.assertEqual(log(resumed)[0]['step'],2)
        info=json.loads((root/both/'run.json').read_text())
        self.assertEqual((info['hardware']['backend'],info['signature']['world_size']),('gloo',2))

        command('smoke', '--model', 'tiny', '--device', 'cpu', '--nproc', '2', '--output', 'smoke-ddp')
        self.assertTrue(all(n > 0 for n in log('smoke-ddp')[0]['supervised_tokens_per_rank']))

        # Exercise both additional DDP stages via their public entry points.
        command('prepare', 'cpt', '--smoke', '--output', 'books')
        command('train', 'cpt', '--data', 'books', '--model', 'tiny', '--device', 'cpu',
                '--nproc', '2',
                '--gradient-accumulation', '1', '--max-steps', '1', '--output', 'cpt')
        command('train', 'qat', '--data', 'split', '--device', 'cpu',
                '--init-full', both, '--nproc', '2', '--gradient-accumulation', '1',
                '--max-steps', '1', '--output', 'qat')
        for stage in ('cpt', 'qat'):
            checkpoint = torch.load(root/stage/'checkpoint.pt', weights_only=True, map_location='cpu')
            self.assertEqual(checkpoint['signature']['stage'], stage)
            self.assertEqual(checkpoint['signature']['world_size'], 2)
            self.assertTrue(all(n > 0 for n in log(stage)[0]['supervised_tokens_per_rank']))
        self.assertIn('quantization', checkpoint['signature'])

        # Native Muon updates both replicated parameter groups after Gloo synchronization.
        command(*base, *ddp, '--optimizer', 'muon', '--max-steps', '1', '--output', 'muon')
        muon = torch.load(root/'muon/checkpoint.pt', weights_only=True, map_location='cpu')
        self.assertEqual(muon['signature']['world_size'], 2)
        self.assertEqual(muon['signature']['optimizer'], 'torch-muon-adamw-rms-fp32-v1')
        self.assertTrue(all(n > 0 for n in log('muon')[0]['supervised_tokens_per_rank']))

    def test_terminal_validation_crash_resumes_finalize_only_on_all_ranks(self):
        for mode in ('ddp', 'fsdp2'):
            with self.subTest(mode=mode):
                self._check_terminal_validation_crash_recovery(mode)

    def _check_terminal_validation_crash_recovery(self, mode):
        import torch

        root = Path(self.enterContext(TemporaryDirectory()))
        tiny_model(root / 'tiny')
        prepared = subprocess.run([sys.executable, str(ENTRY), 'prepare', 'sft', '--output', 'data'],
                                  cwd=root, text=True, capture_output=True, timeout=60)
        self.assertEqual(prepared.returncode, 0, prepared.stdout + prepared.stderr)
        worker = root / 'worker.py'
        worker.write_text(textwrap.dedent("""
            import os, sys
            from training import train
            real_validate = train.validate
            calls = [0]
            def validate(*args, **kwargs):
                calls[0] += 1
                if os.environ.get('INTERRUPT_FINAL') == '1' and calls[0] == 2:
                    raise RuntimeError('final validation interrupted')
                return real_validate(*args, **kwargs)
            train.validate = validate
            if os.environ.get('NO_UPDATE') == '1':
                def forbidden(*args, **kwargs):
                    raise AssertionError('unexpected optimizer update')
                train.update = forbidden
            train.main(sys.argv[1:], stage='sft')
        """), encoding='utf-8')
        base_env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                    'PYTHONPATH': str(Path(__file__).resolve().parents[1])}
        base_env.pop('INTERRUPT_FINAL', None)
        base_env.pop('NO_UPDATE', None)

        distribution = '--ddp' if mode == 'ddp' else '--fsdp2'
        def run(output, *extra, env):
            return subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                                   '--nproc-per-node=2', str(worker), distribution, '--device', 'cpu',
                                   '--model', 'tiny', '--data', 'data', '--gradient-accumulation', '1',
                                   '--max-steps', '1', '--no-hf-upload', '--no-wandb',
                                   '--output', output, *extra],
                                  cwd=root, env=env, text=True, capture_output=True, timeout=180)

        interrupted = run('interrupted', env={**base_env, 'INTERRUPT_FINAL': '1'})
        self.assertNotEqual(interrupted.returncode, 0)
        self.assertIn('final validation interrupted', interrupted.stdout + interrupted.stderr)
        source_path = root / 'interrupted/checkpoint.pt'
        source_bytes = source_path.read_bytes()
        source = torch.load(source_path, weights_only=True, map_location='cpu')
        self.assertEqual((source['step'], source['extra']['attempt']), (1, 1))
        self.assertEqual(source['extra']['phase'], 'finalize')

        recovered = run('recovered', '--resume', str(source_path), env={**base_env, 'NO_UPDATE': '1'})
        self.assertEqual(recovered.returncode, 0, recovered.stdout + recovered.stderr)
        summary = json.loads((root / 'recovered/summary.json').read_text(encoding='utf-8'))
        self.assertTrue(summary['finalize_only'])
        self.assertEqual((summary['start_step'], summary['step']), (1, 1))
        state = torch.load(root / 'recovered/checkpoint.pt', weights_only=True, map_location='cpu')
        self.assertEqual(state['extra']['phase'], 'publish')
        torch.testing.assert_close(state['full'], source['full'], rtol=0, atol=0)
        self.assertEqual(source_path.read_bytes(), source_bytes)
        rows = [json.loads(line) for line in (root / 'recovered/metrics.jsonl').read_text().splitlines()]
        self.assertTrue(any(row.get('finalize_only') for row in rows))


if __name__ == '__main__':
    unittest.main()
