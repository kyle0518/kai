"""Test the real rank launcher, portable checkpoint and full-state optimizer resume."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import textwrap
import unittest

from .process_utils import run_command
from .test_sft import tiny_model

ENTRY = Path(__file__).resolve().parents[1] / 'kai'


@unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers')), 'requires training dependencies')
class FSDP2Tests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory()))

    def command(self, *flags, env=None):
        result = run_command([sys.executable, str(ENTRY), *flags], cwd=self.work, text=True,
            env=env or {**os.environ, 'HF_HUB_OFFLINE': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'},
            capture_output=True, timeout=150)
        self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-8500:])
        return result

    def test_two_rank_time_limit_pauses_collectively_and_resumes(self):
        import torch
        from training import cli

        tiny_model(self.work / 'tiny')
        cli.main(['prepare', 'sft', '--output', str(self.work / 'data')])
        worker = self.work / 'worker.py'
        worker.write_text(textwrap.dedent("""
            import os
            import sys
            from pathlib import Path
            from types import SimpleNamespace
            from torch.distributed.tensor import DTensor
            import training.timebox as budget
            from training import fsdp2, train
            import faulthandler
            faulthandler.dump_traceback_later(120, repeat=False)

            now = [1000.]
            budget.monotonic = lambda: now[0]
            os.environ[budget.ORIGIN] = '1000'

            class Hub:
                def upload_file(self, **kwargs):
                    assert os.environ['RANK'] == '0'
                    self.checkpoint = Path(kwargs['path_or_fileobj'])
                    if os.environ.get('FAIL_UPLOAD') == '1':
                        raise ConnectionError('injected upload failure')
                    self.checkpoint.with_name('unique-upload').open('x').close()
                    return SimpleNamespace(oid='test')

                def get_paths_info(self, repo, paths, **kwargs):
                    return [SimpleNamespace(path=paths[0], size=self.checkpoint.stat().st_size)]

            budget.private_api = lambda repo: Hub()
            update = train.update
            checkpoint = train.checkpoint
            portable_state = fsdp2.portable_state
            redistribute = DTensor.redistribute
            checkpoint_calls = [0]
            gathering = [False]
            redistributions = [0]

            def clocked(*args, **kwargs):
                result = update(*args, **kwargs)
                now[0] += 95
                return result

            def tracked_portable_state(*args, **kwargs):
                gathering[0] = True
                try:
                    return portable_state(*args, **kwargs)
                finally:
                    gathering[0] = False

            def fail_during_redistribute(self, *args, **kwargs):
                result = redistribute(self, *args, **kwargs)
                if (os.environ.get('FAIL_DURING_GATHER') == '1' and os.environ['RANK'] == '1'
                        and gathering[0]):
                    redistributions[0] += 1
                    if redistributions[0] == 1:
                        raise RuntimeError('injected intra-gather failure')
                return result

            def fail_after_checkpoint(path, *args, **kwargs):
                result = checkpoint(path, *args, **kwargs)
                if (os.environ.get('FAIL_SAVE') == '1' and os.environ['RANK'] == '0'
                        and Path(path).name == 'checkpoint.pt'):
                    raise RuntimeError('injected post-gather save failure')
                return result

            def fail_before_checkpoint(path, *args, **kwargs):
                checkpoint_calls[0] += 1
                if os.environ.get('FAIL_BEFORE_SAVE') == '1' and os.environ['RANK'] == '1':
                    raise RuntimeError('injected pre-gather save failure')
                return fail_after_checkpoint(path, *args, **kwargs)

            fsdp2.portable_state = tracked_portable_state
            DTensor.redistribute = fail_during_redistribute
            train.update = clocked
            train.checkpoint = fail_before_checkpoint
            args = sys.argv[1:]
            out = Path(args[args.index('--output') + 1])
            rank = os.environ['RANK']
            try:
                train.main(args, stage='sft')
            except BaseException as error:
                out.mkdir(parents=True, exist_ok=True)
                (out / f'rank-{rank}-error').write_text(
                    f'{type(error).__name__}: {error}', encoding='utf-8')
                (out / f'rank-{rank}-checkpoint-calls').write_text(
                    str(checkpoint_calls[0]), encoding='utf-8')
                raise
            else:
                (out / f'rank-{rank}-returned').write_text('', encoding='utf-8')
                (out / f'rank-{rank}-checkpoint-calls').write_text(
                    str(checkpoint_calls[0]), encoding='utf-8')
        """), encoding='utf-8')
        # oneDNN's CPU convolution backward is not bitwise reproducible across a
        # fresh process and a resumed process when causal_conv1d is unavailable.
        # Keep the exact-resume assertions on the deterministic CPU path.
        (self.work / 'sitecustomize.py').write_text(
            'import torch\ntorch.backends.mkldnn.enabled = False\n', encoding='utf-8')
        env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
               'PYTHONPATH': str(self.work) + os.pathsep + str(Path(__file__).resolve().parents[1])}

        def run(name, *, save_every=50, fail_upload=False, fail_save=False,
                fail_before_save=False, fail_during_gather=False):
            try:
                return run_command([
                    sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
                    str(worker), '--fsdp2', '--device', 'cpu', '--model', 'tiny', '--data', 'data',
                    '--output', name, '--time-limit', '100', '--upload-buffer', '10',
                    '--hf-repo', 'org/private', '--gradient-accumulation', '1', '--max-steps', '2',
                    '--save-every', str(save_every), '--eval-every', '0', '--validation-windows', '1',
                    '--no-data-cache', '--no-wandb',
                ], cwd=self.work, env={**env, 'FAIL_UPLOAD': '1' if fail_upload else '0',
                                      'FAIL_SAVE': '1' if fail_save else '0',
                                      'FAIL_BEFORE_SAVE': '1' if fail_before_save else '0',
                                      'FAIL_DURING_GATHER': '1' if fail_during_gather else '0'},
                    capture_output=True, text=True, timeout=180)
            except subprocess.TimeoutExpired as error:
                self.fail(f'{name} timed out\nSTDOUT:\n{error.output}\nSTDERR:\n{error.stderr}')

        paused = run('paused', save_every=1)
        self.assertEqual(paused.returncode, 0, (paused.stdout + paused.stderr)[-8500:])
        for rank in range(2):
            self.assertTrue((self.work / f'paused/rank-{rank}-returned').is_file())
            # --save-every 1 durably saved step 1 before the due pause. The pause
            # must publish that checkpoint without gathering/writing it a second time.
            self.assertEqual((self.work / f'paused/rank-{rank}-checkpoint-calls').read_text(), '1')
        self.assertTrue((self.work / 'paused/unique-upload').is_file())
        self.assertFalse((self.work / 'paused/summary.json').exists())
        receipt = json.loads((self.work / 'paused/pause.json').read_text())
        self.assertEqual((receipt['status'], receipt['step'], receipt['stage']), ('paused_uploaded', 1, 'sft'))
        self.assertEqual(receipt['remote']['path'], 'kai-checkpoints/sft/latest/sft-checkpoint.pt')
        state = torch.load(self.work / 'paused/checkpoint.pt', weights_only=True, map_location='cpu')
        self.assertEqual((state['step'], state['extra']['phase']), (1, 'train'))

        base = ['train', 'sft', '--device', 'cpu', '--nproc', '2', '--fsdp2', '--model', 'tiny',
                '--data', 'data', '--gradient-accumulation', '1', '--eval-every', '0',
                '--validation-windows', '1', '--no-data-cache', '--no-hf-upload', '--no-wandb']
        self.command(*base, '--output', 'clean', '--max-steps', '2', env=env)
        self.command(*base, '--output', 'resumed', '--resume', 'paused/checkpoint.pt', '--max-steps', '2', env=env)
        clean = torch.load(self.work / 'clean/checkpoint.pt', weights_only=True, map_location='cpu')
        resumed = torch.load(self.work / 'resumed/checkpoint.pt', weights_only=True, map_location='cpu')
        self.assertEqual(clean['signature'], state['signature'])
        self.assertEqual(resumed['signature'], clean['signature'])
        self.assertEqual((clean['step'], resumed['step']), (2, 2))
        for key in clean['full']:
            torch.testing.assert_close(resumed['full'][key], clean['full'][key], rtol=0, atol=0)

        failed = run('failed', fail_upload=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn('Checkpoint pause upload failed', failed.stderr)
        self.assertIn('ConnectionError: injected upload failure', failed.stderr)
        for rank in range(2):
            message = (self.work / f'failed/rank-{rank}-error').read_text(encoding='utf-8')
            self.assertIn('Checkpoint pause upload failed', message)
            self.assertIn('ConnectionError: injected upload failure', message)
        self.assertFalse((self.work / 'failed/unique-upload').exists())
        self.assertFalse((self.work / 'failed/summary.json').exists())
        receipt = json.loads((self.work / 'failed/pause.json').read_text())
        self.assertEqual((receipt['status'], receipt['step']), ('upload_unverified', 1))
        state = torch.load(self.work / 'failed/checkpoint.pt', weights_only=True, map_location='cpu')
        self.assertEqual((state['step'], state['extra']['phase']), (1, 'train'))

        failed_save = run('failed-save', fail_save=True)
        self.assertNotEqual(failed_save.returncode, 0)
        self.assertIn('Checkpoint pause failed', failed_save.stderr)
        self.assertIn('rank 0: RuntimeError: injected post-gather save failure', failed_save.stderr)
        for rank in range(2):
            message = (self.work / f'failed-save/rank-{rank}-error').read_text(encoding='utf-8')
            self.assertIn('originating rank 0: RuntimeError: injected post-gather save failure', message)
        self.assertFalse((self.work / 'failed-save/unique-upload').exists())
        self.assertFalse((self.work / 'failed-save/pause.json').exists())
        self.assertFalse((self.work / 'failed-save/summary.json').exists())
        state = torch.load(self.work / 'failed-save/checkpoint.pt', weights_only=True, map_location='cpu')
        self.assertEqual((state['step'], state['extra']['phase']), (1, 'train'))

        failed_before = run('failed-before', fail_before_save=True)
        self.assertNotEqual(failed_before.returncode, 0)
        self.assertIn('injected pre-gather save failure', failed_before.stderr)
        for rank in range(2):
            message = (self.work / f'failed-before/rank-{rank}-error').read_text(encoding='utf-8')
            self.assertIn('originating rank 1: RuntimeError: injected pre-gather save failure', message)
        self.assertFalse((self.work / 'failed-before/unique-upload').exists())
        self.assertFalse((self.work / 'failed-before/pause.json').exists())
        self.assertFalse((self.work / 'failed-before/summary.json').exists())

        failed_during = run('failed-during', fail_during_gather=True)
        self.assertNotEqual(failed_during.returncode, 0)
        self.assertIn('injected intra-gather failure', failed_during.stderr)
        for rank in range(2):
            message = (self.work / f'failed-during/rank-{rank}-error').read_text(encoding='utf-8')
            self.assertIn('originating rank 1: RuntimeError: injected intra-gather failure', message)
            report = json.loads((self.work / f'failed-during/pause-failure-0-1-rank-{rank}.json').read_text())
            self.assertEqual(report['rank'], rank)
        self.assertFalse((self.work / 'failed-during/unique-upload').exists())
        self.assertFalse((self.work / 'failed-during/pause.json').exists())
        self.assertFalse((self.work / 'failed-during/summary.json').exists())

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
                '--nproc','2','--fsdp2','--optimizer',optimizer,'--loop','--max-length','32',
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
        flags = ['train','cpt','--loop','--device','cpu','--parallelism','fsdp2',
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
