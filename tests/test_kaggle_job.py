"""Kaggle worker contract and offline one-step execution with a small model."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import kaggle_job as job


class KaggleJobTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for p in ('input', 'working', 'temp'):
            (self.root / p).mkdir()

    def config(self, **settings):
        return job.normalize_settings(settings, self.root)

    def test_check_only_skips_runtime(self):
        cfgpath = self.root / 'job.json'
        cfgpath.write_text('{"device":"tpu"}', encoding='utf-8')
        with patch.object(job, 'run', side_effect=AssertionError), redirect_stdout(io.StringIO()) as out:
            cfg = job.main(['--settings', str(cfgpath), '--validate-only'])
        self.assertEqual(cfg, json.loads(out.getvalue()))
        self.assertEqual(cfg['version'], 1)
        self.assertEqual(cfg['output'], '/kaggle/working/kai-tpu-smoke')
        self.assertEqual((cfg['max_steps'], cfg['max_length'], cfg['gradient_accumulation']), (1, 256, 1))
        self.assertIsNone(cfg['model'])
        self.assertEqual(job.MODEL_ID, 'Qwen/Qwen3.5-2B')
        cfgpath.write_text('{"device":"tpu","device":"cuda"}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            job.read_settings(cfgpath)

    def test_validate_modes_paths_and_types(self):
        data = str(self.root / 'input/kai-reviewed/data')
        cfg = self.config(mode='train', data=data, model=job.MODEL_ID)
        self.assertEqual(cfg['model'], job.MODEL_ID)
        resumed = self.config(mode='train', data=data, resume=str(self.root / 'input/old/checkpoint.pt'))
        self.assertIsNone(resumed['model'])
        self.assertEqual((cfg['max_steps'], cfg['max_length'], cfg['gradient_accumulation']), (None, 512, 16))
        bad = [
            ({'mode': 'train'}, 'prepared data'),
            ({'mode': 'train', 'data': data}, r'--model'),
            ({'device': 'tpu', 'evaluate': True}, 'separately'),
            ({'version': True}, 'version'),
            ({'evaluate': 'true'}, 'boolean'),
            ({'wheelhouse': data, 'install_dependencies': False}, 'requires'),
            ({'max_steps': True}, 'positive integer'),
            ({'seed': -1}, 'nonnegative'),
            ({'learning_rate': float('inf')}, 'finite'),
            ({'method': 'other'}, 'Unknown job settings'),
            ({'steps': 1}, 'Unknown'),
            ({'model': 'invalid-model-path'}, 'Hub model ID'),
            ({'output': data}, 'must be inside'),
            ({'data': str(self.root / 'input/../temp/path')}, 'must be inside'),
            ({'output': str(self.root / 'working')}, 'must be inside'),
        ]
        for input_, error in bad:
            with self.subTest(input_=input_), self.assertRaisesRegex(ValueError, error):
                self.config(**input_)

    def test_architecture_commands_are_canonical_and_tpu_fails_closed(self):
        baseline = self.config()
        self.assertEqual(job.architecture_args(baseline), [])
        loop = self.config(architecture='loop')
        self.assertEqual(loop, self.config(architecture='dualloop'))
        self.assertEqual(self.config(**loop), loop)
        split = self.config(architecture='loop', split_model=True)
        self.assertTrue(split['split_model'])
        self.assertEqual(job.architecture_args(loop),
                         ['--loop'])
        with self.assertRaisesRegex(ValueError, 'architecture must be'):
            self.config(architecture='moe')
        with self.assertRaisesRegex(ValueError, 'requires|require'):
            self.config(device='tpu', architecture='loop')

    def test_runtime_keeps_cuda_and_finds_offline_tpu_wheels(self):
        with patch.object(job, 'execute') as called:
            python = job.python_runtime(self.config(), self.root / 'temp', {})
        self.assertEqual(python, self.root / 'temp/venv/bin/python')
        calls = [cmd.args[0] for cmd in called.call_args_list]
        self.assertIn('--system-site-packages', calls[0])
        self.assertIn('--without-pip', calls[0], 'image pip must be reused, not bootstrapped')
        self.assertNotIn(job.TPU_TORCH, calls[1])
        self.assertEqual(calls[2], [python, '-m', 'training.gpu_kernels'])
        wheelhouse = str(self.root / 'input/wheels')
        with patch.object(job, 'execute') as called:
            job.python_runtime(self.config(wheelhouse=wheelhouse), self.root / 'temp', {})
        self.assertEqual(called.call_args.args[0],
                         [python, '-m', 'training.gpu_kernels', '--wheelhouse', wheelhouse])
        with patch.object(job, 'execute') as called:
            job.python_runtime(self.config(device='tpu', wheelhouse=wheelhouse), self.root / 'temp', {})
        calls = [cmd.args[0] for cmd in called.call_args_list]
        self.assertEqual(len(calls), 3)
        self.assertIn('--without-pip', calls[0])
        self.assertIn(job.TPU_TORCH, calls[1])
        self.assertIn('torch_tpu==0.3.0', calls[2])
        self.assertTrue(all('--no-index' in cmd and wheelhouse in cmd for cmd in calls[1:]))
        with patch.object(job, 'execute', side_effect=AssertionError):
            self.assertEqual(job.python_runtime(self.config(install_dependencies=False), self.root, {}),
                             job.sys.executable)

    def test_invalid_paths_and_failed_run_preserve_state(self):
        (self.root / 'working/link').symlink_to(self.root / 'input', target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'Output must resolve inside'):
            job.check_paths(self.config(output=str(self.root / 'working/link/out')), self.root)
        with self.assertRaisesRegex(FileNotFoundError, 'not mounted'):
            job.check_paths(self.config(model=str(self.root / 'input/model')), self.root)
        cfg = self.config()
        with patch.object(job, 'execute', side_effect=subprocess.CalledProcessError(1, 'prepare')):
            with self.assertRaises(subprocess.CalledProcessError):
                job.run(cfg, self.root)
        out = Path(cfg['output'])
        rec = job.read_settings(out / 'job.json')
        self.assertEqual((rec['phase'], rec['status'], rec['error']), ('prepare', 'failed', 'CalledProcessError'))
        with self.assertRaises(FileExistsError):
            job.run(cfg, self.root)
        self.assertEqual(job.read_settings(out / 'job.json'), rec)

    def test_finalize_only_setting_requires_resume_and_is_forwarded(self):
        data = str(self.root / 'input/kai-reviewed/data')
        with self.assertRaisesRegex(ValueError, 'finalize_only requires resume'):
            self.config(mode='train', data=data, model=job.MODEL_ID, finalize_only=True)
        cfg = self.config(mode='train', data=data, finalize_only=True,
                          resume=str(self.root / 'input/old/checkpoint.pt'))
        with (patch.object(job, 'execute', side_effect=RuntimeError('stop after argv')) as executed,
              self.assertRaisesRegex(RuntimeError, 'stop after argv')):
            job.train_job('python', cfg, Path(data), self.root / 'working/recover', {})
        self.assertIn('--finalize-only', executed.call_args.args[0])

    def test_finalize_only_summary_contract(self):
        import torch
        from training import prepare_sft

        out = self.root / 'artifact'
        out.mkdir()
        checkpoint = out / 'checkpoint.pt'
        full = dict(step=1, start_step=1, attempt=1, supervised_tokens_this_run=0,
                    validation_loss_before=None, validation_loss_after=1.25,
                    finalize_only=True, training_complete=True)
        torch.save(dict(step=1, extra=dict(phase='publish', attempt=1)), checkpoint)
        full['checkpoint_sha256'] = prepare_sft.file_hash(checkpoint)
        self.assertTrue(job.verifiable_summary(full, rl=False, out=out))
        self.assertFalse(job.verifiable_summary(dict(full, finalize_only=False), rl=False, out=out))
        self.assertFalse(job.verifiable_summary(dict(full, validation_loss_after=None), rl=False, out=out))
        self.assertFalse(job.verifiable_summary(dict(full, checkpoint_sha256='0' * 64), rl=False, out=out))
        self.assertFalse(job.verifiable_summary(dict(full, step=0, start_step=0, attempt=0), rl=False, out=out))

        torch.save(dict(step=1, extra=dict(phase='no_updates', attempt=1)), checkpoint)
        full['checkpoint_sha256'] = prepare_sft.file_hash(checkpoint)
        self.assertFalse(job.verifiable_summary(full, rl=False, out=out))

        normal = dict(full, step=2, start_step=1, attempt=2, supervised_tokens_this_run=5,
                      validation_loss_before=1.5, finalize_only=False)
        torch.save(dict(step=2, extra=dict(phase='publish', attempt=2)), checkpoint)
        normal['checkpoint_sha256'] = prepare_sft.file_hash(checkpoint)
        self.assertTrue(job.verifiable_summary(normal, rl=False, out=out))

        rl_out = self.root / 'rl-artifact'
        rl_out.mkdir()
        rl_checkpoint = rl_out / 'checkpoint.pt'
        rl = dict(step=1, start_step=1, attempts=2, policy_tokens_this_run=0,
                  validation_before=None, validation_after=dict(n=1, exact=.5, ended=1.),
                  finalize_only=True, training_complete=True)
        torch.save(dict(step=1, extra=dict(phase='publish', attempts=2)), rl_checkpoint)
        rl['checkpoint_sha256'] = prepare_sft.file_hash(rl_checkpoint)
        self.assertTrue(job.verifiable_summary(rl, rl=True, out=rl_out))
        self.assertFalse(job.verifiable_summary(dict(rl, finalize_only=False), rl=True, out=rl_out))
        self.assertFalse(job.verifiable_summary(
            dict(rl, validation_after=dict(n=1, exact=2., ended=1.)), rl=True, out=rl_out))

    @unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers')),
                         'install SFT requirements to run the offline integration case')
    def test_worker_runs_real_training_and_evaluation_offline(self):
        from .test_sft import tiny_model

        snapshot = self.root / 'input/tiny'
        tiny_model(snapshot, (('linear_attention',) * 3 + ('full_attention',)) * 6)
        for architecture in ('dense', 'dualloop'):
            with self.subTest(architecture=architecture):
                self.check_worker_artifacts(snapshot, architecture)

    def check_worker_artifacts(self, snapshot, architecture):
        cfg = self.config(model=str(snapshot), install_dependencies=False, evaluate=True,
                          max_length=512, architecture=architecture,
                          output=str(self.root / 'working' / architecture))
        commands = []
        execute = job.execute

        def cpu_only(argv, env):
            cmd = list(map(str, argv))
            commands.append(cmd)
            env = {**env, 'OMP_NUM_THREADS': '2', 'HF_HUB_OFFLINE': '1'}
            if '--device' in cmd:
                cmd[cmd.index('--device') + 1] = 'cpu'
            if 'evaluation.sft' in cmd:
                cmd.extend(('--max-new-tokens', '1'))
            execute(cmd, env)

        with patch.object(job, 'preflight') as checked, patch.object(job, 'execute', side_effect=cpu_only):
            record = job.run(cfg, self.root)
        checked.assert_called_once()
        self.assertEqual(record['status'], 'complete')
        self.assertEqual(record['training']['step'], 1)
        self.assertGreater(record['training']['supervised_tokens_this_run'], 0)
        self.assertEqual([c[2] for c in commands],
                         ['training.prepare_sft', 'training.progress', 'evaluation.sft'])
        self.assertEqual([c[3] for c in commands if c[2] == 'training.progress'], ['sft'])
        self.assertFalse(any('--dry-run' in c or '--check' in c for c in commands))
        out = Path(cfg['output'])
        self.assertEqual({p.name for p in out.iterdir()}, {'train', 'eval', 'job.json'})
        self.assertFalse((out / 'train/adapter').exists())
        self.assertEqual(job.read_settings(out / 'train/run.json')['signature']['architecture']['architecture'], architecture)
        self.assertTrue((out / 'train/checkpoint.pt').is_file())
        self.assertTrue((out / 'eval/review.jsonl').is_file())
        if architecture != 'dense':
            self.assertEqual(job.read_settings(out / 'eval/summary.json')['architecture']['architecture'],
                             architecture)
        self.assertEqual(job.read_settings(out / 'job.json'), record)
        self.assertFalse(any((self.root / 'temp').iterdir()))



if __name__ == '__main__':
    unittest.main()
