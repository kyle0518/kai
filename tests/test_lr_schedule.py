"""Exercise LR warmup through the public trainer and checkpoint/resume cycle."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from training import lr_schedule


ENTRY = Path(__file__).resolve().parents[1] / 'lai'


class WarmupTests(unittest.TestCase):
    def test_every_optimizer_group_uses_the_same_update_based_schedule(self):
        mock = SimpleNamespace(param_groups=[{'lr': 1.}, {'lr': 1.}])
        self.assertIsNone(lr_schedule.apply(mock, .12, 0, 0))
        self.assertEqual(mock.param_groups, [{'lr': 1.}, {'lr': 1.}])
        for completed, expected in enumerate((.04, .08, .12, .12)):
            rate = lr_schedule.apply(mock, .12, 3, completed)
            self.assertAlmostEqual(rate, expected)
            self.assertEqual([g['lr'] for g in mock.param_groups], [rate, rate])

    def test_resume_validates_the_schedule_without_resetting_it(self):
        self.assertEqual(lr_schedule.resolve(None, {}), 0)
        self.assertEqual(lr_schedule.resolve(None, {'warmup_steps': 50}), 50)
        self.assertEqual(lr_schedule.resolve(50, {'warmup_steps': 50}), 50)
        with self.assertRaisesRegex(ValueError, 'does not match the checkpoint'):
            lr_schedule.resolve(0, {'warmup_steps': 50})
        with self.assertRaisesRegex(ValueError, 'Invalid learning-rate warmup'):
            lr_schedule.resolve(None, {'warmup_steps': True})

    def test_automatic_warmup_tapers_and_bounds_long_and_smoke_runs(self):
        auto = lr_schedule.automatic_steps
        self.assertEqual([auto(n) for n in (0, 1, 2, 20, 100, 1_000, 5_000, 100_000)],
                         [0, 0, 2, 2, 10, 55, 135, 1_000])
        self.assertEqual([auto(n) for n in (99, 100, 101, 999, 1000, 1001)],
                         [10, 10, 11, 55, 55, 56])
        flags = SimpleNamespace(warmup=True, warmup_steps=None)
        self.assertEqual(lr_schedule.select(flags, 90), (9, 90))
        self.assertEqual(lr_schedule.select(flags, 4_000, {'warmup_steps': 9, 'warmup_plan_updates': 90}),
                         (9, 90))
        with self.assertRaisesRegex(ValueError, 'cannot change an existing run'):
            lr_schedule.select(flags, 4_000, {'warmup_steps': 9})

    def test_old_source_fingerprints_preserve_fixed_and_disabled_schedules(self):
        from training import data_cache_compat as compat, prepare_sft, rl, train

        pairs = compat.AUTO_LR_WARMUP
        for path, module in (('train.py', train), ('rl.py', rl), ('lr_schedule.py', lr_schedule)):
            latest = compat.WSD_LION.get(path, compat.MODEL_FEATURE_DEFAULTS.get(path, pairs[path]))
            self.assertEqual(prepare_sft.file_hash(Path(module.__file__)), latest[1])
        for steps in (0, 5):
            used = {k for k in pairs if steps or k != 'lr_schedule.py'}
            to_resume = dict(stage='rl', data={'train': 'fixture'}, source_sha256={k: pairs[k][1] for k in used})
            if steps:
                to_resume['warmup_steps'] = steps
            before = dict(to_resume, source_sha256={k: pairs[k][0] for k in used})
            self.assertTrue(compat.pre_cpt_tokens_match(before, to_resume))
            self.assertFalse(compat.pre_cpt_tokens_match(before, dict(to_resume, warmup_plan_updates=40)))
            self.assertFalse(compat.pre_cpt_tokens_match(dict(before, data={'train': 'other'}), to_resume))
            self.assertFalse(compat.pre_cpt_tokens_match(before, dict(to_resume, source_sha256={
                **to_resume['source_sha256'], 'rl.py': 'unreviewed'})))

    @unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers')), 'requires training dependencies')
    def test_public_train_warmup_and_mid_warmup_resume(self):
        import torch
        from .test_sft import tiny_model

        root = Path(self.enterContext(TemporaryDirectory()))
        tiny_model(root / 'tiny')
        env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'OMP_NUM_THREADS': '1',
               'MKL_NUM_THREADS': '1', 'LAI_LOG_FORMAT': 'text'}

        def run(*parts, success=True):
            result = subprocess.run([str(ENTRY), *parts], cwd=root, env=env, capture_output=True,
                                    text=True, timeout=120)
            self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
            return result.stdout if success else result.stderr

        run('prepare', 'cpt', '--smoke', '--output', 'data')
        args = ('train', 'cpt', '--model', 'tiny', '--device', 'cpu', '--data', 'data',
                '--max-length', '16', '--gradient-accumulation', '2', '--optimizer', 'adamw',
                '--learning-rate', '.0003', '--no-hf-upload', '--no-wandb', '--no-data-cache')
        out = run(*args, '--max-steps', '4', '--warmup-steps', '3', '--output', 'whole')
        self.assertIn('LR warmup 3 updates', out)
        self.assertIn('LR 0.0001', out)
        run(*args, '--max-steps', '1', '--warmup-steps', '3', '--output', 'partial')
        run(*args, '--max-steps', '4', '--resume', 'partial/checkpoint.pt', '--output', 'continued')
        run(*args, '--max-steps', '1', '--warmup-steps', '0', '--output', 'disabled')
        miss = run(*args, '--max-steps', '3', '--resume', 'partial/checkpoint.pt',
                   '--warmup-steps', '4', '--output', 'conflict', success=False)
        self.assertIn('does not match the checkpoint (3)', miss)
        self.assertNotIn('conflict', [p.name for p in root.iterdir()])
        bad = run(*args, '--warmup-steps', '-1', '--output', 'bad', success=False)
        self.assertIn('nonnegative number of optimizer updates', bad)
        bad_auto = run(*args, '--warmup', '--warmup-steps', '3', '--output', 'bad-auto', success=False)
        self.assertIn('not allowed with argument', bad_auto)
        # The preview derives exactly the same optimizer-update budget as training.
        preview = run(*args, '--dry-run', '--warmup', '--log-format', 'json', '--epochs', '8')
        preview = next(row for line in preview.splitlines() if line.startswith('{')
                       if 'warmup' in (row := json.loads(line)))
        expected = ((preview['train']['used_windows'] + 1) // 2) * 8
        self.assertEqual(preview['warmup']['planned_updates'], expected)
        self.assertEqual(preview['warmup']['steps'], lr_schedule.automatic_steps(expected))
        self.assertGreater(preview['warmup']['steps'], 2)
        out = run(*args, '--max-steps', '4', '--warmup', '--output', 'automatic')
        self.assertIn('Auto LR warmup 2/4 updates (50.0%)', out)
        run(*args, '--max-steps', '2', '--warmup', '--output', 'automatic-paused')
        run(*args, '--max-steps', '4', '--resume', 'automatic-paused/checkpoint.pt',
            '--output', 'automatic-resumed')
        one = run(*args, '--max-steps', '1', '--dry-run', '--warmup')
        self.assertIn('Auto LR warmup 0/1 updates (0.0%)', one)

        def checkpoint(name):
            return torch.load(root/name/'checkpoint.pt', weights_only=True, map_location='cpu')

        def rows(name):
            return [json.loads(line) for line in (root/name/'metrics.jsonl').read_text().splitlines()]

        result, continued = (checkpoint(name) for name in ('whole', 'continued'))
        for name in ('full', 'optimizer'):
            torch.testing.assert_close(result[name], continued[name], atol=0, rtol=0)
        self.assertEqual(result['signature']['warmup_steps'], 3)
        self.assertNotIn('warmup_steps', checkpoint('disabled')['signature'])
        self.assertNotIn('learning_rate', rows('disabled')[0])
        self.assertAlmostEqual(checkpoint('partial')['optimizer']['param_groups'][0]['lr'], .0001)
        self.assertEqual(result['optimizer']['param_groups'][0]['lr'], .0003)
        actual = rows('whole')
        self.assertEqual([row['step'] for row in actual], [1, 2, 3, 4])
        for row, expected in zip(actual, (.0001, .0002, .0003, .0003), strict=True):
            self.assertAlmostEqual(row['learning_rate'], expected)
        self.assertEqual([row['learning_rate'] for row in rows('continued')],
                         [row['learning_rate'] for row in actual[1:]])
        original, resumed = (checkpoint(name) for name in ('automatic', 'automatic-resumed'))
        self.assertEqual(original['signature']['warmup_plan_updates'], 4)
        self.assertEqual(resumed['signature']['warmup_plan_updates'], 2)
        self.assertEqual(original['signature']['warmup_steps'], 2)
        self.assertEqual(resumed['signature']['warmup_steps'], 2)
        for name in ('full', 'optimizer'):
            torch.testing.assert_close(original[name], resumed[name], atol=0, rtol=0)
        self.assertEqual([row['learning_rate'] for row in rows('automatic')],
                         [.00015, .0003, .0003, .0003])
