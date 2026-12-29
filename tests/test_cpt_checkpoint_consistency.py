"""CPU CPT recovery through the real stage entry point, with controlled validation loss."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import prepare_stage, sft, train, wsd
from training.engine import checkpoints
from training.validation.engine import ValidationEngine
from training.validation.executor import ValidationExecutor

HAS_TRAINING_DEPS = all(find_spec(name) for name in ('torch', 'transformers', 'tokenizers', 'yaml'))


class CheckpointCompatibilityTests(unittest.TestCase):
    def test_checkpoint_consistency_bridge_checks_all_reviewed_source_pins(self):
        from hashlib import sha256
        from training.data_cache_compat import (
            CHECKPOINT_CONSISTENCY, before_checkpoint_consistency, pre_cpt_tokens_match)

        root = Path(__file__).resolve().parents[1] / 'training'
        sources = {name: sha256((root / name).read_bytes()).hexdigest()
                   for name in CHECKPOINT_CONSISTENCY}
        current = dict(stage='cpt', data={'train': 'same'}, source_sha256=sources)
        previous = dict(current, source_sha256={name: pair[0]
                                                for name, pair in CHECKPOINT_CONSISTENCY.items()})
        self.assertEqual(before_checkpoint_consistency(current), previous)
        self.assertTrue(pre_cpt_tokens_match(previous, current))
        self.assertFalse(pre_cpt_tokens_match(dict(previous, data={'train': 'changed'}), current))
        for name in sources:
            for altered in ({**sources, name: '0' * 64},
                            {key: value for key, value in sources.items() if key != name}):
                self.assertFalse(pre_cpt_tokens_match(previous, dict(current, source_sha256=altered)))


@unittest.skipUnless(HAS_TRAINING_DEPS, 'install CPU training dependencies')
class CPTCheckpointConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from .test_sft import tiny_model

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        env = patch.dict(os.environ, HF_HUB_OFFLINE='1')
        env.start()
        cls.addClassCleanup(env.stop)
        cls.temp = TemporaryDirectory(prefix='kai-cpt-consistency-')
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.model = cls.root / 'tiny'
        cls.data = cls.root / 'cpt'
        tiny_model(cls.model)
        with redirect_stdout(io.StringIO()):
            prepare_stage.prepare('cpt', cls.data)
        cls.config = cls.root / 'validation.yaml'
        cls.config.write_text(
            f'datasets:\n  - name: target\n    path: {cls.data / "validation.jsonl"}\n'
            '    role: target\n    kind: cpt\nquick:\n  max_rows: 1\n'
            'baseline_full: true\nfinal_full: true\nselection:\n  objective: target\n',
            encoding='utf-8')

    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def run_stage(self, name, *extra, steps=10, save_every=2):
        return sft.main([
            '--stage', 'cpt', '--model', str(self.model), '--data', str(self.data),
            '--device', 'cpu', '--batch-size', '1', '--gradient-accumulation', '1',
            '--epochs', '20', '--max-steps', str(steps), '--save-every', str(save_every),
            '--validation-config', str(self.config), '--save-best', '--wsd',
            '--no-data-cache', '--no-wandb', '--no-hf-upload', '--output', str(self.root / name),
            *extra,
        ])

    def read(self, name, filename='checkpoint.pt'):
        import torch
        return torch.load(self.root / name / filename, map_location='cpu', weights_only=True)

    def validation(self, score):
        real = ValidationExecutor.run_all

        def controlled(executor, *args, **kwargs):
            # Run the real CPU forward, then control the quality ordering to
            # exercise publication without depending on tiny-model convergence.
            rows = real(executor, *args, **kwargs)
            for row in rows.values():
                row.metrics.loss_sum = score(row.step) * row.metrics.valid_tokens
            return rows

        self.enterContext(patch.object(ValidationExecutor, 'run_all', controlled))
        self.enterContext(patch.object(ValidationEngine, 'due',
                                       lambda self, level, **kwargs: level == 'full'))

    def stop_on_update(self, number):
        real = train.update
        calls = 0

        def interrupted(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == number:
                raise RuntimeError('injected crash before next optimizer update')
            return real(*args, **kwargs)

        return patch.object(train, 'update', interrupted)

    def test_scheduled_and_unscheduled_improvements_are_resumeable_and_wsd_extends(self):
        self.validation(lambda step: 8. - min(step, 3) if step <= 3 else 9.)

        with self.stop_on_update(4), self.assertRaisesRegex(RuntimeError, 'injected crash'):
            self.run_stage('interrupted', '--async-checkpoint-mib', '1')
        ordinary = self.read('interrupted')
        best = self.read('interrupted', 'checkpoint.best.pt')
        # Step 3 was not a scheduled save; its Full improvement is durable.
        self.assertEqual((ordinary['step'], best['step']), (3, 3))
        self.assertEqual(ordinary['extra']['validation']['best_step'], 3)
        self.assertEqual(ordinary['extra']['validation']['scheduler']['last_full_step'], 3)
        self.assertEqual(self.read('interrupted', 'checkpoint.prev.pt')['extra']['validation']['best_step'], 2)
        self.assertEqual(self.read('interrupted', 'checkpoint.best.prev.pt')['step'], 2)
        self.assertFalse((self.root / 'interrupted/checkpoint.best.recovery.pt').exists())

        # First extension uses a best created under the original horizon and
        # later non-improving results must preserve those exact weights.
        source = self.root / 'interrupted/checkpoint.pt'
        summary = self.run_stage('extended', '--resume', str(source), steps=12)
        self.assertEqual((summary['start_step'], summary['step'], summary['best_step']), (3, 12, 3))
        inherited = self.read('extended', 'checkpoint.best.pt')
        self.assertEqual(inherited['signature']['lr_schedule']['planned_updates'], 10)
        self.assertEqual(self.read('extended')['signature']['lr_schedule']['planned_updates'], 12)
        for name, value in best['full'].items():
            self.assertTrue(value.equal(inherited['full'][name]))

    def test_crash_before_ordinary_commit_selects_referenced_best_not_newer_primary(self):
        self.validation(lambda step: 20. - step)
        real = train.checkpoint

        def fail_post_validation(path, signature, step, *args, **kwargs):
            if (Path(path).name == 'checkpoint.pt' and step == 3
                    and kwargs['extra']['validation']['best_step'] == 3):
                raise RuntimeError('injected ordinary publication failure')
            return real(path, signature, step, *args, **kwargs)

        with patch.object(train, 'checkpoint', fail_post_validation), \
                self.assertRaisesRegex(RuntimeError, 'injected ordinary publication failure'):
            self.run_stage('uncommitted', save_every=2)
        source = self.root / 'uncommitted'
        self.assertEqual(self.read('uncommitted')['extra']['validation']['best_step'], 2)
        self.assertEqual(self.read('uncommitted', 'checkpoint.best.pt')['step'], 3)
        self.assertEqual(self.read('uncommitted', 'checkpoint.best.prev.pt')['step'], 2)
        self.assertEqual(self.read('uncommitted', 'checkpoint.best.recovery.pt')['step'], 1)
        previous = self.read('uncommitted', 'checkpoint.prev.pt')
        old_best = previous['extra']['validation']
        path, state, _ = checkpoints.resolve_best_for_resume(
            source / 'checkpoint.best.pt', step=old_best['best_step'],
            loss=old_best['best_score'], score=old_best['best_score'],
            signature=previous['signature'])
        self.assertEqual((path.name, state['step']), ('checkpoint.best.recovery.pt', 1))

        summary = self.run_stage('recovered', '--resume', str(source / 'checkpoint.pt'))
        self.assertEqual(summary['start_step'], 2)
        self.assertEqual(summary['best_step'], 10)
        state = self.read('recovered')
        best = self.read('recovered', 'checkpoint.best.pt')
        self.assertEqual(state['extra']['validation']['best_step'], best['step'])

    def test_completed_quick_validation_refreshes_scheduled_async_checkpoint(self):
        self.validation(lambda step: 8. - min(step, 1))
        with patch.object(ValidationEngine, 'due', lambda self, level, **kwargs: level == 'quick'):
            with self.stop_on_update(2), self.assertRaisesRegex(RuntimeError, 'injected crash'):
                self.run_stage('quick', '--async-checkpoint-mib', '1', save_every=1)
        ordinary = self.read('quick')
        validation = ordinary['extra']['validation']
        self.assertEqual(ordinary['step'], 1)
        self.assertIsNone(validation['best_step'])
        self.assertEqual(validation['scheduler']['last_quick_step'], 1)
        self.assertEqual(validation['history'][-1]['step'], 1)
        self.assertEqual(validation['history'][-1]['level'], 'quick')

    def test_resolver_rejects_unreviewed_signature_and_illegal_wsd_replan(self):
        self.validation(lambda step: 8. - min(step, 1))
        with self.stop_on_update(2), self.assertRaisesRegex(RuntimeError, 'injected crash'):
            self.run_stage('signature', save_every=2)
        original = self.read('signature')
        sig = original['signature']
        path = self.root / 'signature/checkpoint.best.pt'
        state = original['extra']['validation']
        expected = dict(step=state['best_step'], loss=state['best_score'], score=state['best_score'])
        with self.assertRaisesRegex(ValueError, 'signature mismatch'):
            checkpoints.resolve_best_for_resume(path, signature=dict(sig, lr=sig['lr'] * 2), **expected)
        invalid = dict(sig, lr_schedule=wsd.plan(12))  # restarts warmup if it differs
        invalid['lr_schedule'] = dict(invalid['lr_schedule'], min_lr_ratio=.5)
        with self.assertRaisesRegex(ValueError, 'signature mismatch'):
            checkpoints.resolve_best_for_resume(path, signature=invalid, **expected)


if __name__ == '__main__':
    unittest.main()
