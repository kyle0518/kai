"""Periodic validation metrics and best-checkpoint selection on real tiny models."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import argparse
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import cli, prepare_stage, sft, timebox, train
from .test_sft import tiny_model


class AutoValidationPlanningTests(unittest.TestCase):
    def test_eval_every_parser_accepts_auto_and_non_negative_integers(self):
        self.assertEqual(train.parse_eval_every('auto'), 'auto')
        self.assertEqual(train.parse_eval_every('0'), 0)
        self.assertEqual(train.parse_eval_every('17'), 17)
        for value in ('-1', '1.5', 'often'):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                train.parse_eval_every(value)

    def test_validation_window_cap_must_be_positive(self):
        from contextlib import redirect_stderr
        import io

        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as raised:
            sft.main(['--model', 'tiny', '--device', 'cpu', '--validation-windows', '0', '--dry-run'])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn('--validation-windows must be positive', stderr.getvalue())

    def test_calibration_aggregates_three_updates_stably(self):
        self.assertEqual(train.calibration_seconds([1., 100., 2.]), 2.)
        self.assertEqual(train.calibration_seconds([1., 100., 2.], method='ema'), 26.25)
        self.assertEqual(train.calibration_seconds([]), 0.)
        with self.assertRaises(ValueError):
            train.calibration_seconds([1.], method='unknown')

    def test_auto_interval_budgets_validation_at_five_percent(self):
        self.assertEqual(train.automatic_validation_interval(10., 1.), 200)
        self.assertEqual(train.automatic_validation_interval(1., 1.), 20)
        self.assertEqual(train.automatic_validation_interval(.1, 1.), 2)
        self.assertEqual(train.automatic_validation_interval(0., 1.), 1)
        self.assertEqual(train.automatic_validation_interval(1., 0.), 50)
        self.assertEqual(train.automatic_validation_interval(float('inf'), 1.), 50)


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers')), 'install training dependencies')
class ValidationAccumulationTests(unittest.TestCase):
    def test_validation_accumulates_on_device_and_reads_once(self):
        import torch
        from training import train

        examples = [train.Example([1], [index]) for index in range(5)]
        values = [torch.tensor(value, dtype=torch.float32)
                  for value in (1.25, 2.5, 3.75, 4.0, 5.5)]
        expected = sum(value.item() for value in values) / len(examples)
        item_calls = []
        original_item = torch.Tensor.item

        def counted_item(tensor):
            item_calls.append(tensor)
            return original_item(tensor)

        with (patch.object(train, 'loss_sum', side_effect=values),
              patch.object(torch.Tensor, 'item', counted_item)):
            score = train.validate(torch.nn.Identity(), examples, 1, 0, torch.device('cpu'))
        self.assertEqual(score, expected)
        self.assertEqual(len(item_calls), 1)

    def test_validation_still_rejects_non_finite_accumulated_loss(self):
        import torch
        from training import train

        examples = [train.Example([1], [index]) for index in range(3)]
        for value in (float('nan'), float('inf'), float('-inf')):
            with self.subTest(value=value), patch.object(
                    train, 'loss_sum', return_value=torch.tensor(value)):
                with self.assertRaisesRegex(FloatingPointError, 'Non-finite validation loss'):
                    train.validate(torch.nn.Identity(), examples, 2, 0, torch.device('cpu'))

    def test_validation_keeps_scalar_fallback_for_other_accelerators(self):
        from types import SimpleNamespace
        import torch
        from training import train

        examples = [train.Example([1], [index]) for index in range(3)]
        values = [torch.tensor(value) for value in (1., 2., 3.)]
        with patch.object(train, 'loss_sum', side_effect=values):
            score = train.validate(torch.nn.Identity(), examples, 1, 0,
                                   SimpleNamespace(type='tpu'))
        self.assertEqual(score, 2.)


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers')), 'install training dependencies')
class PeriodicValidationTests(unittest.TestCase):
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

    def train(self, name, *extra, max_steps=3):
        return sft.main([
            '--model', str(self.model), '--device', 'cpu', '--stage', 'cpt',
            '--data', str(self.root / 'cpt'), '--max-steps', str(max_steps),
            '--batch-size', '1', '--gradient-accumulation', '1',
            '--no-data-cache', '--no-hf-upload', '--no-wandb',
            '--output', str(self.root / name), *extra,
        ])

    def metrics(self, name):
        return [json.loads(line) for line in (self.root / name / 'metrics.jsonl').read_text().splitlines()]

    def test_periodic_validation_logs_metrics_and_keeps_best_checkpoint(self):
        import torch

        scores = iter([3.0, 2.0, 2.5, 2.8])
        with patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)) as validated:
            summary = self.train('run', '--eval-every', '1', '--save-best')
        self.assertEqual(validated.call_count, 4)

        periodic = [row for row in self.metrics('run') if row.get('validation_kind') == 'periodic']
        self.assertEqual([row['step'] for row in periodic], [1, 2])
        self.assertEqual([row['validation_loss'] for row in periodic], [2.0, 2.5])
        self.assertTrue(all(row['validation_seconds'] >= 0 for row in periodic))
        self.assertTrue(all(row['validation_tokens'] > 0 for row in periodic))
        self.assertTrue(all(row['wall_seconds'] >= row['seconds'] for row in periodic))
        self.assertTrue(all(row['validation_overhead_seconds'] == row['validation_seconds'] for row in periodic))
        self.assertIn('checkpoint_seconds', periodic[0])

        best_path = self.root / 'run/checkpoint.best.pt'
        best = torch.load(best_path, weights_only=True, map_location='cpu')
        self.assertEqual(best['step'], 1)
        self.assertEqual(best['extra']['phase'], 'train')
        self.assertEqual(best['extra']['best_validation_loss'], 2.0)
        self.assertEqual(best['extra']['best_step'], 1)
        self.assertFalse((self.root / 'run/checkpoint.best.prev.pt').exists())
        self.assertEqual(summary['best_validation_loss'], 2.0)
        self.assertEqual(summary['best_step'], 1)
        self.assertEqual(summary['best_checkpoint'], 'checkpoint.best.pt')
        self.assertGreater(summary['validation_seconds_total'], 0)
        self.assertGreater(summary['checkpoint_seconds_total'], 0)
        self.assertGreater(summary['validation_tokens'], 0)
        self.assertGreaterEqual(summary['validation_overhead_fraction'], 0)

        run = json.loads((self.root / 'run/run.json').read_text())
        self.assertEqual((run['eval_every'], run['save_best']), (1, True))

    def test_final_validation_can_replace_the_best_checkpoint(self):
        import torch

        scores = iter([3.0, 2.0, 2.5, 1.5])
        with patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)):
            summary = self.train('run', '--eval-every', '1', '--save-best')
        best = torch.load(self.root / 'run/checkpoint.best.pt', weights_only=True, map_location='cpu')
        self.assertEqual(best['step'], 3)
        self.assertEqual(best['extra']['phase'], 'finalize')
        self.assertEqual(summary['best_validation_loss'], 1.5)
        self.assertEqual(summary['best_step'], 3)

    def test_zero_interval_keeps_only_initial_and_final_validation(self):
        scores = iter([3.0, 2.0])
        with patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)) as validated:
            self.train('run', '--eval-every', '0', max_steps=2)
        self.assertEqual(validated.call_count, 2)
        self.assertFalse(any(row.get('validation_kind') for row in self.metrics('run')))
        self.assertFalse((self.root / 'run/checkpoint.best.pt').exists())

    def test_auto_is_default_and_records_the_measured_interval(self):
        import torch

        scores = iter([3.0, 2.0, 1.5])
        with (patch.object(train, 'automatic_validation_interval', return_value=2) as planner,
              patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)) as validated):
            summary = self.train('auto', '--save-best', '--epochs', '2', max_steps=5)
        self.assertEqual(planner.call_count, 2)  # Initial calibration plus first-periodic recalibration.
        validation_seconds, update_seconds = planner.call_args.args
        self.assertGreaterEqual(validation_seconds, 0)
        self.assertGreater(update_seconds, 0)
        self.assertEqual(validated.call_count, 3)

        rows = self.metrics('auto')
        periodic = [row for row in rows if row.get('validation_kind') == 'periodic']
        self.assertEqual([row['step'] for row in periodic], [4])
        self.assertEqual(rows[2]['eval_every_interval'], 2)
        self.assertEqual(rows[2]['calibration_update_count'], 3)
        self.assertTrue(rows[3]['calibration_recalibrated'])
        self.assertEqual([row['calibration_update_count'] for row in rows], [1, 2, 3, 4, 5])
        self.assertNotIn('calibration_update_seconds', rows[4])
        run = json.loads((self.root / 'auto/run.json').read_text())
        self.assertEqual((run['eval_every'], run['eval_every_interval']), ('auto', 2))
        self.assertEqual(run['calibration']['update_count'], 4)
        self.assertTrue(run['calibration']['resolved'])
        self.assertTrue(run['calibration']['recalibrated'])
        self.assertEqual((summary['eval_every'], summary['eval_every_interval']), ('auto', 2))
        best = torch.load(self.root / 'auto/checkpoint.best.pt', weights_only=True, map_location='cpu')
        self.assertEqual((best['step'], best['extra']['best_validation_loss']), (5, 1.5))

    def test_auto_skips_periodic_validation_when_interval_exceeds_the_run(self):
        scores = iter([3.0, 2.0])
        with (patch.object(train, 'automatic_validation_interval', return_value=100) as planner,
              patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)) as validated):
            summary = self.train('auto', '--eval-every', 'auto', '--save-best', max_steps=3)
        self.assertEqual(planner.call_count, 1)
        self.assertEqual(validated.call_count, 2)
        self.assertFalse(any(row.get('validation_kind') for row in self.metrics('auto')))
        self.assertEqual(summary['eval_every_interval'], 100)
        self.assertEqual((summary['best_step'], summary['best_validation_loss']), (3, 2.0))

    def test_auto_resume_counts_updates_from_the_new_run(self):
        with patch.object(train, 'automatic_validation_interval', return_value=2):
            self.train('source', '--eval-every', 'auto', '--epochs', '2', max_steps=1)
        scores = iter([4.0, 5.0, 6.0])
        with (patch.object(train, 'automatic_validation_interval', return_value=2) as planner,
              patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)) as validated):
            self.train('resumed', '--eval-every', 'auto', '--save-best', '--epochs', '2',
                       '--resume', str(self.root / 'source/checkpoint.pt'), max_steps=6)
        self.assertEqual(planner.call_count, 2)
        self.assertEqual(validated.call_count, 3)
        periodic = [row for row in self.metrics('resumed') if row.get('validation_kind') == 'periodic']
        self.assertEqual([row['step'] for row in periodic], [5])

    def test_auto_waits_for_three_successful_updates(self):
        real_update = train.update
        calls = [0]

        def skip_first(*args, **kwargs):
            calls[0] += 1
            if calls[0] == 1:
                raise train.NonFiniteLoss('bad first attempt')
            return real_update(*args, **kwargs)

        scores = iter([3.0, 2.0, 1.5, 1.2])
        with (patch.object(train, 'update', side_effect=skip_first),
              patch.object(train, 'automatic_validation_interval', return_value=1) as planner,
              patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)) as validated):
            self.train('auto', '--eval-every', 'auto', '--skip-bad-batch', '--epochs', '2', max_steps=4)
        self.assertEqual(planner.call_count, 2)
        self.assertEqual(validated.call_count, 3)
        rows = self.metrics('auto')
        self.assertTrue(rows[0]['skipped'])
        self.assertNotIn('eval_every_interval', rows[0])
        self.assertNotIn('eval_every_interval', rows[1])
        self.assertEqual(rows[3]['eval_every_interval'], 1)
        self.assertEqual(rows[3]['validation_kind'], 'periodic')

    def test_periodic_validation_runs_without_allocated_gradients(self):
        real_validate = train.validate
        gradient_states = []

        def check_gradients(model, *args, **kwargs):
            gradient_states.append(any(parameter.grad is not None for parameter in model.parameters()))
            return real_validate(model, *args, **kwargs)

        with patch.object(train, 'validate', side_effect=check_gradients):
            self.train('run', '--eval-every', '1', max_steps=2)
        self.assertEqual(gradient_states, [False, False, False])

    def test_periodic_validation_failure_keeps_a_due_checkpoint(self):
        import torch

        with patch.object(train, 'validate', side_effect=[3.0, RuntimeError('validation failed')]):
            with self.assertRaisesRegex(RuntimeError, 'validation failed'):
                self.train('failed', '--eval-every', '1', '--save-every', '1', max_steps=2)
        state = torch.load(self.root / 'failed/checkpoint.pt', weights_only=True, map_location='cpu')
        self.assertEqual((state['step'], state['extra']['phase']), (1, 'train'))
        self.assertFalse((self.root / 'failed/summary.json').exists())

    def test_incomplete_periodic_validation_pauses_without_best_checkpoint(self):
        now = [1000.]
        calls = [0]

        def expire_during_validation(*args, **kwargs):
            calls[0] += 1
            if calls[0] == 2:
                now[0] = 1093.
                return None
            return 3.0

        with (patch.object(timebox, 'monotonic', side_effect=lambda: now[0]),
              patch.object(timebox, 'private_api', return_value=object()),
              patch.object(timebox, 'upload', return_value={'revision': 'fake', 'bytes': 1}),
              patch.object(train, 'validate', side_effect=expire_during_validation)):
            cli.main([
                'train', 'cpt', '--model', str(self.model), '--device', 'cpu',
                '--data', str(self.root / 'cpt'), '--max-steps', '2',
                '--batch-size', '1', '--gradient-accumulation', '1',
                '--eval-every', '1', '--save-best', '--no-data-cache', '--no-wandb',
                '--time-limit', '100s', '--upload-buffer', '10s', '--hf-repo', 'org/private',
                '--output', str(self.root / 'paused'),
            ], started=1000.)

        rows = self.metrics('paused')
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['validation_kind'], 'periodic_incomplete')
        self.assertNotIn('validation_loss', rows[0])
        self.assertFalse((self.root / 'paused/checkpoint.best.pt').exists())
        self.assertFalse((self.root / 'paused/summary.json').exists())
        receipt = json.loads((self.root / 'paused/pause.json').read_text())
        self.assertEqual((receipt['status'], receipt['step']), ('paused_uploaded', 1))

    def test_periodic_validation_estimate_defers_without_pausing_solely_for_estimate(self):
        import time

        now = [1000.]

        def set_near_deadline(*args, **kwargs):
            result = real_update(*args, **kwargs)
            now[0] = 1089.5
            return result

        real_update = train.update

        def slow_validation(*args, **kwargs):
            time.sleep(.6)
            return 2.0

        with (patch.object(timebox, 'monotonic', side_effect=lambda: now[0]),
              patch.object(timebox, 'private_api', return_value=object()),
              patch.object(timebox, 'upload', return_value={'revision': 'fake', 'bytes': 1}),
              patch.object(train, 'update', side_effect=set_near_deadline),
              patch.object(train, 'validate', side_effect=slow_validation)):
            summary = cli.main([
                'train', 'cpt', '--model', str(self.model), '--device', 'cpu',
                '--data', str(self.root / 'cpt'), '--max-steps', '2',
                '--batch-size', '1', '--gradient-accumulation', '1',
                '--eval-every', '1', '--save-best', '--save-every', '1',
                '--no-data-cache', '--no-wandb',
                '--time-limit', '100s', '--upload-buffer', '10s', '--hf-repo', 'org/private',
                '--output', str(self.root / 'deferred'),
            ], started=1000.)

        rows = self.metrics('deferred')
        self.assertEqual(rows[0]['validation_kind'], 'periodic_deferred')
        self.assertNotIn('validation_loss', rows[0])
        self.assertFalse((self.root / 'deferred/pause.json').exists())
        self.assertTrue(summary['training_complete'])
        self.assertEqual(summary['validation_deferred_total'], 1)
        self.assertFalse(summary['best_checkpoint_deferred'])

    def test_best_write_estimate_defers_after_completed_validation(self):
        import time

        now = [1000.]
        real_update = train.update
        real_checkpoint = train.checkpoint

        def set_near_deadline(*args, **kwargs):
            result = real_update(*args, **kwargs)
            now[0] = 1089.5
            return result

        def slow_normal_checkpoint(path, *args, **kwargs):
            if Path(path).name == 'checkpoint.pt':
                time.sleep(.6)
            return real_checkpoint(path, *args, **kwargs)

        with (patch.object(timebox, 'monotonic', side_effect=lambda: now[0]),
              patch.object(timebox, 'private_api', return_value=object()),
              patch.object(timebox, 'upload', return_value={'revision': 'fake', 'bytes': 1}),
              patch.object(train, 'update', side_effect=set_near_deadline),
              patch.object(train, 'checkpoint', side_effect=slow_normal_checkpoint),
              patch.object(train, 'validate', return_value=2.0)):
            summary = cli.main([
                'train', 'cpt', '--model', str(self.model), '--device', 'cpu',
                '--data', str(self.root / 'cpt'), '--max-steps', '2',
                '--batch-size', '1', '--gradient-accumulation', '1',
                '--eval-every', '1', '--save-best', '--save-every', '1',
                '--no-data-cache', '--no-wandb',
                '--time-limit', '100s', '--upload-buffer', '10s', '--hf-repo', 'org/private',
                '--output', str(self.root / 'best-deferred'),
            ], started=1000.)

        rows = self.metrics('best-deferred')
        self.assertEqual(rows[0]['validation_kind'], 'periodic')
        self.assertTrue(rows[0]['best_checkpoint_deferred'])
        self.assertFalse((self.root / 'best-deferred/checkpoint.best.pt').exists())
        self.assertTrue(summary['training_complete'])
        self.assertTrue(summary['best_checkpoint_deferred'])

    def test_first_best_write_without_checkpoint_estimate_defers(self):
        with (patch.object(timebox, 'monotonic', return_value=1000.),
               patch.object(timebox, 'private_api', return_value=object()),
               patch.object(timebox, 'upload', return_value={'revision': 'fake', 'bytes': 1}),
               patch.object(train, 'validate', return_value=2.0)):
            summary = cli.main([
                'train', 'cpt', '--model', str(self.model), '--device', 'cpu',
                '--data', str(self.root / 'cpt'), '--max-steps', '2',
                '--batch-size', '1', '--gradient-accumulation', '1',
                '--eval-every', '1', '--save-best', '--save-every', '100',
                '--no-data-cache', '--no-wandb',
                '--time-limit', '100s', '--upload-buffer', '10s', '--hf-repo', 'org/private',
                '--output', str(self.root / 'first-best-deferred'),
            ], started=1000.)

        rows = self.metrics('first-best-deferred')
        self.assertEqual(rows[0]['validation_kind'], 'periodic')
        self.assertTrue(rows[0]['best_checkpoint_deferred'])
        self.assertFalse((self.root / 'first-best-deferred/pause.json').exists())
        self.assertTrue(summary['training_complete'])
        self.assertTrue(summary['best_checkpoint_deferred'])
        self.assertEqual(summary['best_step'], 2)  # Final write uses the measured terminal checkpoint.

    def test_disabled_best_writes_are_not_reported_as_deferred(self):
        import time

        now = [1000.]
        real_update = train.update

        def set_near_deadline(*args, **kwargs):
            result = real_update(*args, **kwargs)
            now[0] = 1089.5
            return result

        def slow_validation(*args, **kwargs):
            time.sleep(.6)
            return 2.0

        with (patch.object(timebox, 'monotonic', side_effect=lambda: now[0]),
               patch.object(timebox, 'private_api', return_value=object()),
               patch.object(timebox, 'upload', return_value={'revision': 'fake', 'bytes': 1}),
               patch.object(train, 'update', side_effect=set_near_deadline),
               patch.object(train, 'validate', side_effect=slow_validation)):
            summary = cli.main([
                'train', 'cpt', '--model', str(self.model), '--device', 'cpu',
                '--data', str(self.root / 'cpt'), '--max-steps', '2',
                '--batch-size', '1', '--gradient-accumulation', '1',
                '--eval-every', '1', '--no-data-cache', '--no-wandb',
                '--time-limit', '100s', '--upload-buffer', '10s', '--hf-repo', 'org/private',
                '--output', str(self.root / 'no-best'),
            ], started=1000.)

        rows = self.metrics('no-best')
        self.assertEqual(rows[0]['validation_kind'], 'periodic_deferred')
        self.assertFalse(rows[0].get('best_checkpoint_deferred', False))
        self.assertFalse(summary['best_checkpoint_deferred'])

    def test_save_best_requires_periodic_validation(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            sft.main([
                '--model', str(self.model), '--device', 'cpu', '--stage', 'cpt',
                '--data', str(self.root / 'cpt'), '--dry-run',
                '--eval-every', '0', '--save-best',
            ])

    def test_resume_starts_a_fresh_best_checkpoint_for_the_new_output(self):
        import torch

        with patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)):
            scores = iter([3.0, 2.0])
            self.train('source', '--eval-every', '1', '--save-best', max_steps=1)
        with patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)):
            scores = iter([4.0, 5.0, 6.0])
            summary = self.train('resumed', '--eval-every', '1', '--save-best',
                                 '--resume', str(self.root / 'source/checkpoint.pt'))
        best = torch.load(self.root / 'resumed/checkpoint.best.pt', weights_only=True, map_location='cpu')
        self.assertEqual((best['step'], best['extra']['best_validation_loss']), (2, 5.0))
        self.assertEqual((summary['best_step'], summary['best_validation_loss']), (2, 5.0))

    def test_periodic_validation_does_not_change_exact_resume(self):
        import torch

        self.train('whole', '--eval-every', '0', '--validation-windows', '1')
        self.train('partial', '--eval-every', '1', '--validation-windows', '1', max_steps=1)
        self.train('resumed', '--eval-every', '1', '--validation-windows', '1',
                   '--resume', str(self.root / 'partial/checkpoint.pt'))
        whole = torch.load(self.root / 'whole/checkpoint.pt', weights_only=True, map_location='cpu')
        resumed = torch.load(self.root / 'resumed/checkpoint.pt', weights_only=True, map_location='cpu')
        torch.testing.assert_close(resumed['full'], whole['full'], rtol=0, atol=0)
        sampling = whole['signature']['data']['validation']['sampling']
        self.assertEqual((sampling['method'], sampling['cap'], sampling['selected_count']),
                         ('stratified', 1, 1))
        self.assertIn('selected_digest', sampling)
        self.assertIn('selected_supervised_tokens', sampling)

    def test_legacy_cpt_resume_uses_prefix_and_compatibility_bridge(self):
        import torch
        from training.data_cache_compat import (
            AUTO_VALIDATION, ESC_OFF, LENGTH_BUCKETS, VALIDATION_SAMPLING,
            _before_source_change, before_engine_split,
        )

        self.train('source', '--eval-every', '0', '--validation-windows', '128',
                   '--loss-backend', 'standard', max_steps=1)
        state = torch.load(self.root / 'source/checkpoint.pt', weights_only=True, map_location='cpu')
        from .resume_helpers import validation_at_buckets

        state['signature'] = validation_at_buckets(state['signature'])
        # Build the legacy fixture in the same order as the strict resume bridges.
        prior = _before_source_change(state['signature'], LENGTH_BUCKETS, anchor='engine/policy.py')
        self.assertIsNotNone(prior)
        state['signature'] = before_engine_split(prior)
        self.assertIsNotNone(state['signature'])
        state['signature']['data']['validation'].pop('sampling')
        state['signature']['source_sha256'].pop('validation_sampling.py')
        state['signature'].pop('linear_ce')
        sources = state['signature']['source_sha256']
        sources.pop('prefetch.py')
        sources.pop('update_stream.py')
        sources.pop('projection.py')
        sources.pop('loss_config.py')
        sources.update({name: ESC_OFF[name][0] for name in sources.keys() & ESC_OFF.keys()})
        sources['train.py'] = AUTO_VALIDATION['train.py'][1]
        state['signature']['source_sha256']['data_cache.py'] = VALIDATION_SAMPLING['data_cache.py'][0]
        state['signature']['source_sha256']['cpt.py'] = VALIDATION_SAMPLING['cpt.py'][0]
        state['signature']['source_sha256']['cpt_tokens.py'] = VALIDATION_SAMPLING['cpt_tokens.py'][0]
        legacy = self.root / 'legacy.pt'
        torch.save(state, legacy)
        self.train('resumed', '--eval-every', '0', '--validation-windows', '128',
                   '--resume', str(legacy), max_steps=2)
        resumed = torch.load(self.root / 'resumed/checkpoint.pt', weights_only=True, map_location='cpu')
        self.assertEqual(resumed['signature']['data']['validation']['sampling']['method'], 'prefix')

    def test_hub_resume_reconstructs_requested_sampling_cap(self):
        from training import hub_resume

        self.train('source', '--eval-every', '0', '--validation-windows', '1', max_steps=1)
        flags = hub_resume._defaults(self.root / 'source/checkpoint.pt', 'cpt', [])
        self.assertIn('--validation-windows', flags)
        self.assertEqual(flags[flags.index('--validation-windows') + 1], '1')


if __name__ == '__main__':
    unittest.main()
