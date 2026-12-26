"""Best-checkpoint integrity, rotation, and weight-only restoration tests."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import prepare_stage, sft, train
from .test_sft import tiny_model


HAS_TRAINING_DEPS = all(find_spec(name) for name in ('torch', 'transformers', 'tokenizers'))


class BestCheckpointCLITests(unittest.TestCase):
    def assert_parser_error(self, extra, message):
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as raised:
            sft.main(['--model', 'tiny', '--device', 'cpu', *extra])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn(message, stderr.getvalue())

    def test_keep_best_previous_requires_save_best(self):
        self.assert_parser_error(['--keep-best-previous', '--dry-run'],
                                 '--keep-best-previous requires --save-best')

    def test_best_loss_ema_requires_save_best_and_valid_alpha(self):
        self.assert_parser_error(['--best-loss-ema', '0.5', '--dry-run'],
                                 '--best-loss-ema requires --save-best')
        self.assert_parser_error(['--best-loss-ema', '1.5', '--save-best', '--dry-run'],
                                 '--best-loss-ema must be in [0, 1]')
        self.assert_parser_error(['--best-loss-ema', '-0.1', '--save-best', '--dry-run'],
                                 '--best-loss-ema must be in [0, 1]')

    def test_best_loss_ema_is_rejected_for_multi_dataset_selection(self):
        with TemporaryDirectory() as temporary:
            config = Path(temporary) / 'validation.yaml'
            config.write_text('datasets:\n  - name: target\n    path: target.jsonl\n    role: target\n',
                              encoding='utf-8')
            self.assert_parser_error(
                ['--save-best', '--best-loss-ema', '0.5', '--validation-config', str(config), '--dry-run'],
                '--best-loss-ema is only supported by legacy validation')

    def test_restore_best_cannot_replace_resume_or_parent_initialization(self):
        self.assert_parser_error(['--restore-best', 'best.pt', '--resume', 'resume.pt', '--dry-run'],
                                 '--restore-best cannot be combined with --resume or --init-full')
        self.assert_parser_error(['--restore-best', 'best.pt', '--init-full', 'parent', '--dry-run'],
                                 '--restore-best cannot be combined with --resume or --init-full')

    def test_restore_best_rejects_dry_run_and_missing_files(self):
        self.assert_parser_error(['--restore-best', 'best.pt', '--dry-run'],
                                 '--restore-best cannot be combined with --dry-run')
        self.assert_parser_error(['--restore-best', 'does-not-exist.pt'],
                                 '--restore-best checkpoint does not exist')


@unittest.skipUnless(HAS_TRAINING_DEPS, 'install training dependencies')
class BestCheckpointFileTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE='1'))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def write_checkpoint(self, path, model, step, *, loss=None, phase='train'):
        import torch

        state = dict(step=step, full={name: value.detach().clone()
                                      for name, value in model.state_dict().items()})
        if loss is not None:
            state['extra'] = dict(best_validation_loss=loss, best_step=step, phase=phase)
        torch.save(state, path)
        if loss is not None:
            self.write_metadata(path, step, loss, phase)
        return state

    def write_metadata(self, path, step, loss, phase):
        metadata = dict(format=train.BEST_CHECKPOINT_FORMAT,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        bytes=path.stat().st_size, step=step, loss=loss, phase=phase)
        train.write_json(train.best_metadata_path(path), metadata)
        return metadata

    def test_sidecar_checksum_and_metadata_are_verified(self):
        import torch

        model = torch.nn.Linear(3, 2)
        path = self.root / 'checkpoint.best.pt'
        self.write_checkpoint(path, model, 4, loss=1.25, phase='train')
        state, digest, size = train.verify_best_checkpoint(path, step=4, loss=1.25, phase='train')
        self.assertEqual(state['step'], 4)
        self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(size, path.stat().st_size)

        metadata_path = train.best_metadata_path(path)
        metadata = json.loads(metadata_path.read_text())
        metadata['sha256'] = '0' * 64
        train.write_json(metadata_path, metadata)
        with self.assertRaisesRegex(ValueError, 'checksum or size mismatch'):
            train.verify_best_checkpoint(path)

    def test_restore_best_loads_weights_without_optimizer_state(self):
        import torch

        source = torch.nn.Linear(3, 2)
        with torch.no_grad():
            source.weight.fill_(2.5)
            source.bias.fill_(-.75)
        path = self.root / 'checkpoint.best.pt'
        state = self.write_checkpoint(path, source, 7)
        self.assertNotIn('optimizer', state)
        self.assertNotIn('scaler', state)
        self.assertNotIn('extra', state)

        target = torch.nn.Linear(3, 2)
        self.assertEqual(train.restore_best(path, target), 7)
        torch.testing.assert_close(target.weight, source.weight)
        torch.testing.assert_close(target.bias, source.bias)

    def test_restore_best_rejects_parameter_mismatch(self):
        import torch

        path = self.root / 'checkpoint.best.pt'
        self.write_checkpoint(path, torch.nn.Linear(3, 2), 1, loss=2., phase='train')
        with self.assertRaisesRegex(ValueError, 'parameters do not match'):
            train.restore_best(path, torch.nn.Linear(4, 2))

    def test_restore_best_falls_back_to_previous_on_checksum_mismatch(self):
        import torch

        current = torch.nn.Linear(3, 2)
        previous = torch.nn.Linear(3, 2)
        with torch.no_grad():
            current.weight.fill_(9.)
            previous.weight.fill_(3.)
        path = self.root / 'checkpoint.best.pt'
        previous_path = train.previous_checkpoint(path)
        self.write_checkpoint(path, current, 2, loss=1., phase='finalize')
        self.write_checkpoint(previous_path, previous, 1, loss=2., phase='train')
        path.write_bytes(path.read_bytes() + b'corrupt')

        target = torch.nn.Linear(3, 2)
        with redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(train.restore_best(path, target), 1)
        torch.testing.assert_close(target.weight, previous.weight)
        self.assertIn('falling back to', stderr.getvalue())

    def test_restore_best_rejects_corruption_without_previous(self):
        import torch

        path = self.root / 'checkpoint.best.pt'
        path.write_bytes(b'not a torch checkpoint')
        with self.assertRaisesRegex(ValueError, 'No readable best checkpoint'):
            train.restore_best(path, torch.nn.Linear(3, 2))

    def test_ple_index_mismatch_fails_before_copy_and_invalid_index_uses_backup(self):
        import torch
        from kai_model import ple, ple_config

        def make_model(index):
            model = torch.nn.Module()
            model.model = torch.nn.Linear(2, 2)
            model.model.kai_ple = ple.Memory(2, index)
            return model

        path = self.root / 'checkpoint.best.pt'
        index = dict(version=ple_config.VERSION, groups=[1], excluded=[0], bigram=[1, 2], trigram=[3])
        other = dict(index, bigram=[1, 4])
        with patch.dict(ple_config.ROWS_BY_VERSION, {ple_config.VERSION: 8}):
            source, target = make_model(index), make_model(other)
            state = dict(step=4, signature=dict(ple=ple_config.metadata(index)), ple_index=index,
                         full={k: v.detach() for k, v in source.named_parameters()})
            torch.save(state, path)
            before = {k: v.detach().clone() for k, v in target.named_parameters()}
            with self.assertRaisesRegex(ValueError, 'PLE index does not match'):
                train.restore_best(path, target)
            torch.testing.assert_close(dict(target.named_parameters()), before, rtol=0, atol=0)
            for bad in (None, other):
                torch.save(dict(state, ple_index=bad), path)
                with self.assertRaisesRegex(ValueError, 'PLE checkpoint index'):
                    train.verify_best_checkpoint(path)
            torch.save(state, train.previous_checkpoint(path))
            same = make_model(index)
            with redirect_stderr(io.StringIO()):
                self.assertEqual(train.restore_best(path, same), 4)
            torch.testing.assert_close(dict(same.named_parameters()), state['full'], rtol=0, atol=0)


@unittest.skipUnless(HAS_TRAINING_DEPS, 'install training dependencies')
class BestCheckpointTrainingTests(unittest.TestCase):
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

    def metadata(self, name):
        return json.loads((self.root / name / 'checkpoint.best.json').read_text())

    def test_default_save_writes_verified_sidecar_without_previous(self):
        scores = iter([3., 2., 2.5, 2.8])
        with patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)):
            summary = self.train('run', '--eval-every', '1', '--save-best')
        path = self.root / 'run/checkpoint.best.pt'
        metadata = self.metadata('run')
        self.assertEqual(metadata['format'], train.BEST_CHECKPOINT_FORMAT)
        self.assertEqual(metadata['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(metadata['bytes'], path.stat().st_size)
        self.assertEqual((metadata['step'], metadata['loss'], metadata['phase']), (1, 2., 'train'))
        self.assertFalse((self.root / 'run/checkpoint.best.prev.pt').exists())
        self.assertFalse((self.root / 'run/checkpoint.best.prev.json').exists())
        self.assertEqual((summary['best_step'], summary['best_validation_loss']), (1, 2.))

    def test_checkpoint_timing_includes_best_verification_and_sidecar(self):
        import time

        real_verify = train.verify_best_checkpoint

        def slow_verify(*args, **kwargs):
            time.sleep(.2)
            return real_verify(*args, **kwargs)

        with (patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)),
              patch.object(train, 'verify_best_checkpoint', side_effect=slow_verify)):
            scores = iter([3., 2., 1.5])
            summary = self.train('run', '--eval-every', '1', '--save-best', max_steps=1)
        self.assertGreaterEqual(summary['checkpoint_seconds_total'], .15)

    def test_keep_best_previous_rotates_checkpoint_and_sidecar(self):
        scores = iter([3., 2., 1.5, 1.4])
        with patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)):
            self.train('run', '--eval-every', '1', '--save-best', '--keep-best-previous')
        current_path = self.root / 'run/checkpoint.best.pt'
        previous_path = self.root / 'run/checkpoint.best.prev.pt'
        current = self.metadata('run')
        previous = json.loads((self.root / 'run/checkpoint.best.prev.json').read_text())
        self.assertEqual((current['step'], current['loss'], current['phase']), (3, 1.4, 'finalize'))
        self.assertEqual((previous['step'], previous['loss'], previous['phase']), (2, 1.5, 'train'))
        self.assertEqual(current['sha256'], hashlib.sha256(current_path.read_bytes()).hexdigest())
        self.assertEqual(previous['sha256'], hashlib.sha256(previous_path.read_bytes()).hexdigest())

    def test_failed_verification_restores_the_previous_best(self):
        scores = iter([3., 2., 1.5])
        real_verify = train.verify_best_checkpoint
        calls = [0]

        def fail_second(*args, **kwargs):
            calls[0] += 1
            if calls[0] == 2:
                raise RuntimeError('injected verification failure')
            return real_verify(*args, **kwargs)

        with (patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)),
              patch.object(train, 'verify_best_checkpoint', side_effect=fail_second),
              self.assertRaisesRegex(RuntimeError, 'injected verification failure')):
            self.train('run', '--eval-every', '1', '--save-best', '--keep-best-previous', max_steps=2)
        path = self.root / 'run/checkpoint.best.pt'
        metadata = self.metadata('run')
        self.assertEqual((metadata['step'], metadata['loss']), (1, 2.))
        self.assertEqual(metadata['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertFalse((self.root / 'run/checkpoint.best.prev.pt').exists())

    def test_failed_pre_rotation_write_preserves_current_and_previous_best(self):
        scores = iter([3., 2., 1.5, 1.4])
        real_checkpoint = train.checkpoint
        calls = [0]

        def fail_third_best(path, *args, **kwargs):
            if Path(path).name == 'checkpoint.best.pt':
                calls[0] += 1
                if calls[0] == 3:
                    # The sidecar has rotated, but checkpoint() has not touched
                    # the still-valid current primary yet.
                    self.assertFalse(train.best_metadata_path(path).exists())
                    self.assertTrue(train.previous_checkpoint(path).exists())
                    raise RuntimeError('injected pre-rotation failure')
            return real_checkpoint(path, *args, **kwargs)

        with (patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)),
              patch.object(train, 'checkpoint', side_effect=fail_third_best),
              self.assertRaisesRegex(RuntimeError, 'injected pre-rotation failure')):
            self.train('run', '--eval-every', '1', '--save-best', '--keep-best-previous', max_steps=3)
        path = self.root / 'run/checkpoint.best.pt'
        previous_path = train.previous_checkpoint(path)
        current = self.metadata('run')
        previous = json.loads(train.best_metadata_path(previous_path).read_text())
        self.assertEqual((current['step'], current['loss']), (2, 1.5))
        self.assertEqual((previous['step'], previous['loss']), (1, 2.))
        self.assertEqual(current['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(previous['sha256'], hashlib.sha256(previous_path.read_bytes()).hexdigest())

    def test_failed_nonrotating_write_restores_the_previous_sidecar(self):
        scores = iter([3., 2., 1.5])
        real_checkpoint = train.checkpoint
        calls = [0]

        def fail_second_best(path, *args, **kwargs):
            if Path(path).name == 'checkpoint.best.pt':
                calls[0] += 1
                if calls[0] == 2:
                    self.assertFalse(train.best_metadata_path(path).exists())
                    raise RuntimeError('injected write failure')
            return real_checkpoint(path, *args, **kwargs)

        with (patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)),
              patch.object(train, 'checkpoint', side_effect=fail_second_best),
              self.assertRaisesRegex(RuntimeError, 'injected write failure')):
            self.train('run', '--eval-every', '1', '--save-best', max_steps=2)
        path = self.root / 'run/checkpoint.best.pt'
        metadata = self.metadata('run')
        self.assertEqual((metadata['step'], metadata['loss']), (1, 2.))
        self.assertEqual(metadata['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_ema_selection_keeps_raw_best_metadata_and_smoothed_score(self):
        import torch

        scores = iter([3., 2., 10., 1.5, 1.4])
        with patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)):
            summary = self.train('run', '--eval-every', '1', '--save-best', '--best-loss-ema', '0.1')
        path = self.root / 'run/checkpoint.best.pt'
        state = torch.load(path, weights_only=True, map_location='cpu')
        self.assertEqual((state['step'], state['extra']['best_validation_loss']), (1, 2.))
        self.assertAlmostEqual(state['extra']['best_score'], 2.)
        self.assertAlmostEqual(self.metadata('run')['score'], 2.)
        self.assertEqual((summary['best_step'], summary['best_validation_loss']), (1, 2.))
        self.assertAlmostEqual(summary['best_score'], 2.)

    def test_restore_best_cli_starts_a_fresh_weight_only_run(self):
        scores = iter([3., 2., 1.5])
        with patch.object(train, 'validate', side_effect=lambda *args, **kwargs: next(scores)):
            self.train('source', '--eval-every', '1', '--save-best', max_steps=2)
        summary = self.train('restored', '--restore-best', str(self.root / 'source/checkpoint.best.pt'),
                             '--eval-every', '0', max_steps=1)
        self.assertEqual(summary['start_step'], 0)
        self.assertEqual(summary['step'], 1)
        run = json.loads((self.root / 'restored/run.json').read_text())
        self.assertEqual(run['restore_best'], str(self.root / 'source/checkpoint.best.pt'))


if __name__ == '__main__':
    unittest.main()
