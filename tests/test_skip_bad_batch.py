"""Regression tests for non-finite batch skipping and progress/checkpoint consistency."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import prepare_sft, qwen, sft
from training import train as trainer

from .test_sft import tiny_model


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers', 'tokenizers')),
                     'install training/requirements-sft.txt plus PyTorch')
class SkipBadBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        env = patch.dict(os.environ, {'HF_HUB_OFFLINE': '1'})
        env.start()
        cls.addClassCleanup(env.stop)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.snapshot = cls.root / 'tiny'
        tiny_model(cls.snapshot)
        cls.tokenizer = qwen.load_tokenizer(str(cls.snapshot))
        cls.data = cls.root / 'data'
        source = cls.root / 'dialogs.json'
        dialogs = [dict(instruction=q, output=a) for q, a in [
            ('你好', '你好！'), ('早安', '早安！'), ('明天見', '再見。'),
            ('今天？', '今天！'), ('晚安！', '晚安。'), ('我想問你', '你好。')]]
        source.write_text(json.dumps(dialogs), encoding='utf-8')
        with redirect_stdout(io.StringIO()):
            prepare_sft.main(['--input', str(source), '--reviewed', '--output', str(cls.data)])
        cls.argv = ['--model', str(cls.snapshot),
                    '--train', str(cls.data / 'train.jsonl'),
                    '--validation', str(cls.data / 'validation.jsonl'),
                    '--device', 'cpu', '--batch-size', '2', '--gradient-accumulation', '2',
                    '--no-hf-upload', '--no-wandb']
        cls.real_update = staticmethod(trainer.update)
        cls.real_checkpoint = staticmethod(trainer.checkpoint)

    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory()))

    def run_train(self, name, *extra, update=None, checkpoint=None):
        output = self.work / name
        argv = self.argv + ['--output', str(output), *extra]
        with patch.object(trainer, 'update', side_effect=update) if update else patch.object(
                trainer, 'update', side_effect=self.real_update):
            with patch.object(trainer, 'checkpoint', side_effect=checkpoint) if checkpoint else patch.object(
                    trainer, 'checkpoint', side_effect=self.real_checkpoint):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    result = sft.main(argv)
        return output, result

    def fail_at(self, failing_calls):
        calls = 0
        def update(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls in failing_calls:
                raise trainer.NonFiniteLoss(f'injected non-finite update {calls}')
            return self.real_update(*args, **kwargs)
        return update

    def read_json(self, folder, name):
        return json.loads((folder / name).read_text(encoding='utf-8'))

    def read_metrics(self, folder):
        return [json.loads(line) for line in (folder / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]

    def assert_checkpoint_matches_summary(self, folder, summary):
        import torch

        state = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True)
        self.assertEqual(state['step'], summary['step'])
        self.assertEqual((state.get('extra') or {})['attempt'], summary['attempt'])
        self.assertEqual(summary['checkpoint_sha256'], prepare_sft.file_hash(folder / 'checkpoint.pt'))

    def test_trailing_skip_saves_matching_checkpoint_and_summary(self):
        folder, summary = self.run_train('trailing', '--epochs', '1', '--save-every', '1',
                                         '--skip-bad-batch', update=self.fail_at({2}))
        self.assertEqual((summary['start_step'], summary['step']), (0, 1))
        self.assertEqual((summary['start_attempt'], summary['attempt']), (0, 2))
        self.assertEqual(summary['skipped_batches_this_run'], 1)
        self.assert_checkpoint_matches_summary(folder, summary)
        rows = self.read_metrics(folder)
        self.assertEqual([(row['step'], row['attempt']) for row in rows], [(1, 1), (1, 2)])
        self.assertTrue(rows[-1]['skipped'])

    def test_all_skipped_attempts_never_publish_completion(self):
        with self.assertRaisesRegex(RuntimeError, 'No successful optimizer updates'):
            self.run_train('all-bad', '--epochs', '1', '--skip-bad-batch', update=self.fail_at({1, 2, 3, 4}))
        folder = self.work / 'all-bad'
        self.assertFalse((folder / 'summary.json').exists())
        self.assertTrue((folder / 'failure.json').is_file())
        import torch
        state = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True)
        self.assertEqual(state['step'], 0)
        self.assertEqual((state.get('extra') or {})['attempt'], 2)

    def test_resume_uses_attempt_cursor_and_successful_step(self):
        first, first_summary = self.run_train('first', '--epochs', '1', '--save-every', '1',
                                              '--skip-bad-batch', update=self.fail_at({2}))
        self.assertEqual((first_summary['step'], first_summary['attempt']), (1, 2))
        resumed, summary = self.run_train('resumed', '--epochs', '2', '--save-every', '1',
                                          '--resume', str(first / 'checkpoint.pt'))
        self.assertEqual((summary['start_step'], summary['start_attempt']), (1, 2))
        self.assertEqual((summary['step'], summary['attempt']), (3, 4))
        self.assertEqual(summary['skipped_batches_this_run'], 0)
        self.assert_checkpoint_matches_summary(resumed, summary)
        first_row = self.read_metrics(resumed)[0]
        self.assertEqual((first_row['step'], first_row['attempt'], first_row['epoch']), (2, 3, 2))

    def test_max_steps_counts_successes_not_skipped_attempts(self):
        folder, summary = self.run_train('cap', '--epochs', '2', '--max-steps', '2', '--save-every', '1',
                                         '--skip-bad-batch', update=self.fail_at({2}))
        self.assertEqual((summary['step'], summary['attempt']), (2, 3))
        self.assertEqual(summary['skipped_batches_this_run'], 1)
        self.assert_checkpoint_matches_summary(folder, summary)

    def test_finalization_rejects_mismatched_checkpoint_payload(self):
        def wrong_step(path, signature, step, *args, **kwargs):
            return self.real_checkpoint(path, signature, step + 1, *args, **kwargs)

        with self.assertRaisesRegex(RuntimeError, 'checkpoint progress mismatch'):
            self.run_train('wrong-checkpoint', '--max-steps', '1', checkpoint=wrong_step)
        self.assertFalse((self.work / 'wrong-checkpoint' / 'summary.json').exists())

    def test_nonfinite_gradient_with_disabled_scaler_uses_controlled_error(self):
        import torch

        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        weight = model.weight

        def finite_loss_with_infinite_gradient(*args, **kwargs):
            weight.register_hook(lambda grad: torch.full_like(grad, float('inf')))
            return weight.sum() * 0 + 1

        with patch.object(trainer, 'loss_sum', side_effect=finite_loss_with_infinite_gradient):
            with self.assertRaises(trainer.NonFiniteLoss):
                trainer.update(model, optimizer, scaler, [trainer.Example([1], [2])],
                               1, 0, torch.device('cpu'))


if __name__ == '__main__':
    unittest.main()
