"""Regression tests for non-finite batch skipping and progress/checkpoint consistency."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import prepare_sft, qwen, sft
from training import train as trainer

from .process_utils import run_command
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
        self.assertEqual(state['extra']['consecutive_bad_batches'], summary['consecutive_bad_batches'])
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
        self.assertTrue(rows[-1]['prepared_indices'])
        self.assertEqual(summary['consecutive_bad_batches'], 1)
        self.assertEqual(summary['stop_reason'], 'epoch_limit')

    def test_all_skipped_attempts_never_publish_completion(self):
        with self.assertRaisesRegex(RuntimeError, 'No successful optimizer updates'):
            self.run_train('all-bad', '--epochs', '1', '--skip-bad-batch',
                           '--max-bad-batch-ratio', '1', update=self.fail_at({1, 2, 3, 4}))
        folder = self.work / 'all-bad'
        self.assertFalse((folder / 'summary.json').exists())
        self.assertTrue((folder / 'failure.json').is_file())
        import torch
        state = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True)
        self.assertEqual(state['step'], 0)
        self.assertEqual((state.get('extra') or {})['attempt'], 2)
        self.assertEqual((state.get('extra') or {})['phase'], 'no_updates')

    def test_resumed_all_skipped_attempts_cannot_auto_finalize(self):
        first, first_summary = self.run_train('successful', '--epochs', '1', '--max-steps', '1')
        self.assertEqual(first_summary['step'], 1)
        with self.assertRaisesRegex(RuntimeError, 'No successful optimizer updates'):
            # Exercise the no-update guard independently of the two early-stop limits.
            self.run_train('none', '--epochs', '2', '--skip-bad-batch',
                           '--max-bad-batch-ratio', '1', '--max-consecutive-bad-batches', '4',
                           '--resume', str(first / 'checkpoint.pt'), update=self.fail_at({1, 2, 3, 4}))
        folder = self.work / 'none'
        self.assertFalse((folder / 'summary.json').exists())
        import torch
        state = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True)
        self.assertEqual((state['step'], state['extra']['attempt']), (1, 4))
        self.assertEqual(state['extra']['phase'], 'no_updates')
        with self.assertRaisesRegex(ValueError, 'no successful optimizer updates'):
            self.run_train('auto', '--epochs', '2', '--resume', str(folder / 'checkpoint.pt'))
        self.assertFalse((self.work / 'auto' / 'summary.json').exists())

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

    def test_fail_fast_preserves_latest_weights_and_does_not_consume_attempt(self):
        import torch

        reference, _ = self.run_train('reference', '--max-steps', '1')
        with self.assertRaisesRegex(trainer.NonFiniteLoss, 'fail_fast'):
            self.run_train('fail-fast', '--epochs', '2', update=self.fail_at({2}))
        folder = self.work / 'fail-fast'
        failure = self.read_json(folder, 'failure.json')
        self.assertEqual((failure['attempt'], failure['checkpoint_attempt'], failure['step']), (2, 1, 1))
        self.assertEqual(failure['stop_reason'], 'fail_fast')
        self.assertFalse((folder / 'summary.json').exists())
        actual = torch.load(folder/'checkpoint.pt', map_location='cpu', weights_only=True)
        prior = torch.load(reference/'checkpoint.pt', map_location='cpu', weights_only=True)
        self.assertEqual((actual['step'], actual['extra']['attempt']), (1, 1))
        for name in actual['full']:
            torch.testing.assert_close(actual['full'][name], prior['full'][name], atol=0, rtol=0)

    def test_default_ratio_guard_refuses_second_early_failure(self):
        import torch

        with self.assertRaisesRegex(trainer.NonFiniteLoss, 'bad_batch_ratio_limit'):
            self.run_train('ratio', '--epochs', '2', '--skip-bad-batch', update=self.fail_at({1, 3}))
        out = self.work / 'ratio'
        failure = self.read_json(out, 'failure.json')
        self.assertEqual((failure['attempt'], failure['checkpoint_attempt'], failure['step']), (3, 2, 1))
        self.assertEqual(failure['skipped_batches_total'], 1)
        state = torch.load(out/'checkpoint.pt', map_location='cpu', weights_only=True)
        self.assertEqual((state['step'], state['extra']['attempt']), (1, 2))
        self.assertEqual(state['extra']['consecutive_bad_batches'], 0)
        self.assertFalse((out/'summary.json').exists())

    def test_consecutive_limit_is_preserved_across_resume(self):
        import torch

        first, _ = self.run_train('streak-first', '--skip-bad-batch', update=self.fail_at({2}))
        with self.assertRaisesRegex(trainer.NonFiniteLoss, 'consecutive_bad_batch_limit'):
            self.run_train('streak-resume', '--epochs', '2', '--resume', str(first/'checkpoint.pt'),
                           '--skip-bad-batch', '--max-consecutive-bad-batches', '2',
                           '--max-bad-batch-ratio', '1', update=self.fail_at({1}))
        out = self.work/'streak-resume'
        failure = self.read_json(out, 'failure.json')
        self.assertEqual(failure['consecutive_bad_batches'], 2)
        saved = torch.load(out/'checkpoint.pt', map_location='cpu', weights_only=True)
        self.assertEqual((saved['step'], saved['extra']['attempt'], saved['extra']['consecutive_bad_batches']),
                         (1, 2, 1))
        self.assertFalse((out/'summary.json').exists())

    def test_skip_preserves_lr_and_mtp_sampling_step(self):
        import shutil
        import torch
        from safetensors.torch import load_file, save_file
        from kai_model import mtp

        snapshot = self.work/'tiny-mtp'
        shutil.copytree(self.snapshot, snapshot)
        config_file = snapshot/'config.json'
        config = json.loads(config_file.read_text())
        config['text_config'].update(mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False)
        config_file.write_text(json.dumps(config))
        initial = qwen.load_model(str(snapshot), dtype=torch.float32)
        official = mtp.Predictor(initial.config)
        shard = next(snapshot.glob('*.safetensors'))
        tensors = load_file(shard)
        save_file({**tensors, **{'mtp.'+k:v.contiguous() for k,v in official.state_dict().items()}},
                  shard, metadata={'format':'pt'})
        recorded = []
        def update(*args, **kwargs):
            recorded.append(kwargs.get('mtp_depth'))
            if len(recorded) == 2:
                raise trainer.NonFiniteLoss('injected')
            return self.real_update(*args, **kwargs)
        folder, summary = self.run_train('schedule', '--epochs', '2', '--max-steps', '2',
                                         '--model', str(snapshot), '--wsd', '--mtp',
                                         '--skip-bad-batch', update=update)
        rows = self.read_metrics(folder)
        self.assertEqual(summary['step'], 2)
        self.assertEqual(rows[1]['learning_rate'], rows[2]['learning_rate'])
        self.assertEqual(recorded[1], recorded[2])

    def test_bad_batch_limit_cli_requires_opt_in(self):
        with self.assertRaises(SystemExit):
            self.run_train('bad-cli', '--max-consecutive-bad-batches', '2')
        with self.assertRaises(SystemExit):
            self.run_train('bad-ratio', '--skip-bad-batch', '--max-bad-batch-ratio', '1.1')

    def test_nan_gradient_diagnostics_do_not_contaminate_healthy_parameters(self):
        import torch

        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        model.bias.register_hook(lambda grad: torch.full_like(grad, float('nan')))
        with patch.object(trainer, 'loss_sum', side_effect=lambda *a, **k: model.weight.sum()+model.bias.sum()):
            with self.assertRaisesRegex(trainer.NonFiniteLoss, 'Non-finite gradient norm'):
                trainer.update(model, optimizer, scaler, [trainer.Example([1], [2])],
                               1, 0, torch.device('cpu'))
        self.assertEqual(trainer.non_finite_gradients(model), ['bias'])
        self.assertTrue(torch.isfinite(model.weight.grad).all())
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, before[name], atol=0, rtol=0)

    def test_amp_never_steps_when_aggregate_norm_is_infinite(self):
        import torch

        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        scaler = torch.amp.GradScaler('cpu', init_scale=16.)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        # Finite constituent gradients may overflow the aggregate norm. GradScaler
        # alone does not reject that case; exercise its real CPU implementation.
        with (patch.object(trainer, 'loss_sum', side_effect=lambda *a, **k: model.weight.sum()+model.bias.sum()),
              patch.object(torch.nn.utils, 'get_total_norm', return_value=torch.tensor(float('inf'))),
              patch.object(optimizer, 'step', wraps=optimizer.step) as step):
            with self.assertRaisesRegex(trainer.NonFiniteLoss, 'Persistent FP16 overflow'):
                trainer.update(model, optimizer, scaler, [trainer.Example([1], [2])],
                               1, 0, torch.device('cpu'))
        step.assert_not_called()
        self.assertLess(scaler.get_scale(), 16.)
        self.assertEqual(trainer.non_finite_gradients(model), [])
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, before[name], atol=0, rtol=0)

    @unittest.skipUnless(os.environ.get('GITHUB_ACTIONS') == 'true' or
                         os.environ.get('KAI_TEST_DISTRIBUTED') == '1',
                         'requires a runner allowing Gloo sockets')
    def test_two_rank_ddp_and_fsdp_agree_on_skip_and_checkpoint(self):
        import torch

        worker = self.work/'worker.py'
        worker.write_text("""
import os, sys, torch
from unittest.mock import patch
from training import train
original = torch.nn.utils.get_total_norm
calls = 0
def bad_norm(*args, **kwargs):
    global calls
    calls += 1
    norm = original(*args, **kwargs)
    # Rank 1 is the only rank to report an overflow on the first attempt.
    if calls == 1:
        # Materialize the real norm on *both* ranks before the fault injection;
        # rank-local DTensor arithmetic must not introduce unmatched collectives.
        value = norm.item()
        return torch.tensor(float('nan') if os.environ.get('RANK') == '1' else value,
                            device=norm.device, dtype=norm.dtype)
    return norm
with patch.object(torch.nn.utils, 'get_total_norm', side_effect=bad_norm):
    train.main(sys.argv[1:])
""", encoding='utf-8')
        repo = Path(__file__).resolve().parents[1]
        for mode in ('ddp', 'fsdp2'):
            with self.subTest(mode=mode):
                out = self.work/mode
                args = self.argv + ['--batch-size','1','--gradient-accumulation','1',
                                    '--parallelism',mode,'--optimizer','adamw','--skip-bad-batch',
                                    '--max-steps','2','--output',str(out)]
                command = [sys.executable,'-m','torch.distributed.run','--standalone',
                           '--nnodes=1','--local-addr=127.0.0.1','--nproc-per-node=2',str(worker),*args]
                env = {**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                       'GLOO_SOCKET_IFNAME':'lo',
                       'PYTHONPATH':os.pathsep.join([str(repo), os.environ.get('PYTHONPATH','')])}
                result = run_command(command, env=env, text=True, capture_output=True, timeout=100)
                if result.returncode and 'gloo/transport/tcp/device.cc' in result.stderr and (
                        'Operation not permitted' in result.stderr):
                    self.skipTest('Environment disallows local Gloo sockets')
                self.assertEqual(result.returncode,0,result.stdout[-3000:]+result.stderr[-7000:])
                rows = self.read_metrics(out)
                self.assertEqual([(r['step'],r['attempt']) for r in rows],[(0,1),(1,2),(2,3)])
                self.assertTrue(rows[0]['skipped'])
                info = self.read_json(out,'summary.json')
                self.assertEqual(info['skipped_batches_this_run'],1)
                self.assert_checkpoint_matches_summary(out,info)
                state = torch.load(out/'checkpoint.pt', map_location='cpu', weights_only=True)
                self.assertEqual(state['signature']['world_size'],2)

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
