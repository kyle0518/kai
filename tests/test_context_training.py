"""Real torchrun CPT, validation and restart using only an offline tiny hybrid model."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from .process_utils import run_command
from .test_sft import tiny_model


ENTRY = Path(__file__).resolve().parents[1] / 'kai'


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers')), 'requires training dependencies')
class ContextTrainingTests(unittest.TestCase):
    def test_cpt_matches_single_replica_and_resumes_through_a_zero_token_shard(self):
        self._check_training('cp', 'adamw')

    def test_two_rank_cp_fsdp2_resume(self):
        self._check_training('cp-fsdp2', 'adamw')

    def test_two_rank_cp_fsdp2_mix_resume(self):
        self._check_training('cp-fsdp2', 'mix')

    def _check_training(self, mode, optimizer):
        import torch
        from training import prepare_stage

        if not torch.distributed.is_gloo_available():
            self.skipTest('Gloo unavailable')
        root = Path(self.enterContext(TemporaryDirectory()))
        tiny_model(root / 'tiny')
        # The tiny tokenizer maps each byte to one ID. With a max length of
        # 61, each 60-byte document yields windows with 60 and 1 targets.
        texts = [
            '清晨的市場飄著豆漿香大家都在準備當季蔬果',
            '公車駕駛提醒乘客上車時記得先準備好零錢。',
            '孩子在放學後結伴到公園裡觀察樹上的蝴蝶。',
            '站務人員整理旅客遺失的背包並交給服務臺。',
            '夏日午後雷雨來得又急又快街上行人紛紛躲雨',
            '遠方的山頭逐漸染紅旅人終於看見海上日出。',
        ]
        source = root / 'docs.jsonl'
        source.write_text(''.join(json.dumps(dict(doc_id=str(i), text=text), ensure_ascii=False) + '\n'
                                  for i, text in enumerate(texts)), encoding='utf-8')
        prepare_stage.prepare('cpt', root / 'books', [source], fraction=.2, tokenizer=str(root / 'tiny'))
        # Shuffle seed 6 leaves precisely two one-target windows for the
        # final update. Include partial accumulation, not a dummy second batch.
        options = ['train', 'cpt', '--data', 'books', '--device', 'cpu', '--seed', '6', '--max-length', '61',
                   '--batch-size', '2', '--gradient-accumulation', '2', '--optimizer', optimizer,
                   '--learning-rate', '0.00002', '--eval-every', '1', '--save-every', '1',
                   '--attention-backend', 'sdpa', '--activation-checkpointing', 'mixer',
                   '--loss-backend', 'chunked', '--logit-chunk-size', '17', '--no-wandb', '--no-hf-upload']
        parallel = ['--parallelism', mode, '--nproc', '2']
        if optimizer == 'mix':
            offset = options.index('--learning-rate')
            del options[offset:offset + 2]

        def run(name, *extras, expect_success=True):
            result = run_command([sys.executable, str(ENTRY), *options, '--output', name, *extras],
                                 cwd=root, timeout=180, env={**os.environ, 'HF_HUB_OFFLINE': '1',
                                                           'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                                                           'RAYON_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
            log = result.stdout + result.stderr
            if not expect_success:
                self.assertNotEqual(result.returncode, 0, log[-5000:])
                self.assertIn('--parallelism cp must match the checkpoint', log)
                return
            self.assertEqual(result.returncode, 0, log[-6000:])
            output = root / name
            summary = json.loads((output / 'summary.json').read_text())
            metrics = [json.loads(s) for s in (output / 'metrics.jsonl').read_text().splitlines()]
            state = torch.load(output / 'checkpoint.pt', weights_only=True, map_location='cpu')
            self.assertEqual((state['step'], state['extra']['attempt']), (summary['step'], summary['attempt']))
            self.assertEqual(state['extra']['phase'], 'publish')
            self.assertEqual(summary['supervised_tokens_this_run'], sum(r['supervised_tokens'] for r in metrics))
            self.assertEqual(summary['validation_tokens'], 61)
            return summary, metrics, state

        start, first, _ = run('start', *parallel, '--model', 'tiny', '--max-steps', '1')
        restart = ['--resume', 'start/checkpoint.pt', '--prefetch-depth', '2']
        end, rest, resumed = run('resumed', *parallel, *restart)
        cp, all_rows, continuous = run('continuous', *parallel, '--model', 'tiny', '--async-checkpoint-mib', '32')
        self.assertEqual(cp['async_checkpoint']['completed'], 2)
        dense, expected, reference = run('dense', '--model', 'tiny')
        run('wrong-mode', *restart, expect_success=False)

        self.assertEqual((start['step'], end['start_step'], end['start_attempt'], end['step']), (1, 1, 1, 3))
        self.assertEqual([row['step'] for row in first + rest], [1, 2, 3])
        self.assertEqual([row['supervised_tokens_per_rank'] for row in all_rows], [[62, 60], [91, 90], [2, 0]])
        self.assertEqual([row['supervised_tokens'] for row in expected], [122, 181, 2])
        self.assertEqual(cp['supervised_tokens_this_run'], 305)
        self.assertEqual(cp['supervised_tokens_this_run'], dense['supervised_tokens_this_run'])
        self.assertEqual(start['supervised_tokens_this_run'] + end['supervised_tokens_this_run'], 305)
        for full, resumed_row, single in zip(all_rows, first + rest, expected, strict=True):
            for key in ('attempt', 'step', 'supervised_tokens'):
                self.assertEqual(full[key], single[key])
            for key in ('attempt', 'step', 'supervised_tokens_per_rank', 'loss', 'grad_norm'):
                self.assertEqual(full[key], resumed_row[key])
            for key in ('loss', 'grad_norm'):
                # CP+FSDP2 changes FP32 reduction order. Keep the independent
                # bitwise restart assertions above and compare against dense
                # with a relative tolerance, including for norms above one.
                torch.testing.assert_close(full[key], single[key], atol=2e-6, rtol=2e-6)
            if full['step'] < 3:
                self.assertEqual(full['validation_kind'], 'periodic')
                self.assertAlmostEqual(full['validation_loss'], single['validation_loss'], places=5)
        self.assertEqual(end['validation_loss_after'], cp['validation_loss_after'])
        self.assertEqual(start['validation_loss_after'], end['validation_loss_before'])
        for key in ('validation_loss_before', 'validation_loss_after'):
            self.assertAlmostEqual(cp[key], dense[key], places=5)
        expected_mode = 'cp' if mode == 'cp' else 'fsdp2'
        self.assertEqual((continuous['signature']['distribution'], continuous['signature']['world_size']), (expected_mode, 2))
        self.assertEqual(continuous['signature']['context_parallel']['kv_copies'], 2)
        self.assertEqual(resumed['signature'], continuous['signature'])
        for key in ('full', 'optimizer'):
            # FSDP2 stores parameter *names* in a portable optimizer state.
            from torch.utils._pytree import tree_flatten
            actual, layout = tree_flatten(continuous[key])
            restart, other = tree_flatten(resumed[key])
            self.assertEqual(layout, other)
            for left, right in zip(actual, restart, strict=True):
                if torch.is_tensor(left):
                    torch.testing.assert_close(left, right, atol=0., rtol=0.)
                else:
                    self.assertEqual(left, right)
        torch.testing.assert_close(continuous['full'], reference['full'], atol=3e-6, rtol=3e-5)
