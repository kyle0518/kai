"""Offline RLVR task, verifier, rollout and checkpoint integration tests."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import cli, prepare_sft, prepare_stage, qwen, rl, rl_rewards as rewards, rl_tasks


class VerifierTests(unittest.TestCase):
    def test_json_requires_one_strict_object(self):
        expected = '{"代號":"甲","訂單":[{"數量":1,"折扣":false}]}'
        self.assertEqual(rewards.judge(' { "訂單": [{"折扣": false, "數量": 1}], "代號":"甲" }\n',
                                       expected, 'json'), 'correct')
        for reason, candidate in (
            ('type', expected.replace('false', '0')),
            ('type', expected.replace('1', 'true')),
            ('type', expected.replace('1', '1.0')),
            ('fields', expected.replace('"折扣"', '"單價"')),
            ('fields', expected.replace('{"代號"', '{"其他":1,"代號"')),
            ('length', '{"代號":"甲","訂單":[]}'),
            ('wrong', expected.replace('甲', '乙')),
            ('format', expected.replace('1', '1,"數量":1')),
            ('format', expected.replace('1', 'NaN')),
            ('format', expected.replace('1', 'Infinity')),
            ('format', expected.replace('甲', r'\ud800')),
            ('format', '[]'), ('format', expected + expected),
            ('format', '回覆' + expected), ('format', '```json\n' + expected + '\n```'),
        ):
            with self.subTest(candidate=candidate):
                self.assertEqual(rewards.judge(candidate, expected, 'json'), reason)
        self.assertEqual(rewards.judge('{"v":1.0000000000000001}', '{"v":1.0}', 'json'), 'wrong')
        self.assertEqual(rewards.judge(' 7\n', '7'), 'correct')
        self.assertEqual(rewards.judge('07', '7'), 'wrong')
        with self.assertRaises(ValueError):
            rewards.judge('{}', '{"x":0,"x":1}', 'json')

    def test_generate_replay_and_family_isolation(self):
        rows = list(rl_tasks.generate(64, 8, 42))
        self.assertEqual(rl_tasks.audit(rows), dict(rows=512, families=64, largest_family=8))
        self.assertEqual(rows, list(rl_tasks.generate(64, 8, 42)))
        self.assertNotEqual(rows, list(rl_tasks.generate(64, 8, 13)))
        for change in (dict(family_id='another'), dict(answer='{"代號":"錯"}'),
                       dict(prompt=rows[0]['prompt'].replace('本場改為', '撤回上次更改；本場改為'))):
            with self.assertRaisesRegex(ValueError, 'row 1'):
                rl_tasks.audit([dict(rows[0], **change), *rows[1:]])
        with self.assertRaisesRegex(ValueError, 'row 2'):
            rl_tasks.audit([rows[0], rows[0]])
        root = Path(self.enterContext(TemporaryDirectory()))
        path, split = root / 'tasks.jsonl', root / 'prepared'
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            args = ['rl-data', 'generate', '--output', str(path)]
            result = cli.main(args)
            self.assertEqual(result, cli.main(['rl-data', 'check', '--input', str(path)]))
            before = path.read_bytes()
            with self.assertRaises(SystemExit):
                cli.main(args)
            self.assertEqual(path.read_bytes(), before)
            cli.main(['prepare', 'rl', '--input', str(path), '--output', str(split),
                      '--validation-fraction', '.2'])
        meta = prepare_stage.verify(split, 'rl')
        self.assertEqual(meta['counts']['accepted'], 80)
        groups = [{json.loads(line)['family_id'] for line in (split / name).read_text().splitlines()}
                  for name in ('train.jsonl', 'validation.jsonl')]
        self.assertEqual([len(values) for values in groups], [32, 8])
        self.assertFalse(groups[0] & groups[1])

    def test_invalid_probe_arguments_fail_before_loading(self):
        base = ['--init-full', 'missing', '--data', 'missing', '--probe-groups', '2']
        for options in (['--dry-run'], ['--hf-repo', 'org/repo'], ['--time-limit', '1h'], ['--stop-after', '1h'],
                        ['--resume', 'missing'], ['--probe-groups', '0'],
                        ['--rollout-batch-size', '5'], ['--rollout-batch-size', '0'],
                        ['--device', 'tpu', '--rollout-batch-size', '2']):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                rl.main([*base, *options])


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers')), 'needs training dependencies')
class RolloutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from .test_sft import two_answer_snapshot

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.enterClassContext(patch.dict(os.environ, HF_HUB_OFFLINE='1'))
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.model = cls.root / 'tiny'
        two_answer_snapshot(cls.model)
        cls.tok = qwen.load_tokenizer(str(cls.model))
        data, cls.parent = cls.root / 'sft', cls.root / 'parent'
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            prepare_sft.main(['--output', str(data)])
            cli.main(['train', 'sft', '--model', str(cls.model), '--data', str(data), '--device', 'cpu',
                      '--max-steps', '1', '--gradient-accumulation', '1', '--output', str(cls.parent),
                      '--no-hf-upload', '--no-wandb', '--no-data-cache'])

    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.work = Path(self.enterContext(TemporaryDirectory()))
        self.data = self.work / 'rl'
        self.base = ['--init-full', str(self.parent), '--device', 'cpu', '--data', str(self.data),
                     '--data-cache-dir', str(self.work / 'cache'), '--no-hf-upload', '--no-wandb']

    def make_data(self, answer='7'):
        source = self.work / 'tasks.jsonl'
        source.write_text(''.join(json.dumps(dict(prompt=f'第{i}題，請猜數字。', answer=answer)) + '\n'
                                  for i in range(8)), encoding='utf-8')
        prepare_stage.prepare('rl', self.data, [source], fraction=.25)

    def test_dry_run_and_bad_references_never_load_policy(self):
        self.make_data()
        with patch.object(rl.sft, 'create_model', side_effect=AssertionError):
            preflight = rl.main([*self.base, '--dry-run'])
            self.assertEqual(preflight['max_sampled_tokens'], 6 * 4 * 32)
            self.assertEqual(preflight['max_optimizer_steps'], 6)
            with self.assertRaisesRegex(ValueError, r'train.jsonl:1: --verifier json'):
                rl.main([*self.base, '--dry-run', '--verifier', 'json'])

    def test_equal_rewards_and_failures_are_diagnosed_without_updates(self):
        self.make_data()
        yes, no = [self.tok.encode(text, add_special_tokens=False) + [self.tok.eos_token_id] for text in '78']
        answers = [yes, yes, no, no, yes, no[:-1]]
        out = self.work / 'probe'
        with (patch.object(rl, 'rollout', side_effect=answers),
              patch.object(rl.full, 'optimizer', side_effect=AssertionError),
              patch.object(rl, 'evaluate', side_effect=AssertionError),
              patch.object(rl.wandb_monitor, 'start', side_effect=AssertionError),
              patch.dict(os.environ, HF_CHECKPOINT_REPO='org/repo', WANDB_PROJECT='remote')):
            result = rl.main([*self.base[:-2], '--group-size', '2', '--probe-groups', '3', '--output', str(out)])
        self.assertEqual({p.name for p in out.iterdir()}, {'metrics.jsonl', 'summary.json'})
        self.assertFalse(result['training_complete'])
        stats = result['rollouts']
        self.assertEqual([stats[k] for k in ('all_correct', 'all_wrong', 'mixed')], [1, 1, 1])
        self.assertEqual(stats['outcomes'], dict(correct=3, wrong=2, truncated=1))
        self.assertEqual(stats['equal_reward_tokens'], 8)
        self.assertEqual(stats['sampled_tokens'], 11)
        self.assertEqual(stats['truncated_fraction'], 1 / 6)
        metrics = [json.loads(line) for line in (out / 'metrics.jsonl').read_text().splitlines()]
        self.assertEqual(len({m['train_row'] for m in metrics}), 3)
        self.assertTrue(all(1 <= m['train_row'] <= 6 and 'prompt' not in m for m in metrics))
        with patch.object(rl, 'rollout', return_value=no), self.assertRaisesRegex(RuntimeError, 'No mixed'):
            rl.main([*self.base, '--output', str(self.work / 'zero')])
        summary = json.loads((self.work / 'zero/summary.json').read_text())
        self.assertEqual(summary['rollouts']['all_wrong'], 6)
        self.assertFalse(summary['training_complete'])
        self.assertFalse((self.work / 'zero/checkpoint.pt').exists())

    def test_sample_trims_padding_and_preserves_truncated_tokens(self):
        import torch

        t = self.tok
        end, pad = t.eos_token_id, t.pad_token_id
        digit = t.encode('7', add_special_tokens=False)[0]
        class Model:
            def eval(self):
                pass

            def generate(self, **kwargs):
                assert kwargs['generation_config'].num_return_sequences == 3
                return torch.tensor([[8, digit, end, pad], [8, pad, pad, pad], [8, digit, digit, digit]])

        args = SimpleNamespace(seed=1, group_size=3, rollout_batch_size=3, max_new_tokens=3, verifier='exact')
        tokens, values, report = rl.sample_group(Model(), t, [8], '7', torch.device('cpu'), args, 1)
        self.assertEqual(tokens, [[digit, end], [pad], [digit] * 3])
        self.assertEqual(values, [1, 0, 0])
        self.assertEqual(report['sampled_tokens'], 6)
        self.assertEqual(report['outcomes'], dict(correct=1, wrong=1, truncated=1))
        for token in (-1, len(t), end):
            self.assertEqual(rewards.grade(t, [digit, token, end], '7').reason, 'invalid_token')

    def test_real_batched_sampling_replays_and_handles_short_tail(self):
        self.make_data()
        args = [*self.base, '--probe-groups', '2', '--group-size', '5', '--rollout-batch-size', '2',
                '--max-new-tokens', '4']
        first = rl.main(args)
        self.assertEqual(first['rollouts']['samples'], 10)
        self.assertLessEqual(first['rollouts']['sampled_tokens'], 40)
        self.assertEqual(first['rollouts'], rl.main(args)['rollouts'])

    def test_zero_gradient_does_not_step_or_apply_weight_decay(self):
        import torch

        model = torch.nn.Linear(1, 1, bias=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.1, weight_decay=.5)
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        original = model.weight.detach().clone()
        with (patch.object(rl.sft, 'loss_sum', side_effect=lambda *a: model.weight.sum()),
              self.assertRaisesRegex(FloatingPointError, 'Zero policy gradient')):
            rl.policy_step(model, optimizer, scaler, [1], [[2], [2]], [0, 1], 0, torch.device('cpu'))
        self.assertTrue(torch.equal(model.weight, original))
        self.assertFalse(optimizer.state)

    def test_json_batched_policy_resume_matches_two_updates(self):
        import torch
        self.make_data('{"結果":7}')
        def sample(model, tokenizer, prompt, device, budget, *, sample, count):
            texts = ['{ "結果": 7 }', '{"結果":true}'] if sample else ['{"結果":7}']
            self.assertEqual(len(texts), count)
            return [tokenizer.encode(x, add_special_tokens=False) + [tokenizer.eos_token_id] for x in texts]
        options = ['--verifier', 'json', '--rollout-batch-size', '2']
        def run(name, *extra):
            return rl.main([*self.base, '--group-size', '2', '--output', str(self.work / name), *extra])
        with patch.object(rl, '_generate', side_effect=sample):
            run('first', *options, '--max-steps', '1')
            result = run('whole', *options, '--max-steps', '2')
            checkpoint = self.work / 'first/checkpoint.pt'
            resume = ['--resume', str(checkpoint), '--max-steps', '2']
            resumed = run('resume', *resume)
            self.assertEqual(resumed['validation_after']['exact'], 1.)
            self.assertEqual(result['rollouts']['outcomes'], dict(correct=2, type=2))
            for key, val in (('--verifier', 'exact'), ('--rollout-batch-size', '1')):
                with self.assertRaisesRegex(ValueError, key):
                    run('changed', *resume, key, val)
        def state(name):
            return torch.load(self.work / name / 'checkpoint.pt', map_location='cpu', weights_only=True)
        whole, resumed = state('whole'), state('resume')
        self.assertEqual(whole['signature'], resumed['signature'])
        for key in ('full', 'optimizer'):
            torch.testing.assert_close(whole[key], resumed[key], rtol=0, atol=0)
