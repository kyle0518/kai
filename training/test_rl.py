"""RLOO verifier, generation, skip and optimizer/resume regression checks."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import prepare_sft, prepare_stage, qwen, rl, sft
from .test_sft import tiny_model


class AdvantageTests(unittest.TestCase):
    def test_leave_one_out(self):
        self.assertEqual(rl.advantages([0, 1]), [-1, 1])
        self.assertEqual(rl.advantages([1, 0, 0]), [1, -.5, -.5])
        self.assertEqual(rl.advantages([1, 1]), [0, 0])
        with self.assertRaises(ValueError):
            rl.advantages([1])


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers', 'peft')),
                     'install training/requirements-sft.txt plus PyTorch')
class RLTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.enterContext(patch.dict(os.environ, {'HF_HUB_OFFLINE': '1'}))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.snapshot = self.root / 'snapshot'
        tiny_model(self.snapshot)
        self.tok = qwen.load_tokenizer(str(self.snapshot))

    def test_strict_score_and_real_sampling(self):
        import torch
        t = self.tok
        text = t.encode('7', add_special_tokens=False)
        end = t.eos_token_id
        self.assertEqual(rl.score(t, text + [end], '7'), (1, True))
        self.assertEqual(rl.score(t, text + [end], '8'), (0, True))
        self.assertEqual(rl.score(t, text, '7'), (0, False))
        self.assertEqual(rl.score(t, [end] + text + [end], '7'), (0, True))
        model = qwen.load_model(str(self.snapshot), dtype=torch.float32)
        for sample in (True, False):
            answer = rl.rollout(model, t, text, torch.device('cpu'), 3, sample=sample)
            self.assertTrue(1 <= len(answer) <= 3)

    def test_zero_signal_controlled_groups_and_resume(self):
        from safetensors.torch import load_file
        import torch

        source, train, tasks = self.root / 'raw.jsonl', self.root / 'sft', self.root / 'rl'
        source.write_text(''.join(json.dumps(dict(prompt=q, answer='7')) + '\n'
                                  for q in ('一週幾天？', '七是幾？', '五加二？', '四加三？')))
        prepare_stage.prepare('rl', tasks, [source], 'test')
        prepare_sft.main(['--output', str(train)])
        common = ['--model', str(self.snapshot), '--device', 'cpu']
        parent = sft.main([*common, '--method', 'rslora', '--train', str(train / 'train.jsonl'), '--validation',
                           str(train / 'validation.jsonl'), '--gradient-accumulation', '1',
                           '--max-steps', '1', '--output', str(self.root / 'parent')])
        argv = [*common, '--data', str(tasks), '--init-adapter', str(self.root / 'parent/adapter'),
                '--max-new-tokens', '3', '--group-size', '2']

        def run(name, *args):
            return rl.main([*argv, '--output', str(self.root / name), *args])

        yes, no = [self.tok.encode(s, add_special_tokens=False) + [self.tok.eos_token_id] for s in '78']
        with patch.object(rl, 'rollout', return_value=no), self.assertRaisesRegex(RuntimeError, 'No mixed'):
            run('zero')
        self.assertFalse((self.root / 'zero/adapter').exists())
        # Controlled completions make both reward signs deterministic for the tiny
        # random model. Forward, backward, optimizer and checkpointing are all real.
        def mixed(model, tok, prompt, device, budget, *, sample):
            if not sample:
                return yes
            return next(replies)
        with patch.object(rl, 'rollout', side_effect=mixed):
            replies = iter([yes, no] * 4)
            first = run('first', '--max-steps', '1')
            self.assertNotEqual(first['adapter_sha256'], parent['adapter_sha256'])
            full = run('full', '--max-steps', '2')
            resumed = run('resumed', '--max-steps', '2', '--resume', str(self.root / 'first/checkpoint.pt'))
        self.assertEqual(full['attempts'], resumed['attempts'])
        self.assertEqual(resumed['start_step'], 1)
        states = [load_file(self.root / name / 'adapter/adapter_model.safetensors')
                  for name in ('full', 'resumed')]
        self.assertTrue(all(torch.equal(states[0][k], states[1][k]) for k in states[0]))
