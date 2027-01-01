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

from training import prepare_sft, prepare_stage, qwen, rl, sft
from .test_sft import tiny_model


class AdvantageTests(unittest.TestCase):
    def test_leave_one_out(self):
        self.assertEqual(rl.advantages([0, 1]), [-1, 1])
        self.assertEqual(rl.advantages([1, 0, 0]), [1, -.5, -.5])
        self.assertEqual(rl.advantages([1, 1]), [0, 0])
        with self.assertRaises(ValueError):
            rl.advantages([1])


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers')),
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
        import torch

        source, train, tasks = self.root / 'raw.jsonl', self.root / 'sft', self.root / 'rl'
        source.write_text(''.join(json.dumps(dict(prompt=q, answer='7')) + '\n'
                                  for q in ('一週幾天？', '七是幾？', '五加二？', '四加三？')))
        prepare_stage.prepare('rl', tasks, [source])
        prepare_sft.main(['--output', str(train)])
        common = ['--model', str(self.snapshot), '--device', 'cpu']
        parent = sft.main([*common, '--train', str(train / 'train.jsonl'), '--validation',
                           str(train / 'validation.jsonl'), '--gradient-accumulation', '1',
                           '--max-steps', '1', '--output', str(self.root / 'parent')])
        argv = [*common, '--data', str(tasks), '--init-full', str(self.root / 'parent'),
                '--max-new-tokens', '3', '--group-size', '2', '--epochs', '2']

        def run(name, *args):
            return rl.main([*argv, '--output', str(self.root / name), *args])

        yes, no = [self.tok.encode(s, add_special_tokens=False) + [self.tok.eos_token_id] for s in '78']
        with patch.object(rl, 'rollout', return_value=no), self.assertRaisesRegex(RuntimeError, 'No mixed'):
            run('zero')
        self.assertFalse((self.root / 'zero/checkpoint.pt').exists())
        # Controlled completions make both reward signs deterministic for the tiny
        # random model. Forward, backward, optimizer and checkpointing are all real.
        def mixed(model, tok, prompt, device, budget, *, sample):
            if not sample:
                return yes
            return next(replies)
        with patch.object(rl, 'rollout', side_effect=mixed):
            # An equal-reward attempt must not consume a warmup step.
            replies = iter([no, no] + [yes, no] * 5)
            first = run('first', '--max-steps', '1', '--warmup-steps', '3')
            self.assertNotEqual(first['checkpoint_sha256'], parent['checkpoint_sha256'])
            replies = iter([no, no] + [yes, no] * 5)
            full = run('full', '--max-steps', '2', '--warmup-steps', '3')
            resumed = run('resumed', '--max-steps', '2', '--resume', str(self.root / 'first/checkpoint.pt'))
        self.assertEqual(full['attempts'], resumed['attempts'])
        self.assertEqual(resumed['start_step'], 1)
        def metrics(name):
            return [json.loads(row) for row in (self.root/name/'metrics.jsonl').read_text().splitlines()]

        total = metrics('full')
        self.assertEqual(total[0]['skipped'], 'equal_rewards')
        self.assertNotIn('learning_rate', total[0])
        lr = rl.full.LR['rl']
        self.assertAlmostEqual(total[1]['learning_rate'], lr / 3)
        self.assertAlmostEqual(total[2]['learning_rate'], lr * 2 / 3)
        self.assertEqual(metrics('resumed')[0]['learning_rate'], total[2]['learning_rate'])
        states = [torch.load(self.root / name / 'checkpoint.pt', weights_only=True, map_location='cpu')['full']
                  for name in ('full', 'resumed')]
        self.assertTrue(all(torch.equal(states[0][k], states[1][k]) for k in states[0]))
        from training import cli, timebox
        from .fake_hub import Hub
        from .resume_helpers import state_digest

        hub=Hub()
        now=[1000.]
        policy_step=rl.policy_step
        replies=iter([no,no]+[yes,no]*5)
        def clocked(*args,**kwargs):
            result=policy_step(*args,**kwargs);now[0]=1001.;return result
        with (patch.object(timebox,'monotonic',side_effect=lambda:now[0]),
              patch.object(timebox,'private_api',side_effect=hub.private_api),
              patch.object(rl,'policy_step',side_effect=clocked),
              patch.object(rl,'rollout',side_effect=mixed)):
            timed=cli.main(['train','rl',*argv,'--output',str(self.root/'timer'),
                            '--max-steps','2','--warmup-steps','3','--save-every','50',
                            '--checkpoint-after','1s','--hf-repo','test/private','--hf-upload-every','0',
                            '--no-wandb'],started=1000.)
        self.assertEqual(timed['step'],2)
        self.assertTrue(timed['training_complete'])
        self.assertEqual(timed['checkpoint_timer']['step'],1)
        self.assertEqual(timed['checkpoint_timer']['attempt'],2)
        self.assertEqual(timed['checkpoint_timer']['status'],'timer_uploaded')
        self.assertEqual(len(hub.calls),2)
        first_remote=hub.revisions[('test/private',hub.calls[0]['revision'])][timebox.remote_path('rl')]
        checkpoint=torch.load(io.BytesIO(first_remote),weights_only=True,map_location='cpu')
        self.assertEqual((checkpoint['step'], checkpoint['extra']['attempts'],checkpoint['extra']['phase']),
                         (1,2,'train'))
        a,b=[torch.load(self.root/name/'checkpoint.pt',weights_only=True,map_location='cpu')
             for name in ('full','timer')]
        self.assertEqual(state_digest(a['full']),state_digest(b['full']))
        self.assertEqual(state_digest(a['optimizer']),state_digest(b['optimizer']))
