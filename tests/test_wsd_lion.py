"""Schedule transitions, exact Lion updates and public training/resume."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import wsd

ENTRY = Path(__file__).resolve().parents[1] / 'kai'


class Schedule(unittest.TestCase):
    def test_automatic_phases_and_small_budgets(self):
        get = lambda budget: tuple(wsd.plan(budget)[f'{phase}_steps'] for phase in ('warmup', 'stable', 'decay'))
        self.assertEqual([get(n) for n in (1, 2, 3, 4, 100, 1_000)], [
            (0, 1, 0), (0, 1, 1), (1, 1, 1), (2, 1, 1), (10, 80, 10), (55, 845, 100)])
        plan = wsd.plan(100)
        optimizer = SimpleNamespace(param_groups=[{'lr': 1.}, {'lr': 1.}])
        for step, expected, phase in [(1, .1, 'warmup'), (10, 1., 'warmup'),
                                      (11, 1., 'stable'), (90, 1., 'stable'),
                                      (95, .55, 'decay'), (100, .1, 'decay'), (108, .1, 'decay')]:
            actual = wsd.apply(optimizer, .001, plan, step - 1)
            self.assertAlmostEqual(actual['learning_rate'], .001 * expected)
            self.assertEqual(actual['lr_phase'], phase)
            self.assertEqual([g['lr'] for g in optimizer.param_groups], [actual['learning_rate']] * 2)
        self.assertEqual(wsd.factor(wsd.plan(1), 0), (1., 'stable'))

    def test_restore_wsd_but_do_not_change_other_checkpoints(self):
        saved = {'lr_schedule': wsd.plan(100), 'step': 0}
        self.assertIs(wsd.select(SimpleNamespace(), 100, saved), saved['lr_schedule'])
        with self.assertRaisesRegex(ValueError, 'cannot change'):
            wsd.select(SimpleNamespace(wsd=True), 100, {'warmup_steps': 20})
        with self.assertRaisesRegex(ValueError, 'omit --warmup-steps'):
            wsd.select(SimpleNamespace(warmup_steps=10), 100, saved)
        with self.assertRaisesRegex(ValueError, 'Invalid WSD'):
            wsd.select(SimpleNamespace(), 100, {'lr_schedule': dict(wsd.plan(100), stable_steps=999)})
        self.assertEqual(wsd.select(SimpleNamespace(warmup=True), 100), (10, 100))

    def test_resume_extends_the_horizon_instead_of_decaying_at_the_old_one(self):
        saved = {'lr_schedule': wsd.plan(100), 'step': 50}
        extended = wsd.select(SimpleNamespace(), 200, saved)
        self.assertEqual(extended, wsd.replan(saved['lr_schedule'], 200, 50))
        self.assertEqual((extended['warmup_steps'], extended['planned_updates']), (10, 200))
        # Steps that used to sit at the floor LR now stay on the plateau, then reach it at the new end.
        self.assertEqual(wsd.factor(extended, 150), (1., 'stable'))
        self.assertEqual(wsd.factor(extended, 199), (.1, 'decay'))
        self.assertTrue(wsd.valid(extended))
        # A run that already started decaying cannot be extended.
        with self.assertRaisesRegex(ValueError, 'already decaying'):
            wsd.select(SimpleNamespace(), 200, {'lr_schedule': wsd.plan(100), 'step': 95})
        with self.assertRaisesRegex(ValueError, 'shorter than that'):
            wsd.select(SimpleNamespace(), 5, {'lr_schedule': wsd.plan(100), 'step': 50})

    def test_schedule_only_resume_signature(self):
        before = dict(stage='sft', lr_schedule=wsd.plan(100))
        after = dict(stage='sft', lr_schedule=wsd.replan(wsd.plan(100), 200, 50))
        self.assertEqual(wsd.compatible_signature(before, after, 50), after)
        self.assertIsNone(wsd.compatible_signature(before, dict(after, stage='cpt'), 50))
        self.assertIsNone(wsd.compatible_signature(before, before, 50))
        self.assertIsNone(wsd.compatible_signature(before, dict(after, lr_schedule=wsd.plan(200)), 50))

    def test_legacy_compatibility_only_for_unchanged_optimizer_and_schedule(self):
        from training import data_cache_compat as compat, full

        for stage, names in [('cpt', ('full.py', 'train.py')), ('rl', ('full.py', 'rl.py', 'train.py'))]:
            sources = {key: compat.WSD_LION[key][1] for key in names}
            current = dict(stage=stage, optimizer=full.OPTIMIZER_IDS['adafactor'], source_sha256=sources)
            old = dict(current, source_sha256={key: compat.WSD_LION[key][0] for key in sources})
            self.assertTrue(compat.pre_cpt_tokens_match(old, current))
            for name in names:
                changed = dict(current, source_sha256={**sources, name: 'unknown'})
                self.assertFalse(compat.pre_cpt_tokens_match(old, changed), name)
            self.assertFalse(compat.pre_cpt_tokens_match(old, dict(current, lr_schedule=wsd.plan(100))))
            self.assertFalse(compat.pre_cpt_tokens_match(old, dict(current, optimizer=full.OPTIMIZER_IDS['lion'])))


@unittest.skipUnless(find_spec('torch') and find_spec('transformers'), 'requires training dependencies')
class LionTests(unittest.TestCase):
    def test_lion_step_momentum_decay_and_no_gradient(self):
        import torch
        from training import lion

        ref = torch.arange(24, dtype=torch.float32).reshape(8, 3) / 16
        actual = torch.nn.Parameter(ref.clone())
        frozen = torch.nn.Parameter(torch.ones(2))
        avg = torch.zeros_like(ref)
        opt = lion.Lion([actual, frozen], lr=0.03, weight_decay=0.02)
        with patch.object(lion, 'CHUNK_ELEMENTS', 7):
            for index in (1, 2, 3, 4):
                grad = ((torch.arange(24).reshape(8, 3) + index) % 7 - 3) / 10
                actual.grad = grad
                direction = 0.9 * avg + 0.1 * grad
                ref = ref * (1 - .03 * .02) - .03 * direction.sign()
                avg = 0.99 * avg + 0.01 * grad
                opt.step()
        torch.testing.assert_close(actual, ref, rtol=0, atol=1e-7)
        torch.testing.assert_close(opt.state[actual]['exp_avg'], avg)
        self.assertNotIn(frozen, opt.state)
        torch.testing.assert_close(frozen, torch.ones(2))
        self.assertEqual(lion.scratch_bytes((200_000, 2048)), 4 * (1 << 20))

    def test_planner_budgets_one_momentum_and_forwards_wsd(self):
        from training import full, plan_memory, plan_training
        from .test_plan_training import card

        self.assertEqual(plan_memory.fsdp_state(((16, 8),), 2, 'lion'), (12 * 64, 4 * 64))
        self.assertEqual(full.default_lr('sft', 'lion'), 3e-6)
        args = SimpleNamespace(stage='cpt', architecture='dense', model='Qwen/Qwen3.5-0.8B',
                               optimizer='lion', max_length=64, batch_size=1, data=None,
                               output=None, wsd=True, warmup=True, revision=None)
        layout = SimpleNamespace(cards=(card(0, 16),), mixed_precision='off', tf32=False,
                                 mode='single', mp_pipeline=False)
        command = plan_training.command(args, None, layout, 1, None)
        self.assertIn('--optimizer lion', command)
        self.assertIn('--wsd', command)
        self.assertNotIn('--warmup', command)

    def test_public_cpt_preview_train_and_resume_preserve_real_weights(self):
        import torch
        from training import cli, prepare_stage, train
        from .test_sft import tiny_model

        root = Path(self.enterContext(TemporaryDirectory()))
        env = {'HF_HUB_OFFLINE': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
        self.enterContext(patch.dict(os.environ, env))
        tiny_model(root / 'model')
        prepare_stage.prepare('cpt', root / 'cpt')
        flags = ['train', 'cpt', '--model', str(root / 'model'), '--data', str(root / 'cpt'),
                 '--device', 'cpu', '--max-length', '32', '--epochs', '8', '--max-steps', '12',
                 '--gradient-accumulation', '1', '--save-every', '1', '--no-data-cache']
        preview = subprocess.run([str(ENTRY), *flags, '--wsd', '--optimizer', 'lion', '--dry-run'],
                                 cwd=root, capture_output=True, text=True, timeout=60)
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn('Auto WSD: warmup 2 / stable 8 / decay 2 updates', preview.stdout)
        conflict = subprocess.run([str(ENTRY), *flags, '--wsd', '--warmup-steps', '2', '--dry-run'],
                                  cwd=root, capture_output=True, text=True, timeout=60)
        self.assertEqual(conflict.returncode, 2, conflict.stderr)
        self.assertIn('do not combine it with --warmup-steps', conflict.stderr)

        original = train.checkpoint
        midway = root / 'midway.pt'

        def checkpoint(path, signature, step, *args, **kwargs):
            original(path, signature, step, *args, **kwargs)
            if step == 11:
                shutil.copyfile(path, midway)

        with (patch.object(train, 'checkpoint', checkpoint), redirect_stdout(io.StringIO()),
              redirect_stderr(io.StringIO())):
            cli.main([*flags, '--wsd', '--optimizer', 'lion', '--output', str(root / 'whole')])
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cli.main([*flags, '--resume', str(midway), '--output', str(root / 'resumed')])

        def artifact(out, filename):
            found = sorted((root / out).rglob(filename))
            self.assertEqual(len(found), 1)
            return found[0]

        whole = torch.load(artifact('whole', 'checkpoint.pt'), map_location='cpu', weights_only=True)
        resume = torch.load(artifact('resumed', 'checkpoint.pt'), map_location='cpu', weights_only=True)
        self.assertEqual(whole['signature'], resume['signature'])
        self.assertEqual(resume['step'], 12)
        self.assertEqual(resume['signature']['optimizer'], 'kai-lion-fp32-v1')
        self.assertEqual(resume['signature']['lr_schedule'], wsd.plan(12))
        for key, value in whole['full'].items():
            self.assertTrue(torch.equal(value, resume['full'][key]), key)
        for key, value in whole['optimizer']['state'].items():
            self.assertEqual(tuple(value), ('exp_avg',))
            self.assertTrue(torch.equal(value['exp_avg'], resume['optimizer']['state'][key]['exp_avg']), key)
        rows = [json.loads(line) for line in artifact('whole', 'metrics.jsonl').read_text().splitlines()]
        self.assertEqual([row['lr_phase'] for row in rows], ['warmup'] * 2 + ['stable'] * 8 + ['decay'] * 2)
        self.assertAlmostEqual(rows[-1]['learning_rate'], 5e-7)

    def test_lion_rl_skipped_attempt_does_not_advance_schedule(self):
        from training import cli, prepare_stage, qwen, rl
        from .test_sft import tiny_model

        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE='1'))
        tiny_model(root / 'model')
        common = ['--model', str(root / 'model'), '--device', 'cpu', '--no-data-cache']
        data = root / 'sft'
        sft, source, tasks, dest = root / 'parent', root / 'tasks.jsonl', root / 'rl', root / 'policy'
        source.write_text(''.join(json.dumps(dict(prompt=q, answer='7')) + '\n'
                                  for q in ('一週幾天？', '七是幾？', '五加二？', '四加三？')))
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cli.main(['prepare', 'sft', '--output', str(data)])
            cli.main(['train', 'sft', *common, '--data', str(data), '--output', str(sft),
                      '--max-steps', '1', '--gradient-accumulation', '1'])
        prepare_stage.prepare('rl', tasks, [source])
        tokenizer = qwen.load_tokenizer(str(root / 'model'))
        yes, no = [tokenizer.encode(s, add_special_tokens=False) + [tokenizer.eos_token_id] for s in '78']
        replies = iter([no, no] + [yes, no] * 4)

        def mixed(model, tok, prompt, device, budget, *, sample):
            return next(replies) if sample else yes

        with (patch.object(rl, 'rollout', side_effect=mixed), redirect_stdout(io.StringIO()),
              redirect_stderr(io.StringIO())):
            result = cli.main(['train', 'rl', *common, '--data', str(tasks), '--init-full', str(sft),
                               '--output', str(dest), '--epochs', '2', '--max-steps', '3',
                               '--max-new-tokens', '3', '--group-size', '2', '--wsd', '--optimizer', 'lion'])
        self.assertEqual(result['step'], 3)
        run = json.loads(next(dest.rglob('run.json')).read_text())
        self.assertEqual(run['signature']['optimizer'], 'kai-lion-fp32-v1')
        rows = [json.loads(line) for line in next(dest.rglob('metrics.jsonl')).read_text().splitlines()]
        self.assertEqual(rows[0]['skipped'], 'equal_rewards')
        self.assertNotIn('lr_phase', rows[0])
        self.assertEqual([row['lr_phase'] for row in rows[1:]], ['warmup', 'stable', 'decay'])
        self.assertAlmostEqual(rows[-1]['learning_rate'], 5e-7)
