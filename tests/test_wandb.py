"""Real tiny CPU updates with an in-process fake W&B service; no credentials or network."""
import builtins
from contextlib import redirect_stderr, redirect_stdout
from importlib.machinery import ModuleSpec
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from training import cli, wandb_monitor


class FakeRun:
    def __init__(self, service, project, entity, identity):
        self.service = service
        self.project = project
        self.entity = entity
        self.id = identity
        self.name = identity
        self.url = f'https://wandb.example/{entity}/{project}/runs/{identity}'
        self.step = max((step for run, step, _ in service.events if run == identity), default=-1) + 1
        self.starting_step = self.step
        self.config = {}
        self.summary = {}
        self.finished = False

    def log(self, metrics, step=None, **kwargs):
        if self.finished:
            raise AssertionError('cannot log to an already-closed run')
        if step < self.step:
            raise AssertionError('cannot overwrite a step already recorded by W&B')
        self.service.events.append((self.id, step, dict(metrics)))
        self.step = step + 1

    def define_metric(self, *args, **kwargs):
        pass

    def finish(self, **kwargs):
        self.finished = True


class FakeWandb(ModuleType):
    def __init__(self):
        super().__init__('wandb')
        self.__spec__ = ModuleSpec('wandb', loader=None)
        self.__version__ = '0.0.0'
        self.events, self.calls, self.runs = [], [], {}
        self.run = None
        self.util = SimpleNamespace(generate_id=self.generate_id)
        self._sequence = 0

    def generate_id(self):
        self._sequence += 1
        return f'fake{self._sequence:04x}'

    def login(self, *args, **kwargs):
        raise AssertionError('KAI must leave optional login to the caller')

    def init(self, *, project=None, entity=None, id=None, resume=None, **kwargs):
        self.calls.append(dict(project=project,entity=entity,id=id,resume=resume))
        identity = id or self.generate_id()
        if resume == 'never':
            if identity in self.runs:
                raise AssertionError('new run reused an existing id')
            self.runs[identity] = (project,entity or 'resolved-user')
        elif resume == 'must':
            if identity not in self.runs:
                raise AssertionError('resume requested for an unknown run')
            if self.runs[identity] != (project,entity):
                raise AssertionError('resume changed the target project/account')
        else:
            raise AssertionError(f'unexpected resume setting: {resume!r}')
        self.run = FakeRun(self,*self.runs[identity],identity)
        return self.run

    def log(self, metrics, step=None, **kwargs):
        self.run.log(metrics,step=step,**kwargs)

    def define_metric(self,*args,**kwargs):
        pass

    def finish(self, **kwargs):
        self.run.finish(**kwargs)


class WandbEnvironmentTests(unittest.TestCase):
    def test_skips_are_recorded_without_overwriting_successful_optimizer_steps(self):
        fake = FakeWandb()
        run = fake.init(project='p', id='test', resume='never')
        monitor = wandb_monitor.Monitor(run)
        monitor.log(dict(step=1, attempt=1, loss=2.))
        monitor.log(dict(step=1, attempt=2, skipped=True, skipped_batches_total=1,
                         learning_rate=.01, supervised_tokens=8, mtp_depth=2))
        monitor.log(dict(step=2, attempt=3, loss=1., skipped_batches_total=1))
        self.assertEqual([step for _,step,_ in fake.events], [1,2,3])
        self.assertEqual([m['optimizer_step'] for _,_,m in fake.events], [1,1,2])
        self.assertEqual([m['skipped'] for _,_,m in fake.events], [0,1,0])
        skipped = fake.events[1][2]
        self.assertNotIn('learning_rate', skipped)
        self.assertNotIn('supervised_tokens', skipped)
        self.assertEqual((skipped['attempt_learning_rate'],skipped['attempt_supervised_tokens'],
                          skipped['attempt_mtp_depth']), (.01, 8, 2))
        monitor.log(dict(step=1, attempt=2, skipped=True))
        self.assertEqual(len(fake.events), 3)

    def test_standard_names_and_flag_precedence(self):
        args = SimpleNamespace()
        with patch.dict(os.environ, {'WANDB_PROJECT': 'ambient', 'WANDB_ENTITY': 'ambient-team'}, clear=True):
            self.assertEqual(wandb_monitor._target(args, None)[:2], ('ambient', 'ambient-team'))
            explicit = SimpleNamespace(wandb_project='direct', wandb_entity='direct-team')
            self.assertEqual(wandb_monitor._target(explicit, None)[:2], ('direct', 'direct-team'))
            saved = {'project': 'saved', 'entity': 'saved-team', 'id': 'existing'}
            self.assertEqual(wandb_monitor._target(args, saved), ('saved', 'saved-team', 'existing'))
            with patch.dict(os.environ, WANDB_PROJECT=''):
                self.assertEqual(wandb_monitor._target(args, None), (None, None, None))


    def test_team_alone_does_not_enable_monitoring(self):
        with patch.dict(os.environ, {'WANDB_ENTITY': 'team'}, clear=True):
            self.assertEqual(wandb_monitor._target(SimpleNamespace(), None), (None, None, None))
            with self.assertRaisesRegex(ValueError, 'requires a W&B project'):
                wandb_monitor._target(SimpleNamespace(wandb_entity='team'), None)


@unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers')), 'requires training dependencies')
class WandbTrainingTests(unittest.TestCase):
    def setUp(self):
        import torch
        from .test_sft import tiny_model

        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.snapshot = self.root/'tiny'
        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE='1'))
        for name in ('HF_CHECKPOINT_REPO','WANDB_PROJECT',
                     'WANDB_ENTITY','WANDB_RUN_ID','WANDB_RESUME','WANDB_MODE','WANDB_API_KEY'):
            os.environ.pop(name,None)
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        tiny_model(self.snapshot)
        self.enterContext(redirect_stdout(io.StringIO()))
        cli.main(['prepare','sft','--output',str(self.root/'data')])
        self.common = ['train','sft','--data',str(self.root/'data'),'--model',str(self.snapshot),
                       '--device','cpu','--gradient-accumulation','1']

    def train(self, name, steps, *options):
        return cli.main([*self.common,'--output',str(self.root/name),'--max-steps',str(steps),*options])

    def checkpoint(self, name):
        import torch
        return torch.load(self.root/name/'checkpoint.pt',map_location='cpu',weights_only=True)

    def test_no_project_does_not_import_or_login(self):
        original = builtins.__import__
        def guarded(name,*args,**kwargs):
            if name.split('.')[0]=='wandb':
                raise AssertionError('W&B was imported even though monitoring was not enabled')
            return original(name,*args,**kwargs)
        with patch.object(builtins,'__import__',side_effect=guarded):
            self.train('untracked',1)
        self.assertFalse(self.checkpoint('untracked').get('wandb'))

    def test_resumed_checkpoint_appends_to_existing_run_at_global_steps(self):
        fake = FakeWandb()
        with patch.dict(sys.modules,wandb=fake):
            self.train('first',1,'--wandb-project','kai-example','--wandb-entity','kai-team')
            checkpoint = self.checkpoint('first')
            tracking = checkpoint['wandb']
            self.assertEqual((tracking['project'],tracking['entity']),('kai-example','kai-team'))
            self.assertTrue(tracking['id'])
            first = self.root/'first/checkpoint.pt'
            self.train('resumed',3,'--resume',str(first))
            resumed = self.checkpoint('resumed')
            self.assertEqual(resumed['step'],3)
            self.assertEqual(resumed['wandb'],tracking)
            self.assertEqual(self.checkpoint('first')['step'],1)
            self.assertEqual([(call['project'],call['entity'],call['resume']) for call in fake.calls],
                             [('kai-example','kai-team','never'),('kai-example','kai-team','must')])
            self.assertEqual(fake.calls[1]['id'],tracking['id'])
            self.assertEqual({identity for identity,_,_ in fake.events},{tracking['id']})
            steps = [step for _,step,_ in fake.events]
            self.assertTrue(all(isinstance(step,int) for step in steps),steps)
            self.assertEqual([step for step in steps if step > 0],[1,2,3])

            for key,value in [('project','other-project'),('entity','other-user')]:
                with (self.subTest(conflict=key), redirect_stderr(io.StringIO()),
                      self.assertRaises((ValueError,SystemExit))):
                    self.train('bad-'+key,2,'--resume',str(first),'--wandb-'+key,value)
            self.assertEqual(len(fake.calls),2)

    def test_resuming_older_weights_does_not_overwrite_newer_remote_steps(self):
        fake = FakeWandb()
        with patch.dict(sys.modules, wandb=fake):
            self.train('tracked', 1, '--wandb-project', 'kai-example')
            run_id = self.checkpoint('tracked')['wandb']['id']
            # W&B recorded a step whose weights had not yet been checkpointed when the
            # process stopped. Recompute locally, but append only at the next new step.
            fake.events.append((run_id, 2, {'loss': 123.0}))
            self.train('continued', 3, '--resume', str(self.root / 'tracked/checkpoint.pt'))
        self.assertEqual([step for _, step, _ in fake.events], [1, 2, 3])
        self.assertEqual(fake.events[1][2]['loss'], 123.0)

    def test_single_session_opt_out_preserves_identity_for_later_resume(self):
        fake = FakeWandb()
        with patch.dict(sys.modules, wandb=fake):
            self.train('tracked', 1, '--wandb-project', 'kai-example')
            first = self.root / 'tracked/checkpoint.pt'
            self.train('muted', 2, '--resume', str(first), '--no-wandb')
            self.assertEqual(self.checkpoint('tracked')['wandb'], self.checkpoint('muted')['wandb'])
            self.train('tracked-again', 3, '--resume', str(self.root / 'muted/checkpoint.pt'))
        self.assertEqual([call['resume'] for call in fake.calls], ['never', 'must'])
        self.assertEqual([step for _, step, _ in fake.events], [1, 3])

    def test_setup_failure_leaves_local_checkpoint(self):
        fake = FakeWandb()
        with (patch.dict(sys.modules, wandb=fake),
              patch.object(fake, 'init', side_effect=ConnectionError('secret-safe')),
              redirect_stderr(io.StringIO()) as stderr):
            self.train('local', 1, '--wandb-project', 'kai-example')
        self.assertIn('local training', stderr.getvalue())
        self.assertNotIn('secret-safe', stderr.getvalue())
        self.assertEqual(self.checkpoint('local')['step'], 1)
        self.assertNotIn('wandb', self.checkpoint('local'))

    def test_project_can_be_enabled_from_environment(self):
        fake = FakeWandb()
        with patch.dict(sys.modules,wandb=fake), patch.dict(os.environ,WANDB_PROJECT='via-env'):
            self.train('env',1)
        self.assertEqual(len(fake.calls),1)
        self.assertEqual(fake.calls[0]['project'],'via-env')
        info = self.checkpoint('env')['wandb']
        self.assertEqual((info['project'],info['entity']),('via-env','resolved-user'))


if __name__=='__main__':
    unittest.main()
