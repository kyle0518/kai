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
        self.summary = service.summaries.setdefault(identity, {})
        self.finished = False
        self.definitions = {}

    def log(self, metrics, step=None, **kwargs):
        if self.finished:
            raise AssertionError('cannot log to an already-closed run')
        if step < self.step:
            raise AssertionError('cannot overwrite a step already recorded by W&B')
        self.service.events.append((self.id, step, dict(metrics)))
        self.summary.update(metrics)
        self.step = step + 1

    def define_metric(self, name, **kwargs):
        self.definitions[name] = dict(kwargs)

    def finish(self, **kwargs):
        self.finished = True


class FakeWandb(ModuleType):
    def __init__(self):
        super().__init__('wandb')
        self.__spec__ = ModuleSpec('wandb', loader=None)
        self.__version__ = '0.0.0'
        self.events, self.calls, self.runs = [], [], {}
        self.summaries = {}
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
                         learning_rate=.01, learning_rate_groups={'attention': .0003},
                         supervised_tokens=8, mtp_depth=2))
        monitor.log(dict(step=2, attempt=3, loss=1., skipped_batches_total=1))
        self.assertEqual([step for _,step,_ in fake.events], [1,2,3])
        self.assertEqual([m['optimizer_step'] for _,_,m in fake.events], [1,1,2])
        self.assertEqual([m['skipped'] for _,_,m in fake.events], [0,1,0])
        skipped = fake.events[1][2]
        self.assertNotIn('learning_rate', skipped)
        self.assertNotIn('supervised_tokens', skipped)
        self.assertEqual(skipped, dict(optimizer_step=1, skipped=1, skipped_batches_total=1))
        monitor.log(dict(step=1, attempt=2, skipped=True))
        self.assertEqual(len(fake.events), 3)

    def test_compact_dashboard_only_logs_curves_and_hidden_metadata(self):
        fake = FakeWandb()
        run = fake.init(project='p', id='compact', resume='never')
        wandb_monitor._define_curves(run, 'cpt')
        monitor = wandb_monitor.Monitor(run)
        source = dict(step=1, attempt=1, epoch=1, loss=2., ntp_loss=1.2, mtp_loss=1.4,
                      mtp_depth=2, validation_loss=1.6, learning_rate=.01, grad_norm=.2,
                      supervised_tokens_per_second=321., peak_allocated_per_gpu=[2**30, 3*2**30],
                      peak_allocated_bytes=2**30, supervised_tokens=10, seconds=.1,
                      calibration_update_estimate=999., validation_seconds=.3, checkpoint_seconds=.6,
                      wall_seconds=1., best_score=1.5, unknown_numeric=7)
        original = dict(source)
        monitor.log(source)
        self.assertEqual(source, original)  # local diagnostics remain untouched
        metrics = fake.events[0][2]
        visible = {name for name in metrics if not run.definitions[name].get('hidden')}
        self.assertEqual(visible, {'loss', 'ntp_loss', 'mtp_loss', 'validation_loss',
                                  'learning_rate', 'grad_norm', 'supervised_tokens_per_second',
                                  'peak_vram_gib'})
        self.assertEqual(metrics['peak_vram_gib'], 3.)
        self.assertEqual(metrics['optimizer_step'], 1)
        self.assertEqual(metrics['mtp_depth'], 2)
        self.assertNotIn('epoch', metrics)
        self.assertTrue(run.definitions['epoch']['hidden'])
        self.assertTrue(run.definitions['optimizer_step']['hidden'])
        self.assertTrue(run.definitions['mtp_depth']['hidden'])
        self.assertTrue(all(run.definitions[name]['step_metric'] == 'optimizer_step' for name in visible))

    def test_memory_and_rl_curves(self):
        fake = FakeWandb()
        run = fake.init(project='p', id='rl', resume='never')
        wandb_monitor._define_curves(run, 'rl')
        monitor = wandb_monitor.Monitor(run, stage='rl')
        monitor.log(dict(step=1, attempts=4, epoch=2, policy_loss=.25, exact=.5, ended=.75,
                         validation_exact=.6, validation_ended=.9, learning_rate=.01, grad_norm=.3,
                         peak_allocated_tpu_bytes=4*2**30, sampled_tokens=30, unique_samples=3,
                         train_row=5, seconds=.1))
        self.assertEqual(fake.events[0][2], dict(policy_loss=.25, exact=.5, ended=.75,
                                                validation_exact=.6, validation_ended=.9,
                                                learning_rate=.01, grad_norm=.3, peak_tpu_gib=4.))
        self.assertTrue(run.definitions['attempts']['hidden'])
        self.assertEqual(wandb_monitor._memory({'peak_allocated_bytes': 4*2**30}), {'peak_vram_gib': 4.})
        self.assertEqual(wandb_monitor._memory({}), {})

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


    def test_continuation_of_legacy_distinct_runs_keeps_only_direct_parent(self):
        from contextlib import ExitStack
        a = dict(project='p', entity='team', id='a')
        b = dict(project='p', entity='team', id='b')
        fake = FakeWandb()
        for identity, step in ((a, 10), (b, 2)):
            r = fake.init(**identity, resume='never')
            r.log({'optimizer_step': step}, step=step)
            r.finish()
        history = [dict(checkpoint_sha256='a'*64, train_sha256='1'*64, step=10, wandb=a),
                   dict(checkpoint_sha256='b'*64, train_sha256='2'*64, step=2, wandb=b)]
        fake.summaries[b['id']].update(cpt_dataset_number=2, cpt_dataset_sha256='2'*64,
                                      cpt_parent_checkpoint_sha256='a'*64)
        parent = dict(wandb=b, step=2, attempt=2)
        with patch.dict(sys.modules, wandb=fake), ExitStack() as stack:
            monitor = wandb_monitor.start(SimpleNamespace(), Path('.'), 'cpt', None, stack,
                                          cpt_history=history, dataset='3'*64, parent_tracking=parent)
            self.assertEqual(monitor.identity['id'], 'b')
            self.assertEqual(monitor.identity['cpt']['optimizer_step_offset'], 2)
            monitor.log(dict(step=0, attempt=1, skipped=True, learning_rate=.123))
            monitor.log(dict(step=1, attempt=2, loss=1., learning_rate=.123))
            self.assertEqual(fake.events[-2][1:],
                             (3, dict(optimizer_step=2, skipped=1, cpt_dataset_number=3,
                                      cpt_dataset_sha256='3'*64, cpt_local_optimizer_step=0, cpt_local_attempt=1)))
            self.assertEqual(fake.events[-1][1], 4)
            self.assertEqual(fake.events[-1][2]['optimizer_step'], 3)
            self.assertEqual(fake.events[-1][2]['cpt_local_optimizer_step'], 1)
        self.assertEqual([x[1] for x in fake.events if x[0] == 'a'], [10])
        self.assertEqual(fake.calls[-1]['resume'], 'must')
        with ExitStack() as stack:
            muted = wandb_monitor.start(SimpleNamespace(no_wandb=True), Path('.'), 'cpt', None, stack,
                                        cpt_history=history, dataset='3'*64, parent_tracking=parent)
            self.assertEqual(muted.identity['id'], 'b')
            self.assertEqual(muted.identity['cpt']['attempt_offset'], 2)
            self.assertIsNone(muted.run)
        with ExitStack() as stack, self.assertRaisesRegex(ValueError, 'conflicts'):
            wandb_monitor.start(SimpleNamespace(wandb_project='different'), Path('.'), 'cpt', None, stack,
                                cpt_history=history, dataset='3'*64, parent_tracking=parent)
        with patch.dict(sys.modules, wandb=fake), ExitStack() as stack:
            with self.assertRaisesRegex(ValueError, 'different CPT dataset'):
                wandb_monitor.start(SimpleNamespace(), Path('.'), 'cpt', None, stack,
                                    cpt_history=history, dataset='4'*64, parent_tracking=parent)
        # An earlier remote segment can also be the wrong branch. Even a
        # numerically later requested child must not splice its history.
        alternate = {**history[-1], 'train_sha256': '9'*64}
        fake.summaries[b['id']]['cpt_tracking'] = dict(
            dataset_number=2, train_sha256='2'*64, parent_checkpoint_sha256='a'*64,
            optimizer_step_offset=0, attempt_offset=0)
        with patch.dict(sys.modules, wandb=fake), ExitStack() as stack:
            with self.assertRaisesRegex(ValueError, 'different CPT dataset'):
                wandb_monitor.start(SimpleNamespace(), Path('.'), 'cpt', None, stack,
                                    cpt_history=[history[0],alternate], dataset='3'*64, parent_tracking=parent)
        # An inherited run survives a failed SDK connection for later resume.
        with patch.dict(sys.modules, wandb=fake), patch.object(fake, 'init', side_effect=ConnectionError), ExitStack() as stack:
            offline = wandb_monitor.start(SimpleNamespace(), Path('.'), 'cpt', None, stack,
                                          cpt_history=history, dataset='3'*64, parent_tracking=parent)
            self.assertEqual(offline.identity['id'], 'b')
            self.assertEqual(offline.identity['cpt']['optimizer_step_offset'], 2)
            self.assertIsNone(offline.run)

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
            expected = checkpoint['signature']['lr']
            self.assertEqual([metrics['learning_rate'] for _,_,metrics in fake.events], [expected]*3)
            self.assertEqual([json.loads(line)['learning_rate'] for name in ('first','resumed')
                              for line in (self.root/name/'metrics.jsonl').read_text().splitlines()], [expected]*3)

            for key,value in [('project','other-project'),('entity','other-user')]:
                with (self.subTest(conflict=key), redirect_stderr(io.StringIO()),
                      self.assertRaises((ValueError,SystemExit))):
                    self.train('bad-'+key,2,'--resume',str(first),'--wandb-'+key,value)
            self.assertEqual(len(fake.calls),2)

    def test_real_cpt_compact_dashboard_keeps_local_diagnostics(self):
        fake = FakeWandb()
        from .resume_helpers import prepare_fixture
        root = self.root / 'cpt-fixture'
        root.mkdir()
        prepare_fixture(root, layer_types=(['linear_attention'] * 3 + ['full_attention']) * 6)
        out = root / 'run'
        argv = ['train','cpt','--model',str(root/'tiny'),'--data',str(root/'cpt'),
                '--output',str(out),'--device','cpu','--max-length','16','--max-steps','2',
                '--gradient-accumulation','1','--eval-every','1','--validation-windows','1',
                '--no-data-cache','--no-hf-upload','--wandb-project','kai-example',
                '--kai','--lastkv-chunk-size','4','--mtp-depth','1']
        with patch.dict(sys.modules,wandb=fake):
            cli.main(argv)
        rows = [json.loads(line) for line in (out/'metrics.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual([step for _,step,_ in fake.events], [1,2])
        for local, (_, _, remote) in zip(rows, fake.events, strict=True):
            self.assertIn('epoch', local)
            self.assertIn('wall_seconds', local)
            self.assertIn('supervised_tokens', local)
            self.assertNotIn('epoch', remote)
            self.assertNotIn('wall_seconds', remote)
            self.assertNotIn('supervised_tokens', remote)
            self.assertEqual(remote['loss'], local['loss'])
            self.assertEqual(remote['ntp_loss'], local['ntp_loss'])
            self.assertEqual(remote['mtp_loss'], local['mtp_loss'])
            self.assertEqual(remote['learning_rate'], local['learning_rate'])
            self.assertEqual(remote['optimizer_step'], local['step'])
        self.assertIn('validation_loss', fake.events[0][2])
        self.assertTrue(fake.run.definitions['optimizer_step']['hidden'])

    def test_real_mix_group_rates_follow_constant_warmup_and_wsd(self):
        from kai_model import ple_config
        from training import optimizer_mix
        from .resume_helpers import prepare_fixture

        root = self.root / 'mix-fixture'
        prepare_fixture(root, layer_types=(['linear_attention'] * 3 + ['full_attention']) * 6)
        for name, flags, scalars in (
                ('constant', [], (1., 1.)),
                ('warmup', ['--warmup-steps', '3'], (1/3, 2/3, 1., 1.)),
                ('wsd', ['--wsd'], (.5, 1., 1., .1))):
            with self.subTest(schedule=name):
                fake = FakeWandb()
                out = root/name
                argv = ['train','cpt','--model',str(root/'tiny'),'--data',str(root/'cpt'),
                        '--output',str(out),'--device','cpu','--max-length','16',
                        '--epochs','4','--max-steps',str(len(scalars)),
                        '--gradient-accumulation','1','--eval-every','0','--validation-windows','1',
                        '--no-data-cache','--no-hf-upload','--wandb-project','kai-example',
                        '--kai','--lastkv-chunk-size','4','--mtp-depth','1','--optimizer','mix',*flags]
                with (patch.dict(sys.modules, wandb=fake),
                      patch.dict(ple_config.ROWS_BY_VERSION, {ple_config.VERSION: 256})):
                    cli.main(argv)
                import torch
                saved = torch.load(out/'checkpoint.pt', map_location='cpu', weights_only=True)
                reference = saved['signature']['lr']
                groups = {g['kai_role']: g for g in saved['optimizer']['param_groups']}
                self.assertEqual(set(groups), set(optimizer_mix.ROLES))
                self.assertGreater(len({g['kai_peak_lr'] for g in groups.values()}), 1)
                rows = [json.loads(line) for line in (out/'metrics.jsonl').read_text().splitlines()]
                self.assertEqual([step for _,step,_ in fake.events], list(range(1, len(scalars)+1)))
                for row, (_, _, remote), factor in zip(rows, fake.events, scalars, strict=True):
                    self.assertAlmostEqual(row['learning_rate'], reference * factor)
                    self.assertEqual(remote['learning_rate'], row['learning_rate'])
                    self.assertEqual(remote['optimizer_step'], row['step'])
                    self.assertEqual(set(row['learning_rate_groups']), set(groups))
                    for role, group in groups.items():
                        key = 'learning_rate_group/' + role
                        self.assertAlmostEqual(row['learning_rate_groups'][role], group['kai_peak_lr'] * factor)
                        self.assertEqual(remote[key], row['learning_rate_groups'][role])
                        self.assertEqual(fake.run.definitions[key], dict(step_metric='optimizer_step', hidden=True))
                    self.assertEqual({key for key in remote if key.startswith('learning_rate_group/')},
                                     {'learning_rate_group/' + role for role in groups})
                self.assertEqual(rows[-1]['learning_rate_groups'], {role: g['lr'] for role,g in groups.items()})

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
