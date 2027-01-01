"""Private upload behavior is exercised with a fake Hub; never contacts the user's account."""
import io
import json
import os
import sys
import textwrap
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import cli, hub_resume, timebox, train

from .process_utils import run_command


from .fake_hub import Hub


def fixture_checkpoint(path, stage):
    import torch
    torch.save(dict(signature=dict(stage=stage, method='full'), step=1, extra={}), path)
    return path.read_bytes()


class FinalizationModeTests(unittest.TestCase):
    def test_phase_markers_legacy_and_no_update_guards(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            checkpoint = root / 'checkpoint.pt'
            checkpoint.write_bytes(b'checkpoint')

            def args(finalize=False):
                return SimpleNamespace(resume=checkpoint, finalize_only=finalize)

            self.assertTrue(timebox.finalization_mode(args(), {'phase': 'finalize'}, True))
            with self.assertRaisesRegex(ValueError, 'ready for publication'):
                timebox.finalization_mode(args(), {'phase': 'publish'}, True)
            self.assertTrue(timebox.finalization_mode(args(True), {'phase': 'publish'}, True))
            for flag in (False, True):
                with self.assertRaisesRegex(ValueError, 'no successful optimizer updates'):
                    timebox.finalization_mode(args(flag), {'phase': 'no_updates'}, True)
            with self.assertRaisesRegex(ValueError, 'not terminal'):
                timebox.finalization_mode(args(), {'phase': 'train'}, True)
            with self.assertRaisesRegex(ValueError, '--finalize-only'):
                timebox.finalization_mode(args(), {}, True)
            self.assertTrue(timebox.finalization_mode(args(True), {}, True))

            # A larger horizon remains a normal extension even beside an old summary.
            (root / 'summary.json').write_text('{}\n', encoding='utf-8')
            self.assertFalse(timebox.finalization_mode(args(), {'phase': 'publish'}, False))
            with self.assertRaisesRegex(ValueError, 'already has summary.json'):
                timebox.finalization_mode(args(), {'phase': 'finalize'}, True)

    def test_summary_write_is_atomic_and_recovers_after_crash(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            summary = root / 'summary.json'
            checkpoint = root / 'checkpoint.pt'
            checkpoint.write_bytes(b'checkpoint')
            with (patch.object(timebox.os, 'fsync', side_effect=RuntimeError('crash before rename')),
                  self.assertRaisesRegex(RuntimeError, 'crash before rename')):
                train.write_json(summary, {'step': 1})
            self.assertFalse(summary.exists())
            args = SimpleNamespace(resume=checkpoint, finalize_only=True)
            self.assertTrue(timebox.finalization_mode(args, {'phase': 'publish'}, True))
            train.write_json(summary, {'step': 1})
            self.assertEqual(json.loads(summary.read_text(encoding='utf-8')), {'step': 1})

    def test_finalize_recovery_hash_bridge_matches_real_stage_signature_shapes(self):
        from training import data_cache_compat as compat

        for stage, names in (('sft', ('train.py', 'full.py')),
                             ('rl', ('rl.py', 'full.py', 'sft.py'))):
            with self.subTest(stage=stage):
                sources = {name: 'unchanged-' + name for name in names}
                for name, (_, new) in compat.FINALIZE_RECOVERY.items():
                    if name in sources:
                        sources[name] = new
                current = dict(stage=stage, seed=42, source_sha256=sources)
                previous = dict(current, source_sha256=dict(sources))
                for name, (old, _) in compat.FINALIZE_RECOVERY.items():
                    if name in previous['source_sha256']:
                        previous['source_sha256'][name] = old
                self.assertIsNotNone(compat.before_finalize_recovery(current))
                self.assertTrue(compat.pre_cpt_tokens_match(previous, current))

                changed_data = dict(previous, seed=43)
                self.assertFalse(compat.pre_cpt_tokens_match(changed_data, current))
                changed_source = dict(previous, source_sha256=dict(previous['source_sha256']))
                changed_source['source_sha256']['qwen.py'] = 'unexpected'
                self.assertFalse(compat.pre_cpt_tokens_match(changed_source, current))


class BudgetTests(unittest.TestCase):
    def test_checkpoint_failure_message_prefers_the_originating_rank(self):
        peer = RuntimeError('Connection closed by peer')
        origin = RuntimeError('injected intra-gather failure')
        failures = {
            0: f'{type(peer).__name__}: {peer}',
            1: f'{type(origin).__name__}: {origin}',
        }
        message = timebox._pause_failure_message(0, peer, failures)
        self.assertIn('originating rank 1: RuntimeError: injected intra-gather failure', message)
        self.assertIn('rank 0: RuntimeError: Connection closed by peer', message)

    def assert_stage_path(self, path, stage):
        self.assertRegex(path, rf'^kai-checkpoints/{stage}/latest/{stage}-checkpoint\.pt$')

    def test_durations_and_refuse_public_or_unconfigured_upload(self):
        self.assertEqual([timebox.seconds(x) for x in ('2h','30m','00:03:15','2.5s')],[7200,1800,195,2.5])
        from argparse import ArgumentTypeError
        for bad in ('-1','0','12:68:00','nan','infinity'):
            with self.assertRaises(ArgumentTypeError):
                timebox.seconds(bad)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()), patch.dict(os.environ):
            os.environ.pop('HF_CHECKPOINT_REPO', None)
            cli.main(['train','cpt','--stop-after','1h','--data','does-not-exist','--output','nothing'])
        with TemporaryDirectory() as td:
            f = Path(td)/'checkpoint.pt'; f.write_bytes(b'example')
            with patch('huggingface_hub.HfApi') as api, self.assertRaisesRegex(ValueError,'PRIVATE'):
                api.return_value.repo_info.return_value.private = False
                timebox.upload(f, 'example/private', 'test/checkpoint.pt')
            api.return_value.create_commit.assert_not_called()

    def test_insurance_timer_cli_and_explicit_stop_are_unambiguous(self):
        from argparse import ArgumentParser

        p = ArgumentParser()
        p.add_argument('--dry-run', action='store_true')
        timebox.add_options(p)
        with patch.dict(os.environ, {}, clear=True), redirect_stderr(io.StringIO()) as errors:
            for alias in ('--time-limit', '--checkpoint-after'):
                args = p.parse_args([alias, '100s'])
                self.assertEqual(timebox.configure(p, args, 1000.), (None, None))
                self.assertEqual(args.checkpoint_timer.info(), dict(checkpoint_after_seconds=100.,
                                                                    mode='one_shot_continue'))
                with patch.object(timebox, 'monotonic', return_value=1099.):
                    self.assertFalse(args.checkpoint_timer.requested())
                with patch.object(timebox, 'monotonic', return_value=1100.):
                    self.assertTrue(args.checkpoint_timer.requested())
            with self.assertRaises(SystemExit):
                timebox.configure(p, p.parse_args(['--time-limit','100s','--upload-buffer','10s']), 1000.)
            self.assertIn('--upload-buffer now requires --stop-after', errors.getvalue())
            with self.assertRaises(SystemExit):
                p.parse_args(['--time-limit','100s','--stop-after','100s'])
            args = p.parse_args(['--stop-after','100s','--hf-repo','test/private'])
            repo, budget = timebox.configure(p, args, 1000.)
            self.assertEqual((repo,budget.reserve), ('test/private',20.))
            self.assertIsNone(args.checkpoint_timer)

    def test_checkpoint_environment_name_and_precedence(self):
        from argparse import ArgumentParser

        p = ArgumentParser()
        timebox.add_options(p)
        p.add_argument('--dry-run', action='store_true')

        def settings(*flags):
            return timebox.configure(p, p.parse_args(flags), 0)[0]

        with patch.dict(os.environ, {'HF_CHECKPOINT_REPO': 'org/default'}, clear=True):
            self.assertEqual(settings(), 'org/default')
            self.assertEqual(settings('--hf-repo', 'org/direct'), 'org/direct')
            self.assertIsNone(settings('--no-hf-upload'))
            with patch.dict(os.environ, HF_CHECKPOINT_REPO=''):
                self.assertIsNone(settings())


    def test_already_saved_pause_publishes_without_writing_again(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            (root / 'run.json').write_text(json.dumps({'signature': {'stage': 'cpt'}}), encoding='utf-8')
            checkpoint = root / 'checkpoint.pt'
            original = fixture_checkpoint(checkpoint, 'cpt')
            hub = Hub()
            budget = timebox.Budget(timebox.monotonic(), 120, 20, 'org/private')
            with patch.object(timebox, 'private_api', side_effect=hub.private_api):
                result = budget.pause(
                    root, 0, 2, lambda path: self.fail('already-saved checkpoint was rewritten'),
                    stage='cpt', already_saved=True)
            self.assertEqual((result['status'], result['step']), ('paused_uploaded', 2))
            self.assertEqual(checkpoint.read_bytes(), original)
            self.assertEqual(len(hub.calls), 1)
            self.assertEqual(hub.source, checkpoint)

    def test_failed_upload_keeps_local_checkpoint_and_receipt(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            bud=timebox.Budget(timebox.monotonic(),120,20,'org/private')
            with patch.object(timebox,'private_api',side_effect=ConnectionError), self.assertRaises(ConnectionError):
                bud.pause(root,0,2,lambda f:f.write_bytes(b'checkpoint-state'), stage='cpt')
            self.assertEqual((root/'checkpoint.pt').read_bytes(),b'checkpoint-state')
            receipt = json.loads((root/'pause.json').read_text())
            self.assertEqual((receipt['status'], receipt['stage']), ('upload_unverified', 'cpt'))
            self.assert_stage_path(receipt['remote_path'], 'cpt')
            hub=Hub()
            with patch.object(timebox,'private_api',side_effect=hub.private_api):
                fixture_checkpoint(root/'checkpoint.pt', 'cpt')
                cli.main(['upload-checkpoint','--checkpoint',str(root/'checkpoint.pt'),'--hf-repo','org/private','--stage','cpt'])
            self.assertEqual(len(hub.calls),1)
            receipt = json.loads((root/'checkpoint-upload.json').read_text())
            self.assertEqual((receipt['revision'],receipt['stage']),(hub.calls[0]['revision'],'cpt'))
            self.assert_stage_path(receipt['path'],'cpt')

    def test_completion_failure_keeps_summary_and_checkpoint(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            checkpoint = root / 'checkpoint.pt'
            checkpoint.write_bytes(b'completed-checkpoint')
            expected = {'step': 3, 'checkpoint_sha256': 'fixture'}
            (root / 'summary.json').write_text(json.dumps(expected), encoding='utf-8')
            with patch.object(timebox, 'upload', side_effect=ConnectionError), self.assertRaises(ConnectionError):
                timebox.complete(root, 'org/private', 3, stage='qat')
            self.assertEqual(checkpoint.read_bytes(), b'completed-checkpoint')
            self.assertEqual(json.loads((root / 'summary.json').read_text()), expected)
            receipt = json.loads((root / 'backup.json').read_text())
            self.assertEqual((receipt['status'], receipt['step'], receipt['stage']), ('upload_unverified', 3, 'qat'))
            self.assertNotIn('remote', receipt)
            self.assert_stage_path(receipt['remote_path'], 'qat')
            self.assertFalse((root / 'pause.json').exists())

    def test_completion_advances_stage_latest_without_touching_other_stages(self):
        with TemporaryDirectory() as td, ExitStack() as stack:
            root = Path(td)
            hub = Hub()
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(timebox,'private_api',side_effect=hub.private_api))
            for i, stage in enumerate(('cpt','sft','rl','qat','cpt')):
                run = root/f'run-{i}'
                run.mkdir()
                original = fixture_checkpoint(run/'checkpoint.pt', stage)
                timebox.complete(run, 'org/private', 1, stage=stage)
                receipt = json.loads((run/'backup.json').read_text())
                self.assertEqual(receipt['stage'], stage)
                self.assert_stage_path(receipt['remote']['path'], stage)
                self.assertEqual((run/'checkpoint.pt').read_bytes(), original)
            paths = [call['path_in_repo'] for call in hub.calls]
            self.assertEqual(len(paths),5)
            self.assertEqual(len(set(paths)),4)
            self.assertEqual(paths[0], paths[4])

    def test_retry_infers_stage_refuses_conflicts_and_requires_stage_when_detached(self):
        with TemporaryDirectory() as td, ExitStack() as stack:
            root = Path(td)
            fixture_checkpoint(root/'checkpoint.pt', 'qat')
            command = ['upload-checkpoint','--checkpoint',str(root/'checkpoint.pt'),
                       '--hf-repo','org/private']
            hub = Hub()
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(redirect_stderr(io.StringIO()))
            stack.enter_context(patch.object(timebox,'private_api',side_effect=hub.private_api))
            with self.assertRaises(SystemExit):
                cli.main(command)
            (root/'run.json').write_text(json.dumps({'signature':{'stage':'qat'}}), encoding='utf-8')
            with self.assertRaises(SystemExit):
                cli.main([*command,'--stage','rl'])
            self.assertEqual(hub.calls, [])
            cli.main(command)
            self.assertEqual(len(hub.calls), 1)
            self.assert_stage_path(hub.calls[0]['path_in_repo'], 'qat')

    def test_repo_cli_uses_same_dest_over_environment_and_preserves_local_resume(self):
        with TemporaryDirectory() as td:
            path = Path(td) / 'checkpoint.pt'
            path.write_bytes(b'checkpoint')
            flags = ['--resume=org/checkpoints', '--data', 'split', '--output', 'new']
            with (patch.dict(os.environ, HF_CHECKPOINT_REPO='org/unrelated'),
                  patch.object(hub_resume, 'fetch_latest', return_value=path) as fetch,
                  patch.object(hub_resume, '_defaults', return_value=['--loop'])):
                args = hub_resume.prepare_cli('cpt', flags)
                self.assertEqual(args, ['--resume='+str(path), '--data', 'split', '--output', 'new',
                                        '--loop', '--hf-repo', 'org/checkpoints'])
                fetch.assert_called_once_with('org/checkpoints', 'cpt')
                with self.assertRaisesRegex(ValueError, 'same repo'):
                    hub_resume.prepare_cli('cpt', [*flags, '--hf-repo', 'org/other'])
                self.assertFalse('--hf-repo' in hub_resume.prepare_cli('cpt', [*flags, '--no-hf-upload']))
                local = ['--resume', str(path)]
                self.assertEqual(hub_resume.prepare_cli('cpt', local), local)

    def test_repo_fetch_is_pinned_to_the_stage_backup(self):
        with TemporaryDirectory() as td:
            local = Path(td) / 'checkpoint.pt'
            fixture_checkpoint(local, 'sft')
            revision = 'a' * 40
            api = unittest.mock.Mock()
            latest = timebox.remote_path('sft')
            api.get_paths_info.return_value = [SimpleNamespace(path=latest, size=local.stat().st_size)]
            with (patch.object(timebox, 'private_api', return_value=(api, SimpleNamespace(sha=revision))),
                  patch('huggingface_hub.hf_hub_download', return_value=str(local)) as download,
                  redirect_stdout(io.StringIO())):
                self.assertEqual(hub_resume.fetch_latest('org/private', 'sft'), local)
                download.assert_called_once_with(repo_id='org/private', filename=latest, revision=revision,
                                                 repo_type='model', token=True)
                api.list_repo_tree.assert_not_called()
                api.get_paths_info.return_value = []
                download.reset_mock()
                with self.assertRaisesRegex(ValueError, 'No sft checkpoint at kai-checkpoints/sft/latest'):
                    hub_resume.fetch_latest('org/private', 'sft')
                api.list_repo_tree.assert_not_called()
                download.assert_not_called()


    def test_dry_run_rejects_explicit_upload_options(self):
        with patch.dict(os.environ, HF_CHECKPOINT_REPO='org/default'), redirect_stderr(io.StringIO()):
            for flags in (['--hf-repo', 'org/private'], ['--time-limit', '100s'], ['--stop-after', '100s'],
                          ['--upload-buffer', '10s']):
                with self.subTest(flags=flags), self.assertRaises(SystemExit), patch.object(
                        timebox, 'private_api', side_effect=AssertionError):
                    cli.main(['train', 'sft', '--data', 'unused', '--dry-run', *flags])

    @unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers')), 'needs training dependencies')
    def test_ordinary_training_backup_opt_in_and_precedence(self):
        import torch
        from .test_sft import tiny_model

        with TemporaryDirectory() as td, ExitStack() as stack:
            root = Path(td)
            tiny_model(root / 'tiny')
            console = stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(patch.dict(os.environ, HF_HUB_OFFLINE='1', KAI_LOG_FORMAT='json'))
            os.environ.pop('HF_CHECKPOINT_REPO', None)
            cli.main(['prepare','sft','--output',str(root/'split')])
            base = ['train', 'sft', '--device', 'cpu', '--model', str(root/'tiny'),
                    '--data', str(root/'split'), '--gradient-accumulation', '1', '--max-steps', '1']
            hub = Hub()
            api = stack.enter_context(patch.object(timebox, 'private_api', side_effect=hub.private_api))
            cli.main([*base, '--output', str(root/'local')])
            self.assertFalse((root/'local/backup.json').exists())
            api.assert_not_called()
            with patch.dict(os.environ, HF_CHECKPOINT_REPO='org/env'):
                cli.main([*base, '--dry-run'])
                cli.main([*base, '--no-hf-upload', '--output', str(root/'disabled')])
                cli.main(['smoke', '--device', 'cpu', '--model', str(root/'tiny'),
                          '--output', str(root/'smoke')])
                api.assert_not_called()
                for name in ('disabled', 'smoke'):
                    self.assertFalse((root/name/'backup.json').exists())
                cli.main([*base, '--output', str(root/'env')])
                cli.main([*base, '--output', str(root/'explicit'), '--hf-repo', 'org/explicit'])
            cli.main([*base, '--output', str(root/'flag'), '--hf-repo', 'org/flag'])
            self.assertEqual([call['repo_id'] for call in hub.calls],
                             ['org/env','org/explicit','org/flag'])
            for folder, repo in [('env','org/env'),('explicit','org/explicit'),('flag','org/flag')]:
                run = root/folder
                self.assertFalse((run/'pause.json').exists())
                receipt = json.loads((run/'backup.json').read_text())
                self.assertEqual((receipt['status'],receipt['step'],receipt['stage']), ('completed_uploaded',1,'sft'))
                self.assert_stage_path(receipt['remote']['path'], 'sft')
                self.assertEqual((receipt['remote']['repo'],receipt['remote']['revision']), (repo, hub.heads[repo]))
                self.assertEqual(receipt['remote']['bytes'], (run/'checkpoint.pt').stat().st_size)
                checkpoint = torch.load(run/'checkpoint.pt', weights_only=True, map_location='cpu')
                self.assertEqual(checkpoint['step'],1)
                self.assertEqual(json.loads((run/'summary.json').read_text())['step'],1)
            self.assertEqual(json.loads(console.getvalue().splitlines()[-1]),
                             json.loads((root/'flag/summary.json').read_text()))

    @unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers')), 'needs training dependencies')
    def test_insurance_timer_forces_one_backup_at_50_or_100_and_keeps_training(self):
        import torch
        from .test_sft import tiny_model
        from .resume_helpers import state_digest

        with TemporaryDirectory() as td, ExitStack() as st:
            root = Path(td)
            tiny_model(root/'tiny')
            cli.main(['prepare','cpt','--smoke','--output',str(root/'data')])
            st.enter_context(redirect_stdout(io.StringIO()))
            st.enter_context(patch.dict(os.environ, HF_HUB_OFFLINE='1', KAI_LOG_FORMAT='json'))
            os.environ.pop('HF_CHECKPOINT_REPO', None)
            st.callback(torch.set_num_threads,torch.get_num_threads())
            torch.set_num_threads(1)
            base = ['train','cpt','--device','cpu','--model',str(root/'tiny'),'--data',str(root/'data'),
                    '--gradient-accumulation','1','--epochs','100','--max-length','16','--validation-windows','1',
                    '--eval-every','0','--no-wandb','--no-data-cache','--optimizer','adamw','--save-every','50']
            update, save = train.update, train.checkpoint
            for threshold, failed in ((50,False),(100,False),(150,True)):
                with self.subTest(threshold=threshold,failed=failed):
                    out = root/f'run-{threshold}'
                    hub = Hub()
                    now, updates, writes, captured = [1000.],[0],[],[]
                    timer_file = root/f'timer-{threshold}.pt'
                    def clocked(*args, **kwargs):
                        if updates[0] == threshold:
                            snapshot = torch.load(out/'checkpoint.pt', map_location='cpu', weights_only=True)
                            self.assertEqual((snapshot['step'], snapshot['extra']['phase']), (threshold,'train'))
                            timer_file.write_bytes((out/'checkpoint.pt').read_bytes())
                            receipt = json.loads((out/'backup.timer.json').read_text())
                            self.assertEqual(receipt['step'],threshold)
                            self.assertEqual(receipt['elapsed_seconds'],threshold)
                            self.assertEqual(receipt['triggered_elapsed_seconds'],threshold)
                            if failed:
                                self.assertEqual(receipt['status'],'upload_unverified')
                                prior = json.loads((out/'backup.periodic.json').read_text())
                                self.assertEqual(prior['step'],100)
                                self.assertEqual(prior['remote']['revision'],hub.heads['test/private'])
                            else:
                                self.assertEqual(receipt['status'],'timer_uploaded')
                                self.assertEqual(receipt['remote']['revision'],hub.heads['test/private'])
                            captured.append(receipt)
                            hub.fail_upload=False
                        result=update(*args,**kwargs)
                        updates[0]+=1
                        now[0]=1000.+updates[0]
                        if failed and updates[0]==threshold: hub.fail_upload=True
                        return result
                    def record(path,signature,step,*args,**kwargs):
                        writes.append((step,kwargs.get('extra',{}).get('phase')))
                        return save(path,signature,step,*args,**kwargs)
                    with (patch.object(timebox,'monotonic',side_effect=lambda:now[0]),
                          patch.object(timebox,'private_api',side_effect=hub.private_api),
                          patch.object(train,'update',side_effect=clocked),
                          patch.object(train,'checkpoint',side_effect=record)):
                        result=cli.main([*base,'--output',str(out),'--max-steps',str(threshold+1),
                                         '--time-limit',f'{threshold}s','--hf-repo','test/private',
                                         '--hf-upload-every','2',
                                         *(['--async-checkpoint-mib','32'] if threshold==50 else [])],started=1000.)
                    self.assertTrue(result['training_complete'])
                    self.assertEqual(result['step'],threshold+1)
                    self.assertEqual(writes.count((threshold,'train')),1)
                    self.assertEqual(len(captured),1)
                    self.assertEqual(result['checkpoint_timer']['step'],threshold)
                    self.assertFalse((out/'pause.json').exists())
                    uploaded=[]
                    for call in hub.calls:
                        payload=hub.revisions[('test/private',call['revision'])][timebox.remote_path('cpt')]
                        remote=torch.load(io.BytesIO(payload),weights_only=True,map_location='cpu')
                        uploaded.append((remote['step'],remote['extra']['phase']))
                    self.assertEqual(uploaded, [(100,'train'),(151,'publish')] if failed else
                                     [(threshold,'train'),(threshold+1,'publish')])
                    if threshold==50:
                        resumed=root/'resumed'
                        # A new command independently starts its one-shot timer.
                        now[0]=2000.
                        def next_update(*args,**kwargs):
                            result=update(*args,**kwargs);now[0]=2001.;return result
                        with (patch.object(timebox,'monotonic',side_effect=lambda:now[0]),
                              patch.object(train,'update',side_effect=next_update)):
                            summary=cli.main([*base,'--output',str(resumed),'--max-steps','51',
                                              '--resume',str(timer_file),'--checkpoint-after','1s',
                                              '--no-hf-upload'],started=2000.)
                        self.assertEqual(summary['checkpoint_timer']['step'],51)
                        self.assertEqual(summary['checkpoint_timer']['status'],'saved_locally')
                        a,b=[torch.load(x/'checkpoint.pt',weights_only=True,map_location='cpu')
                             for x in (out,resumed)]
                        self.assertEqual(state_digest(a['full']),state_digest(b['full']))
                        self.assertEqual(state_digest(a['optimizer']),state_digest(b['optimizer']))

    @unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers')), 'needs training dependencies')
    def test_insurance_timer_matures_during_regular_upload_and_reuses_receipt(self):
        import torch
        from .test_sft import tiny_model
        with TemporaryDirectory() as td, ExitStack() as st:
            root=Path(td);tiny_model(root/'tiny')
            cli.main(['prepare','sft','--output',str(root/'data')])
            st.enter_context(redirect_stdout(io.StringIO()))
            st.enter_context(patch.dict(os.environ,HF_HUB_OFFLINE='1'))
            st.callback(torch.set_num_threads,torch.get_num_threads())
            torch.set_num_threads(1)
            hub=Hub();now=[1000.]
            commit=hub.create_commit
            def clocked_commit(**kwargs):
                result=commit(**kwargs)
                if len(hub.calls)==1:
                    now[0]=1001.
                return result
            with (patch.object(timebox,'monotonic',side_effect=lambda:now[0]),
                  patch.object(timebox,'private_api',side_effect=hub.private_api),
                  patch.object(hub,'create_commit',side_effect=clocked_commit)):
                result=cli.main(['train','sft','--model',str(root/'tiny'),'--data',str(root/'data'),
                                 '--device','cpu','--max-steps','2','--gradient-accumulation','1',
                                 '--save-every','1','--output',str(root/'run'),'--checkpoint-after','1s',
                                 '--hf-repo','test/private','--no-wandb'],started=1000.)
            self.assertEqual(len(hub.calls),2)
            receipt=json.loads((root/'run/backup.timer.json').read_text())
            self.assertEqual(receipt['step'],1)
            self.assertTrue(receipt['coalesced_periodic'])
            self.assertEqual(receipt['remote']['revision'],hub.calls[0]['revision'])
            self.assertTrue(result['training_complete'])

    @unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers')), 'needs training dependencies')
    def test_insurance_timer_works_without_hub_and_coalesces_terminal_save(self):
        import torch
        from .test_sft import tiny_model
        with TemporaryDirectory() as td, ExitStack() as st:
            root=Path(td);tiny_model(root/'tiny')
            cli.main(['prepare','sft','--output',str(root/'data')])
            st.enter_context(redirect_stdout(io.StringIO()))
            st.enter_context(patch.dict(os.environ, HF_HUB_OFFLINE='1'))
            st.callback(torch.set_num_threads,torch.get_num_threads())
            torch.set_num_threads(1)
            update,save=train.update,train.checkpoint
            now=[1000.]
            writes=[]
            def clocked(*args,**kwargs):
                res=update(*args,**kwargs);now[0]=1001.;return res
            def record(path,signature,step,*args,**kwargs):
                writes.append((step,kwargs['extra']['phase']))
                return save(path,signature,step,*args,**kwargs)
            with (patch.object(timebox,'monotonic',side_effect=lambda:now[0]),
                  patch.object(train,'update',side_effect=clocked),
                  patch.object(train,'checkpoint',side_effect=record),
                  patch.object(timebox,'private_api',side_effect=AssertionError('no Hub access'))):
                result=cli.main(['train','sft','--model',str(root/'tiny'),'--data',str(root/'data'),
                                 '--device','cpu','--max-steps','1','--gradient-accumulation','1',
                                 '--save-every','50','--output',str(root/'run'),'--checkpoint-after','1s',
                                 '--no-hf-upload','--no-wandb'],started=1000.)
            self.assertEqual(writes,[(1,'finalize'),(1,'publish')])
            self.assertEqual(result['checkpoint_timer']['status'],'saved_locally')
            self.assertEqual(result['checkpoint_timer']['phase'],'finalize')
            self.assertTrue(result['training_complete'])

    @unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers')), 'needs training dependencies')
    def test_real_update_upload_once_and_exact_resume(self):
        import torch
        from .test_sft import tiny_model
        with TemporaryDirectory() as td, ExitStack() as st:
            root=Path(td); tiny_model(root/'tiny')
            st.enter_context(redirect_stdout(io.StringIO()))
            st.enter_context(patch.dict(os.environ))
            os.environ.pop('HF_CHECKPOINT_REPO', None)
            cli.main(['prepare','sft','--output',str(root/'split')])
            base=['train','sft','--device','cpu','--model',str(root/'tiny'),'--data',str(root/'split'),
                  '--gradient-accumulation','1','--max-steps','2']
            stopped, resumed, clean=root/'timed',root/'resume',root/'reference'
            hub=Hub(); now=[1000.]
            update=train.update
            def after_update(*args,**kwargs):
                result=update(*args,**kwargs);now[0]=1093.;return result
            st.enter_context(patch.object(timebox,'private_api',side_effect=hub.private_api))
            st.enter_context(patch.object(timebox,'monotonic',side_effect=lambda:now[0]))
            with patch.object(train,'update',side_effect=after_update):
                cli.main([*base,'--output',str(stopped),'--stop-after','100s','--upload-buffer','10s',
                          '--hf-repo','test/private'],started=1000.)
            self.assertEqual(len(hub.calls),1)
            self.assertEqual(hub.source,stopped/'checkpoint.pt')
            receipt=json.loads((stopped/'pause.json').read_text())
            self.assertEqual((receipt['status'],receipt['step'],receipt['elapsed_seconds']),('paused_uploaded',1,93))
            self.assertEqual(receipt['stage'], 'sft')
            self.assert_stage_path(receipt['remote']['path'], 'sft')
            self.assertFalse((stopped/'summary.json').exists())
            cli.main([*base,'--output',str(resumed),'--resume',str(stopped/'checkpoint.pt')])
            cli.main([*base,'--output',str(clean)])
            self.assertEqual(len(hub.calls),1)
            remote_resume=root/'remote-resume'
            # No --model, --gradient-accumulation or --hf-repo on this invocation.
            # The saved state supplies the first two, and the repo supplies the last.
            with patch.object(hub_resume, 'fetch_latest', return_value=stopped/'checkpoint.pt') as fetch:
                cli.main(['train','sft','--device','cpu','--data',str(root/'split'),
                          '--output',str(remote_resume),'--resume','test/private','--max-steps','2'])
            fetch.assert_called_once_with('test/private','sft')
            self.assertEqual(len(hub.calls),2)
            self.assertEqual(hub.calls[-1]['repo_id'],'test/private')
            self.assertEqual([x['path_in_repo'] for x in hub.calls], [timebox.remote_path('sft')]*2)
            a,b,c=[torch.load(p/'checkpoint.pt',weights_only=True,map_location='cpu')
                   for p in [resumed,clean,remote_resume]]
            self.assertEqual(c['step'], 2)
            self.assertEqual(c['signature'], b['signature'])
            for k in b['full']:
                torch.testing.assert_close(c['full'][k], b['full'][k], rtol=0, atol=0)
            self.assertEqual((a['step'],b['step']),(2,2))
            for k in a['full']:
                torch.testing.assert_close(a['full'][k],b['full'][k],rtol=0,atol=0)

    @unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers')), 'needs training dependencies')
    def test_rl_completion_uploads_but_no_signal_does_not(self):
        from training import rl
        from .test_sft import tiny_model
        from .test_sft import two_answer_snapshot

        with TemporaryDirectory() as td, ExitStack() as stack:
            root = Path(td)
            model = root / 'model'
            tiny_model(model)
            two_answer_snapshot(model)
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(patch.dict(os.environ, HF_HUB_OFFLINE='1'))
            os.environ.pop('HF_CHECKPOINT_REPO', None)
            cli.main(['prepare','sft','--output',str(root/'dialogs')])
            cli.main(['prepare','rl','--smoke','--output',str(root/'tasks')])
            cli.main(['train','sft','--device','cpu','--model',str(model),'--data',str(root/'dialogs'),
                      '--output',str(root/'teacher'),
                      '--gradient-accumulation','1','--max-steps','1'])
            common = ['train','rl','--device','cpu','--attention-backend','sdpa','--model',str(model),'--data',str(root/'tasks'),
                      '--init-full',str(root/'teacher'),'--hf-repo','org/private','--max-new-tokens','6',
                      '--group-size','64','--max-steps','1']
            hub = Hub()
            stack.enter_context(patch.object(timebox,'private_api',side_effect=hub.private_api))
            cli.main([*common,'--output',str(root/'rl')])
            self.assertEqual(len(hub.calls),1)
            receipt = json.loads((root/'rl/backup.json').read_text())
            self.assertEqual((receipt['status'],receipt['step'],receipt['stage']),('completed_uploaded',1,'rl'))
            self.assert_stage_path(receipt['remote']['path'], 'rl')
            self.assertEqual(json.loads((root/'rl/run.json').read_text())['signature']['attention_backend'], 'sdpa')
            self.assertGreater(json.loads((root/'rl/summary.json').read_text())['policy_tokens_this_run'],0)
            with patch.object(rl,'rollout',return_value=[]), self.assertRaisesRegex(RuntimeError,'No mixed-reward'):
                cli.main([*common,'--output',str(root/'no-signal')])
            self.assertEqual(len(hub.calls),1)
            self.assertFalse((root/'no-signal/backup.json').exists())
            self.assertEqual(json.loads((root/'no-signal/summary.json').read_text())['status'],'no_signal')

    @unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers')), 'needs training dependencies')
    def test_terminal_budget_and_finalize_only_full_recovery(self):
        import math
        import shutil
        import torch
        from training import full, lineage, prepare_sft, qwen
        from .test_sft import tiny_model

        with TemporaryDirectory() as td, ExitStack() as stack:
            root = Path(td)
            tiny_model(root / 'tiny')
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(patch.dict(os.environ, HF_HUB_OFFLINE='1', KAI_LOG_FORMAT='json'))
            os.environ.pop('HF_CHECKPOINT_REPO', None)
            cli.main(['prepare', 'sft', '--output', str(root / 'split')])
            base = ['train', 'sft', '--device', 'cpu', '--model', str(root / 'tiny'),
                    '--data', str(root / 'split'), '--gradient-accumulation', '1']
            hub = Hub()
            now = [1000.]
            stack.enter_context(patch.object(timebox, 'private_api', side_effect=hub.private_api))
            stack.enter_context(patch.object(timebox, 'monotonic', side_effect=lambda: now[0]))
            real_update = train.update

            def expire_after_update(*args, **kwargs):
                result = real_update(*args, **kwargs)
                now[0] = 1093.
                return result

            with patch.object(train, 'update', side_effect=expire_after_update):
                result = cli.main([*base, '--max-steps', '1', '--output', str(root / 'terminal'),
                                   '--stop-after', '100s', '--upload-buffer', '10s',
                                   '--hf-repo', 'org/private'], started=1000.)
            self.assertEqual(result['step'], 1)
            self.assertTrue((root / 'terminal/summary.json').is_file())
            self.assertFalse((root / 'terminal/pause.json').exists())
            self.assertEqual(json.loads((root / 'terminal/backup.json').read_text())['status'],
                             'completed_uploaded')

            # A terminal all-skipped attempt is an error, never a successful pause/upload.
            def fail_expired_update(*args, **kwargs):
                now[0] = 1093.
                raise train.NonFiniteLoss('injected terminal bad batch')

            uploads = len(hub.calls)
            now[0] = 1000.
            with (patch.object(train, 'update', side_effect=fail_expired_update),
                  self.assertRaisesRegex(RuntimeError, 'No successful optimizer updates')):
                cli.main([*base, '--epochs', '1', '--batch-size', '100', '--skip-bad-batch',
                          '--output', str(root / 'no-updates'), '--stop-after', '100s',
                          '--upload-buffer', '10s', '--hf-repo', 'org/private'], started=1000.)
            self.assertEqual(len(hub.calls), uploads)
            self.assertFalse((root / 'no-updates/summary.json').exists())
            self.assertFalse((root / 'no-updates/pause.json').exists())
            self.assertFalse((root / 'no-updates/backup.json').exists())
            self.assertTrue((root / 'no-updates/failure.json').is_file())
            state = torch.load(root / 'no-updates/checkpoint.pt', weights_only=True, map_location='cpu')
            self.assertEqual(state['extra']['phase'], 'no_updates')
            now[0] = 1000.

            # Interrupt final validation after the terminal, unpublished checkpoint is durable.
            real_validate = train.validate
            validation_calls = [0]
            def interrupt_final_validation(*args, **kwargs):
                validation_calls[0] += 1
                if validation_calls[0] == 2:
                    raise RuntimeError('final validation interrupted')
                return real_validate(*args, **kwargs)

            interrupted = root / 'interrupted'
            with (patch.object(train, 'validate', side_effect=interrupt_final_validation),
                  self.assertRaisesRegex(RuntimeError, 'final validation interrupted')):
                cli.main([*base, '--max-steps', '1', '--output', str(interrupted)])
            self.assertFalse((interrupted / 'summary.json').exists())
            state = torch.load(interrupted / 'checkpoint.pt', weights_only=True, map_location='cpu')
            self.assertEqual((state['step'], state['extra']['attempt']), (1, 1))
            self.assertEqual(state['extra']['phase'], 'finalize')
            source_state = state
            source_bytes = (interrupted / 'checkpoint.pt').read_bytes()

            # A marked terminal checkpoint resumes directly into finalization: one validation,
            # no initial validation and no optimizer update.
            recovered = root / 'recovered'
            with (patch.object(train, 'update', side_effect=AssertionError('unexpected update')),
                  patch.object(train, 'validate', side_effect=real_validate) as validated):
                recovered_summary = cli.main([*base, '--max-steps', '1', '--output', str(recovered),
                                              '--resume', str(interrupted / 'checkpoint.pt'),
                                              '--hf-repo', 'org/private'])
            self.assertEqual(validated.call_count, 1)
            self.assertTrue(recovered_summary['finalize_only'])
            self.assertTrue(recovered_summary['training_complete'])
            self.assertEqual((recovered_summary['start_step'], recovered_summary['step']), (1, 1))
            self.assertEqual(recovered_summary['supervised_tokens_this_run'], 0)
            self.assertIsNone(recovered_summary['validation_loss_before'])
            self.assertTrue(math.isfinite(recovered_summary['validation_loss_after']))
            recovered_state = torch.load(recovered / 'checkpoint.pt', weights_only=True, map_location='cpu')
            self.assertEqual(recovered_state['extra']['phase'], 'publish')
            torch.testing.assert_close(recovered_state['full'], source_state['full'], rtol=0, atol=0)
            torch.testing.assert_close(recovered_state['optimizer'], source_state['optimizer'], rtol=0, atol=0)
            self.assertEqual(recovered_state['scaler'], source_state['scaler'])
            self.assertEqual((interrupted / 'checkpoint.pt').read_bytes(), source_bytes)
            self.assertFalse((interrupted / 'summary.json').exists())
            tok = qwen.load_tokenizer(str(root / 'tiny'))
            parent = full.inspect(recovered, 'qat', str(root / 'tiny'), None, tok,
                                  lineage.snapshot(str(root / 'tiny')))
            self.assertEqual(parent['step'], 1)
            state = torch.load(recovered / 'checkpoint.pt', weights_only=True, map_location='cpu')
            state['extra']['phase'] = 'no_updates'
            torch.save(state, recovered / 'checkpoint.pt')
            tampered = json.loads((recovered / 'summary.json').read_text(encoding='utf-8'))
            tampered['checkpoint_sha256'] = prepare_sft.file_hash(recovered / 'checkpoint.pt')
            train.write_json(recovered / 'summary.json', tampered)
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                full.inspect(recovered, 'qat', str(root / 'tiny'), None, tok,
                             lineage.snapshot(str(root / 'tiny')))

            # The explicit flag is rejected when updates remain.
            with self.assertRaisesRegex(ValueError, 'current epoch/step limit'):
                cli.main([*base, '--max-steps', '2', '--finalize-only', '--output', str(root / 'invalid'),
                          '--resume', str(interrupted / 'checkpoint.pt')])

            # A crash after the publish-phase checkpoint but before summary.json is
            # explicitly recoverable, never automatically published twice.
            real_write_json = train.write_json
            def crash_summary(path, obj):
                if path.name == 'summary.json':
                    raise RuntimeError('summary write interrupted')
                return real_write_json(path, obj)

            publish_crash = root / 'publish-crash'
            with (patch.object(train, 'write_json', side_effect=crash_summary),
                  self.assertRaisesRegex(RuntimeError, 'summary write interrupted')):
                cli.main([*base, '--max-steps', '1', '--output', str(publish_crash)])
            state = torch.load(publish_crash / 'checkpoint.pt', weights_only=True, map_location='cpu')
            self.assertEqual(state['extra']['phase'], 'publish')
            with self.assertRaisesRegex(ValueError, 'ready for publication'):
                cli.main([*base, '--max-steps', '1', '--output', str(root / 'publish-auto'),
                          '--resume', str(publish_crash / 'checkpoint.pt')])
            with patch.object(train, 'update', side_effect=AssertionError('unexpected update')):
                publish_summary = cli.main([*base, '--max-steps', '1', '--finalize-only',
                                            '--output', str(root / 'publish-recovered'),
                                            '--resume', str(publish_crash / 'checkpoint.pt')])
            self.assertTrue(publish_summary['finalize_only'])

            # Legacy checkpoints have no phase markers and therefore require an explicit choice.
            legacy = root / 'legacy'
            legacy.mkdir()
            shutil.copyfile(interrupted / 'run.json', legacy / 'run.json')
            state = torch.load(interrupted / 'checkpoint.pt', weights_only=True, map_location='cpu')
            state['extra'] = {k: v for k, v in state['extra'].items()
                              if k not in ('phase', 'attempt')}
            torch.save(state, legacy / 'checkpoint.pt')
            with self.assertRaisesRegex(ValueError, '--finalize-only'):
                cli.main([*base, '--max-steps', '1', '--output', str(root / 'legacy-auto'),
                          '--resume', str(legacy / 'checkpoint.pt')])
            with patch.object(train, 'update', side_effect=AssertionError('unexpected update')):
                legacy_summary = cli.main([*base, '--max-steps', '1', '--finalize-only',
                                           '--output', str(root / 'legacy-recovered'),
                                           '--resume', str(legacy / 'checkpoint.pt'),
                                           '--hf-repo', 'org/private'])
            self.assertTrue(legacy_summary['finalize_only'])
            self.assertEqual(legacy_summary['step'], 1)

            # Every full-training stage uses the same zero-update recovery path.
            cli.main(['prepare', 'cpt', '--smoke', '--output', str(root / 'cpt')])
            stage_bases = {
                'cpt': ['train', 'cpt', '--device', 'cpu', '--model', str(root / 'tiny'),
                        '--data', str(root / 'cpt'), '--max-length', '32',
                        '--gradient-accumulation', '1', '--max-steps', '1'],
                'qat': ['train', 'qat', '--device', 'cpu', '--model', str(root / 'tiny'),
                        '--data', str(root / 'split'), '--init-full', str(root / 'terminal'),
                        '--gradient-accumulation', '1', '--max-steps', '1'],
            }
            for stage, stage_base in stage_bases.items():
                with self.subTest(stage=stage):
                    validation_calls[0] = 0
                    stage_interrupted = root / f'{stage}-interrupted'
                    with (patch.object(train, 'validate', side_effect=interrupt_final_validation),
                          self.assertRaisesRegex(RuntimeError, 'final validation interrupted')):
                        cli.main([*stage_base, '--output', str(stage_interrupted)])
                    stage_state = torch.load(stage_interrupted / 'checkpoint.pt', weights_only=True,
                                             map_location='cpu')
                    self.assertEqual(stage_state['extra']['phase'], 'finalize')
                    with patch.object(train, 'update', side_effect=AssertionError('unexpected update')):
                        stage_summary = cli.main([
                            *stage_base, '--output', str(root / f'{stage}-recovered'), '--resume',
                            str(stage_interrupted / 'checkpoint.pt'),
                        ])
                    self.assertTrue(stage_summary['finalize_only'])
                    self.assertEqual(stage_summary['step'], 1)
                    recovered_state = torch.load(root / f'{stage}-recovered' / 'checkpoint.pt',
                                                 weights_only=True, map_location='cpu')
                    self.assertEqual(recovered_state['extra']['phase'], 'publish')
                    self.assertEqual(recovered_state['signature']['stage'], stage)
                    if stage == 'qat':
                        self.assertIn('quantization', recovered_state['signature'])

            self.assertEqual(len(hub.calls), 3)

    @unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers')), 'needs training dependencies')
    def test_terminal_budget_and_finalize_only_rl_recovery(self):
        import shutil
        import torch
        from training import full, lineage, prepare_sft, prepare_stage, qwen, rl, sft
        from .test_sft import tiny_model

        with TemporaryDirectory() as td, ExitStack() as stack:
            root = Path(td)
            snapshot = root / 'snapshot'
            tiny_model(snapshot)
            tok = qwen.load_tokenizer(str(snapshot))
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(patch.dict(os.environ, HF_HUB_OFFLINE='1', KAI_LOG_FORMAT='json'))
            os.environ.pop('HF_CHECKPOINT_REPO', None)
            source = root / 'raw.jsonl'
            source.write_text(''.join(json.dumps(dict(prompt=q, answer='7')) + '\n'
                                      for q in ('一週幾天？', '七是幾？', '五加二？', '四加三？')))
            tasks = root / 'tasks'
            prepare_stage.prepare('rl', tasks, [source])
            split = root / 'split'
            prepare_sft.main(['--output', str(split)])
            parent = root / 'parent'
            sft.main(['--model', str(snapshot), '--device', 'cpu',
                      '--train', str(split / 'train.jsonl'), '--validation', str(split / 'validation.jsonl'),
                      '--gradient-accumulation', '1', '--max-steps', '1', '--output', str(parent)])
            base = ['train', 'rl', '--device', 'cpu', '--model', str(snapshot), '--data', str(tasks),
                    '--init-full', str(parent), '--max-new-tokens', '3', '--group-size', '2', '--epochs', '2']
            yes, no = [tok.encode(s, add_special_tokens=False) + [tok.eos_token_id] for s in '78']
            replies = iter(())
            def mixed(model, tokenizer, prompt, device, budget, *, sample):
                return next(replies) if sample else yes

            hub = Hub()
            now = [1000.]
            stack.enter_context(patch.object(timebox, 'private_api', side_effect=hub.private_api))
            stack.enter_context(patch.object(timebox, 'monotonic', side_effect=lambda: now[0]))
            real_policy = rl.policy_step
            def expire_after_policy(*args, **kwargs):
                result = real_policy(*args, **kwargs)
                now[0] = 1093.
                return result

            replies = iter([no, no] + [yes, no] * 8)
            with (patch.object(rl, 'rollout', side_effect=mixed),
                  patch.object(rl, 'policy_step', side_effect=expire_after_policy)):
                result = cli.main([*base, '--max-steps', '1', '--output', str(root / 'terminal'),
                                   '--stop-after', '100s', '--upload-buffer', '10s',
                                   '--hf-repo', 'org/private'], started=1000.)
            self.assertEqual((result['step'], result['attempts']), (1, 2))
            self.assertTrue((root / 'terminal/summary.json').is_file())
            self.assertFalse((root / 'terminal/pause.json').exists())

            uploads = len(hub.calls)
            rollout_calls = [0]
            def equal_reward_until_deadline(model, tokenizer, prompt, device, budget, *, sample):
                if not sample:
                    return yes
                rollout_calls[0] += 1
                if rollout_calls[0] == 6:
                    now[0] = 1093.
                return no

            now[0] = 1000.
            with (patch.object(rl, 'rollout', side_effect=equal_reward_until_deadline),
                  self.assertRaisesRegex(RuntimeError, 'No mixed-reward groups')):
                cli.main([*base, '--epochs', '1', '--max-steps', '1', '--output', str(root / 'no-signal'),
                          '--stop-after', '100s', '--upload-buffer', '10s',
                          '--hf-repo', 'org/private'], started=1000.)
            self.assertEqual(len(hub.calls), uploads)
            self.assertFalse((root / 'no-signal/pause.json').exists())
            self.assertFalse((root / 'no-signal/backup.json').exists())
            self.assertFalse((root / 'no-signal/checkpoint.pt').exists())
            self.assertEqual(json.loads((root / 'no-signal/summary.json').read_text())['status'], 'no_signal')
            now[0] = 1000.

            real_evaluate = rl.evaluate
            evaluation_calls = [0]
            def interrupt_final_evaluation(*args, **kwargs):
                evaluation_calls[0] += 1
                if evaluation_calls[0] == 2:
                    raise RuntimeError('final evaluation interrupted')
                return real_evaluate(*args, **kwargs)

            interrupted = root / 'interrupted'
            replies = iter([no, no] + [yes, no] * 8)
            with (patch.object(rl, 'rollout', side_effect=mixed),
                  patch.object(rl, 'evaluate', side_effect=interrupt_final_evaluation),
                  self.assertRaisesRegex(RuntimeError, 'final evaluation interrupted')):
                cli.main([*base, '--max-steps', '1', '--output', str(interrupted)])
            state = torch.load(interrupted / 'checkpoint.pt', weights_only=True, map_location='cpu')
            self.assertEqual((state['step'], state['extra']['attempts']), (1, 2))
            self.assertEqual(state['extra']['phase'], 'finalize')
            source_state = state
            source_bytes = (interrupted / 'checkpoint.pt').read_bytes()

            metric = dict(n=1, exact=1., ended=1.)
            recovered = root / 'recovered'
            with (patch.object(rl, 'evaluate', return_value=metric) as evaluated,
                  patch.object(rl, 'rollout', side_effect=AssertionError('unexpected rollout')),
                  patch.object(rl, 'policy_step', side_effect=AssertionError('unexpected policy update')),
                  patch.object(rl.wsd, 'apply', side_effect=AssertionError('unexpected schedule advance'))):
                recovered_summary = cli.main([*base, '--max-steps', '1', '--output', str(recovered),
                                              '--resume', str(interrupted / 'checkpoint.pt'),
                                              '--hf-repo', 'org/private'])
            self.assertEqual(evaluated.call_count, 1)
            self.assertTrue(recovered_summary['finalize_only'])
            self.assertEqual((recovered_summary['start_step'], recovered_summary['step']), (1, 1))
            self.assertEqual(recovered_summary['attempts'], 2)
            self.assertEqual(recovered_summary['policy_tokens_this_run'], 0)
            self.assertIsNone(recovered_summary['validation_before'])
            self.assertEqual(recovered_summary['validation_after'], metric)
            recovered_state = torch.load(recovered / 'checkpoint.pt', weights_only=True, map_location='cpu')
            self.assertEqual(recovered_state['extra']['phase'], 'publish')
            torch.testing.assert_close(recovered_state['full'], source_state['full'], rtol=0, atol=0)
            torch.testing.assert_close(recovered_state['optimizer'], source_state['optimizer'], rtol=0, atol=0)
            self.assertEqual(recovered_state['scaler'], source_state['scaler'])
            self.assertEqual((interrupted / 'checkpoint.pt').read_bytes(), source_bytes)
            self.assertFalse((interrupted / 'summary.json').exists())
            parent_info = full.inspect(recovered, 'qat', str(snapshot), None, tok,
                                       lineage.snapshot(str(snapshot)))
            self.assertEqual(parent_info['step'], 1)

            # RL has the same explicit publish-phase crash recovery path.
            real_write_json = rl.sft.write_json
            def crash_rl_summary(path, obj):
                if path.name == 'summary.json':
                    raise RuntimeError('RL summary write interrupted')
                return real_write_json(path, obj)

            publish_crash = root / 'publish-crash'
            replies = iter([no, no] + [yes, no] * 8)
            with (patch.object(rl, 'rollout', side_effect=mixed),
                  patch.object(rl.sft, 'write_json', side_effect=crash_rl_summary),
                  self.assertRaisesRegex(RuntimeError, 'RL summary write interrupted')):
                cli.main([*base, '--max-steps', '1', '--output', str(publish_crash)])
            state = torch.load(publish_crash / 'checkpoint.pt', weights_only=True, map_location='cpu')
            self.assertEqual(state['extra']['phase'], 'publish')
            with self.assertRaisesRegex(ValueError, 'ready for publication'):
                cli.main([*base, '--max-steps', '1', '--output', str(root / 'publish-auto'),
                          '--resume', str(publish_crash / 'checkpoint.pt')])
            with (patch.object(rl, 'evaluate', return_value=metric),
                  patch.object(rl, 'rollout', side_effect=AssertionError('unexpected rollout')),
                  patch.object(rl, 'policy_step', side_effect=AssertionError('unexpected policy update'))):
                publish_summary = cli.main([*base, '--max-steps', '1', '--finalize-only',
                                            '--output', str(root / 'publish-recovered'),
                                            '--resume', str(publish_crash / 'checkpoint.pt')])
            self.assertTrue(publish_summary['finalize_only'])
            self.assertEqual(publish_summary['attempts'], 2)

            # Legacy RL is recoverable only when its independent attempts cursor survives.
            legacy = root / 'legacy'
            legacy.mkdir()
            shutil.copyfile(interrupted / 'run.json', legacy / 'run.json')
            state = torch.load(interrupted / 'checkpoint.pt', weights_only=True, map_location='cpu')
            state['extra'].pop('phase')
            torch.save(state, legacy / 'checkpoint.pt')
            with self.assertRaisesRegex(ValueError, '--finalize-only'):
                cli.main([*base, '--max-steps', '1', '--output', str(root / 'legacy-auto'),
                          '--resume', str(legacy / 'checkpoint.pt')])
            with (patch.object(rl, 'evaluate', return_value=metric),
                  patch.object(rl, 'rollout', side_effect=AssertionError('unexpected rollout')),
                  patch.object(rl, 'policy_step', side_effect=AssertionError('unexpected policy update'))):
                legacy_summary = cli.main([*base, '--max-steps', '1', '--finalize-only',
                                           '--output', str(root / 'legacy-recovered'),
                                           '--resume', str(legacy / 'checkpoint.pt')])
            self.assertTrue(legacy_summary['finalize_only'])
            self.assertEqual(legacy_summary['attempts'], 2)

            state = torch.load(legacy / 'checkpoint.pt', weights_only=True, map_location='cpu')
            state['extra'].pop('attempts')
            torch.save(state, legacy / 'checkpoint.pt')
            with self.assertRaisesRegex(ValueError, 'no attempts cursor'):
                cli.main([*base, '--max-steps', '1', '--finalize-only',
                          '--output', str(root / 'legacy-no-cursor'),
                          '--resume', str(legacy / 'checkpoint.pt')])
            self.assertEqual(len(hub.calls), 2)

    def test_timer_rank_zero_decision_and_failed_upload_are_shared_with_peer(self):
        import torch

        with TemporaryDirectory() as td, ExitStack() as stack:
            out=Path(td)
            (out/'run.json').write_text(json.dumps({'signature':{'stage':'cpt'}}))
            path=out/'checkpoint.pt'
            torch.save(dict(signature=dict(stage='cpt',method='full'),step=50,
                            extra=dict(attempt=50,phase='train')),path)
            original=path.read_bytes()
            hub=Hub()
            hub.fail_upload=True
            zero,peer=SimpleNamespace(rank=0),SimpleNamespace(rank=1)
            a,b=timebox.CheckpointTimer(1000.,50.),timebox.CheckpointTimer(2000.,50.)
            flag,message=[],[]
            def broadcast(tensor,src):
                self.assertEqual(src,0)
                if not flag:flag.append(tensor.clone())
                else:tensor.copy_(flag[0])
            def broadcast_object(items,src):
                self.assertEqual(src,0)
                if not message:message.append(items[0])
                else:items[0]=message[0]
            stack.enter_context(patch.object(timebox,'private_api',side_effect=hub.private_api))
            stack.enter_context(patch.object(timebox,'monotonic',return_value=1050.))
            stack.enter_context(patch('torch.distributed.broadcast',side_effect=broadcast))
            stack.enter_context(patch('torch.distributed.broadcast_object_list',side_effect=broadcast_object))
            self.assertTrue(a.requested(zero,torch.device('cpu')))
            self.assertTrue(b.requested(peer,torch.device('cpu')))  # peer's clock is not due
            first=a.publish(out,'test/private',50,50,'train',group=zero)
            second=b.publish(out,'test/private',50,50,'train',group=peer)
            self.assertEqual(first,second)
            self.assertEqual(first['status'],'upload_unverified')
            self.assertEqual(path.read_bytes(),original)
            self.assertFalse(a.requested(zero,torch.device('cpu')))
            self.assertFalse(b.requested(peer,torch.device('cpu')))
            self.assertEqual(len(flag),1)
            self.assertEqual(len(message),1)

    @unittest.skipUnless(os.environ.get('GITHUB_ACTIONS') == 'true' or os.environ.get('KAI_TEST_DISTRIBUTED') == '1',
                         'requires a runner allowing Gloo sockets')
    def test_two_rank_insurance_timer_upload_failure_and_continuation(self):
        import torch
        from .test_sft import tiny_model

        with TemporaryDirectory() as td:
            root=Path(td)
            tiny_model(root/'tiny')
            cli.main(['prepare','sft','--output',str(root/'data')])
            worker=root/'timer_worker.py'
            worker.write_text(textwrap.dedent("""
                import json, os, sys, torch
                from pathlib import Path
                from training import timebox, train
                from tests.fake_hub import Hub
                now=[1000.]
                timebox.monotonic=lambda:now[0]
                os.environ[timebox.ORIGIN]='1000'
                rank=int(os.environ['RANK'])
                output=Path(sys.argv[sys.argv.index('--output')+1])
                class RankHub(Hub):
                    def create_commit(self, **kwargs):
                        assert rank==0
                        state=torch.load(output/'checkpoint.pt',map_location='cpu',weights_only=True,mmap=True)
                        step,phase=state['step'],state['extra']['phase']
                        with (output/'upload-attempts.jsonl').open('a') as stream:
                            print(json.dumps([step,phase]),file=stream)
                        if step==1:
                            raise ConnectionError('injected timer upload failure')
                        return super().create_commit(**kwargs)
                timebox.private_api=RankHub().private_api
                update,checkpoint,run=train.update,train.checkpoint,train.train
                writes=[]
                def clocked(*args,**kwargs):
                    result=update(*args,**kwargs);now[0]+=1. if rank==0 else .1;return result
                def save(path,signature,step,*args,**kwargs):
                    result=checkpoint(path,signature,step,*args,**kwargs)
                    writes.append([step,kwargs['extra']['phase']]);return result
                def observe(args,stack):
                    result=run(args,stack)
                    (output/f'rank-{rank}-result.json').write_text(json.dumps(
                        {'timer':args.checkpoint_timer.event,'writes':writes}))
                    return result
                train.update,train.checkpoint,train.train=clocked,save,observe
                train.main(sys.argv[1:],stage='sft')
            """))
            env={**os.environ,'HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                 'GLOO_SOCKET_IFNAME':'lo',
                 'PYTHONPATH':str(Path(__file__).resolve().parents[1])+os.pathsep+os.environ.get('PYTHONPATH','')}
            for mode in ('ddp','fsdp2'):
                with self.subTest(mode=mode):
                    out=root/mode
                    proc=run_command([sys.executable,'-m','torch.distributed.run','--standalone',
                        '--nproc-per-node=2',str(worker),'--'+mode,'--device','cpu','--model','tiny',
                        '--data','data','--output',str(out),'--time-limit','1s','--hf-repo','test/private',
                        '--hf-upload-every','2','--save-every','1','--gradient-accumulation','1',
                        '--max-steps','2','--eval-every','0','--no-data-cache','--no-wandb'],
                        cwd=root,env=env,capture_output=True,text=True,timeout=180)
                    self.assertEqual(proc.returncode,0,(proc.stdout+proc.stderr)[-7000:])
                    events=[json.loads((out/f'rank-{rank}-result.json').read_text()) for rank in (0,1)]
                    self.assertEqual(events[0]['timer'],events[1]['timer'])
                    self.assertEqual(events[0]['timer']['status'],'upload_unverified')
                    for event in events:
                        self.assertEqual(event['writes'].count([1,'train']),1)
                        self.assertEqual(event['writes'][-1],[2,'publish'])
                    self.assertEqual([json.loads(line) for line in
                                      (out/'upload-attempts.jsonl').read_text().splitlines()],
                                     [[1,'train'],[2,'publish']])
                    self.assertEqual(torch.load(out/'checkpoint.pt',weights_only=True,map_location='cpu')['step'],2)
                    self.assertTrue(json.loads((out/'summary.json').read_text())['training_complete'])

    @unittest.skipUnless(os.environ.get('GITHUB_ACTIONS') == 'true', 'requires a runner allowing Gloo sockets')
    def test_real_ddp_only_rank_zero_uploads_at_pause_or_completion(self):
        from .test_sft import tiny_model
        with TemporaryDirectory() as td:
            root = Path(td)
            tiny_model(root/'tiny')
            cli.main(['prepare','sft','--output',str(root/'data')])
            worker = root/'worker.py'
            worker.write_text(textwrap.dedent("""
                import json, os, sys
                from pathlib import Path
                from types import SimpleNamespace
                import training.timebox as b
                from training import train
                now = [1000.]
                b.monotonic = lambda: now[0]
                os.environ[b.ORIGIN] = '1000'
                from tests.fake_hub import Hub
                class RankHub(Hub):
                    def create_commit(self, **kwargs):
                        assert os.environ['RANK'] == '0'
                        result = super().create_commit(**kwargs)
                        self.source.with_name('unique-upload').open('x').close()
                        return result
                b.private_api = RankHub().private_api
                update = train.update
                def clocked(*args, **kwargs):
                    result = update(*args, **kwargs)
                    now[0] += 95
                    return result
                train.update = clocked
                train.main(sys.argv[1:], stage='sft')
            """))
            for name, budget, receipt_file, status, step, max_steps, completed in (
                    ('paused', ['--stop-after','100','--upload-buffer','10'],
                     'pause.json', 'paused_uploaded', 1, 2, False),
                    ('completed', [], 'backup.json', 'completed_uploaded', 2, 2, True),
                    ('terminal-budget', ['--stop-after','100','--upload-buffer','10'],
                     'backup.json', 'completed_uploaded', 1, 1, True)):
                with self.subTest(name=name):
                    proc = run_command([sys.executable, '-m', 'torch.distributed.run',
                        '--standalone', '--nproc-per-node=2', str(worker), '--ddp', '--device', 'cpu',
                        '--model', 'tiny', '--data', 'data', '--output', name, *budget,
                        '--hf-repo','org/private', '--gradient-accumulation','1',
                        '--max-steps',str(max_steps)],
                        cwd=root, env={**os.environ, 'HF_HUB_OFFLINE':'1', 'OMP_NUM_THREADS':'1',
                                       'PYTHONPATH':str(Path(__file__).resolve().parents[1])},
                        capture_output=True, text=True, timeout=180)
                    self.assertEqual(proc.returncode,0,(proc.stdout+proc.stderr)[-3000:])
                    self.assertTrue((root/name/'unique-upload').is_file())
                    receipt = json.loads((root/name/receipt_file).read_text())
                    self.assertEqual((receipt['status'],receipt['step'],receipt['stage']),(status,step,'sft'))
                    self.assert_stage_path(receipt['remote']['path'], 'sft')
                    self.assertEqual((root/name/'summary.json').exists(), completed)


if __name__=='__main__':
    unittest.main()
