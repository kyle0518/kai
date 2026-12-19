"""Private upload behavior is exercised with a fake Hub; never contacts the user's account."""
import io
import json
import os
import subprocess
import sys
import textwrap
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import cli, hub_resume, timebox, train


class Hub:
    def __init__(self):
        self.calls = []
        self.source = None
    def upload_file(self, **kwargs):
        self.calls.append(kwargs)
        self.source = Path(kwargs['path_or_fileobj'])
        return SimpleNamespace(oid='fake-commit')
    def get_paths_info(self, repo, paths, *, revision, repo_type):
        assert revision == 'fake-commit' and repo_type == 'model'
        return [SimpleNamespace(path=paths[0], size=self.source.stat().st_size)]


class BudgetTests(unittest.TestCase):
    def assert_stage_path(self, path, stage):
        self.assertRegex(path, rf'^kai-checkpoints/{stage}/latest/{stage}-checkpoint\.pt$')

    def test_durations_and_refuse_public_or_unconfigured_upload(self):
        self.assertEqual([timebox.seconds(x) for x in ('2h','30m','00:03:15','2.5s')],[7200,1800,195,2.5])
        from argparse import ArgumentTypeError
        for bad in ('-1','0','12:68:00','nan','infinity'):
            with self.assertRaises(ArgumentTypeError):
                timebox.seconds(bad)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()), patch.dict(os.environ):
            os.environ.pop('KAI_HF_REPO', None)
            os.environ.pop('HF_CHECKPOINT_REPO', None)
            cli.main(['train','cpt','--time-limit','1h','--data','does-not-exist','--output','nothing'])
        with TemporaryDirectory() as td:
            f = Path(td)/'checkpoint.pt'; f.write_bytes(b'example')
            with patch('huggingface_hub.HfApi') as api, self.assertRaisesRegex(ValueError,'PRIVATE'):
                api.return_value.repo_info.return_value.private = False
                timebox.upload(f, 'example/private', 'test/checkpoint.pt')
            api.return_value.upload_file.assert_not_called()

    def test_checkpoint_environment_name_and_precedence(self):
        from argparse import ArgumentParser

        p = ArgumentParser()
        timebox.add_options(p)
        p.add_argument('--dry-run', action='store_true')

        def settings(*flags):
            return timebox.configure(p, p.parse_args(flags), 0)[0]

        with patch.dict(os.environ, {'KAI_HF_REPO': 'org/old'}, clear=True):
            self.assertEqual(settings(), 'org/old')
            with patch.dict(os.environ, HF_CHECKPOINT_REPO='org/new'):
                self.assertEqual(settings(), 'org/new')
                self.assertEqual(settings('--hf-repo', 'org/direct'), 'org/direct')
                self.assertIsNone(settings('--no-hf-upload'))
            with patch.dict(os.environ, HF_CHECKPOINT_REPO=''):
                self.assertIsNone(settings())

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
            with patch.object(timebox,'private_api',return_value=hub):
                cli.main(['upload-checkpoint','--checkpoint',str(root/'checkpoint.pt'),'--hf-repo','org/private','--stage','cpt'])
            self.assertEqual(len(hub.calls),1)
            receipt = json.loads((root/'checkpoint-upload.json').read_text())
            self.assertEqual((receipt['revision'],receipt['stage']),('fake-commit','cpt'))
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
            stack.enter_context(patch.object(timebox,'private_api',return_value=hub))
            for i, stage in enumerate(('cpt','sft','rl','qat','cpt')):
                run = root/f'run-{i}'
                run.mkdir()
                (run/'checkpoint.pt').write_bytes(b'local checkpoint')
                timebox.complete(run, 'org/private', 1, stage=stage)
                receipt = json.loads((run/'backup.json').read_text())
                self.assertEqual(receipt['stage'], stage)
                self.assert_stage_path(receipt['remote']['path'], stage)
                self.assertEqual((run/'checkpoint.pt').read_bytes(), b'local checkpoint')
            paths = [call['path_in_repo'] for call in hub.calls]
            self.assertEqual(len(paths),5)
            self.assertEqual(len(set(paths)),4)
            self.assertEqual(paths[0], paths[4])

    def test_retry_infers_stage_refuses_conflicts_and_requires_stage_when_detached(self):
        with TemporaryDirectory() as td, ExitStack() as stack:
            root = Path(td)
            (root/'checkpoint.pt').write_bytes(b'checkpoint')
            command = ['upload-checkpoint','--checkpoint',str(root/'checkpoint.pt'),
                       '--hf-repo','org/private']
            hub = Hub()
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(redirect_stderr(io.StringIO()))
            stack.enter_context(patch.object(timebox,'private_api',return_value=hub))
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
                  patch.object(hub_resume, '_defaults', return_value=['--architecture', 'loopres'])):
                args = hub_resume.prepare_cli('cpt', flags)
                self.assertEqual(args, ['--resume='+str(path), '--data', 'split', '--output', 'new',
                                        '--architecture', 'loopres', '--hf-repo', 'org/checkpoints'])
                fetch.assert_called_once_with('org/checkpoints', 'cpt')
                with self.assertRaisesRegex(ValueError, 'same repo'):
                    hub_resume.prepare_cli('cpt', [*flags, '--hf-repo', 'org/other'])
                self.assertFalse('--hf-repo' in hub_resume.prepare_cli('cpt', [*flags, '--no-hf-upload']))
                local = ['--resume', str(path)]
                self.assertEqual(hub_resume.prepare_cli('cpt', local), local)

    def test_repo_fetch_is_pinned_and_legacy_uses_commit_date_not_uuid(self):
        from datetime import datetime, timezone
        with TemporaryDirectory() as td:
            local = Path(td) / 'checkpoint.pt'
            local.write_bytes(b'checkpoint')
            revision = 'a' * 40
            api = unittest.mock.Mock()
            latest = timebox.remote_path('sft')
            api.get_paths_info.return_value = [SimpleNamespace(path=latest, size=10)]
            with (patch.object(timebox, 'private_api', return_value=(api, SimpleNamespace(sha=revision))),
                  patch('huggingface_hub.hf_hub_download', return_value=str(local)) as download,
                  redirect_stdout(io.StringIO())):
                self.assertEqual(hub_resume.fetch_latest('org/private', 'sft'), local)
                download.assert_called_once_with(repo_id='org/private', filename=latest, revision=revision,
                                                 repo_type='model', token=True)
                api.list_repo_tree.assert_not_called()
                api.get_paths_info.return_value = []
                newest = SimpleNamespace(path='kai-checkpoints/sft/'+('1'*32)+'/sft-checkpoint.pt', size=10,
                                         last_commit=SimpleNamespace(date=datetime(2026, 1, 2, tzinfo=timezone.utc)))
                oldest = SimpleNamespace(path='kai-checkpoints/sft/'+('f'*32)+'/sft-checkpoint.pt', size=10,
                                         last_commit=SimpleNamespace(date=datetime(2026, 1, 1, tzinfo=timezone.utc)))
                api.list_repo_tree.return_value = [oldest, newest]
                hub_resume.fetch_latest('org/private', 'sft')
                self.assertEqual(download.call_args.kwargs['filename'], newest.path)
                self.assertEqual(download.call_args.kwargs['revision'], revision)
                oldest.last_commit.date = newest.last_commit.date
                with self.assertRaisesRegex(ValueError, 'Cannot safely choose'):
                    hub_resume.fetch_latest('org/private', 'sft')

    def test_dry_run_rejects_explicit_upload_options(self):
        with patch.dict(os.environ, HF_CHECKPOINT_REPO='org/default'), redirect_stderr(io.StringIO()):
            for flags in (['--hf-repo', 'org/private'], ['--time-limit', '100s'],
                          ['--upload-buffer', '10s']):
                with self.subTest(flags=flags), self.assertRaises(SystemExit), patch.object(
                        timebox, 'private_api', side_effect=AssertionError):
                    cli.main(['train', 'sft', '--data', 'unused', '--dry-run', *flags])

    @unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers','peft')), 'needs training dependencies')
    def test_ordinary_training_backup_opt_in_and_precedence(self):
        import torch
        from .test_sft import tiny_model

        with TemporaryDirectory() as td, ExitStack() as stack:
            root = Path(td)
            tiny_model(root / 'tiny')
            console = stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(patch.dict(os.environ, HF_HUB_OFFLINE='1'))
            os.environ.pop('KAI_HF_REPO', None)
            os.environ.pop('HF_CHECKPOINT_REPO', None)
            cli.main(['prepare','sft','--output',str(root/'split')])
            base = ['train', 'sft', '--device', 'cpu', '--model', str(root/'tiny'),
                    '--data', str(root/'split'), '--gradient-accumulation', '1', '--max-steps', '1']
            hub = Hub()
            api = stack.enter_context(patch.object(timebox, 'private_api', return_value=hub))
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
                self.assertEqual((receipt['remote']['repo'],receipt['remote']['revision']), (repo,'fake-commit'))
                self.assertEqual(receipt['remote']['bytes'], (run/'checkpoint.pt').stat().st_size)
                checkpoint = torch.load(run/'checkpoint.pt', weights_only=True, map_location='cpu')
                self.assertEqual(checkpoint['step'],1)
                self.assertEqual(json.loads((run/'summary.json').read_text())['step'],1)
            self.assertEqual(json.loads(console.getvalue().splitlines()[-1]),
                             json.loads((root/'flag/summary.json').read_text()))

    @unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers','peft')), 'needs training dependencies')
    def test_real_update_upload_once_and_exact_resume(self):
        import torch
        from .test_sft import tiny_model
        with TemporaryDirectory() as td, ExitStack() as st:
            root=Path(td); tiny_model(root/'tiny')
            st.enter_context(redirect_stdout(io.StringIO()))
            st.enter_context(patch.dict(os.environ))
            os.environ.pop('KAI_HF_REPO', None)
            os.environ.pop('HF_CHECKPOINT_REPO', None)
            cli.main(['prepare','sft','--output',str(root/'split')])
            base=['train','sft','--device','cpu','--model',str(root/'tiny'),'--data',str(root/'split'),
                  '--gradient-accumulation','1','--max-steps','2']
            stopped, resumed, clean=root/'timed',root/'resume',root/'reference'
            hub=Hub(); now=[1000.]
            update=train.update
            def after_update(*args,**kwargs):
                result=update(*args,**kwargs);now[0]=1093.;return result
            st.enter_context(patch.object(timebox,'private_api',return_value=hub))
            st.enter_context(patch.object(timebox,'monotonic',side_effect=lambda:now[0]))
            with patch.object(train,'update',side_effect=after_update):
                cli.main([*base,'--output',str(stopped),'--time-limit','100s','--upload-buffer','10s',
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

    @unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers','peft')), 'needs training dependencies')
    def test_rl_completion_uploads_but_no_signal_does_not(self):
        from . import rl
        from .test_sft import tiny_model
        from .test_kaggle_chain import two_answer_snapshot

        with TemporaryDirectory() as td, ExitStack() as stack:
            root = Path(td)
            model = root / 'model'
            tiny_model(model)
            two_answer_snapshot(model)
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(patch.dict(os.environ, HF_HUB_OFFLINE='1'))
            os.environ.pop('KAI_HF_REPO', None)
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
            stack.enter_context(patch.object(timebox,'private_api',return_value=hub))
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
                class Hub:
                    def upload_file(self, **kw):
                        assert os.environ['RANK'] == '0'
                        self.checkpoint = Path(kw['path_or_fileobj'])
                        self.checkpoint.with_name('unique-upload').open('x').close()
                        return SimpleNamespace(oid='test')
                    def get_paths_info(self, repo, paths, **kw):
                        return [SimpleNamespace(path=paths[0],size=self.checkpoint.stat().st_size)]
                b.private_api = lambda repo: Hub()
                update = train.update
                def clocked(*args, **kwargs):
                    result = update(*args, **kwargs)
                    now[0] += 95
                    return result
                train.update = clocked
                train.main(sys.argv[1:], stage='sft')
            """))
            for name, budget, receipt_file, status, step in (
                    ('paused', ['--time-limit','100','--upload-buffer','10'],
                     'pause.json', 'paused_uploaded', 1),
                    ('completed', [], 'backup.json', 'completed_uploaded', 2)):
                with self.subTest(name=name):
                    proc = subprocess.run([sys.executable, '-m', 'torch.distributed.run',
                        '--standalone', '--nproc-per-node=2', str(worker), '--ddp', '--device', 'cpu',
                        '--model', 'tiny', '--data', 'data', '--output', name, *budget,
                        '--hf-repo','org/private', '--gradient-accumulation','1', '--max-steps','2'],
                        cwd=root, env={**os.environ, 'HF_HUB_OFFLINE':'1', 'OMP_NUM_THREADS':'1',
                                       'PYTHONPATH':str(Path(__file__).resolve().parents[1])},
                        capture_output=True, text=True, timeout=180)
                    self.assertEqual(proc.returncode,0,(proc.stdout+proc.stderr)[-3000:])
                    self.assertTrue((root/name/'unique-upload').is_file())
                    receipt = json.loads((root/name/receipt_file).read_text())
                    self.assertEqual((receipt['status'],receipt['step'],receipt['stage']),(status,step,'sft'))
                    self.assert_stage_path(receipt['remote']['path'], 'sft')
                    self.assertEqual((root/name/'summary.json').exists(), name=='completed')


if __name__=='__main__':
    unittest.main()
