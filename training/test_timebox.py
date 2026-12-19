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

from . import cli, timebox, train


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
    def test_durations_and_refuse_public_or_unconfigured_upload(self):
        self.assertEqual([timebox.seconds(x) for x in ('2h','30m','00:03:15','2.5s')],[7200,1800,195,2.5])
        from argparse import ArgumentTypeError
        for bad in ('-1','0','12:68:00','nan','infinity'):
            with self.assertRaises(ArgumentTypeError):
                timebox.seconds(bad)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            cli.main(['train','cpt','--time-limit','1h','--data','does-not-exist','--output','nothing'])
        with TemporaryDirectory() as td:
            f = Path(td)/'checkpoint.pt'; f.write_bytes(b'example')
            with patch('huggingface_hub.HfApi') as api, self.assertRaisesRegex(ValueError,'PRIVATE'):
                api.return_value.repo_info.return_value.private = False
                timebox.upload(f, 'example/private', 'test/checkpoint.pt')
            api.return_value.upload_file.assert_not_called()

    def test_failed_upload_keeps_local_checkpoint_and_receipt(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            bud=timebox.Budget(timebox.monotonic(),120,20,'org/private')
            with patch.object(timebox,'private_api',side_effect=ConnectionError), self.assertRaises(ConnectionError):
                bud.pause(root,0,2,lambda f:f.write_bytes(b'checkpoint-state'))
            self.assertEqual((root/'checkpoint.pt').read_bytes(),b'checkpoint-state')
            self.assertEqual(json.loads((root/'pause.json').read_text())['status'],'upload_unverified')
            hub=Hub()
            with patch.object(timebox,'private_api',return_value=hub):
                cli.main(['upload-checkpoint','--checkpoint',str(root/'checkpoint.pt'),'--hf-repo','org/private'])
            self.assertEqual(len(hub.calls),1)
            self.assertEqual(json.loads((root/'checkpoint-upload.json').read_text())['revision'],'fake-commit')

    @unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers','peft')), 'needs training dependencies')
    def test_real_update_upload_once_and_exact_resume(self):
        import torch
        from .test_sft import tiny_model
        with TemporaryDirectory() as td, ExitStack() as st:
            root=Path(td); tiny_model(root/'tiny')
            st.enter_context(redirect_stdout(io.StringIO()))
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
            self.assertFalse((stopped/'summary.json').exists())
            cli.main([*base,'--output',str(resumed),'--resume',str(stopped/'checkpoint.pt')])
            cli.main([*base,'--output',str(clean)])
            self.assertEqual(len(hub.calls),1)
            a,b=[torch.load(p/'checkpoint.pt',weights_only=True,map_location='cpu') for p in [resumed,clean]]
            self.assertEqual((a['step'],b['step']),(2,2))
            for k in a['full']:
                torch.testing.assert_close(a['full'][k],b['full'][k],rtol=0,atol=0)

    @unittest.skipUnless(os.environ.get('GITHUB_ACTIONS') == 'true', 'requires a runner allowing Gloo sockets')
    def test_real_ddp_workers_stop_together_one_upload(self):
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
                        Path('unique-upload').open('x').close()
                        return SimpleNamespace(oid='test')
                    def get_paths_info(self, repo, paths, **kw):
                        return [SimpleNamespace(path=paths[0],size=Path('out/checkpoint.pt').stat().st_size)]
                b.private_api = lambda repo: Hub()
                update = train.update
                def clocked(*args, **kwargs):
                    result = update(*args, **kwargs)
                    now[0] += 95
                    return result
                train.update = clocked
                train.main(sys.argv[1:], stage='sft')
            """))
            proc = subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=2',
                str(worker),'--ddp','--device','cpu','--model','tiny','--data','data','--output','out',
                '--time-limit','100','--upload-buffer','10','--hf-repo','org/private',
                '--gradient-accumulation','1','--max-steps','2'],cwd=root,env={
                    **os.environ,'HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'1',
                    'PYTHONPATH':str(Path(__file__).resolve().parents[1])
                },capture_output=True,text=True,timeout=180)
            self.assertEqual(proc.returncode,0,(proc.stdout+proc.stderr)[-3000:])
            self.assertTrue((root/'unique-upload').is_file())
            self.assertEqual(json.loads((root/'out/pause.json').read_text())['step'],1)


if __name__=='__main__':
    unittest.main()
