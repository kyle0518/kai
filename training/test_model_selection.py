"""Model selection through the CLI: explicit starts and authoritative checkpoint lineage."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import cli

ENTRY = Path(__file__).resolve().parents[1] / 'lai'


class ModelArguments(unittest.TestCase):
    def test_builtin_pin_is_automatic_at_the_public_training_entry(self):
        from . import qwen, train

        common = ['train', 'cpt', '--data', 'missing-split', '--output', 'new-run']
        for model, revision in ((qwen.BASE_ID, qwen.BASE_REVISION), (qwen.MODEL_ID, qwen.MODEL_REVISION)):
            with self.subTest(model=model), patch.object(train, 'run', side_effect=lambda args: args):
                args = cli.main([*common, '--model', model])
                self.assertEqual(args.revision, revision)
                args = cli.main([*common, '--model', model, '--revision', 'e' * 40])
                self.assertEqual(args.revision, 'e' * 40)
                resumed = cli.main([*common, '--model', model, '--resume', 'previous/checkpoint.pt'])
                self.assertIsNone(resumed.revision)

    @unittest.skipUnless(find_spec('huggingface_hub'), 'requires Hub dependency')
    def test_fresh_hub_ref_is_resolved_to_an_immutable_commit(self):
        from . import qwen

        with patch('huggingface_hub.HfApi') as api:
            api.return_value.model_info.return_value.sha = 'A' * 40
            self.assertEqual(qwen.training_revision('fixture/tiny', 'v1'), 'a' * 40)
            api.return_value.model_info.assert_called_once_with('fixture/tiny', revision='v1', timeout=15)
            api.return_value.model_info.reset_mock()
            self.assertEqual(qwen.training_revision(qwen.MODEL_ID), qwen.MODEL_REVISION)
            api.return_value.model_info.assert_not_called()

    def test_fresh_training_requires_explicit_model_before_reading_data(self):
        with TemporaryDirectory() as cwd:
            for stage in ('cpt', 'sft'):
                with self.subTest(stage=stage):
                    result = subprocess.run([sys.executable, str(ENTRY), 'train', stage,
                                             '--data', 'missing-split', '--output', 'new-run'],
                                            cwd=cwd, env={**os.environ, 'HF_HUB_OFFLINE':'1'},
                                            capture_output=True, text=True, timeout=20)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('--model', result.stderr)
                    self.assertNotIn('FileNotFoundError', result.stderr)


@unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers','peft')), 'requires training dependencies')
class InheritedModel(unittest.TestCase):
    def setUp(self):
        import torch
        from .test_sft import tiny_model

        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.model = self.root/'tiny'
        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE='1'))
        os.environ.pop('HF_CHECKPOINT_REPO',None)
        os.environ.pop('HF_CHECKPOINT_REPO',None)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tiny_model(self.model)
        self.enterContext(redirect_stdout(io.StringIO()))
        cli.main(['prepare','sft','--output',str(self.root/'dialogs')])

    def signature(self, run):
        return json.loads((self.root/run/'run.json').read_text())['signature']

    def assert_conflict(self, args, flag, value):
        from . import qwen
        with (patch.object(qwen,'load_model', side_effect=AssertionError('loaded weights despite conflict')),
              patch.object(qwen,'load_tokenizer', side_effect=AssertionError('loaded tokenizer despite conflict')),
              redirect_stderr(io.StringIO()) as stderr):
            try:
                cli.main([*args,flag,value])
            except (ValueError,SystemExit) as error:
                self.assertRegex(str(error)+' '+stderr.getvalue(), r'(?i)model|revision')
            else:
                self.fail(f'Expected a model conflict for {flag} {value}')

    def test_resume_inherits_remote_model_and_exact_revision(self):
        from . import qwen

        # Keep real tiny weights/tokenizer while logging a Hub-style model identity and exact pin.
        # The patched loaders cannot make network calls and also verify the inherited arguments.
        remote,revision = 'fixture/tiny', 'a'*40
        original_model, original_tokenizer = qwen.load_model,qwen.load_tokenizer
        def local_model(model, rev, **kwargs):
            self.assertEqual((model,rev),(remote,revision))
            return original_model(str(self.model),None,**kwargs)
        def local_tokenizer(model, rev):
            self.assertEqual((model,rev),(remote,revision))
            return original_tokenizer(str(self.model),None)
        common = ['train','sft','--data',str(self.root/'dialogs'),'--device','cpu',
                  '--gradient-accumulation','1']
        first = self.root/'first'
        with (patch.object(qwen,'load_model', side_effect=local_model),
              patch.object(qwen,'load_tokenizer',side_effect=local_tokenizer)):
            cli.main([*common,'--model',remote,'--revision',revision,
                      '--output',str(first),'--max-steps','1'])
            cli.main([*common,'--resume',str(first/'checkpoint.pt'),
                      '--output',str(self.root/'resumed'),'--max-steps','2'])
        signature = self.signature('resumed')
        self.assertEqual((signature['model'],signature['revision']),(remote,revision))
        self.assertEqual(json.loads((self.root/'resumed/summary.json').read_text())['start_step'],1)
        conflicting = [*common,'--resume',str(first/'checkpoint.pt'),
                       '--output',str(self.root/'conflict'),'--max-steps','2']
        self.assert_conflict(conflicting,'--model','fixture/other')
        self.assert_conflict(conflicting,'--revision','b'*40)

    def test_full_and_adapter_parents_inherit_local_model(self):
        from .test_kaggle_chain import two_answer_snapshot
        two_answer_snapshot(self.model)
        cli.main(['prepare','rl','--smoke','--output',str(self.root/'tasks')])
        common = ['--device','cpu','--gradient-accumulation','1','--max-steps','1']
        data = ['--data',str(self.root/'dialogs')]
        for method in ('full','rslora'):
            parent = self.root/f'sft-{method}'
            cli.main(['train','sft',*data,*common,'--method',method,'--model',str(self.model),
                      '--output', str(parent)])
            init = (['--init-full', str(parent)] if method=='full' else
                    ['--init-adapter', str(parent/'adapter')])
            transfer = ['train','qat',*data,*common,*init,'--method',method]
            self.assert_conflict([*transfer,'--output',str(self.root/f'bad-{method}')],
                                 '--model','fixture/other')
            cli.main([*transfer,'--output',str(self.root/f'qat-{method}')])
            signature = self.signature(f'qat-{method}')
            self.assertEqual((signature['model'],signature['revision']),(str(self.model),None))

        rl = ['train','rl','--data',str(self.root/'tasks'),'--device','cpu',
              '--init-full',str(self.root/'sft-full'),'--group-size','64',
              '--max-new-tokens','6','--max-steps','1']
        self.assert_conflict([*rl,'--output',str(self.root/'bad-rl')],'--revision','b'*40)
        cli.main([*rl,'--output',str(self.root/'rl')])
        self.assertEqual((self.signature('rl')['model'],self.signature('rl')['revision']),
                         (str(self.model),None))


if __name__=='__main__':
    unittest.main()
