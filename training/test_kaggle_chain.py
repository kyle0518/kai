"""Integration: unpack the real private notebooks and replay their CLI commands on CPU.

The backend preflight and GPU selector are substituted. No Kaggle account, API
calls, external checkpoints or paid resources are used.
"""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import kaggle_cli as cli, kaggle_job as job
from .test_sft import tiny_model


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers', 'peft')),
                     'install training/requirements-sft.txt plus PyTorch')
class StageChainTests(unittest.TestCase):
    def test_cpt_sft_qat_offline(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.dict(os.environ, {'HF_HUB_OFFLINE': '1', 'OMP_NUM_THREADS': '1'}))
        for folder in ('input', 'temp', 'working'):
            (root / folder).mkdir()
        tiny_model(root / 'input/tiny')
        previous = None
        last_hash = None
        real_subprocess = job.subprocess.run

        for stage in ('cpt', 'sft', 'qat'):
            slug, folder = f'kai-{stage}', root / f'upload-{stage}'
            argv = ['build', '--kernel', 'owner/' + slug, '--stage', stage, '--output', str(folder),
                    '--offline', '--no-install', '--model', '/kaggle/input/tiny',
                    '--dataset-source', 'owner/tiny-model', '--max-length', '512']
            if previous:
                argv.extend(['--from-kernel', 'owner/' + previous])
            cli.main(argv)
            contents = json.loads((folder / cli.CODE_FILE).read_text(encoding='utf-8'))
            code = ''.join(contents['cells'][1]['source'])

            def run_extracted(command, cwd, env, check):
                cfg = job.read_settings(Path(command[-1]))
                for key in ('model', 'output'):
                    cfg[key] = cfg[key].replace('/kaggle/', str(root) + '/')
                cfg = job.normalize_settings(cfg, root)

                def cpu_execute(command, env):
                    args = list(map(str, command))
                    if '--device' in args:
                        args[args.index('--device') + 1] = 'cpu'
                    real_subprocess(args, cwd=cwd, env=env, check=True)

                with patch.object(job, 'preflight'), patch.object(job, 'execute', side_effect=cpu_execute):
                    record = job.run(cfg, root)
                self.assertEqual(record['status'], 'complete')

            with patch('subprocess.run', side_effect=run_extracted):
                exec(compile(code, 'generated.ipynb', 'exec'), {})
            result = root / 'working' / slug
            signature = job.read_settings(result / 'train/run.json')['signature']
            self.assertEqual(signature['stage'], stage)
            if last_hash is not None:
                self.assertEqual(signature['parent']['adapter_sha256'], last_hash)
            last_hash = job.read_settings(result / 'train/summary.json')['adapter_sha256']
            (root / 'input' / slug).mkdir()
            result.rename(root / 'input' / slug / slug)
            previous = slug
