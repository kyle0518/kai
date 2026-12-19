"""Exercise the checkout entry point from a separate working directory, including mounted paths."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from importlib.util import find_spec
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import cli, container_runtime as runtime, train

ENTRY = Path(__file__).resolve().parents[1] / 'kai'


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory(prefix='kai container ')))

    def command(self, *args, success=True):
        result = subprocess.run([str(ENTRY), *map(str, args)], cwd=self.work, text=True,
            env={**os.environ, 'PATH': str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH'],
                 'HF_HUB_OFFLINE': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'},
            capture_output=True)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return result

    def test_help_and_input_contract(self):
        for command in ('setup', 'doctor', 'smoke', 'clean', 'eval', 'export'):
            self.command(command, '--help')
        for stage in cli.STAGES:
            self.assertIn('--data', self.command('train', stage, '--help').stdout)
            self.command('prepare', stage, '--help')
        result = self.command('train', 'sft', '--output', 'runs/a', success=False)
        self.assertIn('--data', result.stderr)
        self.command('train', 'sft', '--data', 'one', '--stage', 'cpt', success=False)
        self.command('train', 'unknown', '--help', success=False)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            train.main(['--data', 'one', '--train', 'two/train.jsonl', '--dry-run'])

    def test_prepare_only_uses_caller_paths_and_never_overwrites(self):
        self.command('prepare', 'cpt', '--smoke', '--output', 'my split')
        self.command('prepare', 'cpt', '--check', '--output', 'my split')
        manifest = json.loads((self.work / 'my split/manifest.json').read_text())
        self.assertGreater(manifest['files']['train']['rows'], 0)
        self.command('prepare', 'cpt', '--smoke', '--output', 'my split', success=False)

    def test_setup_constraints_and_cpu_refusal(self):
        calls = []
        def spy(argv, check):
            self.assertTrue(check)
            calls.append(list(argv))
            self.assertEqual(Path(argv[argv.index('-c') + 1]).read_text(), 'torch===2.12.0+cu130\n')
        torch = SimpleNamespace(version=SimpleNamespace(cuda='13.0'))
        with (patch.dict(sys.modules, torch=torch), patch.object(runtime, 'version', return_value='2.12.0+cu130'),
              patch.object(runtime.subprocess, 'run', side_effect=spy), redirect_stdout(io.StringIO())):
            runtime.setup(['--wheelhouse', '/mnt/wheels'])
            self.assertIn('--no-index', calls[0])
            torch.version.cuda = None
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                runtime.setup([])
            self.assertEqual(len(calls), 1)

    @unittest.skipUnless(all(find_spec(x) for x in ('torch', 'transformers', 'peft')), 'requires training stack')
    def test_real_tiny_update_resume_and_stage_transfer(self):
        from .test_sft import tiny_model
        tiny_model(self.work / 'tiny')
        cpu = ['--device', 'cpu', '--model', 'tiny']
        self.command('smoke', '--output', 'runs/first', *cpu)
        self.command('prepare', 'sft', '--output', 'data/sft')
        self.command('train', 'sft', '--data', 'data/sft', '--dry-run', *cpu)
        result = self.command('train', 'sft', '--data', 'data/sft', '--output', 'runs/resumed',
                              '--resume', 'runs/first/checkpoint.pt', '--max-steps', '2',
                              '--gradient-accumulation', '1', *cpu)
        summary = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual((summary['start_step'], summary['step']), (1, 2))
        self.assertTrue(summary['supervised_tokens_this_run'] > 0 and math.isfinite(summary['validation_loss_after']))
        self.command('train', 'qat', '--data', 'data/sft', '--init-full', 'runs/resumed',
                     '--output', 'runs/qat', '--max-steps', '1', '--gradient-accumulation', '1', *cpu)
        info = json.loads((self.work / 'runs/qat/run.json').read_text())
        self.assertEqual(info['signature']['parent']['checkpoint_sha256'], summary['checkpoint_sha256'])
        self.assertGreater(info['hardware']['trainable_parameters'], 0)
        self.assertEqual(info['hardware']['trainable_parameters'], info['hardware']['total_parameters'])


if __name__ == '__main__':
    unittest.main()
