"""Offline coverage for the private Kaggle Notebook and Dataset launch artifacts."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from . import kaggle_cli as cli
from . import prepare_sft


class BuildTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.target = self.root / 'kernel'

    def build(self, *extra):
        args = ['build', '--kernel', 'testuser/kai-gpu-smoke', '--output', str(self.target)]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return cli.main(args + list(extra))

    def read(self, name):
        return json.loads((self.target / name).read_text(encoding='utf-8'))

    def test_private_gpu_build_and_bootstrap(self):
        flags = self.build()
        self.assertEqual(flags['is_private'], 'true')
        self.assertEqual(flags['enable_gpu'], 'true')
        self.assertEqual(flags['machine_shape'], 'NvidiaTeslaT4')
        self.assertEqual(flags['code_file'], 'kai-training.ipynb')
        self.assertEqual(flags, self.read('kernel-metadata.json'))
        plan = self.read('kai-plan.json')
        self.assertEqual(plan['job']['max_steps'], 1)
        self.assertEqual(plan['job']['method'], 'full')
        self.assertIsNone(plan['job']['rank'])
        self.assertIsNone(plan['job']['alpha'])
        self.assertEqual(plan['job']['output'], '/kaggle/working/kai-gpu-smoke')
        code = ''.join(self.read(cli.CODE_FILE)['cells'][1]['source'])
        compiled = compile(code, '<generated Kaggle Notebook>', 'exec')
        calls = []

        def launch(argv, cwd, env, check):
            calls.append(argv)
            self.assertTrue(check)
            self.assertEqual(env['PYTHONUNBUFFERED'], '1')
            self.assertEqual(argv[2:5], ['-m', 'training.kaggle_job', '--settings'])
            self.assertEqual(json.loads(Path(argv[-1]).read_text(encoding='utf-8')), plan['job'])
            self.assertEqual(sorted(str(f.relative_to(cwd)) for f in cwd.rglob('*') if f.is_file()),
                             sorted(cli.RUNTIME))
            self.assertEqual(hashlib.sha256(cli.package_code(cwd)).hexdigest(), plan['code_sha256'])

        env = {'KAGGLE_KEY': 'never-copy,this-key'}
        with (patch.dict(os.environ, env), patch('subprocess.run', side_effect=launch),
              redirect_stdout(io.StringIO())):
            exec(compiled, {})
        self.assertEqual(len(calls), 1)
        self.assertNotIn(env['KAGGLE_KEY'], (self.target / cli.CODE_FILE).read_text(encoding='utf-8'))
        # Rebuilding the same folder is allowed; a foreign file is not.
        self.build()
        (self.target / 'notes.txt').write_text('mine', encoding='utf-8')
        with self.assertRaises(SystemExit):
            self.build()

    def test_tpu_and_offline_settings(self):
        flags = self.build('--device', 'tpu', '--method', 'rslora', '--offline', '--no-install',
                           '--model', '/kaggle/input/qwen/snapshot', '--dataset-source', 'testuser/qwen')
        self.assertEqual(flags['enable_internet'], 'false')
        self.assertEqual(flags['enable_tpu'], 'true')
        self.assertEqual(flags['machine_shape'], 'TpuV5E8')
        self.assertNotIn('docker_image', flags)
        self.assertNotIn('kaggle', self.read(cli.CODE_FILE)['metadata'])
        self.assertFalse(self.read('kai-plan.json')['job']['install_dependencies'])

    def test_experimental_bundle_contains_full_reproducible_settings(self):
        flags = self.build('--architecture', 'loop', '--architecture-layers', '8,9,10,11',
                           '--loop-repeats', '2', '--evaluate')
        plan = self.read('kai-plan.json')
        self.assertEqual(flags['machine_shape'], 'NvidiaTeslaT4')
        self.assertEqual(plan['job']['architecture'], 'loop')
        self.assertEqual(plan['job']['architecture_layers'], [8, 9, 10, 11])
        self.assertEqual(plan['job']['loop_repeats'], 2)
        self.assertEqual(plan['job']['loop_init'], 'damped')
        self.assertIn('training/full.py', plan['code_files'])
        self.assertIn('training/architecture.py', plan['code_files'])
        self.assertIn('training/architecture_config.py', plan['code_files'])

    def test_refuse_inconsistent_settings(self):
        for args in (('--device', 'tpu', '--accelerator', 'NvidiaTeslaT4'),
                     ('--device', 'tpu', '--architecture', 'moe'),
                     ('--architecture', 'loop', '--architecture-layers', '8,11'),
                     ('--device', 'tpu', '--evaluate'),
                     ('--mode', 'train'),
                     ('--rank', '4'), ('--loop-init', 'damped'), ('--architecture', 'moe'),
                     ('--model', '/kaggle/input/qwen'),
                     ('--offline', '--no-install'),
                     ('--offline', '--model', '/kaggle/input/qwen', '--dataset-source', 'testuser/qwen'),
                     ('--kernel', 'another/bad slug')):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.build(*args)
            self.assertFalse(self.target.exists())

    def test_corrupt_embedded_archive_stops_before_execution(self):
        nb = cli.notebook({}, False, cli.package_code())
        source = ''.join(nb['cells'][1]['source'])
        source = source.replace("payload = base64.b64decode(ENCODED_ARCHIVE, validate=True)",
                                'payload = bytes([42])')
        with patch('subprocess.run', side_effect=AssertionError), self.assertRaisesRegex(ValueError, 'checksum'):
            exec(compile(source, '<tampered Notebook>', 'exec'), {})

    def test_packaged_code_covers_every_relative_import(self):
        archive = cli.package_code()
        names = set(ZipFile(io.BytesIO(archive)).namelist())
        self.assertIn('training/train.py', names)
        pattern = re.compile(r'^\s*from\s+\.(\w+)\s+import', re.M)
        missing = set()
        for name in sorted(n for n in names if n.endswith('.py')):
            source = ZipFile(io.BytesIO(archive)).read(name).decode('utf-8')
            for module in pattern.findall(source):
                here = Path(name).parent
                if not {(here / f'{module}.py'), (here / module / '__init__.py')} & {Path(n) for n in names}:
                    missing.add(f'{name} -> .{module}')
        self.assertFalse(missing, f'packaged code misses relative imports: {sorted(missing)}')

    def test_unpack_returns_the_code_the_notebook_runs(self):
        self.build()
        out = self.root / 'code'
        with redirect_stdout(io.StringIO()):
            cli.main(['unpack', '--job', str(self.target), '--output', str(out)])
        self.assertEqual(sorted(str(f.relative_to(out)) for f in out.rglob('*') if f.is_file()),
                         sorted(cli.RUNTIME))
        for name in cli.RUNTIME:
            self.assertEqual((out / name).read_bytes(), (cli.ROOT / name).read_bytes())
        header = ''.join(self.read(cli.CODE_FILE)['cells'][0]['source'])
        self.assertIn('unpack --job', header)
        self.assertIn('`testuser/kai-gpu-smoke`', header)
        plan = self.read('kai-plan.json')
        plan['code_sha256'] = '0' * 64
        (self.target / 'kai-plan.json').write_text(json.dumps(plan), encoding='utf-8')
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(['unpack', '--job', str(self.target), '--output', str(self.root / 'again')])
        self.assertFalse((self.root / 'again').exists())

    def test_stage_data_can_be_rerun_in_the_same_folder(self):
        raw = self.root / 'prepared-rerun'
        with redirect_stdout(io.StringIO()):
            prepare_sft.main(['--output', str(raw)])
        opts = ['stage-data', '--dataset', 'testuser/kai-rerun', '--license', 'other',
                '--license-description', 'Test fixture']
        for _ in range(2):
            with redirect_stdout(io.StringIO()):
                cli.main(opts + ['--prepared', str(raw), '--output', str(self.target)])
        self.assertEqual({p.name for p in self.target.iterdir()}, set(cli.STAGED_FILES))
        (self.target / 'notes.txt').write_text('mine', encoding='utf-8')
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(opts + ['--prepared', str(raw), '--output', str(self.target)])

    def test_stage_only_reviewed_files(self):
        raw = self.root / 'prepared'
        with redirect_stdout(io.StringIO()):
            prepare_sft.main(['--output', str(raw)])
        (raw / 'api-key.txt').write_text('Do not upload this', encoding='utf-8')
        opts = ['stage-data', '--dataset', 'testuser/kai-reviewed', '--license', 'other',
                '--license-description', 'Test fixture, private use']
        with redirect_stdout(io.StringIO()):
            cli.main(opts + ['--prepared', str(raw), '--output', str(self.target)])
        self.assertEqual({p.name for p in self.target.iterdir()},
                         set(cli.DATA_FILES) | {'dataset-metadata.json'})
        self.assertEqual(self.read('dataset-metadata.json')['id'], 'testuser/kai-reviewed')
        self.assertFalse(prepare_sft.verify(self.target)['review_required'])
        candidate = self.root / 'candidate'
        with redirect_stdout(io.StringIO()):
            prepare_sft.main(['--input', str(prepare_sft.SEED), '--license', 'fixture',
                              '--output', str(candidate)])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(opts + ['--prepared', str(candidate), '--output', str(self.root / 'discard')])


if __name__ == '__main__':
    unittest.main()
