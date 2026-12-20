"""Offline coverage for the private Kaggle Notebook and Dataset launch artifacts."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import ast

from . import kaggle_cli as cli
from . import prepare_sft


def execute_notebook(nb):
    """Only replace IPython's native writefile magic in dependency-free unit tests."""
    namespace = {}
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        if source.startswith(cli.MAGIC):
            line, _, body = source.partition('\n')
            (namespace['LAI_REPO'] / line[len(cli.MAGIC):]).write_bytes(body.encode())
        else:
            exec(compile(source, cell['id'], 'exec'), namespace)


class BuildTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.target = self.root / 'kernel'

    def build(self, *extra):
        args = ['build', '--kernel', 'testuser/lai-gpu-smoke', '--output', str(self.target)]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return cli.main(args + list(extra))

    def read(self, name):
        return json.loads((self.target / name).read_text(encoding='utf-8'))

    def test_private_gpu_build_and_bootstrap(self):
        flags = self.build()
        self.assertEqual(flags['is_private'], 'true')
        self.assertEqual(flags['enable_gpu'], 'true')
        self.assertEqual(flags['machine_shape'], 'NvidiaTeslaT4')
        self.assertEqual(flags['code_file'], 'lai-training.ipynb')
        self.assertEqual(flags, self.read('kernel-metadata.json'))
        plan = self.read('lai-plan.json')
        self.assertEqual(plan['job']['max_steps'], 1)
        self.assertEqual(plan['job']['method'], 'full')
        self.assertFalse(plan['job']['split_model'])
        self.assertIsNone(plan['job']['rank'])
        self.assertIsNone(plan['job']['alpha'])
        self.assertEqual(plan['job']['output'], '/kaggle/working/lai-gpu-smoke')
        nb = self.read(cli.CODE_FILE)
        self.assertEqual(plan['source_format'], cli.FORMAT)
        self.assertNotIn('b64decode', (self.target / cli.CODE_FILE).read_text())
        self.assertEqual(len(nb['cells']), len(cli.RUNTIME) + 3)
        calls = []

        def launch(argv, cwd, env, check):
            calls.append(argv)
            self.assertTrue(check)
            self.assertEqual(env['PYTHONUNBUFFERED'], '1')
            self.assertEqual(argv[2:5], ['-m', 'training.kaggle_job', '--settings'])
            self.assertEqual(json.loads(Path(argv[-1]).read_text(encoding='utf-8')), plan['job'])
            self.assertEqual(sorted(str(f.relative_to(cwd)) for f in cwd.rglob('*') if f.is_file()),
                             sorted(cli.RUNTIME))
            self.assertEqual(cli.manifest_digest(cli.file_hashes(cli.sources(cwd))), plan['code_sha256'])

        env = {'KAGGLE_KEY': 'never-copy,this-key'}
        with (patch.dict(os.environ, env), patch('subprocess.run', side_effect=launch),
              redirect_stdout(io.StringIO())):
            execute_notebook(nb)
        self.assertEqual(len(calls), 1)
        self.assertNotIn(env['KAGGLE_KEY'], (self.target / cli.CODE_FILE).read_text(encoding='utf-8'))
        # Rebuilding the same folder is allowed; a foreign file is not.
        self.build()
        (self.target / 'notes.txt').write_text('mine', encoding='utf-8')
        with self.assertRaises(SystemExit):
            self.build()

    def test_notebook_preserves_explicit_precision_settings(self):
        self.build('--mixed-precision', 'fp16', '--tf32', 'off')
        settings = self.read('lai-plan.json')['job']
        self.assertEqual(settings['mixed_precision'], 'fp16')
        self.assertEqual(settings['tf32'], 'off')
        with self.assertRaises(SystemExit):
            self.build('--device', 'tpu', '--tf32', 'on')

    def test_fresh_train_requires_explicit_hub_model(self):
        fresh = ('--mode', 'train', '--from-dataset', 'testuser/reviewed')
        with self.assertRaises(SystemExit):
            self.build(*fresh)
        self.build(*fresh, '--model', 'testuser/custom-qwen', '--revision', 'v1')
        settings = self.read('lai-plan.json')['job']
        self.assertEqual((settings['model'], settings['revision']), ('testuser/custom-qwen', 'v1'))

    def test_tpu_and_offline_settings(self):
        flags = self.build('--device', 'tpu', '--method', 'rslora', '--offline', '--no-install',
                           '--model', '/kaggle/input/qwen/snapshot', '--dataset-source', 'testuser/qwen')
        self.assertEqual(flags['enable_internet'], 'false')
        self.assertEqual(flags['enable_tpu'], 'true')
        self.assertEqual(flags['machine_shape'], 'TpuV5E8')
        self.assertNotIn('docker_image', flags)
        self.assertNotIn('kaggle', self.read(cli.CODE_FILE)['metadata'])
        self.assertFalse(self.read('lai-plan.json')['job']['install_dependencies'])

    def test_experimental_bundle_contains_full_reproducible_settings(self):
        flags = self.build('--architecture', 'loopres', '--evaluate')
        plan = self.read('lai-plan.json')
        self.assertEqual(flags['machine_shape'], 'NvidiaTeslaT4')
        self.assertEqual(plan['job']['architecture'], 'loopres')
        self.assertEqual(plan['job']['architecture_layers'], list(range(6, 18)))
        self.assertIn('training/full.py', plan['code_files'])
        self.assertIn('training/data_cache.py', plan['code_files'])
        self.assertIn('training/prep_workers.py', plan['code_files'])
        self.assertIn('training/architecture.py', plan['code_files'])
        self.assertIn('training/loop_res.py', plan['code_files'])
        self.assertIn('training/architecture_config.py', plan['code_files'])

    def test_model_split_is_an_explicit_kaggle_setting(self):
        from . import kaggle_job
        self.build('--split-model')
        cfg = self.read('lai-plan.json')['job']
        self.assertTrue(cfg['split_model'])
        for split in (True, False):
            with self.subTest(split=split), patch.object(kaggle_job, 'execute') as run:
                with self.assertRaisesRegex(RuntimeError, 'did not write expected outputs'):
                    kaggle_job.train_job('python', {**cfg, 'split_model': split},
                                         self.root / 'data', self.root / 'out', {})
                launch, = [call.args[0] for call in run.call_args_list]
                self.assertNotIn('--dry-run', launch)
                self.assertEqual('--split-model' in launch, split)

    def test_refuse_inconsistent_settings(self):
        for args in (('--device', 'tpu', '--accelerator', 'NvidiaTeslaT4'),
                     ('--device', 'tpu', '--architecture', 'moe'),
                     ('--architecture', 'loop', '--architecture-layers', '8,11'),
                     ('--device', 'tpu', '--evaluate'),
                     ('--device', 'tpu', '--split-model'), ('--method', 'lora', '--split-model'),
                     ('--mode', 'train'),
                     ('--rank', '4'), ('--loop-init', 'damped'), ('--architecture', 'moe'),
                     ('--model', '/kaggle/input/qwen'),
                     ('--offline', '--no-install'),
                     ('--offline', '--model', '/kaggle/input/qwen', '--dataset-source', 'testuser/qwen'),
                     ('--kernel', 'another/bad slug')):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.build(*args)
            self.assertFalse(self.target.exists())

    def test_corrupt_source_stops_before_execution(self):
        nb = cli.notebook({}, False, cli.sources())
        nb['cells'][2]['source'].append('# changed\n')
        with patch('subprocess.run', side_effect=AssertionError), self.assertRaisesRegex(ValueError, 'checksum'):
            execute_notebook(nb)

    def test_published_relative_imports_have_packaged_modules(self):
        files = cli.sources()
        paths = set(map(Path, files))
        for name, source in files.items():
            if not name.endswith('.py'):
                continue
            for node in ast.walk(ast.parse(source)):
                if not isinstance(node, ast.ImportFrom) or not node.level:
                    continue
                here = Path(name).parents[node.level - 1]
                modules = [node.module] if node.module else [alias.name for alias in node.names]
                for mod in modules:
                    rel = here.joinpath(*mod.split('.'))
                    self.assertTrue({rel.with_suffix('.py'), rel / '__init__.py'} & paths, (name, mod))

    def test_reject_changed_notebook_path(self):
        self.build()
        nb = self.read(cli.CODE_FILE)
        nb['cells'][2]['source'][0] = cli.MAGIC + '../outside.py\n'
        (self.target / cli.CODE_FILE).write_text(json.dumps(nb))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(['unpack', '--job', str(self.target), '--output', str(self.root / 'code')])
        self.assertFalse((self.root / 'outside.py').exists())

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
        self.assertIn('`testuser/lai-gpu-smoke`', header)
        plan = self.read('lai-plan.json')
        plan['code_sha256'] = '0' * 64
        (self.target / 'lai-plan.json').write_text(json.dumps(plan), encoding='utf-8')
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(['unpack', '--job', str(self.target), '--output', str(self.root / 'again')])
        self.assertFalse((self.root / 'again').exists())

    def test_stage_data_can_be_rerun_in_the_same_folder(self):
        raw = self.root / 'prepared-rerun'
        with redirect_stdout(io.StringIO()):
            prepare_sft.main(['--output', str(raw)])
        opts = ['stage-data', '--dataset', 'testuser/lai-rerun', '--license', 'other',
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
        opts = ['stage-data', '--dataset', 'testuser/lai-reviewed', '--license', 'other',
                '--license-description', 'Test fixture, private use']
        with redirect_stdout(io.StringIO()):
            cli.main(opts + ['--prepared', str(raw), '--output', str(self.target)])
        self.assertEqual({p.name for p in self.target.iterdir()},
                         set(cli.DATA_FILES) | {'dataset-metadata.json'})
        self.assertEqual(self.read('dataset-metadata.json')['id'], 'testuser/lai-reviewed')
        self.assertFalse(prepare_sft.verify(self.target)['review_required'])
        candidate = self.root / 'candidate'
        with redirect_stdout(io.StringIO()):
            prepare_sft.main(['--input', str(prepare_sft.SEED),
                              '--output', str(candidate)])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(opts + ['--prepared', str(candidate), '--output', str(self.root / 'discard')])


if __name__ == '__main__':
    unittest.main()
