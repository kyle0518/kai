"""Offline coverage for the private Kaggle Notebook and Dataset launch artifacts."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import ast

from training import kaggle_cli as cli
from training import prepare_sft
from training.progress_style import NOTEBOOK_PREFIX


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


class FakeProcess:
    def __init__(self, lines=(), status=0):
        self.stdout = iter(lines)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def wait(self):
        return self.status

    def poll(self):
        return self.status


def notebook_event(channel, line):
    return NOTEBOOK_PREFIX + json.dumps(dict(channel=channel, line=line), ensure_ascii=False) + '\n'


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
        self.assertNotIn('method', plan['job'])
        self.assertFalse(plan['job']['split_model'])
        self.assertEqual(plan['job']['output'], '/kaggle/working/lai-gpu-smoke')
        nb = self.read(cli.CODE_FILE)
        self.assertEqual(plan['source_format'], cli.FORMAT)
        self.assertNotIn('b64decode', (self.target / cli.CODE_FILE).read_text())
        self.assertEqual(len(nb['cells']), len(cli.RUNTIME) + 3)
        calls = []

        def launch(argv, cwd, env, **options):
            calls.append(argv)
            self.assertEqual(options['stdout'], subprocess.PIPE)
            self.assertEqual(options['stderr'], subprocess.STDOUT)
            self.assertEqual(env['LAI_NOTEBOOK_PROGRESS'], 'events')
            self.assertEqual(env['PYTHONUNBUFFERED'], '1')
            self.assertEqual(argv[2:5], ['-m', 'training.kaggle_job', '--settings'])
            self.assertEqual(json.loads(Path(argv[-1]).read_text(encoding='utf-8')), plan['job'])
            self.assertEqual(sorted(str(f.relative_to(cwd)) for f in cwd.rglob('*') if f.is_file()),
                             sorted(cli.RUNTIME))
            self.assertEqual(cli.manifest_digest(cli.file_hashes(cli.sources(cwd))), plan['code_sha256'])
            return FakeProcess()

        env = {'KAGGLE_KEY': 'never-copy,this-key'}
        with (patch.dict(os.environ, env), patch('subprocess.Popen', side_effect=launch),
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

    def test_notebook_updates_existing_preparation_and_training_displays(self):
        self.build()
        nb = self.read(cli.CODE_FILE)
        calls = []
        def display(line, *, display_id):
            self.assertIs(display_id, True)
            log = [line]
            calls.append(log)
            return SimpleNamespace(update=log.append)
        mock_kernel = SimpleNamespace(get_ipython=lambda: SimpleNamespace(kernel=object()))
        ipython = {'IPython': mock_kernel, 'IPython.display': SimpleNamespace(Pretty=str, display=display)}
        process = FakeProcess([
            notebook_event('prepare', 'CPT [━━──] 2/4 docs 50%'),
            'ordinary worker log\n',
            notebook_event('prepare', 'CPT [━━━━] 4/4 docs 100%'),
            notebook_event('training', 'Initial validation'),
            notebook_event('training', 'CPT [━━━━] 10/10 100%'),
        ])
        with (patch.dict(sys.modules, ipython), patch('subprocess.Popen', return_value=process),
              redirect_stdout(io.StringIO()) as out):
            execute_notebook(nb)
        self.assertEqual(calls, [['CPT [━━──] 2/4 docs 50%', 'CPT [━━━━] 4/4 docs 100%'],
                                 ['Initial validation', 'CPT [━━━━] 10/10 100%']])
        self.assertIn('ordinary worker log', out.getvalue())
        self.assertNotIn(NOTEBOOK_PREFIX, out.getvalue())

    def test_notebook_plain_text_fallback_and_failed_child_are_visible(self):
        self.build()
        nb = self.read(cli.CODE_FILE)
        captured = []
        mock_kernel = SimpleNamespace(get_ipython=lambda: None)
        mock_display = SimpleNamespace(Pretty=str, display=lambda *a, **kw: self.fail('not a notebook kernel'))
        def launch(*args, cwd, **kwargs):
            captured.append(cwd)
            return FakeProcess([notebook_event('training', 'CPT [━━──] 2/4 50%'),
                                'training error\n'], status=7)
        with (patch.dict(sys.modules, {'IPython': mock_kernel, 'IPython.display': mock_display}),
              patch('subprocess.Popen', side_effect=launch), redirect_stdout(io.StringIO()) as out,
              self.assertRaises(subprocess.CalledProcessError) as failure):
            execute_notebook(nb)
        self.assertEqual(failure.exception.returncode, 7)
        self.assertIn('CPT [━━──] 2/4 50%', out.getvalue())
        self.assertIn('training error', out.getvalue())
        self.assertNotIn(NOTEBOOK_PREFIX, out.getvalue())
        self.assertFalse(captured[0].parent.exists())

    def test_kaggle_notebook_preserves_mtp_depth_and_weight(self):
        self.build('--mtp', '--mtp-depth', '3', '--mtp-weight', '.15', '--warmup-steps', '32')
        plan = self.read('lai-plan.json')
        job = plan['job']
        self.assertEqual((job['mtp'], job['mtp_depth'], job['mtp_weight']), (True, 3, .15))
        self.assertEqual(job['warmup_steps'], 32)
        self.assertIn('training/lr_schedule.py', plan['code_files'])
        with self.assertRaises(SystemExit):
            self.build('--mtp', '--device', 'tpu')

    def test_kaggle_notebook_keeps_automatic_warmup_without_a_manual_count(self):
        self.build('--warmup')
        plan = self.read('lai-plan.json')
        self.assertTrue(plan['job']['warmup'])
        self.assertIsNone(plan['job']['warmup_steps'])
        with self.assertRaises(SystemExit):
            self.build('--warmup', '--warmup-steps', '5')

    def test_mtp_fresh_job_defaults_and_resume_inheritance(self):
        from training.kaggle_job import normalize_settings

        fresh = normalize_settings(dict(mtp=True))
        self.assertEqual((fresh['mtp_min_depth'], fresh['mtp_max_depth'], fresh['mtp_weight']), (1, 2, .3))
        self.assertIsNone(fresh['mtp_depth'])
        resume = normalize_settings(dict(mtp=True, resume='/kaggle/input/prior/checkpoint.pt'))
        self.assertTrue(all(resume[name] is None for name in ('mtp_depth', 'mtp_min_depth', 'mtp_max_depth')))
        fixed = normalize_settings(dict(mtp=True, mtp_depth=3))
        self.assertEqual(fixed['mtp_depth'], 3)
        self.assertIsNone(fixed['mtp_min_depth'])

    def test_fresh_train_requires_explicit_hub_model(self):
        fresh = ('--mode', 'train', '--from-dataset', 'testuser/reviewed')
        with self.assertRaises(SystemExit):
            self.build(*fresh)
        self.build(*fresh, '--model', 'testuser/custom-qwen', '--revision', 'v1')
        settings = self.read('lai-plan.json')['job']
        self.assertEqual((settings['model'], settings['revision']), ('testuser/custom-qwen', 'v1'))

    def test_tpu_and_offline_settings(self):
        flags = self.build('--device', 'tpu', '--offline', '--no-install',
                           '--model', '/kaggle/input/qwen/snapshot', '--dataset-source', 'testuser/qwen')
        self.assertEqual(flags['enable_internet'], 'false')
        self.assertEqual(flags['enable_tpu'], 'true')
        self.assertEqual(flags['machine_shape'], 'TpuV5E8')
        self.assertNotIn('docker_image', flags)
        self.assertNotIn('kaggle', self.read(cli.CODE_FILE)['metadata'])
        self.assertFalse(self.read('lai-plan.json')['job']['install_dependencies'])

    def test_experimental_bundle_contains_full_reproducible_settings(self):
        flags = self.build('--loop', '--ple', '--mtp', '--gated-residual', '--evaluate')
        plan = self.read('lai-plan.json')
        self.assertEqual(flags['machine_shape'], 'NvidiaTeslaT4')
        self.assertEqual(plan['job']['architecture'], 'loop')
        for name in ('ple', 'mtp', 'gated_residual'):
            self.assertTrue(plan['job'][name])
        self.assertEqual(plan['job']['architecture_layers'], list(range(8, 16)))
        self.assertIn('training/full.py', plan['code_files'])
        self.assertIn('training/data_cache.py', plan['code_files'])
        self.assertIn('training/prep_workers.py', plan['code_files'])
        self.assertIn('lai_model/architecture.py', plan['code_files'])
        self.assertIn('lai_model/forward.py', plan['code_files'])
        self.assertFalse(any(name.startswith('tests/') for name in plan['code_files']))
        self.assertIn('lai_model/dual_loop.py', plan['code_files'])
        self.assertNotIn('training/loop_res.py', plan['code_files'])
        self.assertIn('lai_model/architecture_config.py', plan['code_files'])

    def test_model_split_is_an_explicit_kaggle_setting(self):
        from training import kaggle_job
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
                     ('--loop', '--architecture-layers', '8,11'),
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
        with patch('subprocess.Popen', side_effect=AssertionError), self.assertRaisesRegex(ValueError, 'checksum'):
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
