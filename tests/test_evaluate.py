"""Standalone checkpoint validation CLI and report integration tests."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from training import cli, evaluate, qwen
from kai_model.architecture_config import architecture_settings

ENTRY = Path(__file__).resolve().parents[1] / 'kai'
HAS_TRAINING_DEPS = all(find_spec(name) for name in ('torch', 'transformers', 'tokenizers', 'yaml'))


class EvaluateCLITests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(PathTemporaryDirectory()))

    def test_dispatch_forwards_arguments(self):
        argv = ['evaluate', '--checkpoint', 'checkpoint.pt', '--validation-config', 'validation.yaml',
                '--mode', 'quick', '--output', 'reports', '--batch-size', '2', '--benchmark']
        with patch('training.evaluate.main', return_value='evaluated') as main:
            self.assertEqual(cli.main(argv), 'evaluated')
        main.assert_called_once_with(argv[1:])

    def test_entrypoint_help_lists_validation_contract(self):
        result = subprocess.run([str(ENTRY), 'evaluate', '--help'], text=True, capture_output=True,
                                env={**os.environ, 'HF_HUB_OFFLINE': '1'})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for flag in ('--checkpoint', '--validation-config', '--mode', '--output',
                     '--batch-size', '--benchmark', '--data-cache-dir', '--no-data-cache',
                     '--dtype', '--attention-backend'):
            self.assertIn(flag, result.stdout)

    def test_invalid_batch_size_fails_before_loading_checkpoint(self):
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as raised:
            evaluate.main(['--checkpoint', 'missing.pt', '--validation-config', 'missing.yaml',
                           '--mode', 'quick', '--batch-size', '0'])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn('--batch-size must be a positive integer or auto', stderr.getvalue())

    def test_missing_checkpoint_is_an_input_error(self):
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as raised:
            evaluate.main(['--checkpoint', str(self.work / 'missing.pt'),
                           '--validation-config', str(self.work / 'missing.yaml'), '--mode', 'full'])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn('Checkpoint does not exist', stderr.getvalue())

    def test_output_file_is_rejected_without_touching_it(self):
        checkpoint = self.work / 'checkpoint.pt'
        checkpoint.write_bytes(b'checkpoint')
        config = self.work / 'validation.yaml'
        config.write_text('datasets:\n  - name: target\n    path: unused.jsonl\n    role: target\n',
                          encoding='utf-8')
        output = self.work / 'reports'
        output.write_text('keep', encoding='utf-8')
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as raised:
            evaluate.main(['--checkpoint', str(checkpoint), '--validation-config', str(config),
                           '--mode', 'quick', '--output', str(output)])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn('not a directory', stderr.getvalue())
        self.assertEqual(output.read_text(encoding='utf-8'), 'keep')
        self.assertEqual(checkpoint.read_bytes(), b'checkpoint')

    def test_benchmark_requires_benchmark_configuration(self):
        checkpoint = self.work / 'checkpoint.pt'
        checkpoint.write_bytes(b'checkpoint')
        config = self.work / 'validation.yaml'
        config.write_text('datasets:\n  - name: target\n    path: unused.jsonl\n    role: target\n',
                          encoding='utf-8')
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as raised:
            evaluate.main(['--checkpoint', str(checkpoint), '--validation-config', str(config),
                           '--mode', 'quick', '--benchmark'])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn('requires validation.benchmark', stderr.getvalue())

    def test_checkpoint_and_default_output_resolution(self):
        run = self.work / 'run'
        run.mkdir()
        best = run / 'checkpoint.best.pt'
        best.write_bytes(b'best')
        self.assertEqual(evaluate.resolve_checkpoint(run), best)
        self.assertEqual(evaluate.resolve_checkpoint(best), best)
        output = evaluate.default_output(best, 'full')
        self.assertEqual(output, Path.cwd() / 'validation-reports' / 'run-checkpoint.best-full')
        self.assertFalse(output.is_relative_to(run))
        previous = Path.cwd()
        os.chdir(run)
        try:
            from_run = evaluate.default_output(best, 'full')
        finally:
            os.chdir(previous)
        self.assertEqual(from_run, self.work / 'validation-reports' / 'run-checkpoint.best-full')
        self.assertFalse(from_run.is_relative_to(run))


class PathTemporaryDirectory:
    """Small local alias to keep test setup consistent with pathlib paths."""
    def __new__(cls):
        from tempfile import TemporaryDirectory

        temporary = TemporaryDirectory(prefix='kai evaluate tests ')
        return temporary


@unittest.skipUnless(HAS_TRAINING_DEPS, 'install training dependencies and PyYAML')
class EvaluateIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from .test_sft import tiny_model

        cls.temporary = PathTemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.snapshot = cls.root / 'tiny'
        tiny_model(cls.snapshot)
        model = qwen.load_model(str(cls.snapshot), dtype=torch.float32)
        cls.checkpoint = cls.root / 'run' / 'checkpoint.best.pt'
        cls.checkpoint.parent.mkdir()
        state = {
            'signature': {'stage': 'sft', 'method': 'full', 'model': str(cls.snapshot),
                          'revision': None, 'dtype': 'torch.float32',
                          'architecture': architecture_settings()},
            'step': 7,
            'full': {name: value.detach() for name, value in model.named_parameters()},
            'extra': {'tokens_seen': 99, 'validation': {'tokens_seen': 99}},
        }
        torch.save(state, cls.checkpoint)
        del model
        cls.dataset = cls.root / 'validation.jsonl'
        cls.dataset.write_text('\n'.join(json.dumps(row) for row in (
            {'instruction': 'hello', 'output': '你好'},
            {'instruction': 'goodbye', 'output': '再見'},
        )) + '\n', encoding='utf-8')
        cls.config = cls.root / 'validation.yaml'
        cls.config.write_text(
            'datasets:\n  - name: target\n    path: ' + json.dumps(str(cls.dataset)) + '\n'
            '    role: target\n    kind: sft\nquick:\n  max_rows: 1\n', encoding='utf-8')

    def run_evaluate(self, mode, output, *extra):
        with redirect_stdout(io.StringIO()):
            return evaluate.main(['--checkpoint', str(self.checkpoint),
                                  '--validation-config', str(self.config), '--mode', mode,
                                  '--output', str(output), '--device', 'cpu', '--no-data-cache', *extra])

    def test_quick_validation_publishes_reports_without_changing_checkpoint(self):
        before = sha256(self.checkpoint.read_bytes()).hexdigest()
        run_files = sorted(path.name for path in self.checkpoint.parent.iterdir())
        output = self.root / 'quick-report'
        summary = self.run_evaluate('quick', output, '--batch-size', '2')
        report = json.loads((output / 'validation.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['step'], 7)
        self.assertEqual(report['level'], 'quick')
        self.assertEqual(report['step'], 7)
        self.assertEqual(report['tokens_seen'], 99)
        self.assertEqual(report['datasets']['target']['metrics']['examples'], 1)
        self.assertTrue((output / 'validation.md').is_file())
        self.assertTrue((output / 'validation-history.json').is_file())
        self.assertTrue((output / 'evaluation.json').is_file())
        self.assertEqual(sha256(self.checkpoint.read_bytes()).hexdigest(), before)
        self.assertEqual(sorted(path.name for path in self.checkpoint.parent.iterdir()), run_files)

    def test_explicit_evaluation_dtype_and_sdpa_use_public_cli(self):
        output = self.root / 'explicit-sdpa'
        with redirect_stdout(io.StringIO()):
            summary = cli.main(['evaluate', '--checkpoint', str(self.checkpoint),
                                '--validation-config', str(self.config), '--mode', 'quick',
                                '--output', str(output), '--device', 'cpu', '--no-data-cache',
                                '--dtype', 'auto', '--attention-backend', 'sdpa'])
        self.assertEqual(summary['storage_dtype'], 'float32')
        self.assertEqual(summary['compute_dtype'], 'float32')
        self.assertEqual(summary['attention_backend'], 'sdpa')
        self.assertEqual(json.loads((output/'evaluation.json').read_text()), summary)
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
            self.run_evaluate('quick', self.root/'invalid-fp16-cpu', '--dtype', 'fp16')
        self.assertIn('Reduced-precision inference requires CUDA', stderr.getvalue())

    def test_full_validation_uses_the_complete_dataset(self):
        output = self.root / 'full-report'
        self.run_evaluate('full', output)
        report = json.loads((output / 'validation.json').read_text(encoding='utf-8'))
        self.assertEqual(report['level'], 'full')
        self.assertEqual(report['datasets']['target']['metrics']['examples'], 2)

    def test_validation_token_cache_honors_cli_environment_and_disable_flags(self):
        for source in ('cli', 'environment', 'disabled'):
            with self.subTest(source=source):
                cache = self.root / f'{source}-cache'
                output = self.root / f'{source}-report'
                argv = ['--checkpoint', str(self.checkpoint),
                        '--validation-config', str(self.config), '--mode', 'quick',
                        '--output', str(output), '--device', 'cpu']
                environment = {}
                if source == 'cli':
                    argv += ['--data-cache-dir', str(cache)]
                else:
                    environment['KAI_DATA_CACHE_DIR'] = str(cache)
                    if source == 'disabled':
                        argv.append('--no-data-cache')
                with patch.dict(os.environ, environment), redirect_stdout(io.StringIO()):
                    evaluate.main(argv)
                files = list((cache / 'validation').glob('*.json.gz'))
                self.assertEqual(len(files), 0 if source == 'disabled' else 1)

    def test_yaml_can_disable_validation_token_cache(self):
        config = self.root / 'no-token-cache.yaml'
        config.write_text(self.config.read_text(encoding='utf-8') + 'token_cache: false\n',
                          encoding='utf-8')
        cache = self.root / 'unused-cache'
        output = self.root / 'no-token-cache-report'
        with redirect_stdout(io.StringIO()):
            evaluate.main(['--checkpoint', str(self.checkpoint),
                           '--validation-config', str(config), '--mode', 'quick',
                           '--output', str(output), '--device', 'cpu',
                           '--data-cache-dir', str(cache)])
        self.assertFalse(cache.exists())

    def test_default_output_is_separate_from_the_training_run(self):
        work = self.root / 'cli-work'
        work.mkdir()
        previous = Path.cwd()
        os.chdir(work)
        try:
            with redirect_stdout(io.StringIO()):
                evaluate.main(['--checkpoint', str(self.checkpoint),
                               '--validation-config', str(self.config), '--mode', 'quick',
                               '--device', 'cpu', '--no-data-cache'])
        finally:
            os.chdir(previous)
        output = work / 'validation-reports' / 'run-checkpoint.best-quick'
        self.assertTrue((output / 'validation.json').is_file())
        self.assertFalse(output.is_relative_to(self.checkpoint.parent))

    def test_benchmark_flag_runs_configured_benchmark_synchronously(self):
        config = self.root / 'benchmark.yaml'
        config.write_text(
            'datasets:\n  - name: target\n    path: ' + json.dumps(str(self.dataset)) + '\n'
            '    role: target\n    kind: sft\nbenchmark:\n    backend: command\n    tasks: [fixture]\n'
            '    output_name: capability\n', encoding='utf-8')
        output = self.root / 'benchmark-report'
        metadata = {'status': 'completed', 'score': 1.0}
        with patch('training.validation.benchmark.run_benchmark', return_value=metadata) as benchmark:
            with redirect_stdout(io.StringIO()):
                evaluate.main(['--checkpoint', str(self.checkpoint),
                               '--validation-config', str(config), '--mode', 'quick',
                               '--output', str(output), '--device', 'cpu', '--no-data-cache', '--benchmark'])
        benchmark.assert_called_once()
        self.assertEqual(benchmark.call_args.args[0].backend, 'command')
        self.assertEqual(benchmark.call_args.args[1:],
                         (self.checkpoint, output / 'capability'))
        self.assertEqual(benchmark.call_args.kwargs, dict(device='cpu', asynchronous=False))
        self.assertEqual(json.loads((output / 'evaluation.json').read_text(encoding='utf-8'))['benchmark'],
                         metadata)


if __name__ == '__main__':
    unittest.main()
