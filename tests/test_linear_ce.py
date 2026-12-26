"""Numerical and integration gates for full-vocabulary projection backends."""
from contextlib import chdir, nullcontext, redirect_stderr, redirect_stdout
from importlib.util import find_spec
import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from kai_model import ce, loss_config
from .test_sft import tiny_model


STANDARD = dict(backend='standard')
CHUNKED = dict(backend='chunked', chunk_size=2)


class PolicyTests(unittest.TestCase):
    def test_auto_and_resume(self):
        resolve = loss_config.resolve
        self.assertEqual(resolve(SimpleNamespace(device='tpu')), STANDARD)
        self.assertEqual(resolve(SimpleNamespace(device='cuda')), dict(backend='chunked', chunk_size=256))
        self.assertEqual(resolve(SimpleNamespace(mtp=True))['chunk_size'], 128)
        self.assertIsNone(resolve(SimpleNamespace(), {}))
        saved = dict(linear_ce=CHUNKED)
        self.assertEqual(resolve(SimpleNamespace(), saved), CHUNKED)
        for options in (dict(loss_backend='standard'), dict(logit_chunk_size=3)):
            with self.assertRaisesRegex(ValueError, 'Resume mismatch'):
                resolve(SimpleNamespace(**options), saved)
            with self.assertRaisesRegex(ValueError, 'Legacy'):
                resolve(SimpleNamespace(**options), {})

    def test_bad_options(self):
        parser = argparse.ArgumentParser()
        loss_config.add_options(parser)
        for flags in (['--logit-chunk-size', '0'], ['--logit-chunk-size', '-1'],
                      ['--logit-chunk-size', '2147483648'],
                      ['--loss-backend', 'standard', '--logit-chunk-size', '4'],
                      ['--loss-backend', 'fused', '--logit-chunk-size', 'auto']):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                loss_config.check_args(parser, parser.parse_args(flags))

    def test_legacy_source_checks_are_exact(self):
        from training.data_cache_compat import LINEAR_CE, LINEAR_CE_SOURCES, pre_cpt_tokens_match
        for stage, extra in [('cpt', ['mtp.py']), ('sft', ['mp_pipeline.py', 'mp_dual.py']), ('rl', [])]:
            names = ['train.py', *extra]
            old = dict(stage=stage, source_sha256={name: LINEAR_CE[name][0] for name in names})
            sources = {name: LINEAR_CE[name][1] for name in names}
            if stage != 'rl':
                sources.update(LINEAR_CE_SOURCES)
            current = dict(stage=stage, source_sha256=sources)
            self.assertTrue(pre_cpt_tokens_match(old, current))
            self.assertFalse(pre_cpt_tokens_match(old, dict(current, linear_ce=CHUNKED)))
            for name in sources:
                changed = dict(current, source_sha256={**sources, name: 'changed'})
                self.assertFalse(pre_cpt_tokens_match(old, changed))

    def test_unified_standard_ce_resume_bridge_is_exact(self):
        from training.data_cache_compat import LINEAR_CE_SOURCES, UNIFIED_CE, pre_cpt_tokens_match

        sources = dict(LINEAR_CE_SOURCES)
        sources.update({name: pair[1] for name, pair in UNIFIED_CE.items()})
        current = dict(stage='cpt', linear_ce=STANDARD, source_sha256=sources)
        previous = dict(current, source_sha256={name: UNIFIED_CE[name][0] if name in UNIFIED_CE else digest
                                                for name, digest in sources.items()})
        self.assertTrue(pre_cpt_tokens_match(previous, current))
        self.assertFalse(pre_cpt_tokens_match(previous, dict(current, linear_ce=CHUNKED)))
        for name in UNIFIED_CE:
            changed = dict(current, source_sha256={**sources, name: 'changed'})
            self.assertFalse(pre_cpt_tokens_match(previous, changed))

    def test_no_silent_fused_fallback(self):
        with self.assertRaisesRegex(ValueError, 'CUDA'):
            loss_config.resolve(SimpleNamespace(loss_backend='fused', device='cpu'))
        with patch.object(loss_config, 'version', side_effect=loss_config.PackageNotFoundError):
            with self.assertRaisesRegex(ValueError, 'liger-kernel'):
                loss_config.resolve(SimpleNamespace(loss_backend='fused', device='cuda'))


@unittest.skipUnless(find_spec('torch'), 'install training dependencies')
class CEProbeTests(unittest.TestCase):
    def test_native_backends_match_loss_and_gradients(self):
        import torch

        missing = dict(backend='fused', installed=False, version=None, reason='liger-kernel is not installed')
        with patch.object(ce, 'fused_availability', return_value=missing):
            report = ce.probe(torch, 'cpu', chunk_size=2)
        self.assertTrue(report['ok'])
        self.assertEqual(report['backends']['standard']['status'], 'ok')
        self.assertEqual(report['backends']['chunked']['status'], 'ok')
        self.assertEqual(report['backends']['fused']['status'], 'unavailable')
        self.assertIn('chunked=ok', ce.format_probe(report))
        self.assertIn('fused=unavailable', ce.format_probe(report))
        self.assertNotIn('(;', ce.format_probe(report))
        for row in (report['backends']['standard'], report['backends']['chunked']):
            self.assertTrue(all(value >= 0 for value in row['max_abs_delta'].values()))

    def test_requested_fused_must_pass(self):
        import torch

        missing = dict(backend='fused', installed=False, version=None, reason='liger-kernel is not installed')
        with patch.object(ce, 'fused_availability', return_value=missing):
            report = ce.probe(torch, 'cpu', requested='fused')
        self.assertFalse(report['ok'])
        self.assertEqual(report['backends']['fused']['status'], 'unavailable')
        self.assertIn('liger-kernel is not installed', report['backends']['fused']['reason'])

    def test_optional_fused_failure_does_not_disable_native_ce(self):
        import torch

        installed = dict(backend='fused', installed=True, version='fixture', reason=None)
        original = ce.numerical_check

        def check(torch, device, policy, **kwargs):
            if policy['backend'] == 'fused':
                raise RuntimeError('incompatible fixture kernel')
            return original(torch, device, policy, **kwargs)

        with (patch.object(ce, 'fused_availability', return_value=installed),
              patch.object(ce, 'numerical_check', side_effect=check)):
            report = ce.probe(torch, 'cpu')
        self.assertTrue(report['ok'])
        self.assertEqual(report['backends']['fused']['status'], 'failed')
        self.assertIn('incompatible fixture kernel', report['backends']['fused']['reason'])

    def test_probe_rejects_invalid_chunk_and_backend(self):
        import torch

        with self.assertRaisesRegex(ValueError, 'positive integer'):
            ce.probe(torch, 'cpu', chunk_size=0)
        with self.assertRaisesRegex(ValueError, 'Unknown CE backend'):
            ce.probe(torch, 'cpu', requested='unknown')
        with self.assertRaisesRegex(ValueError, 'positive integer'):
            ce.numerical_check(torch, 'cpu', dict(backend='chunked', chunk_size='2'))


@unittest.skipUnless(find_spec('torch'), 'install training dependencies')
class ProjectionTests(unittest.TestCase):
    def compare(self, device, dtype, backend):
        import torch
        from kai_model.projection import linear_ce

        torch.manual_seed(30)
        embed = torch.nn.Embedding(320, 32, device=device)
        head = torch.nn.Linear(32, 320, bias=False, device=device)
        head.weight = embed.weight
        ids = torch.tensor([[1, 2, 3, 4], [3, 4, 1, 1]], device=device)
        labels = torch.tensor([[2, 3, 4, 5], [4, -100, -100, -100]], device=device)

        def run(policy):
            head.zero_grad(set_to_none=True)
            hidden = embed(ids) * .125
            hidden.retain_grad()
            calls = []
            hook = head.register_forward_pre_hook(lambda _, args: calls.append(len(args[0])))
            with torch.autocast(device, dtype=dtype, cache_enabled=False) if dtype else nullcontext():
                value = linear_ce(head, hidden, labels, policy, (4, 1))
            if policy == CHUNKED:
                self.assertEqual(calls, [2, 2, 1])
            (value / 5).backward()
            hook.remove()
            if policy == CHUNKED:
                self.assertEqual(calls[3:], [1, 2, 2])
            return value.detach(), hidden.grad, head.weight.grad

        expected = run(STANDARD)
        actual = run(backend)
        for x, y in zip(actual, expected, strict=True):
            torch.testing.assert_close(x, y, rtol=.02 if dtype else 2e-5, atol=.002 if dtype else 2e-6)

    def test_ragged_tied_weight_and_recompute(self):
        import torch
        self.compare('cpu', None, CHUNKED)
        self.compare('cpu', torch.bfloat16, CHUNKED)

    def test_empty_horizon_and_no_grad(self):
        import torch
        from kai_model.projection import linear_ce
        head = torch.nn.Linear(16, 32, bias=False)
        h = torch.randn(2, 4, 16, requires_grad=True)
        y = torch.full((2, 4), -100)
        loss = linear_ce(head, h, y, CHUNKED, (0, 0), multiple_heads=True)
        loss.backward()
        self.assertEqual(loss.item(), 0.)
        for grad in (head.weight.grad, h.grad):
            self.assertEqual(grad.count_nonzero(), 0)
        y[0, ::2] = 2
        with torch.no_grad(), patch('kai_model.projection.checkpoint', side_effect=AssertionError):
            torch.testing.assert_close(linear_ce(head, h, y, CHUNKED), linear_ce(head, h, y, STANDARD))

    def test_cuda_parity_and_peak(self):
        import torch
        from kai_model.projection import linear_ce
        if not torch.cuda.is_available():
            self.skipTest('requires CUDA')
        for dtype in [None, torch.float16] + ([torch.bfloat16] if torch.cuda.is_bf16_supported() else []):
            self.compare('cuda', dtype, CHUNKED)
        head = torch.nn.Linear(256, 16384, bias=False, device='cuda')
        h = torch.randn(1, 1024, 256, requires_grad=True, device='cuda')
        y = torch.zeros((1, 1024), dtype=torch.long, device='cuda')

        def peak(policy):
            h.grad = None
            head.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            linear_ce(head, h, y, policy, (1024,)).backward()
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated()
        self.assertLess(peak(dict(backend='chunked', chunk_size=64)), peak(STANDARD))

    def test_cuda_liger(self):
        import torch
        if not torch.cuda.is_available() or not find_spec('liger_kernel'):
            self.skipTest('requires CUDA and liger-kernel')
        self.compare('cuda', None, dict(backend='fused'))
        if torch.cuda.is_bf16_supported():
            self.compare('cuda', torch.bfloat16, dict(backend='fused'))


@unittest.skipUnless(find_spec('torch') and find_spec('transformers'), 'install training dependencies')
class TinyModelTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / 'tiny'
        tiny_model(self.path)

    def test_real_model_gradients_validation_and_pipeline(self):
        import torch
        from kai_model import mtp, projection
        from training import mp_pipeline, qwen, train

        device = torch.device('cpu')
        batch = [train.Example([1, 2], [3, 4, 5, 6]), train.Example([7], [8])]
        for use_mtp in (False, True):
            model = qwen.load_model(str(self.path), dtype=torch.float32)
            if use_mtp:
                model.config.mtp_num_hidden_layers = 1
                model.config.mtp_use_dedicated_embeddings = False
                mtp.attach(model, mtp.Predictor(model.config), .3, 2)
            keys = set(model.state_dict())

            def run(policy):
                projection.attach(model, policy)
                model.train()
                model.zero_grad(set_to_none=True)
                loss = train.loss_sum(model, batch, 0, device)
                (loss / 5).backward()
                grads = {k: p.grad for k, p in model.named_parameters()}
                valid = train.validate(model, batch, 2, 0, device)
                with torch.no_grad():
                    logits = model(**train.collate(batch, 0, device)[0]).logits
                return loss.detach(), grads, valid, logits

            reference = run(STANDARD)
            actual = run(CHUNKED)
            self.assertEqual(keys, set(model.state_dict()))
            torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)
            if not use_mtp:
                decoded = mp_pipeline.decoder_batch(model, batch, 0, device)
                torch.testing.assert_close(mp_pipeline.projection_loss(model, decoded), reference[0])
            else:
                model.train()
                model.zero_grad(set_to_none=True)
                train.loss_sum(model, batch[1:], 0, device).backward()
                for p in model.mtp.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertEqual(p.grad.count_nonzero(), 0)

    def test_standard_supervised_forward_matches_original_logits_path(self):
        import torch
        from kai_model import projection
        from training import qwen, train

        model = qwen.load_model(str(self.path), dtype=torch.float32)
        projection.attach(model, STANDARD)
        batch = [train.Example([1, 2], [3, 4, 5, 6]), train.Example([7], [8])]
        inputs, labels = train.collate(batch, 0, torch.device('cpu'))
        model.train()

        def run(unified):
            model.zero_grad(set_to_none=True)
            if unified:
                loss = train.loss_sum(model, batch, 0, torch.device('cpu'))
            else:
                loss = train.cross_entropy_sum(model(**inputs).logits, labels)
            loss.backward()
            return loss.detach(), {name: p.grad for name, p in model.named_parameters()}

        expected = run(False)
        actual = run(True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_benchmark_compares_matched_updates(self):
        from training import cli
        report = self.root / 'bench.json'
        cli.main(['bench-train', '--model', str(self.path), '--device', 'cpu', '--cpu-threads', '1',
                  '--stage', 'sft', '--max-length', '16', '--gradient-accumulation', '2',
                  '--warmup', '1', '--repeats', '1', '--json', str(report),
                  '--baseline-loss-backend', 'standard', '--loss-backend', 'chunked', '--logit-chunk-size', '2'])
        result = json.loads(report.read_text())
        a, b = result['baseline'], result['candidate']
        self.assertEqual(a['linear_ce'], STANDARD)
        self.assertEqual(b['linear_ce'], CHUNKED)
        self.assertEqual(a['effective_tokens_per_update'], b['effective_tokens_per_update'])
        self.assertAlmostEqual(a['initial_loss'], b['initial_loss'], places=5)
        self.assertAlmostEqual(a['losses'][0], b['losses'][0], places=5)

    def test_cli_sweep_runs_real_updates_in_reused_worker(self):
        import subprocess
        import sys

        report = self.root / 'ce.json'
        entry = Path(__file__).resolve().parents[1] / 'kai'
        result = subprocess.run([
            sys.executable, str(entry), 'bench-train', '--model', str(self.path), '--device', 'cpu',
            '--cpu-threads', '1', '--max-length', '8', '--chunks', '2', '--warmup', '1', '--repeats', '1',
            '--json', str(report)], capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        a, b = json.loads(report.read_text())['runs']
        self.assertEqual(result.stderr.count('Model ready in'), 2)
        self.assertEqual(result.stderr.count('Warmup done in'), 2)
        self.assertTrue(all(r['setup_seconds'] > 0 and r['warmup_seconds'] > 0 for r in (a, b)))
        self.assertEqual((a['linear_ce'], b['linear_ce']), (STANDARD, CHUNKED))
        self.assertEqual((a['max_length'], b['max_length']), (8, 8))
        self.assertAlmostEqual(a['initial_loss'], b['initial_loss'], places=5)

    def test_cpt_resume_keeps_chunks(self):
        import torch
        from training import prepare_stage, sft
        prepare_stage.prepare('cpt', self.root / 'data')

        def run(name, steps, *extra):
            sft.main(['--model', str(self.path), '--device', 'cpu', '--stage', 'cpt',
                      '--data', str(self.root / 'data'), '--max-steps', str(steps), '--max-length', '16',
                      '--gradient-accumulation', '1', '--no-data-cache', '--no-hf-upload', '--no-wandb',
                      '--output', str(self.root / name), *extra])
            return torch.load(self.root / name / 'checkpoint.pt', weights_only=True, map_location='cpu')

        whole = run('whole', 2, '--logit-chunk-size', '2')
        run('partial', 1, '--loss-backend', 'chunked', '--logit-chunk-size', '2')
        resumed = run('resumed', 2, '--resume', str(self.root / 'partial/checkpoint.pt'))
        self.assertEqual(resumed['signature']['linear_ce'], CHUNKED)
        torch.testing.assert_close(resumed['full'], whole['full'], rtol=0, atol=0)


class IsolatedBenchmarkTests(unittest.TestCase):
    def test_oom_does_not_skip_candidate_or_next_length(self):
        from evaluation import bench_ce
        from training import cli

        success = dict(status='ok', peak_allocated_bytes_by_device={'cuda:0': 2**30},
                       initial_loss=9.5, effective_tokens_per_second=100)
        trials = [dict(status='oom', reason='CUDA out of memory'), success, success, success]
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as out:
            path = Path(folder) / 'report.json'
            with patch.object(bench_ce, 'ProcessPoolExecutor') as factory:
                pools = [MagicMock(), MagicMock()]
                factory.side_effect = pools
                for pool, cases in zip(pools, [trials[:1], trials[1:]], strict=True):
                    pool.__enter__.return_value = pool
                    pool.submit.return_value.result.side_effect = cases
                cli.main(['bench-train', '--model', 'Qwen/Qwen3.5-0.8B', '--lengths', '1024', '2048',
                          '--json', str(path)])
            report = json.loads(path.read_text())
            self.assertEqual([r['status'] for r in report['runs']], ['oom', 'ok', 'ok', 'ok'])
            self.assertEqual(factory.call_count, 2)
            self.assertEqual([p.submit.call_count for p in pools], [1, 3])
            options = [call.args[1] for p in pools for call in p.submit.call_args_list]
            self.assertEqual([a.logit_chunk_size for a in options], [None, 256] * 2)
            self.assertTrue(all(a.parallelism == 'mp' for a in options))
            self.assertTrue(all(a.revision == report['revision'] for a in options))
            self.assertIn('loss delta +0', out.getvalue())

    def test_terminal_sweep_preserves_existing_files_and_compares_within_length(self):
        from evaluation import bench_ce
        from training import cli

        base = dict(status='ok', peak_allocated_bytes_by_device={'cuda:0': 3 * 2**30, 'cuda:1': 2**30},
                    initial_loss=9.5, effective_tokens_per_second=100)
        candidate = dict(base, effective_tokens_per_second=120, initial_loss=9.5001)
        trials = [base, candidate, dict(status='oom', reason='CUDA out of memory'), candidate]
        with TemporaryDirectory() as folder, chdir(folder), redirect_stdout(io.StringIO()) as out:
            Path('ce.json').write_text('keep')
            with patch.object(bench_ce, 'trials') as runner:
                runner.return_value.__enter__.return_value.side_effect = trials
                cli.main(['bench-train', '--model', 'Qwen/Qwen3.5-0.8B', '--lengths', '1024', '2048',
                          '--chunks', '128'])
            self.assertEqual(Path('ce.json').read_text(), 'keep')
            self.assertNotIn('Saved', out.getvalue())
            table = out.getvalue().split('CE results')[-1]
            self.assertIn('cuda:0', table)
            self.assertIn('cuda:1', table)
            self.assertIn('OOM', table)
            self.assertEqual(table.count('+20.0%'), 1)
            self.assertEqual(table.count('+0.0001'), 1)
            self.assertEqual(table.splitlines()[-1].split(), [
                '2048', 'chunked/128', '3.00', '1.00', '120.0', '-', '9.500100', '-'])

    def test_retire_worker_after_retained_allocation(self):
        from evaluation import bench_ce

        with patch.object(bench_ce, 'ProcessPoolExecutor') as factory, bench_ce.trials() as run:
            pool = factory.return_value.__enter__.return_value
            pool.submit.return_value.result.side_effect = [
                dict(status='ok', retained_bytes_by_device=[0, 1]),
                dict(status='ok', retained_bytes_by_device=[0, 0])]
            with redirect_stdout(io.StringIO()):
                run('first')
                run('second')
            self.assertEqual(factory.call_count, 2)

    def test_sweep_rejects_ambiguous_flags_before_loading(self):
        from training import cli

        for option in (['--lengths', '1'], ['--max-length', '8', '--lengths', '8'],
                       ['--baseline-loop'], ['--baseline-loss-backend', 'standard'],
                       ['--logit-chunk-size', '64'], ['--loss-backend', 'auto']):
            with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                cli.main(['bench-train', '--model', 'unused', '--chunks', '128', *option])
            self.assertEqual(ctx.exception.code, 2)
