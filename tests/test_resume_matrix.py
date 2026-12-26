"""Process-isolated exact resume matrix on real tiny Qwen3.5 models.

Run with: python -m unittest tests.test_resume_matrix -v
"""
import copy
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from .resume_helpers import (
    assert_checkpoint_equal, assert_trace_continues, prepare_fixture, run_distributed_worker,
    run_worker, sft_argv,
)
from training import sft, train


class CheckpointComparisonTests(unittest.TestCase):
    def test_gpu_tolerance_policy_is_dtype_based_and_reports_maxima(self):
        for dtype, accepted, rejected in (
                (torch.float32, 5e-6, 2e-5),
                (torch.float16, 1e-3, 4e-3),
                (torch.bfloat16, 1e-2, 4e-2)):
            with self.subTest(dtype=dtype):
                expected = {'full': {'weight': torch.zeros(1, dtype=dtype)},
                            'optimizer': {}, 'scaler': {}}
                actual = {'full': {'weight': torch.tensor([accepted], dtype=dtype)},
                          'optimizer': {}, 'scaler': {}}
                maxima = assert_checkpoint_equal(expected, actual, device='cuda')
                self.assertGreater(maxima['full'], 0.)
                actual['full']['weight'] = torch.tensor([rejected], dtype=dtype)
                with self.assertRaises(AssertionError):
                    assert_checkpoint_equal(expected, actual, device='cuda')

    def test_cpu_tensor_comparison_is_bitwise(self):
        expected = {'full': {'weight': torch.tensor([0.0])}, 'optimizer': {}, 'scaler': {}}
        actual = {'full': {'weight': torch.tensor([-0.0])}, 'optimizer': {}, 'scaler': {}}
        with self.assertRaises(AssertionError):
            assert_checkpoint_equal(expected, actual)


class ResumeMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = patch.dict(os.environ, HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1',
                             MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        cls.env.start()
        cls.addClassCleanup(cls.env.stop)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        prepare_fixture(cls.root)
        # A legal local SFT parent for the QAT stage.
        parent = cls.root / 'sft-parent'
        argv = sft_argv(cls.root, parent, '--max-steps', '1')
        run_worker(cls.request('parent', argv), cls.root / 'parent-trace.json')

    @classmethod
    def request(cls, name, argv, **kwargs):
        path = cls.root / f'{name}.request.json'
        path.write_text(json.dumps(dict(argv=[str(x) for x in argv], **kwargs)), encoding='utf-8')
        return path

    def run_case(self, name, flags, *, n=4, split=2, stage='sft', fail_at=None,
                 fixed_logits=False, qat_parent=False, device='cpu'):
        outputs = self.root / name
        outputs.mkdir()
        common = [*flags]
        if qat_parent:
            common += ['--init-full', str(self.root / 'sft-parent')]
        reference_argv = sft_argv(self.root, outputs / 'a', *common, '--max-steps', str(n), stage=stage, device=device)
        first_argv = sft_argv(self.root, outputs / 'b', *common, '--max-steps', str(split), stage=stage, device=device)
        resumed_argv = sft_argv(self.root, outputs / 'c', *common, '--max-steps', str(n),
                                '--resume', str(outputs / 'b/checkpoint.pt'), stage=stage, device=device)
        if fail_at is not None:
            reference_argv += ['--skip-bad-batch']
            first_argv += ['--skip-bad-batch']
            resumed_argv += ['--skip-bad-batch']
        reference = run_worker(self.request(name + '-a', reference_argv, fail_at=fail_at,
                                            fixed_logits=fixed_logits), outputs / 'a.trace.json')
        first = run_worker(self.request(name + '-b', first_argv, fail_at=fail_at,
                                        fixed_logits=fixed_logits), outputs / 'b.trace.json')
        resumed = run_worker(self.request(name + '-c', resumed_argv, fixed_logits=fixed_logits),
                             outputs / 'c.trace.json')
        self.assertEqual(first['updates'][-1]['step'], split)
        assert_trace_continues(reference, resumed, split)
        self.assertEqual([r['step'] for r in resumed['updates']], list(range(split + 1, n + 1)))
        if fail_at is not None:
            self.assertEqual(reference['failures'][0]['attempt'], fail_at)
            self.assertTrue(any(row['attempt'] != row['step'] for row in reference['updates']))
            if fail_at == 1:
                self.assertEqual(reference['updates'][0]['attempt'], 2)
        a_state = torch.load(outputs / 'a/checkpoint.pt', weights_only=True, map_location='cpu')
        c_state = torch.load(outputs / 'c/checkpoint.pt', weights_only=True, map_location='cpu')
        self.assertEqual(a_state['step'], c_state['step'])
        self.assertEqual(a_state['signature'], c_state['signature'])
        for field in ('attempt', 'consecutive_bad_batches', 'phase'):
            self.assertEqual(a_state['extra'][field], c_state['extra'][field], field)
        for key in ('full', 'optimizer', 'scaler'):
            maxima = assert_checkpoint_equal({key: a_state[key]}, {key: c_state[key]})
            self.assertFalse(maxima)
        if fixed_logits:
            self.assertEqual(reference['fixed_logits'], resumed['fixed_logits'])
            self.assertEqual(reference['labels'], resumed['labels'])
        return reference, first, resumed

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv('KAI_TEST_GPU') == '1',
                         'set KAI_TEST_GPU=1 on a CUDA host for GPU resume cases')
    def test_gpu_bfd_amp_checkpoint_tolerance(self):
        outputs = self.root / 'gpu'
        outputs.mkdir()
        flags = ['--epochs', '2', '--packing', 'bfd', '--token-budget', '24',
                 '--mixed-precision', 'bf16']
        def run(name, steps=3, *extra):
            argv = sft_argv(self.root, outputs / name, *flags, '--max-steps', str(steps), device='cuda')
            argv += list(extra)
            return run_worker(self.request('gpu-' + name, argv), outputs / f'{name}.trace.json', timeout=300)
        a = run('a')
        run('b', 1)
        c = run('c', 3, '--resume', str(outputs / 'b/checkpoint.pt'))
        maxima = assert_trace_continues(a, c, 1, device='cuda')
        expected = torch.load(outputs / 'a/checkpoint.pt', weights_only=True, map_location='cpu')
        actual = torch.load(outputs / 'c/checkpoint.pt', weights_only=True, map_location='cpu')
        self.assertEqual(expected['signature'], actual['signature'])
        self.assertEqual(expected['step'], actual['step'])
        for field in ('attempt', 'consecutive_bad_batches', 'phase'):
            self.assertEqual(expected['extra'][field], actual['extra'][field], field)
        for key in ('full', 'optimizer', 'scaler'):
            for section, maximum in assert_checkpoint_equal(
                    {key: expected[key]}, {key: actual[key]}, device='cuda').items():
                maxima[f'checkpoint.{section}'] = maximum
        print('GPU resume maximum absolute deviations:', json.dumps(maxima, sort_keys=True))

    def test_cpt_bfd_chunked_ce_mid_epoch_and_cross_epoch(self):
        for name, split in (('mid', 1), ('cross', 3)):
            with self.subTest(case=name):
                reference, _, resumed = self.run_case(
                    'cpt-' + name, ['--epochs', '2', '--packing', 'bfd', '--token-budget', '32',
                                    '--loss-backend', 'chunked', '--logit-chunk-size', '2',
                                    '--gradient-accumulation', '1'],
                    n=4, split=split, stage='cpt')
                self.assertEqual(len(reference['updates']), 4)
                self.assertGreater(len({json.dumps(r['data']) for r in reference['updates'][:2]}), 1)
                epochs = [r['epoch'] for r in reference['metrics'] if 'epoch' in r]
                self.assertGreater(len(set(epochs)), 1)
                phases = [row['extra']['phase'] for row in resumed['checkpoints']]
                self.assertIn('finalize', phases)
                self.assertEqual(phases[-1], 'publish')

    def test_sft_padded_mixed_lengths_bad_batch_attempt_cursor(self):
        reference, first, resumed = self.run_case(
            'sft-padded-bad', ['--epochs', '2', '--packing', 'off', '--token-budget', '16',
                               '--loss-backend', 'chunked', '--logit-chunk-size', '3'],
            n=3, split=2, fail_at=1)
        self.assertEqual(len(first['failures']), 1)
        self.assertEqual(first['updates'][0]['attempt'], 2)
        self.assertEqual(resumed['updates'][0]['attempt'], 4)
        self.assertTrue(any(len(batch) == 1 for row in reference['updates'] for batch in row['data']))
        # Inherit the complete packing/budget policy rather than restating it.
        inherit = sft_argv(self.root, self.root / 'sft-padded-bad/inherit', '--max-steps', '3',
                           '--resume', str(self.root / 'sft-padded-bad/b/checkpoint.pt'))
        trace = run_worker(self.request('inherit', inherit), self.root / 'sft-padded-bad/inherit.trace.json')
        assert_trace_continues(reference, trace, 2)

    def test_sft_bfd_bad_batch_mid_epoch(self):
        self.run_case('sft-bfd-bad', ['--epochs', '2', '--packing', 'bfd', '--token-budget', '24'],
                      n=3, split=2, fail_at=2)

    def test_dense_qat_parent_master_weights_optimizer_and_fixed_logits(self):
        reference, _, resumed = self.run_case(
            'qat', ['--epochs', '2', '--packing', 'bfd', '--token-budget', '24'],
            n=3, split=1, stage='qat', fixed_logits=True, qat_parent=True)
        state = torch.load(self.root / 'qat/c/checkpoint.pt', weights_only=True, map_location='cpu')
        self.assertEqual(state['signature']['quantization'], reference['checkpoints'][-1]['signature']['quantization'])
        self.assertIsNotNone(state['signature']['parent']['checkpoint_sha256'])
        self.assertTrue(any(k.endswith('mlp.down_proj') for k in state['signature']['quantization']['projections']))
        self.assertEqual(state['signature']['quantization']['frozen'], 0)
        self.assertEqual(len(state['optimizer']['state']), len(state['full']))

    def test_mtp_packing_short_samples_and_depth_continuity(self):
        reference, _, resumed = self.run_case(
            'mtp', ['--epochs', '2', '--packing', 'bfd', '--token-budget', '24', '--mtp',
                    '--mtp-depth', '2', '--loss-backend', 'chunked', '--logit-chunk-size', '2'],
            n=4, split=2)
        self.assertTrue(all(row['mtp_depth'] in (1, 2) for row in reference['updates']))
        self.assertTrue(any(tokens <= 2 for row in reference['updates']
                            for batch in row['data'] if batch and batch['kind'] == 'packed'
                            for tokens in batch['sample_tokens']),
                        'fixture must include a sample without depth-2 targets')
        self.assertEqual([r['mtp_depth'] for r in resumed['updates']],
                         [r['mtp_depth'] for r in reference['updates'][2:]])

    def test_validation_interruption_before_and_after_evaluation(self):
        outputs = self.root / 'validation-interrupt'
        outputs.mkdir()
        flags = ['--epochs', '2', '--packing', 'bfd', '--token-budget', '24', '--save-best']
        reference = run_worker(
            self.request('validation-interrupt-a', sft_argv(
                self.root, outputs / 'a', *flags, '--max-steps', '4')),
            outputs / 'a.trace.json')
        for when in ('before', 'after'):
            with self.subTest(when=when):
                first_argv = sft_argv(self.root, outputs / f'b-{when}', *flags, '--max-steps', '4')
                first = run_worker(self.request(
                    f'validation-interrupt-b-{when}', first_argv, expect_failure=True,
                    fail_validation={'step': 2, 'phase': 'train', 'when': when}),
                    outputs / f'b-{when}.trace.json')
                self.assertEqual(first['error']['type'], 'RuntimeError')
                state = torch.load(outputs / f'b-{when}/checkpoint.pt', weights_only=True)
                self.assertEqual((state['step'], state['extra']['phase']), (2, 'train'))
                self.assertFalse((outputs / f'b-{when}/summary.json').exists())
                resumed_argv = sft_argv(
                    self.root, outputs / f'c-{when}', *flags, '--max-steps', '4',
                    '--resume', str(outputs / f'b-{when}/checkpoint.pt'))
                resumed = run_worker(self.request(
                    f'validation-interrupt-c-{when}', resumed_argv), outputs / f'c-{when}.trace.json')
                assert_trace_continues(reference, resumed, 2)
                self.assertEqual([r['step'] for r in resumed['updates']], [3, 4])
                self.assertEqual([r['step'] for r in resumed['metrics']
                                  if r.get('validation_kind') == 'periodic'], [3])
                self.assertTrue((outputs / f'c-{when}/checkpoint.best.json').is_file())
                self.assertFalse((outputs / f'c-{when}/checkpoint.best.tmp').exists())

    def test_final_validation_interruption_resumes_finalize_only_once(self):
        outputs = self.root / 'finalize-interrupt'
        outputs.mkdir()
        flags = ['--epochs', '2', '--packing', 'bfd', '--token-budget', '24', '--save-best']
        reference = run_worker(
            self.request('finalize-interrupt-a', sft_argv(
                self.root, outputs / 'a', *flags, '--max-steps', '4')),
            outputs / 'a.trace.json')
        for when in ('before', 'after'):
            with self.subTest(when=when):
                first_argv = sft_argv(self.root, outputs / f'b-{when}', *flags, '--max-steps', '4')
                first = run_worker(self.request(
                    f'finalize-interrupt-b-{when}', first_argv, expect_failure=True,
                    fail_validation={'step': 4, 'phase': 'finalize', 'when': when}),
                    outputs / f'b-{when}.trace.json')
                self.assertEqual(first['error']['type'], 'RuntimeError')
                self.assertEqual(first['checkpoints'][-1]['extra']['phase'], 'finalize')
                self.assertFalse((outputs / f'b-{when}/summary.json').exists())
                resumed_argv = sft_argv(
                    self.root, outputs / f'c-{when}', *flags, '--max-steps', '4',
                    '--resume', str(outputs / f'b-{when}/checkpoint.pt'))
                resumed = run_worker(self.request(
                    f'finalize-interrupt-c-{when}', resumed_argv), outputs / f'c-{when}.trace.json')
                self.assertEqual(resumed['updates'], [])
                self.assertTrue(resumed['summary']['finalize_only'])
                self.assertFalse(any('grad_norm' in row for row in resumed['metrics']))
                self.assertEqual(reference['summary']['validation_loss_after'],
                                 resumed['summary']['validation_loss_after'])
                expected = torch.load(outputs / 'a/checkpoint.pt', weights_only=True, map_location='cpu')
                actual = torch.load(outputs / f'c-{when}/checkpoint.pt',
                                    weights_only=True, map_location='cpu')
                self.assertEqual(expected['step'], actual['step'])
                self.assertEqual(expected['signature'], actual['signature'])
                self.assertEqual(expected['extra']['phase'], actual['extra']['phase'])
                for key in ('full', 'optimizer', 'scaler'):
                    assert_checkpoint_equal({key: expected[key]}, {key: actual[key]})
                best_files = list((outputs / f'c-{when}').glob('checkpoint.best*.pt'))
                self.assertEqual(len(best_files), 1)
                sidecar = json.loads((outputs / f'c-{when}/checkpoint.best.json').read_text(encoding='utf-8'))
                self.assertEqual(sidecar['step'], resumed['summary']['best_step'])
                self.assertEqual(sidecar['loss'], resumed['summary']['best_validation_loss'])

    def test_validation_schedule_and_best_score_survive_checkpoint(self):
        reference, _, resumed = self.run_case(
            'validation', ['--epochs', '2', '--packing', 'bfd', '--token-budget', '24', '--save-best'],
            n=4, split=2)
        periodic_a = [r for r in reference['metrics'] if r.get('validation_kind') == 'periodic']
        periodic_c = [r for r in resumed['metrics'] if r.get('validation_kind') == 'periodic']
        self.assertEqual([r['step'] for r in periodic_c], [r['step'] for r in periodic_a if r['step'] > 2])
        self.assertFalse(any(r.get('validation_kind') == 'periodic' for r in resumed['metrics'] if r['step'] <= 2))
        self.assertEqual(reference['summary']['validation_loss_after'], resumed['summary']['validation_loss_after'])
        candidates = [(r['validation_loss'], r['step']) for r in reference['metrics']
                      if r.get('validation_kind') == 'periodic' and r['step'] > 2]
        candidates.append((reference['summary']['validation_loss_after'], 4))
        expected_loss, expected_step = min(candidates)
        self.assertEqual(resumed['summary']['best_validation_loss'], expected_loss)
        self.assertEqual(resumed['summary']['best_step'], expected_step)

    def test_corrupt_primary_resumes_previous_in_a_fresh_process(self):
        outputs = self.root / 'corrupt-resume'
        outputs.mkdir()
        flags = ['--epochs', '2', '--packing', 'bfd', '--token-budget', '24']
        reference = run_worker(self.request('corrupt-resume-a', sft_argv(
            self.root, outputs / 'a', *flags, '--max-steps', '3')), outputs / 'a.trace.json')
        run_worker(self.request('corrupt-resume-b', sft_argv(
            self.root, outputs / 'b', *flags, '--max-steps', '3'), expect_failure=True,
            fail_validation={'step': 2, 'phase': 'train', 'when': 'after'}),
            outputs / 'b.trace.json')
        primary = outputs / 'b/checkpoint.pt'
        previous = train.previous_checkpoint(primary)
        self.assertFalse((outputs / 'b/summary.json').exists())
        self.assertEqual(torch.load(previous, weights_only=True)['step'], 1)
        primary.write_bytes(primary.read_bytes()[:32])
        resumed = run_worker(self.request('corrupt-resume-c', sft_argv(
            self.root, outputs / 'c', *flags, '--max-steps', '3', '--resume', str(primary))),
            outputs / 'c.trace.json')
        self.assertEqual([row['step'] for row in resumed['updates']], [2, 3])
        assert_trace_continues(reference, resumed, 1)
        expected = torch.load(outputs / 'a/checkpoint.pt', weights_only=True, map_location='cpu')
        actual = torch.load(outputs / 'c/checkpoint.pt', weights_only=True, map_location='cpu')
        self.assertEqual(expected['signature'], actual['signature'])
        for key in ('full', 'optimizer', 'scaler'):
            assert_checkpoint_equal({key: expected[key]}, {key: actual[key]})

    def test_best_checkpoint_interruption_rolls_back_and_resume_recovers(self):
        outputs = self.root / 'best-interrupt'
        outputs.mkdir()
        flags = ['--epochs', '2', '--packing', 'bfd', '--token-budget', '24',
                 '--save-best', '--keep-best-previous']
        reference = run_worker(self.request('best-interrupt-a', sft_argv(
            self.root, outputs / 'a', *flags, '--max-steps', '6')), outputs / 'a.trace.json')
        first = run_worker(self.request(
            'best-interrupt-b', sft_argv(self.root, outputs / 'b', *flags, '--max-steps', '6'),
            expect_failure=True, fail_best_attempt=2), outputs / 'b.trace.json')
        self.assertEqual(first['error']['type'], 'RuntimeError')
        self.assertEqual(len(first['faults']), 1)
        self.assertEqual(first['faults'][0]['kind'], 'best_sidecar')
        source = outputs / 'b'
        self.assertFalse((source / 'summary.json').exists())
        # The failed second write must leave the previous archive and sidecar as
        # one verified pair, not new bytes with a stale/missing checksum.
        _, previous_best, _ = train._resolve_best_checkpoint(source / 'checkpoint.best.pt')
        self.assertLess(previous_best['step'], first['faults'][0]['step'])
        self.assertTrue((source / 'checkpoint.best.json').is_file())
        regular = first['checkpoints'][-1]
        self.assertEqual(regular['kind'], 'resume')
        split = regular['step']
        self.assertEqual(len(first['updates']), split)
        resumed = run_worker(self.request('best-interrupt-c', sft_argv(
            self.root, outputs / 'c', *flags, '--max-steps', '6',
            '--resume', str(source / 'checkpoint.pt'))), outputs / 'c.trace.json')
        self.assertEqual([row['step'] for row in resumed['updates']],
                         list(range(split + 1, 7)))
        assert_trace_continues(reference, resumed, split)
        expected = torch.load(outputs / 'a/checkpoint.pt', weights_only=True, map_location='cpu')
        actual = torch.load(outputs / 'c/checkpoint.pt', weights_only=True, map_location='cpu')
        self.assertEqual(expected['step'], actual['step'])
        self.assertEqual(expected['signature'], actual['signature'])
        for key in ('full', 'optimizer', 'scaler'):
            assert_checkpoint_equal({key: expected[key]}, {key: actual[key]})
        sidecar = json.loads((outputs / 'c/checkpoint.best.json').read_text(encoding='utf-8'))
        self.assertEqual(sidecar['step'], resumed['summary']['best_step'])
        self.assertEqual(sidecar['loss'], resumed['summary']['best_validation_loss'])
        train._resolve_best_checkpoint(outputs / 'c/checkpoint.best.pt')

    def test_checkpoint_compatibility_rejects_data_packing_model_and_ce_changes(self):
        source = self.root / 'sft-parent/checkpoint.pt'
        state = torch.load(source, weights_only=True, map_location='cpu')
        mutations = [
            ('data', lambda s: s['signature']['data']['train'].__setitem__('sha256', '0' * 64), 'Resume mismatch'),
            ('packing', lambda s: s['signature'].__setitem__(
                'batching', {'mode': 'padded-tokens', 'token_budget': 16, 'requested_token_budget': 16,
                             'token_budget_scope': 'rank', 'shuffle': True}), 'Resume mismatch'),
            ('model', lambda s: s['signature'].__setitem__('model', 'other-model'), 'snapshot is not available'),
            ('ce', lambda s: s['signature'].__setitem__('linear_ce', {'backend': 'chunked', 'chunk_size': 1}), 'Resume mismatch'),
        ]
        for name, mutate, message in mutations:
            with self.subTest(case=name):
                changed = copy.deepcopy(state)
                mutate(changed)
                path = self.root / f'incompatible-{name}.pt'
                torch.save(changed, path)
                # Exercise the real preflight, not a copied allowlist.
                argv = sft_argv(self.root, self.root / f'reject-{name}', '--max-steps', '2', '--resume', str(path))
                if name == 'ce':
                    argv += ['--logit-chunk-size', '2']
                with self.assertRaisesRegex(ValueError, message), patch('builtins.print'):
                    sft.main(argv)

    def test_corrupt_primary_uses_previous_and_corrupt_without_previous_fails(self):
        primary = self.root / 'fault/checkpoint.pt'
        primary.parent.mkdir()
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        torch.save({'step': 1}, primary)
        train.checkpoint(primary, {}, 1, model, optimizer, scaler, extra={'attempt': 1})
        previous = train.previous_checkpoint(primary)
        self.assertEqual(train.resolve_checkpoint(primary), primary)
        primary.write_bytes(primary.read_bytes()[:32])
        self.assertEqual(train.resolve_checkpoint(primary), previous)
        previous.unlink()
        with self.assertRaises(Exception):
            train.resolve_checkpoint(primary)

    def test_failure_between_rotation_and_publish_recovers_previous(self):
        path = self.root / 'rename/checkpoint.pt'
        path.parent.mkdir()
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        train.checkpoint(path, {}, 1, model, optimizer, scaler, extra={'attempt': 1})
        real_replace = os.replace

        def fail_primary(source, destination):
            if Path(destination) == path:
                raise OSError('injected interruption after rotation')
            return real_replace(source, destination)

        with patch.object(train.os, 'replace', side_effect=fail_primary):
            with self.assertRaisesRegex(OSError, 'after rotation'):
                train.checkpoint(path, {}, 2, model, optimizer, scaler, extra={'attempt': 2})
        self.assertFalse(path.exists())
        self.assertEqual(train.resolve_checkpoint(path), train.previous_checkpoint(path))
        recovered = torch.load(train.previous_checkpoint(path), weights_only=True)
        self.assertEqual((recovered['step'], recovered['extra']['attempt']), (1, 1))

    def test_interrupted_temporary_write_preserves_previous_valid_checkpoint(self):
        path = self.root / 'atomic/checkpoint.pt'
        path.parent.mkdir()
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        torch.save({'step': 1}, path)
        train.checkpoint(path, {}, 1, model, optimizer, scaler, extra={'attempt': 1})
        old = path.read_bytes()

        def interrupted(payload, handle, *args, **kwargs):
            handle.write(b'partial')
            raise OSError('injected temporary write interruption')

        with patch.object(torch, 'save', side_effect=interrupted):
            with self.assertRaisesRegex(OSError, 'injected'):
                train.checkpoint(path, {}, 2, model, optimizer, scaler, extra={'attempt': 2})
        self.assertEqual(path.read_bytes(), old)
        self.assertTrue(path.with_suffix('.tmp').exists())  # Partial temp is never published.
        self.assertEqual(torch.load(path, weights_only=True)['step'], 1)
        # A failed first write cannot invent a fallback.
        fresh = path.parent / 'fresh.pt'
        with patch.object(torch, 'save', side_effect=interrupted):
            with self.assertRaises(OSError):
                train.checkpoint(fresh, {}, 1, model, optimizer, scaler)
        with self.assertRaises(Exception):
            train.resolve_checkpoint(fresh)


@unittest.skipUnless(
    find_spec('torch') and find_spec('transformers') and os.getenv('KAI_TEST_DISTRIBUTED') == '1',
    'set KAI_TEST_DISTRIBUTED=1 for two-rank DDP/FSDP2 Packing resume cases')
class DistributedResumeMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = patch.dict(os.environ, HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1',
                             MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        cls.env.start()
        cls.addClassCleanup(cls.env.stop)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        prepare_fixture(cls.root)
        # oneDNN convolution backward is not bitwise reproducible across fresh
        # CPU processes when causal_conv1d is unavailable.
        (cls.root / 'sitecustomize.py').write_text(
            'import torch\ntorch.backends.mkldnn.enabled = False\n', encoding='utf-8')

    @classmethod
    def request(cls, name, argv):
        path = cls.root / f'{name}.request.json'
        path.write_text(json.dumps(dict(argv=[str(x) for x in argv])), encoding='utf-8')
        return path

    def run_case(self, mode):
        outputs = self.root / mode
        outputs.mkdir()
        flags = ['--epochs', '2', '--packing', 'bfd', '--token-budget', '16',
                 '--batch-size', '1', '--gradient-accumulation', '1',
                 '--fsdp2' if mode == 'fsdp2' else '--ddp']

        def run(name, steps, *extra):
            argv = sft_argv(self.root, outputs / name, *flags, '--max-steps', str(steps),
                            *extra, stage='cpt')
            return run_distributed_worker(self.request(f'{mode}-{name}', argv),
                                          outputs / f'{name}.trace.json')

        reference = run('a', 3)
        first = run('b', 2)
        resumed = run('c', 3, '--resume', str(outputs / 'b/checkpoint.pt'))
        for rank in range(2):
            with self.subTest(mode=mode, rank=rank):
                self.assertEqual(len(reference[rank]['updates']), 3)
                self.assertEqual(len(first[rank]['updates']), 2)
                assert_trace_continues(reference[rank], resumed[rank], 2)
        # Empty-tail ranks must execute the same collectives as the data-owning
        # rank; otherwise a resume can silently change reduction participation.
        for index in range(3):
            self.assertEqual(reference[0]['updates'][index]['collectives'],
                             reference[1]['updates'][index]['collectives'])
        rows = [row for row in reference[0]['metrics'] if 'supervised_tokens_per_rank' in row]
        self.assertEqual(len(rows), 3)
        self.assertGreater(sum(rows[-1]['supervised_tokens_per_rank']), 0)
        self.assertTrue(any(0 in row['supervised_tokens_per_rank'] for row in rows),
                        'fixture must exercise an empty tail')
        expected = torch.load(outputs / 'a/checkpoint.pt', weights_only=True, map_location='cpu')
        actual = torch.load(outputs / 'c/checkpoint.pt', weights_only=True, map_location='cpu')
        self.assertEqual(expected['step'], actual['step'])
        self.assertEqual(expected['signature'], actual['signature'])
        self.assertEqual(expected['signature']['world_size'], 2)
        self.assertEqual(expected['signature']['batching']['mode'], 'packed')
        self.assertEqual(expected['extra']['attempt'], actual['extra']['attempt'])
        for key in ('full', 'optimizer', 'scaler'):
            assert_checkpoint_equal({key: expected[key]}, {key: actual[key]})

    def test_ddp_packing_two_rank_empty_tail_resume(self):
        self.run_case('ddp')

    def test_fsdp2_packing_two_rank_empty_tail_resume(self):
        self.run_case('fsdp2')


if __name__ == '__main__':
    unittest.main()
