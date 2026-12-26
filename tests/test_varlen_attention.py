"""CPU contracts and opt-in CUDA execution tests for packed full attention."""
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def _stub(*, head_dim=8, groups=2, backend='eager'):
    return SimpleNamespace(
        head_dim=head_dim,
        num_key_value_groups=groups,
        scaling=head_dim**-0.5,
        training=True,
        config=SimpleNamespace(
            _attn_implementation=backend,
            num_attention_heads=2 * groups,
            num_key_value_heads=2,
        ),
        modules=lambda: iter(()),
    )


def _qkv(torch, lengths, *, heads=4, kv_heads=2, dim=8, dtype=None, requires_grad=False):
    total = sum(lengths)
    dtype = dtype or torch.float32
    generator = torch.Generator().manual_seed(17)
    query = torch.randn(1, heads, total, dim, dtype=dtype, generator=generator,
                        requires_grad=requires_grad)
    key = torch.randn(1, kv_heads, total, dim, dtype=dtype, generator=generator,
                      requires_grad=requires_grad)
    value = torch.randn(1, kv_heads, total, dim, dtype=dtype, generator=generator,
                        requires_grad=requires_grad)
    boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
    cu = torch.tensor(boundaries, dtype=torch.int64)
    return query, key, value, cu


def _reference(torch, module, query, key, value, lengths):
    groups = query.size(1) // key.size(1)
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    outputs = []
    start = 0
    for length in lengths:
        end = start + length
        outputs.append(torch.nn.functional.scaled_dot_product_attention(
            query[:, :, start:end], key[:, :, start:end], value[:, :, start:end],
            is_causal=True, scale=module.scaling).transpose(1, 2))
        start = end
    return torch.cat(outputs, dim=1)


@unittest.skipUnless(all(find_spec(name) for name in ('torch', 'transformers')),
                     'install training dependencies')
class VarlenAttentionContractTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_cpu_probe_reports_native_reason_and_explicit_native_fails(self):
        from kai_model import varlen_attention

        module = _stub(backend='flash_attention_2')
        report = varlen_attention.probe(module, 'cpu', self.torch.float16, training=False)
        self.assertFalse(report.native_available)
        self.assertEqual(report.backend, varlen_attention.SEGMENTED_BACKEND)
        self.assertIn('CUDA', report.reason)
        self.assertFalse(report.executed)

        module.kai_varlen_attention_backend = 'native'
        required = varlen_attention.probe(module, 'cpu', self.torch.float16, training=True)
        self.assertTrue(required.required)
        self.assertIsNone(required.backend)
        query, key, value, cu = _qkv(self.torch, (1, 3), requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, 'required but unavailable'):
            varlen_attention.attention_packed(
                module, query, key, value, cu_seqlens=cu, max_seqlen=3, dropout=0.0)

    def test_probe_reports_missing_package_dtype_and_version_reasons(self):
        from kai_model import varlen_attention

        module = _stub(backend='flash_attention_2')
        with patch.object(self.torch.cuda, 'is_available', return_value=True), \
                patch.object(varlen_attention, '_flash_backend_available', return_value=False):
            report = varlen_attention.probe(module, 'cuda', self.torch.float16, training=False)
        self.assertFalse(report.native_available)
        self.assertIn('unavailable', report.reason)

        with patch.object(self.torch.cuda, 'is_available', return_value=True):
            report = varlen_attention.probe(module, 'cuda', self.torch.float32, training=False)
        self.assertFalse(report.native_available)
        self.assertIn('dtype', report.reason)

        with patch.object(varlen_attention, 'version', return_value='0.0.0'):
            report = varlen_attention.probe(module, 'cpu', self.torch.float16, training=False)
        self.assertFalse(report.native_available)
        self.assertIn('pinned adapter requires', report.reason)

        from importlib.metadata import PackageNotFoundError

        with patch.object(varlen_attention, 'version', side_effect=PackageNotFoundError('transformers')):
            report = varlen_attention.probe(module, 'cpu', self.torch.float16, training=False)
        self.assertFalse(report.native_available)
        self.assertIn('not installed', report.reason)

    def test_probe_preserves_backend_restrictions(self):
        from kai_model import varlen_attention

        for backend in ('eager', 'sdpa'):
            with self.subTest(backend=backend):
                module = _stub(backend=backend)
                report = varlen_attention.probe(module, 'cpu', self.torch.float16, training=False)
                self.assertEqual(report.backend, varlen_attention.SEGMENTED_BACKEND)
                self.assertIn('preserves', report.reason)
        module = _stub(backend='flash_attention_2')
        module.kai_varlen_attention_backend = 'segmented-sdpa'
        report = varlen_attention.probe(module, 'cuda', self.torch.float16, training=False)
        self.assertEqual(report.backend, varlen_attention.SEGMENTED_BACKEND)
        self.assertIn('explicitly restricted', report.reason)
        module.kai_require_native_attention = True
        with self.assertRaisesRegex(ValueError, 'cannot be combined'):
            varlen_attention.probe(module, 'cuda', self.torch.float16, training=False)

        module = _stub(backend='flash_attention_2')
        with patch.object(self.torch.cuda, 'is_available', return_value=True), \
                patch.object(varlen_attention, '_flash_backend_available', return_value=True):
            report = varlen_attention._inspect(module, 'cuda', self.torch.float16, training=False)
        self.assertTrue(report.native_available)
        self.assertEqual(report.native_backend, 'flash_attention_2')
        self.assertEqual(report.backend, varlen_attention.NATIVE_BACKEND)

    def test_native_selection_checks_target_capability_and_dropout(self):
        from kai_model import varlen_attention

        module = _stub(backend='flash_attention_4')
        with patch.object(self.torch.cuda, 'is_available', return_value=True), \
                patch.object(varlen_attention, '_backend_capability_ok', return_value=False):
            report = varlen_attention._inspect(module, 'cuda', self.torch.float16, training=False)
        self.assertFalse(report.native_available)
        self.assertIn('incompatible', report.reason)

        module = _stub(backend='eager')
        module.kai_varlen_attention_backend = 'native'
        with patch.object(self.torch.cuda, 'is_available', return_value=True), \
                patch.object(varlen_attention, '_installed_flash_backend', return_value=None):
            report = varlen_attention._inspect(module, 'cuda', self.torch.float16, training=False)
        self.assertFalse(report.native_available)
        self.assertIn('no compatible', report.reason)

        with patch.object(self.torch.cuda, 'is_available', return_value=True), \
                patch.object(varlen_attention, '_installed_flash_backend',
                             return_value='flash_attention_2'), \
                patch.object(varlen_attention, '_flash_backend_available', return_value=True), \
                patch.object(varlen_attention, '_backend_capability_ok', return_value=True), \
                patch.object(varlen_attention, '_native_dropout_supported', return_value=False):
            zero = varlen_attention._inspect(
                module, 'cuda', self.torch.float16, training=True, dropout=0.0)
            nonzero = varlen_attention._inspect(
                module, 'cuda', self.torch.float16, training=True, dropout=0.1)
        self.assertTrue(zero.native_available)
        self.assertFalse(nonzero.native_available)
        self.assertIn('dropout_p', nonzero.reason)

    def test_native_dropout_support_requires_explicit_varlen_parameter(self):
        from kai_model import varlen_attention
        from transformers import modeling_flash_attention_utils as flash_utils

        def with_dropout(q, k, v, dropout_p=0.0):
            return q

        def without_dropout(q, k, v, **kwargs):
            return q

        varlen_attention._native_dropout_supported.cache_clear()
        self.addCleanup(varlen_attention._native_dropout_supported.cache_clear)
        with patch.object(flash_utils, 'lazy_import_flash_attention'), \
                patch.object(flash_utils, '_flash_varlen_fn', with_dropout):
            self.assertTrue(varlen_attention._native_dropout_supported('flash_attention_2'))
        varlen_attention._native_dropout_supported.cache_clear()
        with patch.object(flash_utils, 'lazy_import_flash_attention'), \
                patch.object(flash_utils, '_flash_varlen_fn', without_dropout):
            self.assertFalse(varlen_attention._native_dropout_supported('flash_attention_3'))

    def test_probe_uses_configured_dropout_and_zero_default(self):
        from kai_model import varlen_attention

        module = _stub()
        module.attention_dropout = 0.0
        report = varlen_attention.AttentionProbe(
            requested='native', required=True, native_available=True,
            backend=varlen_attention.NATIVE_BACKEND, native_backend='flash_attention_2',
            configured_backend='eager', adapter='fake', reason='test', device='cpu',
            dtype='float32', training=True, head_dim=8, gqa_groups=2)
        dropouts = []

        def native(module, query, key, value, cu, maximum, dropout, backend, scaling):
            dropouts.append(dropout)
            return (query + key[:, :1] + value[:, :1]).transpose(1, 2)

        with patch.object(varlen_attention, '_native_attention', side_effect=native):
            zero = varlen_attention._exercise_native(module, report)
        self.assertEqual(dropouts, [0.0])
        self.assertTrue(zero.executed)
        self.assertTrue(zero.forward_backward_checked)
        self.assertFalse(zero.dropout_checked)

        module.attention_dropout = 0.25
        with patch.object(varlen_attention, '_native_attention', side_effect=native), \
                patch.object(varlen_attention, '_native_dropout_supported', return_value=True):
            nonzero = varlen_attention._exercise_native(module, report)
        self.assertEqual(dropouts, [0.0, 0.25])
        self.assertTrue(nonzero.dropout_checked)

        with patch.object(varlen_attention, '_native_attention', side_effect=native), \
                patch.object(varlen_attention, '_native_dropout_supported', return_value=False):
            unsupported = varlen_attention._exercise_native(module, report)
        self.assertEqual(dropouts, [0.0, 0.25])
        self.assertFalse(unsupported.native_available)
        self.assertIsNone(unsupported.backend)
        self.assertIn('dropout_p', unsupported.reason)

    def test_benchmark_numerical_checks_reject_nonfinite_and_large_error(self):
        from evaluation.bench_varlen_attention import NumericalCheckError, _check_error, _error

        expected = self.torch.tensor([1.0, -2.0])
        actual = expected + 1e-4
        error = _error(self.torch, 'output', actual, expected)
        _check_error('output', error, atol=1e-3, rtol=1e-3)
        with self.assertRaises(NumericalCheckError):
            _check_error('output', error, atol=1e-6, rtol=1e-6)
        with self.assertRaises(FloatingPointError):
            _error(self.torch, 'output', self.torch.tensor([float('nan')]), expected[:1])

    def test_outputs_and_qkv_gradients_match_segmented_causal_sdpa(self):
        from kai_model import varlen_attention

        cases = (((1,), 4, 4), ((2, 2, 2), 4, 4), ((1, 2, 7, 1), 4, 4),
                 ((1, 3, 2), 4, 2), ((2, 1, 3), 4, 1))
        for lengths, heads, kv_heads in cases:
            with self.subTest(lengths=lengths, gqa=heads // kv_heads):
                module = _stub(groups=heads // kv_heads)
                query, key, value, cu = _qkv(
                    self.torch, lengths, heads=heads, kv_heads=kv_heads, requires_grad=True)
                expected = _reference(self.torch, module, query, key, value, lengths)
                actual = varlen_attention.attention_packed(
                    module, query, key, value, cu_seqlens=cu,
                    max_seqlen=max(lengths), dropout=0.0)
                self.assertEqual(tuple(actual.shape), (1, sum(lengths), heads, 8))
                self.torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
                weight = self.torch.randn_like(actual)
                actual_grads = self.torch.autograd.grad(
                    (actual * weight).sum(), (query, key, value))
                expected_grads = self.torch.autograd.grad(
                    (expected * weight).sum(), (query, key, value))
                for name, left, right in zip(('q', 'k', 'v'), actual_grads, expected_grads, strict=True):
                    self.assertIsNotNone(left, name)
                    self.assertTrue(self.torch.isfinite(left).all(), name)
                    self.torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-6)

    def test_boundary_aliases_and_illegal_boundaries(self):
        from kai_model import varlen_attention

        module = _stub()
        query, key, value, cu = _qkv(self.torch, (1, 3, 2))
        kwargs = dict(max_seqlen=3, dropout=0.0)
        expected = varlen_attention.attention_packed(module, query, key, value, cu_seqlens=cu, **kwargs)
        wide = self.torch.tensor([0, 99, 1, 99, 4, 99, 6])[::2]
        self.assertFalse(wide.is_contiguous())
        for alias in (cu.to(self.torch.int32), wide):
            actual = varlen_attention.attention_packed(module, query, key, value, cu_seqlens=alias, **kwargs)
            self.torch.testing.assert_close(actual, expected)

        bad_cases = (
            (cu.float(), 3, TypeError, 'dtype'),
            (cu.bool(), 3, TypeError, 'dtype'),
            (self.torch.tensor([1, 2, 4, 6]), 3, ValueError, 'cover'),
            (self.torch.tensor([0, 2, 2, 6]), 3, ValueError, 'strictly increasing'),
            (self.torch.tensor([0, 2, 5]), 3, ValueError, 'cover'),
            (cu, 2, ValueError, 'smaller'),
            (cu, 0, ValueError, 'positive'),
            (cu, 2**31, ValueError, '32-bit'),
            (cu, True, TypeError, 'int'),
            (cu.to('meta'), 3, ValueError, 'same device'),
        )
        for boundaries, maximum, error, message in bad_cases:
            with self.subTest(boundaries=boundaries, maximum=maximum):
                with self.assertRaisesRegex(error, message):
                    varlen_attention.attention_packed(
                        module, query, key, value, cu_seqlens=boundaries,
                        max_seqlen=maximum, dropout=0.0)
        with self.assertRaisesRegex(ValueError, 'cumulative token lengths'):
            varlen_attention.attention_packed(
                module, query, key[:, :, :-1], value, cu_seqlens=cu,
                max_seqlen=3, dropout=0.0)
        wrong_gqa = _stub(groups=1)
        with self.assertRaisesRegex(ValueError, 'GQA ratio'):
            varlen_attention.attention_packed(
                wrong_gqa, query, key, value, cu_seqlens=cu, max_seqlen=3, dropout=0.0)

    def test_tensor_shape_device_dtype_and_dropout_validation(self):
        from kai_model import varlen_attention

        module = _stub()
        query, key, value, cu = _qkv(self.torch, (1, 3, 2))
        invalid_tensors = (
            ('not a tensor', (None, key, value), TypeError, 'tensors'),
            ('rank', (query[0], key, value), ValueError, 'shape'),
            ('batch', (query.expand(2, -1, -1, -1), key, value), ValueError, 'one physical row'),
            ('empty heads', (query[:, :0], key, value), ValueError, 'positive'),
            ('token mismatch', (query, key[:, :, :-1], value), ValueError, 'token lengths'),
            ('head dim mismatch', (query[..., :7], key, value), ValueError, 'head dimensions'),
            ('kv head mismatch', (query, key[:, :1], value), ValueError, 'k and v head counts'),
            ('device mismatch', (query, key.to('meta'), value), ValueError, 'same device'),
            ('dtype mismatch', (query, key.double(), value), ValueError, 'same dtype'),
            ('integer qkv', tuple(tensor.long() for tensor in (query, key, value)),
             ValueError, 'floating dtype'),
        )
        for name, tensors, error, message in invalid_tensors:
            with self.subTest(name=name):
                with self.assertRaisesRegex(error, message):
                    varlen_attention.attention_packed(
                        module, *tensors, cu_seqlens=cu, max_seqlen=3, dropout=0.0)

        for dropout, error, message in (
                (-0.1, ValueError, 'finite'), (1.0, ValueError, 'finite'),
                (float('nan'), ValueError, 'finite'), (float('inf'), ValueError, 'finite'),
                (True, TypeError, 'real number'), ('0', TypeError, 'real number')):
            with self.subTest(dropout=dropout):
                with self.assertRaisesRegex(error, message):
                    varlen_attention.attention_packed(
                        module, query, key, value, cu_seqlens=cu,
                        max_seqlen=3, dropout=dropout)
        with self.assertRaisesRegex(TypeError, 'max_seqlen must be an int'):
            varlen_attention.attention_packed(
                module, query, key, value, cu_seqlens=cu, max_seqlen=3.0, dropout=0.0)

        for scaling in (0, -1, float('nan'), float('inf'), 'scale'):
            with self.subTest(scaling=scaling):
                module.scaling = scaling
                with self.assertRaisesRegex(ValueError, 'scaling'):
                    varlen_attention.attention_packed(
                        module, query, key, value, cu_seqlens=cu,
                        max_seqlen=3, dropout=0.0)
        module.scaling = 8**-0.5
        module.head_dim = 7
        with self.assertRaisesRegex(ValueError, 'head_dim'):
            varlen_attention.attention_packed(
                module, query, key, value, cu_seqlens=cu, max_seqlen=3, dropout=0.0)

    def test_causality_and_cross_segment_gradients(self):
        from kai_model import varlen_attention

        module = _stub()
        query, key, value, cu = _qkv(self.torch, (3, 3), requires_grad=True)
        baseline = varlen_attention.attention_packed(
            module, query, key, value, cu_seqlens=cu, max_seqlen=3, dropout=0.0)
        changed = [tensor.detach().clone() for tensor in (query, key, value)]
        for tensor in changed:
            tensor[:, :, 2:] += 100
        actual = varlen_attention.attention_packed(
            module, *changed, cu_seqlens=cu, max_seqlen=3, dropout=0.0)
        # Position 1 cannot see its future token or the other packed sample.
        self.torch.testing.assert_close(actual[:, 1], baseline[:, 1], atol=0, rtol=0)

        query, key, value, cu = _qkv(self.torch, (3, 3), requires_grad=True)
        output = varlen_attention.attention_packed(
            module, query, key, value, cu_seqlens=cu, max_seqlen=3, dropout=0.0)
        output[:, :3].sum().backward()
        for name, tensor in (('q', query), ('k', key), ('v', value)):
            self.assertEqual(tensor.grad[:, :, 3:].abs().sum().item(), 0., name)

    def test_training_dropout_is_finite_and_eval_disables_it(self):
        from kai_model import varlen_attention

        module = _stub()
        query, key, value, cu = _qkv(self.torch, (1, 3, 2), requires_grad=True)
        output = varlen_attention.attention_packed(
            module, query, key, value, cu_seqlens=cu, max_seqlen=3, dropout=0.25)
        self.assertTrue(self.torch.isfinite(output).all())
        output.square().mean().backward()
        for tensor in (query, key, value):
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(self.torch.isfinite(tensor.grad).all())

        module.training = False
        eval_dropout = varlen_attention.attention_packed(
            module, query, key, value, cu_seqlens=cu, max_seqlen=3, dropout=0.25)
        eval_zero = varlen_attention.attention_packed(
            module, query, key, value, cu_seqlens=cu, max_seqlen=3, dropout=0.0)
        self.torch.testing.assert_close(eval_dropout, eval_zero, atol=0, rtol=0)

    def test_boundary_validation_is_cached_per_tensor_version(self):
        from kai_model import varlen_attention

        torch = self.torch

        class CountingBoundaries:
            def __init__(self, values):
                self.values = values
                self._version = 0
                self.shape = torch.Size([len(values)])
                self.stride = lambda: (1,)
                self.device = torch.device('cpu')
                self.dtype = torch.int64
                self.calls = 0

            def tolist(self):
                self.calls += 1
                return list(self.values)

        cu = CountingBoundaries([0, 2, 5])
        self.assertEqual(varlen_attention._validated_ranges(cu, 5, 3), ((0, 2), (2, 5)))
        self.assertEqual(varlen_attention._validated_ranges(cu, 5, 3), ((0, 2), (2, 5)))
        self.assertEqual(cu.calls, 1)
        cu.values[1] = 1
        cu._version += 1
        self.assertEqual(varlen_attention._validated_ranges(cu, 5, 5), ((0, 1), (1, 5)))
        self.assertEqual(cu.calls, 2)

    def test_fallback_has_no_dense_mask_and_does_not_swallow_errors(self):
        from kai_model import varlen_attention

        module = _stub()
        query, key, value, cu = _qkv(self.torch, (1, 3, 2))
        original = self.torch.nn.functional.scaled_dot_product_attention
        with patch.object(varlen_attention.F, 'scaled_dot_product_attention', wraps=original) as sdpa:
            varlen_attention.attention_packed(
                module, query, key, value, cu_seqlens=cu, max_seqlen=3, dropout=0.0)
        self.assertEqual(sdpa.call_count, 3)
        for call in sdpa.call_args_list:
            self.assertIsNone(call.kwargs.get('attn_mask'))
            self.assertTrue(call.kwargs['is_causal'])
            self.assertLessEqual(call.args[0].size(-2), 3)

        for error in (self.torch.cuda.OutOfMemoryError('probe oom'),
                      FloatingPointError('probe nonfinite'), RuntimeError('probe device')):
            with self.subTest(error=type(error).__name__), \
                    patch.object(varlen_attention.F, 'scaled_dot_product_attention', side_effect=error):
                with self.assertRaises(type(error)) as raised:
                    varlen_attention.attention_packed(
                        module, query, key, value, cu_seqlens=cu, max_seqlen=3, dropout=0.0)
                self.assertIs(raised.exception, error)

    def test_native_adapter_uses_one_varlen_call_without_mutating_config(self):
        from kai_model import varlen_attention

        module = _stub(backend='sdpa')
        module.kai_varlen_attention_backend = 'native'
        query, key, value, cu = _qkv(self.torch, (1, 3, 2))
        report = varlen_attention.AttentionProbe(
            requested='native', required=True, native_available=True,
            backend=varlen_attention.NATIVE_BACKEND, native_backend='flash_attention_2',
            configured_backend='sdpa', adapter='fake', reason='test', device='cpu',
            dtype='float32', training=True, head_dim=8, gqa_groups=2)
        calls = []

        def flash_attention_forward(proxy, q, k, v, mask, **kwargs):
            calls.append((proxy, q, k, v, mask, kwargs))
            return q.transpose(1, 2), None

        flash_attention_forward.__name__ = 'flash_attention_forward'
        flash_attention_forward.__module__ = 'transformers.integrations.flash_attention'
        with patch.object(varlen_attention, '_inspect', return_value=report), \
                patch('transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS.get_interface',
                      return_value=flash_attention_forward):
            output = varlen_attention.attention_packed(
                module, query, key, value, cu_seqlens=cu, max_seqlen=3, dropout=0.2)
        self.assertEqual(len(calls), 1)
        proxy, _, _, _, mask, kwargs = calls[0]
        self.assertIsNone(mask)
        self.assertEqual(proxy.config._attn_implementation, 'flash_attention_2')
        self.assertEqual(module.config._attn_implementation, 'sdpa')
        self.assertEqual(kwargs['cu_seq_lens_q'].dtype, self.torch.int32)
        self.assertTrue(kwargs['cu_seq_lens_q'].is_contiguous())
        self.assertEqual(kwargs['max_length_q'], 3)
        self.assertEqual(kwargs['scaling'], module.scaling)
        self.assertEqual(kwargs['dropout'], 0.2)
        self.assertTrue(kwargs['is_causal'])
        self.assertEqual(tuple(output.shape), (1, 6, 4, 8))

        for error in (self.torch.cuda.OutOfMemoryError('native oom'),
                      FloatingPointError('native nonfinite'), RuntimeError('native device')):
            with self.subTest(error=type(error).__name__), \
                    patch.object(varlen_attention, '_inspect', return_value=report), \
                    patch.object(varlen_attention, '_native_attention', side_effect=error):
                with self.assertRaises(type(error)) as raised:
                    varlen_attention.attention_packed(
                        module, query, key, value, cu_seqlens=cu, max_seqlen=3, dropout=0.0)
                self.assertIs(raised.exception, error)


@unittest.skipUnless(all(find_spec(name) for name in ('torch', 'transformers')),
                     'install training dependencies')
class VarlenAttentionModelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.temp = TemporaryDirectory(prefix='kai varlen attention ')
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.snapshot = cls.root / 'tiny'
        from .test_sft import tiny_model

        tiny_model(cls.snapshot)

    def setUp(self):
        self.pad = 0
        self.device = self.torch.device('cpu')

    def load(self, *, device='cpu', dtype=None):
        from training import qwen

        dtype = dtype or self.torch.float32
        model = qwen.load_model(str(self.snapshot), dtype=dtype, attention_backend='eager')
        model.to(device)
        model.train()
        for module in model.modules():
            if hasattr(module, 'attention_dropout'):
                module.attention_dropout = 0.0
        return model

    def examples(self, lengths):
        from training import train

        examples = []
        for index, length in enumerate(lengths):
            prompt = [10 + index * 20 + offset for offset in range(length)]
            target = [100 + index * 20]
            examples.append(train.Example(prompt, target))
        return examples

    def batch(self, examples):
        from training.variable import VariableLengthBatch, VariableLengthExample

        samples = [VariableLengthExample.from_example(
            example, sample_id=f'sample-{index}', document_id=f'document-{index}',
            sample_index=index, document_index=index)
            for index, example in enumerate(examples)]
        return VariableLengthBatch.from_examples(samples)

    @contextmanager
    def injected_packed_attention(self, inputs):
        from kai_model import varlen, varlen_attention

        cu = inputs['cu_seqlens']
        maximum = inputs['max_seqlen']

        def injected(module, query, key, value, ranges, dropout, **kwargs):
            self.assertEqual(maximum, max(end - start for start, end in ranges))
            return varlen_attention.attention_packed(
                module, query, key, value, cu_seqlens=cu,
                max_seqlen=maximum, dropout=dropout)

        with patch.object(varlen, '_segmented_attention', side_effect=injected), \
                patch.object(varlen_attention, 'attention_packed',
                             wraps=varlen_attention.attention_packed) as called:
            yield called

    def test_packed_collate_to_attention_packed_matches_isolated_model(self):
        from kai_model import varlen_attention
        from training import train
        from training.variable import packed_collate

        for training in (True, False):
            for lengths in ((1,), (2, 2, 2), (1, 2, 7, 1)):
                with self.subTest(training=training, lengths=lengths):
                    model = self.load()
                    model.train(training)
                    examples = self.examples(lengths)
                    batch = self.batch(examples)
                    inputs, labels = packed_collate(batch, self.pad, self.device)
                    with self.injected_packed_attention(inputs) as called:
                        packed_logits = model(**inputs).logits
                    self.assertGreater(called.call_count, 0)

                    isolated_logits = []
                    isolated_losses = []
                    for example in examples:
                        row_inputs, row_labels = train.collate(
                            [example], self.pad, self.device, selective_logits=False)
                        logits = model(**row_inputs).logits
                        isolated_logits.append(logits)
                        isolated_losses.append(train.cross_entropy_sum(logits, row_labels))
                    isolated_logits = self.torch.cat(isolated_logits, dim=1)
                    self.torch.testing.assert_close(
                        packed_logits, isolated_logits, atol=3e-5, rtol=3e-5)

                    packed_loss = train.cross_entropy_sum(packed_logits, labels)
                    isolated_loss = sum(isolated_losses)
                    self.torch.testing.assert_close(
                        packed_loss, isolated_loss, atol=3e-5, rtol=3e-5)
                    if training:
                        packed_loss.backward()
                        packed_grads = {
                            name: None if parameter.grad is None else parameter.grad.detach().clone()
                            for name, parameter in model.named_parameters()}
                        model.zero_grad(set_to_none=True)
                        isolated_loss.backward()
                        for name, parameter in model.named_parameters():
                            expected_grad = parameter.grad
                            actual_grad = packed_grads[name]
                            if expected_grad is None or actual_grad is None:
                                self.assertIs(actual_grad, expected_grad, name)
                            else:
                                self.torch.testing.assert_close(
                                    actual_grad, expected_grad, atol=3e-5, rtol=3e-5, msg=name)
                    self.assertEqual(
                        varlen_attention.probe(model.model.layers[1].self_attn, 'cpu',
                                               self.torch.float32, training=False).backend,
                        varlen_attention.SEGMENTED_BACKEND)

    def test_sft_prompt_only_difference_keeps_supervision_positions(self):
        from training import qwen, train
        from training.variable import packed_collate

        tokenizer = qwen.load_tokenizer(str(self.snapshot))
        turns = [
            [dict(role='user', content='早安'), dict(role='assistant', content='你好！')],
            [dict(role='user', content='晚安'), dict(role='assistant', content='你好！')],
        ]
        examples = [train.encode(tokenizer, conversation) for conversation in turns]
        self.assertEqual(len(examples[0].prompt), len(examples[1].prompt))
        self.assertEqual(examples[0].target, examples[1].target)
        self.assertNotEqual(examples[0].prompt, examples[1].prompt)
        batch = self.batch(examples)
        self.assertEqual(batch.loss_mask[:len(examples[0].prompt) - 1], (False,) * (len(examples[0].prompt) - 1))
        for sample in batch.samples:
            supervised = sum(sample.loss_mask)
            self.assertEqual(
                sample.labels,
                (-100,) * (sample.num_tokens - supervised) + sample.input_ids[-supervised:])
        supervised = [index for index, enabled in enumerate(batch.loss_mask) if enabled]
        expected = [index for index, sample in enumerate(batch.samples)
                    for index in range(sample.num_tokens - len(sample.labels) + sum(sample.loss_mask),
                                       sample.num_tokens)]
        # Each sample has one ignored prefix of len(prompt)-1 and the same target.
        expected = []
        offset = 0
        for sample in batch.samples:
            ignored = sum(not enabled for enabled in sample.loss_mask)
            expected.extend(range(offset + ignored, offset + sample.num_tokens))
            offset += sample.num_tokens
        self.assertEqual(supervised, expected)

        model = self.load()
        inputs, labels = packed_collate(batch, self.pad, self.device)
        with self.injected_packed_attention(inputs):
            packed_loss = train.loss_sum(model, batch, self.pad, self.device)
        isolated_loss = sum(train.loss_sum(model, [example], self.pad, self.device)
                            for example in examples)
        self.torch.testing.assert_close(packed_loss, isolated_loss, atol=3e-5, rtol=3e-5)
        self.assertEqual(labels[supervised].tolist(), examples[0].target * 2)

    def test_benchmark_qkv_projection_uses_text_rotary_and_resets_positions(self):
        from evaluation.bench_varlen_attention import _project_qkv
        from kai_model import varlen

        model = self.load()
        module = next(module for module in model.modules() if varlen._kind(module) == 'attention')
        with patch.object(model.model.rotary_emb, 'forward',
                          wraps=model.model.rotary_emb.forward) as rotary:
            query, key, value, cu = _project_qkv(
                self.torch, model, module, (1, 3, 2), dtype=self.torch.float32,
                device=self.device, seed=42)
        positions = rotary.call_args.args[1]
        self.assertEqual(positions[0, 0].tolist(), [0, 0, 1, 2, 0, 1])
        self.assertEqual(tuple(query.shape), (1, 2, 6, 16))
        self.assertEqual(tuple(key.shape), (1, 1, 6, 16))
        self.assertEqual(tuple(value.shape), (1, 1, 6, 16))
        self.assertEqual(cu.tolist(), [0, 1, 4, 6])
        self.assertTrue(self.torch.isfinite(query).all())
        self.assertTrue(self.torch.isfinite(key).all())

    def test_cuda_native_varlen_executes_once_and_matches_backward(self):
        if not self.torch.cuda.is_available():
            self.skipTest('CUDA is unavailable; run on a FlashAttention-capable GPU')
        from kai_model import varlen, varlen_attention

        model = self.load(device='cuda', dtype=self.torch.float16)
        module = next(module for module in model.modules() if varlen._kind(module) == 'attention')
        module.kai_varlen_attention_backend = 'native'
        report = varlen_attention.probe(module, 'cuda', self.torch.float16, training=True)
        if not report.native_available:
            self.skipTest(report.reason)
        self.assertTrue(report.forward_backward_checked)
        self.assertEqual(
            report.dropout_checked,
            bool(module.attention_dropout > 0
                 and varlen_attention._native_dropout_supported(report.native_backend)))

        lengths = (1, 3, 2)
        query, key, value, cu = _qkv(
            self.torch, lengths, heads=2, kv_heads=1, dim=16,
            dtype=self.torch.float16, requires_grad=True)
        query, key, value, cu = (tensor.cuda() for tensor in (query, key, value, cu))
        query.requires_grad_(True)
        key.requires_grad_(True)
        value.requires_grad_(True)

        module.kai_varlen_attention_backend = 'segmented-sdpa'
        expected = varlen_attention.attention_packed(
            module, query, key, value, cu_seqlens=cu, max_seqlen=3, dropout=0.0)
        expected.float().square().mean().backward()
        expected_grads = [tensor.grad.detach().clone() for tensor in (query, key, value)]
        for tensor in (query, key, value):
            tensor.grad = None

        from transformers import modeling_flash_attention_utils as flash_utils

        flash_utils.lazy_import_flash_attention(report.native_backend)
        original = flash_utils._flash_varlen_fn
        calls = []

        def counted(*args, **kwargs):
            calls.append((args, kwargs))
            return original(*args, **kwargs)

        flash_utils._flash_varlen_fn = counted
        try:
            module.kai_varlen_attention_backend = 'native'
            actual = varlen_attention.attention_packed(
                module, query, key, value, cu_seqlens=cu, max_seqlen=3, dropout=0.0)
            actual.float().square().mean().backward()
        finally:
            flash_utils._flash_varlen_fn = original
        self.assertEqual(len(calls), 1)
        self.torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
        for tensor, expected_grad in zip((query, key, value), expected_grads, strict=True):
            self.torch.testing.assert_close(tensor.grad, expected_grad, atol=2e-2, rtol=2e-2)

        module.eval()
        eval_dropout = varlen_attention.attention_packed(
            module, query, key, value, cu_seqlens=cu, max_seqlen=3, dropout=0.2)
        eval_zero = varlen_attention.attention_packed(
            module, query, key, value, cu_seqlens=cu, max_seqlen=3, dropout=0.0)
        self.torch.testing.assert_close(eval_dropout, eval_zero, atol=0, rtol=0)

    def test_cuda_native_packed_model_matches_isolated_forward_backward(self):
        if not self.torch.cuda.is_available():
            self.skipTest('CUDA is unavailable; run on a FlashAttention-capable GPU')
        from kai_model import varlen, varlen_attention
        from training import train
        from training.variable import packed_collate

        model = self.load(device='cuda', dtype=self.torch.float16)
        attention_modules = [module for module in model.modules() if varlen._kind(module) == 'attention']
        for module in attention_modules:
            module.kai_varlen_attention_backend = 'native'
        report = varlen_attention.probe(
            attention_modules[0], 'cuda', self.torch.float16, training=True)
        if not report.native_available:
            self.skipTest(report.reason)

        examples = self.examples((1, 3, 2))
        batch = self.batch(examples)
        inputs, labels = packed_collate(batch, self.pad, self.torch.device('cuda'))
        cu = inputs['cu_seqlens']
        maximum = inputs['max_seqlen']

        def injected(module, query, key, value, ranges, dropout, **kwargs):
            self.assertEqual(maximum, max(end - start for start, end in ranges))
            return varlen_attention.attention_packed(
                module, query, key, value, cu_seqlens=cu,
                max_seqlen=maximum, dropout=dropout)

        from transformers import modeling_flash_attention_utils as flash_utils

        flash_utils.lazy_import_flash_attention(report.native_backend)
        original = flash_utils._flash_varlen_fn
        calls = []

        def counted(*args, **kwargs):
            calls.append((args, kwargs))
            return original(*args, **kwargs)

        flash_utils._flash_varlen_fn = counted
        try:
            with patch.object(varlen, '_segmented_attention', side_effect=injected):
                packed_logits = model(**inputs).logits
                packed_loss = train.cross_entropy_sum(packed_logits, labels)
                packed_loss.backward()
        finally:
            flash_utils._flash_varlen_fn = original
        self.assertEqual(len(calls), len(attention_modules))
        packed_grads = {
            name: None if parameter.grad is None else parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()}
        model.zero_grad(set_to_none=True)

        isolated_logits = []
        isolated_losses = []
        for example in examples:
            row_inputs, row_labels = train.collate(
                [example], self.pad, self.torch.device('cuda'), selective_logits=False)
            logits = model(**row_inputs).logits
            isolated_logits.append(logits)
            isolated_losses.append(train.cross_entropy_sum(logits, row_labels))
        isolated_logits = self.torch.cat(isolated_logits, dim=1)
        isolated_loss = sum(isolated_losses)
        isolated_loss.backward()
        self.torch.testing.assert_close(
            packed_logits, isolated_logits, atol=5e-3, rtol=5e-3)
        self.torch.testing.assert_close(packed_loss, isolated_loss, atol=5e-3, rtol=5e-3)
        for name, parameter in model.named_parameters():
            actual_grad = packed_grads[name]
            expected_grad = parameter.grad
            if actual_grad is None or expected_grad is None:
                self.assertIs(actual_grad, expected_grad, name)
            else:
                self.torch.testing.assert_close(
                    actual_grad, expected_grad, atol=3e-2, rtol=3e-2, msg=name)


if __name__ == '__main__':
    unittest.main()
