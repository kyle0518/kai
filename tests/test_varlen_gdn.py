"""CPU regressions and opt-in CUDA acceptance tests for native packed GDN."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from kai_model import varlen, varlen_gdn


_PREVIOUS_THREADS = None


def setUpModule():
    global _PREVIOUS_THREADS
    _PREVIOUS_THREADS = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_PREVIOUS_THREADS)


def _config(*, moe=False):
    from transformers import Qwen3_5Config, Qwen3_5MoeTextConfig

    options = dict(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_key_head_dim=8, linear_value_head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_conv_kernel_dim=4, layer_types=['linear_attention'],
        rope_parameters=dict(rope_type='default', rope_theta=10000000,
                             mrope_section=[1, 1, 0], partial_rotary_factor=.25),
    )
    if moe:
        return Qwen3_5MoeTextConfig(
            **options, moe_intermediate_size=16, shared_expert_intermediate_size=16,
            num_experts=2, num_experts_per_tok=1)
    return Qwen3_5Config(text_config=options).text_config


def _module(*, learned_s0=False, moe=False, device='cpu', dtype=torch.float32):
    from kai_model import s0

    if moe:
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet

        module = Qwen3_5MoeGatedDeltaNet(_config(moe=True), 0)
        start_class = s0.S0MoeDeltaNet
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

        module = Qwen3_5GatedDeltaNet(_config(), 0)
        start_class = s0.S0DeltaNet
    if learned_s0:
        module.__class__ = start_class
        module.kai_s0 = torch.nn.Parameter(torch.randn(
            module.num_v_heads, module.head_k_dim, module.head_v_dim) * .1)
    return module.to(device=device, dtype=dtype)


def _ranges(lengths):
    boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
    return tuple(zip(boundaries[:-1], boundaries[1:]))


def _reference_operators(module, ranges):
    """Real PyTorch/HF reference operators, used only by CPU correctness tests."""
    ops = varlen_gdn._ops(module)

    def conv(conv1d, hidden, cache, layer_idx, activation, seq_idx=None, **kwargs):
        del cache, seq_idx, kwargs
        return torch.cat([
            ops.causal_conv1d_forward(
                conv1d, hidden[:, :, start:end], None, layer_idx, activation=activation)
            for start, end in ranges
        ], dim=-1)

    def gdn(query, key, value, g, beta, initial_state=None,
            cu_seqlens=None, cu_seqlens_cpu=None, **kwargs):
        del cu_seqlens, cu_seqlens_cpu
        options = dict(kwargs)
        options.pop('output_final_state', None)
        options.pop('use_qk_l2norm_in_kernel', None)
        outputs = []
        for index, (start, end) in enumerate(ranges):
            state = None if initial_state is None else initial_state[index:index + 1]
            outputs.append(ops.torch_chunk_gated_delta_rule(
                query[:, start:end], key[:, start:end], value[:, start:end],
                g=g[:, start:end], beta=beta[:, start:end], initial_state=state,
                output_final_state=False, use_qk_l2norm_in_kernel=True, **options)[0])
        return torch.cat(outputs, dim=1), None

    return conv, gdn


def _metrics(actual, expected):
    actual = actual.float()
    expected = expected.float()
    nonfinite = int((~torch.isfinite(actual)).sum().item() + (~torch.isfinite(expected)).sum().item())
    if nonfinite:
        raise AssertionError(f'{nonfinite} non-finite values')
    difference = (actual - expected).abs()
    max_abs = difference.max().item() if difference.numel() else 0.
    max_relative = (difference / (expected.abs() + 1e-12)).max().item() if difference.numel() else 0.
    return dict(max_abs=max_abs, max_relative=max_relative, nonfinite=nonfinite)


class PackedGDNMetadataTests(unittest.TestCase):
    def test_prepare_converts_boundaries_and_builds_sequence_indices(self):
        prepared = varlen_gdn.prepare(
            total=10, device='cpu', cu_seqlens=torch.tensor([0, 5, 8, 10], dtype=torch.int64),
            max_seqlen=5, ranges=((0, 5), (5, 8), (8, 10)))
        self.assertEqual(prepared.cu_seqlens.dtype, torch.int32)
        self.assertEqual(prepared.cu_seqlens_cpu.dtype, torch.int64)
        self.assertEqual(prepared.cu_seqlens_cpu.device.type, 'cpu')
        self.assertEqual(prepared.seq_idx.tolist(), [[0, 0, 0, 0, 0, 1, 1, 1, 2, 2]])
        self.assertEqual(prepared.ranges, ((0, 5), (5, 8), (8, 10)))
        self.assertEqual(prepared.max_seqlen, 5)

    def test_prepare_rejects_invalid_boundaries_ranges_and_maximum(self):
        cases = [
            dict(cu_seqlens=[1, 5, 10], max_seqlen=5, ranges=((0, 5), (5, 10))),
            dict(cu_seqlens=[0, 5, 9], max_seqlen=5, ranges=((0, 5), (5, 10))),
            dict(cu_seqlens=[0, 5, 5, 10], max_seqlen=5, ranges=((0, 5), (5, 10))),
            dict(cu_seqlens=[0, 5, 10], max_seqlen=6, ranges=((0, 5), (5, 10))),
            dict(cu_seqlens=[0, 4, 10], max_seqlen=5, ranges=((0, 5), (5, 10))),
            dict(cu_seqlens=[0., 5., 10.], max_seqlen=5, ranges=((0, 5), (5, 10))),
            dict(cu_seqlens=[0, 10], max_seqlen=10, ranges=()),
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                varlen_gdn.prepare(total=10, device='cpu', **case)
        with self.assertRaises(ValueError):
            varlen_gdn.prepare(total=0, device='cpu', cu_seqlens=[0], max_seqlen=1, ranges=None)

    def test_prepared_metadata_is_cached_on_the_boundary_tensor(self):
        hidden = torch.zeros(1, 10, 4)
        cu = torch.tensor([0, 5, 8, 10], dtype=torch.int32)
        kwargs = dict(cu_seqlens=cu, max_seqlen=5, ranges=((0, 5), (5, 8), (8, 10)))
        with patch.object(varlen_gdn, 'prepare', wraps=varlen_gdn.prepare) as prepare:
            first = varlen_gdn._prepare_cached(hidden, **kwargs)
            second = varlen_gdn._prepare_cached(hidden, **kwargs)
            self.assertIs(first, second)
            self.assertEqual(prepare.call_count, 1)
            cu[1] = 4
            with self.assertRaises(ValueError):
                varlen_gdn._prepare_cached(hidden, **kwargs)
            self.assertEqual(prepare.call_count, 2)

    def test_prepared_metadata_keeps_source_boundaries_alive_and_checks_identity(self):
        prepared = varlen_gdn.prepare(
            total=10, device='cpu', cu_seqlens=[0, 5, 8, 10], max_seqlen=5, ranges=None)
        hidden = torch.zeros(1, 10, 4)
        self.assertTrue(varlen_gdn._matches(prepared, hidden, prepared.source_cu))
        self.assertTrue(varlen_gdn._matches(prepared, hidden, prepared.cu_seqlens))
        self.assertFalse(varlen_gdn._matches(
            prepared, hidden, torch.tensor([0, 5, 8, 10], dtype=torch.int32)))
        prepared.source_cu[1] = 4
        self.assertFalse(varlen_gdn._matches(prepared, hidden, prepared.source_cu))

    def test_prepared_scope_rejects_conflicting_maximum_and_ranges(self):
        hidden = torch.zeros(1, 10, 4)
        cu = torch.tensor([0, 5, 8, 10], dtype=torch.int32)
        prepared = varlen_gdn.prepare(
            total=10, device='cpu', cu_seqlens=cu, max_seqlen=5,
            ranges=((0, 5), (5, 8), (8, 10)))
        with varlen_gdn.prepared_scope(prepared):
            with self.assertRaises(ValueError):
                varlen_gdn._prepare_cached(
                    hidden, cu_seqlens=cu, max_seqlen=99,
                    ranges=((0, 5), (5, 8), (8, 10)))
            with self.assertRaises(ValueError):
                varlen_gdn._prepare_cached(
                    hidden, cu_seqlens=cu, max_seqlen=5, ranges=((0, 10),))

    def test_prepare_supports_inference_tensors_with_versioned_derived_metadata(self):
        ordinary = torch.tensor([0, 5, 8, 10], dtype=torch.int64)
        with torch.inference_mode():
            inferred = torch.tensor([0, 5, 8, 10], dtype=torch.int64)
            prepared = varlen_gdn.prepare(
                total=10, device='cpu', cu_seqlens=inferred, max_seqlen=5,
                ranges=((0, 5), (5, 8), (8, 10)))
            self.assertFalse(torch.is_inference(prepared.cu_seqlens))
            self.assertFalse(torch.is_inference(prepared.cu_seqlens_cpu))
            self.assertFalse(torch.is_inference(prepared.seq_idx))
            self.assertIsNotNone(varlen_gdn._tensor_version(prepared.cu_seqlens))
            hidden = torch.zeros(1, 10, 4)
            first = varlen_gdn._prepare_cached(
                hidden, cu_seqlens=inferred, max_seqlen=5,
                ranges=((0, 5), (5, 8), (8, 10)))
            second = varlen_gdn._prepare_cached(
                hidden, cu_seqlens=inferred, max_seqlen=5,
                ranges=((0, 5), (5, 8), (8, 10)))
            self.assertIsNot(first, second)
            with varlen_gdn.prepared_scope(prepared):
                reused = varlen_gdn._prepare_cached(
                    hidden, cu_seqlens=inferred, max_seqlen=5,
                    ranges=((0, 5), (5, 8), (8, 10)))
            self.assertIs(reused, prepared)

            converted = varlen_gdn.prepare(
                total=10, device='cpu', cu_seqlens=ordinary, max_seqlen=5,
                ranges=((0, 5), (5, 8), (8, 10)))
            self.assertFalse(torch.is_inference(converted.cu_seqlens))

            module = _module(learned_s0=True)
            source = torch.randn(1, 10, module.hidden_size)
            conv, gdn = _reference_operators(module, prepared.ranges)
            actual = varlen_gdn._forward_packed_impl(
                module, source, prepared, conv_fn=conv, gdn_fn=gdn)
            expected = torch.cat([
                varlen._unwrapped_forward(module, 'linear')(
                    source[:, start:end], cache=None, attention_mask=None)
                for start, end in prepared.ranges
            ], dim=1)
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)

    def test_prepare_cached_canonicalizes_generator_ranges_once(self):
        hidden = torch.zeros(1, 10, 4)
        cu = torch.tensor([0, 5, 8, 10], dtype=torch.int32)
        with patch.object(varlen_gdn, 'prepare', wraps=varlen_gdn.prepare) as prepare:
            first = varlen_gdn._prepare_cached(
                hidden, cu_seqlens=cu, max_seqlen=5,
                ranges=((start, end) for start, end in ((0, 5), (5, 8), (8, 10))))
            second = varlen_gdn._prepare_cached(
                hidden, cu_seqlens=cu, max_seqlen=5,
                ranges=((start, end) for start, end in ((0, 5), (5, 8), (8, 10))))
        self.assertIs(first, second)
        self.assertEqual(prepare.call_count, 1)

    def test_prepared_scope_avoids_revalidation_in_each_layer(self):
        hidden = torch.zeros(1, 10, 4)
        cu = torch.tensor([0, 5, 8, 10], dtype=torch.int32)
        prepared = varlen_gdn.prepare(
            total=10, device='cpu', cu_seqlens=cu, max_seqlen=5,
            ranges=((0, 5), (5, 8), (8, 10)))
        with patch.object(varlen_gdn, 'prepare', side_effect=AssertionError('must reuse scope')):
            with varlen_gdn.prepared_scope(prepared):
                actual = varlen_gdn._prepare_cached(
                    hidden, cu_seqlens=cu, max_seqlen=5,
                    ranges=((0, 5), (5, 8), (8, 10)))
        self.assertIs(actual, prepared)


class PackedGDNProbeTests(unittest.TestCase):
    def test_cpu_probe_is_a_clear_unavailable_report(self):
        report = varlen_gdn.probe(_module(), 'cpu', torch.float32, training=True)
        self.assertFalse(report['available'])
        self.assertEqual(report['support'], 'none')
        self.assertIn('CUDA', report['reason'])
        self.assertIn('torch', report['versions'])
        self.assertIn('transformers', report['versions'])
        self.assertEqual(report['operators'], {})

    def test_autocast_probe_uses_effective_projection_dtype(self):
        hidden = torch.zeros(1, 10, 4)
        self.assertEqual(varlen_gdn._kernel_dtype(hidden), torch.float32)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            self.assertEqual(varlen_gdn._kernel_dtype(hidden), torch.bfloat16)
            module = _module()
            with patch.object(varlen_gdn, '_capability_for', return_value=dict(
                    available=False, reason='test')) as capability:
                with self.assertRaises(varlen_gdn.NativeGDNUnavailable):
                    varlen_gdn.forward_packed(
                        module, hidden, cu_seqlens=[0, 5, 8, 10], max_seqlen=5,
                        ranges=((0, 5), (5, 8), (8, 10)))
            self.assertEqual(capability.call_args.args[2], torch.bfloat16)

    def test_capability_cache_includes_convolution_weight_dtype(self):
        module = _module()
        report = dict(available=True, support='full', reason=None)
        with patch.object(varlen_gdn, 'probe', return_value=report) as probe:
            first = varlen_gdn._capability_for(
                module, 'cpu', torch.bfloat16, True)
            module.to(dtype=torch.bfloat16)
            second = varlen_gdn._capability_for(
                module, 'cpu', torch.bfloat16, True)
            repeated = varlen_gdn._capability_for(
                module, 'cpu', torch.bfloat16, True)
        self.assertIs(first, report)
        self.assertIs(second, report)
        self.assertIs(repeated, second)
        self.assertEqual(probe.call_count, 2)

    def test_conv_probe_uses_actual_wrapper_and_rejects_reference_fallback(self):
        module = _module()
        ops = varlen_gdn._ops(module)
        ranges = ((0, 5), (5, 8), (8, 10))
        rng_state = torch.random.get_rng_state().clone()
        fallback = varlen_gdn._probe_conv(
            ops, module, 'cpu', torch.float32, True, ranges)
        self.assertTrue(torch.equal(rng_state, torch.random.get_rng_state()))
        self.assertFalse(fallback['forward'])
        self.assertTrue(
            'differs' in fallback['reason'] or 'packed sequences' in fallback['reason'],
            fallback['reason'])

        original = ops.causal_conv1d_forward

        def isolated_wrapper(conv, hidden, cache, layer_idx, activation, seq_idx=None, **kwargs):
            del kwargs
            if seq_idx is None:
                return original(conv, hidden, cache, layer_idx, activation=activation)
            if hidden.stride(1) != 1:
                raise RuntimeError('seq_idx is only supported for channel last layout')
            self.assertEqual(hidden.stride(2), module.conv_dim)
            self.assertTrue(hidden.is_leaf and hidden.requires_grad)
            values = seq_idx[0].tolist()
            boundaries = [0]
            for index in range(1, len(values)):
                if values[index] != values[index - 1]:
                    boundaries.append(index)
            boundaries.append(len(values))
            return torch.cat([
                original(conv, hidden[:, :, start:end], cache, layer_idx, activation=activation)
                for start, end in zip(boundaries, boundaries[1:])
            ], dim=-1)

        supported = varlen_gdn._probe_conv(
            SimpleNamespace(causal_conv1d_forward=isolated_wrapper),
            module, 'cpu', torch.float32, True, ranges)
        self.assertTrue(supported['forward'], supported['reason'])
        self.assertTrue(supported['backward'], supported['reason'])
        self.assertEqual(set(supported['metrics']), {'output', 'input', 'weight'})
        self.assertIsNone(supported['reason'])

    def test_conv_failure_skips_packed_delta_rule_tuning(self):
        from contextlib import nullcontext

        module = _module()
        packages = {
            'causal_conv1d': SimpleNamespace(causal_conv1d_fn=lambda seq_idx: None),
            'fla.ops.gated_delta_rule': SimpleNamespace(
                chunk_gated_delta_rule=lambda cu_seqlens, cu_seqlens_cpu, initial_state: None),
        }
        for training, forward in [(False, False), (True, False), (True, True)]:
            failure = dict(forward=forward, backward=False, reason='conv unsupported', metrics={})
            with (self.subTest(training=training, forward=forward),
                  patch.dict(sys.modules, packages),
                  patch.object(torch.cuda, 'is_available', return_value=True),
                  patch.object(torch.cuda, 'device', return_value=nullcontext()),
                  patch.object(torch.random, 'fork_rng', return_value=nullcontext()),
                  patch.object(varlen_gdn, '_probe_conv', return_value=failure),
                  patch.object(varlen_gdn, '_probe_gdn', side_effect=AssertionError('unneeded tuning'))):
                report = varlen_gdn.probe(module, 'cuda:0', torch.float32, training=training)
                self.assertFalse(report['available'])
                self.assertIn('conv unsupported', report['reason'])
                self.assertIn('skipped', report['reason'])

    def test_missing_optional_packages_are_classified_without_installing(self):
        with patch('torch.cuda.is_available', return_value=True), patch.dict(
                sys.modules, {'causal_conv1d': None, 'fla.ops.gated_delta_rule': None}):
            report = varlen_gdn.probe(_module(), 'cuda', torch.bfloat16, training=True)
        self.assertFalse(report['available'])
        self.assertEqual(report['support'], 'none')
        self.assertIn('causal_conv1d', report['reason'])

    def test_partial_and_forward_only_summaries_are_distinct(self):
        base = dict(training=True)
        forward = dict(forward=True, backward=True, reason=None, metrics={})
        broken = dict(forward=False, backward=False, reason='unsupported', metrics={})
        partial = varlen_gdn._summarize(dict(base), dict(broken), dict(forward))
        self.assertEqual(partial['support'], 'partial')
        self.assertFalse(partial['available'])
        forward_only = varlen_gdn._summarize(
            dict(base), dict(forward, backward=False, reason='no backward'),
            dict(forward, backward=False, reason='no backward'))
        self.assertEqual(forward_only['support'], 'forward-only')
        self.assertFalse(forward_only['available'])
        self.assertEqual(forward_only['actual_operators'], [
            'causal-conv1d(seq_idx)', 'FLA chunk_gated_delta_rule(cu_seqlens)'])
        inference = varlen_gdn._summarize(
            dict(training=False), dict(forward, backward=None), dict(forward, backward=None))
        self.assertEqual(inference['support'], 'full')
        self.assertTrue(inference['available'])

    def test_oom_numerical_and_fatal_cuda_errors_are_not_reclassified(self):
        errors = [
            torch.cuda.OutOfMemoryError('allocation failed'),
            RuntimeError('CUDA error: illegal memory access'),
            FloatingPointError('non-finite packed GDN output'),
        ]
        for error in errors:
            with self.subTest(error=error):
                with self.assertRaises(type(error)) as raised:
                    varlen_gdn._operator_error(error)
                self.assertIs(raised.exception, error)
        with self.assertRaises(FloatingPointError):
            varlen_gdn._compare('output', torch.tensor([float('nan')]),
                                torch.zeros(1), atol=1e-5, rtol=1e-5)

    def test_forward_packed_requires_native_support(self):
        module = _module()
        hidden = torch.randn(1, 10, module.hidden_size)
        with self.assertRaises(varlen_gdn.NativeGDNUnavailable):
            varlen_gdn.forward_packed(
                module, hidden, cu_seqlens=[0, 5, 8, 10], max_seqlen=5,
                ranges=((0, 5), (5, 8), (8, 10)))

    def test_attach_uses_active_autocast_dtype_when_dtype_is_omitted(self):
        module = _module()
        varlen.attach(module)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            with patch.object(varlen_gdn, '_capability_for', return_value=dict(
                    available=True, support='full', reason=None)) as capability:
                varlen_gdn.attach(module, mode='native')
        self.assertEqual(capability.call_args.args[2], torch.bfloat16)

    def test_attached_native_path_rejects_inflated_maximum(self):
        module = _module()
        varlen.attach(module)
        with patch.object(varlen_gdn, '_capability_for', return_value=dict(
                available=True, reason=None, support='full')):
            varlen_gdn.attach(module, mode='native')
            hidden = torch.randn(1, 10, module.hidden_size)
            with self.assertRaisesRegex(ValueError, 'longest sample'):
                module(hidden, cu_seqlens=torch.tensor([0, 5, 8, 10], dtype=torch.int32),
                       max_seqlen=99, kai_seq_ranges=((0, 5), (5, 8), (8, 10)), use_cache=False)

    def test_attach_auto_falls_back_native_errors_and_off_skips_probe(self):
        module = _module()
        varlen.attach(module)
        summary = varlen_gdn.attach(module, mode='auto')
        self.assertEqual(summary['native'], 0)
        self.assertEqual(summary['segmented'], 1)
        hidden = torch.randn(1, 10, module.hidden_size)
        kwargs = dict(cu_seqlens=torch.tensor([0, 5, 8, 10], dtype=torch.int32),
                      max_seqlen=5, kai_seq_ranges=((0, 5), (5, 8), (8, 10)), use_cache=False)
        with torch.no_grad():
            actual = module(hidden, **kwargs)
            expected = torch.cat([
                varlen._unwrapped_forward(module, 'linear')(
                    hidden[:, start:end], cache=None, attention_mask=None)
                for start, end in kwargs['kai_seq_ranges']
            ], dim=1)
            unpacked = module(hidden)
            stock = varlen._unwrapped_forward(module, 'linear')(
                hidden, cache=None, attention_mask=None)
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(unpacked, stock, atol=3e-5, rtol=3e-5)
        with self.assertRaisesRegex(ValueError, 'cache-free'):
            module(hidden, cache=object(), **kwargs)
        with self.assertRaises(varlen_gdn.NativeGDNUnavailable):
            varlen_gdn.attach(module, mode='native')
        module._kai_varlen_gdn_probes.clear()
        varlen_gdn.attach(module, mode='off')
        self.assertFalse(module._kai_varlen_gdn_probes)

    def test_auto_fallback_parses_once_and_off_skips_native_probe(self):
        module = _module()
        varlen.attach(module)
        unavailable = dict(available=False, support='none', reason='test')
        hidden = torch.randn(1, 10, module.hidden_size)
        kwargs = dict(cu_seqlens=torch.tensor([0, 5, 8, 10], dtype=torch.int32),
                      max_seqlen=5, use_cache=False)
        with patch.object(varlen_gdn, '_capability_for', return_value=unavailable):
            varlen_gdn.attach(module, mode='auto')
            with patch.object(varlen, '_packed_arguments', wraps=varlen._packed_arguments) as packed, patch.object(
                    varlen, '_ranges', wraps=varlen._ranges) as ranges:
                module(hidden, **kwargs)
            self.assertEqual(packed.call_count, 1)
            self.assertEqual(ranges.call_count, 1)

        with patch.object(varlen_gdn, '_capability_for') as capability:
            varlen_gdn.attach(module, mode='off')
            with patch.object(varlen, '_packed_arguments', wraps=varlen._packed_arguments) as packed:
                module(hidden, **kwargs)
            capability.assert_not_called()
            self.assertEqual(packed.call_count, 1)


class PackedGDNBenchmarkTests(unittest.TestCase):
    def test_benchmark_partitions_preserve_tokens_and_sample_counts(self):
        from evaluation.bench_varlen_gdn import _partition

        for total in (32, 33, 4096):
            for count in (1, 8, 32):
                for long_tail in (False, True):
                    with self.subTest(total=total, count=count, long_tail=long_tail):
                        lengths = _partition(total, count, long_tail=long_tail)
                        self.assertEqual(len(lengths), count)
                        self.assertEqual(sum(lengths), total)
                        self.assertGreaterEqual(min(lengths), 1)

    def test_first_call_failure_has_a_formattable_report(self):
        from evaluation.bench_varlen_gdn import run_case

        module = _module()
        report = dict(
            available=True, available_forward=True, available_backward=True,
            support='unvalidated', reason=None, actual_operators=['test'], operators={},
            training=True, device='cpu', dtype='torch.float32')
        with patch.object(varlen_gdn, 'probe', return_value=report), patch(
                'evaluation.bench_varlen_gdn._first_call', side_effect=RuntimeError('boom')):
            with self.assertRaises(varlen_gdn.NativeGDNUnavailable) as raised:
                run_case(module, name='failure', lengths=[10], dtype=torch.float32,
                         warmup=0, repeats=1)
        self.assertIn('boom', varlen_gdn.format_report(raised.exception.report))

    def test_long_tail_is_more_skewed_than_even_partition(self):
        from evaluation.bench_varlen_gdn import _partition

        even = _partition(4096, 32)
        tail = _partition(4096, 32, long_tail=True)
        self.assertEqual(max(even) - min(even), 0)
        self.assertGreater(max(tail), 10 * min(tail))


class PackedGDNCPUCorrectnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(31)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def assert_packed_matches_segmented(self, module, lengths, *, checkpoint=False,
                                        loss_start=0, atol=3e-5, rtol=3e-5):
        module.zero_grad(set_to_none=True)
        ranges = _ranges(lengths)
        total = sum(lengths)
        boundaries = [0]
        for length in lengths:
            boundaries.append(boundaries[-1] + length)
        hidden = torch.linspace(-.2, .2, total * module.hidden_size).reshape(
            1, total, module.hidden_size).requires_grad_()
        prepared = varlen_gdn.prepare(
            total=total, device=hidden.device, cu_seqlens=boundaries,
            max_seqlen=max(lengths), ranges=ranges)
        conv, gdn = _reference_operators(module, ranges)

        def packed_forward(value):
            return varlen_gdn._forward_packed_impl(
                module, value, prepared, conv_fn=conv, gdn_fn=gdn)

        if checkpoint:
            from torch.utils.checkpoint import checkpoint

            actual = checkpoint(packed_forward, hidden, use_reentrant=False)
        else:
            actual = packed_forward(hidden)
        expected = torch.cat([
            varlen._unwrapped_forward(module, 'linear')(
                hidden[:, start:end], cache=None, attention_mask=None)
            for start, end in ranges
        ], dim=1)
        weights = torch.zeros_like(actual)
        weights[:, loss_start:] = torch.linspace(.5, 1.5, actual[:, loss_start:].numel()).reshape_as(
            actual[:, loss_start:])
        actual_loss = (actual.float() * weights).sum()
        expected_loss = (expected.float() * weights).sum()
        actual_loss.backward()
        actual_input_grad = hidden.grad.detach().clone()
        actual_parameter_grads = {
            name: parameter.grad.detach().clone()
            for name, parameter in module.named_parameters()
        }
        module.zero_grad(set_to_none=True)
        hidden.grad = None
        expected_loss.backward()

        output_metrics = _metrics(actual, expected)
        input_metrics = _metrics(actual_input_grad, hidden.grad)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        torch.testing.assert_close(actual_loss, expected_loss, atol=atol, rtol=rtol)
        torch.testing.assert_close(actual_input_grad, hidden.grad, atol=atol, rtol=rtol)
        parameter_metrics = {}
        for name, parameter in module.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertIsNotNone(actual_parameter_grads[name], name)
            parameter_metrics[name] = _metrics(actual_parameter_grads[name], parameter.grad)
            torch.testing.assert_close(
                actual_parameter_grads[name], parameter.grad, atol=atol, rtol=rtol, msg=name)
        return dict(output=output_metrics, input_gradient=input_metrics,
                    loss_abs=abs(actual_loss.item() - expected_loss.item()),
                    parameter_gradients=parameter_metrics)

    def test_outputs_loss_input_and_all_parameter_gradients_match(self):
        cases = [(10,), (5, 3, 2), (1, 1, 1), (2, 3, 7), (1, 9, 2, 4), (65, 2, 67)]
        for learned_s0 in (False, True):
            module = _module(learned_s0=learned_s0)
            for lengths in cases:
                with self.subTest(learned_s0=learned_s0, lengths=lengths):
                    metrics = self.assert_packed_matches_segmented(module, lengths)
                    self.assertEqual(metrics['output']['nonfinite'], 0)
                    self.assertEqual(metrics['input_gradient']['nonfinite'], 0)
                    if learned_s0:
                        self.assertGreater(module.kai_s0.grad.abs().sum().item(), 0.)

    def test_moe_outputs_loss_input_and_all_parameter_gradients_match(self):
        module = _module(learned_s0=True, moe=True)
        metrics = self.assert_packed_matches_segmented(module, (5, 3, 2))
        self.assertEqual(metrics['output']['nonfinite'], 0)
        self.assertGreater(module.kai_s0.grad.abs().sum().item(), 0.)

    def test_gradient_checkpoint_recomputation_matches(self):
        module = _module(learned_s0=True)
        self.assert_packed_matches_segmented(module, (5, 3, 2), checkpoint=True)

    def test_changing_earlier_sample_cannot_change_later_output(self):
        module = _module(learned_s0=True)
        ranges = ((0, 5), (5, 8), (8, 10))
        prepared = varlen_gdn.prepare(
            total=10, device='cpu', cu_seqlens=[0, 5, 8, 10], max_seqlen=5, ranges=ranges)
        conv, gdn = _reference_operators(module, ranges)
        hidden = torch.randn(1, 10, module.hidden_size)
        changed = hidden.clone()
        changed[:, :5] = torch.randn_like(changed[:, :5]) * 10
        with torch.no_grad():
            first = varlen_gdn._forward_packed_impl(
                module, hidden, prepared, conv_fn=conv, gdn_fn=gdn)
            second = varlen_gdn._forward_packed_impl(
                module, changed, prepared, conv_fn=conv, gdn_fn=gdn)
        torch.testing.assert_close(first[:, 5:], second[:, 5:], atol=0, rtol=0)

    def test_loss_on_later_sample_has_zero_earlier_input_gradient(self):
        module = _module(learned_s0=True)
        metrics = self.assert_packed_matches_segmented(
            module, (5, 3, 2), loss_start=5)
        # The helper compares both paths; explicitly verify the causal boundary.
        ranges = ((0, 5), (5, 8), (8, 10))
        prepared = varlen_gdn.prepare(
            total=10, device='cpu', cu_seqlens=[0, 5, 8, 10], max_seqlen=5, ranges=ranges)
        conv, gdn = _reference_operators(module, ranges)
        hidden = torch.randn(1, 10, module.hidden_size, requires_grad=True)
        output = varlen_gdn._forward_packed_impl(
            module, hidden, prepared, conv_fn=conv, gdn_fn=gdn)
        output[:, 5:].square().sum().backward()
        self.assertEqual(hidden.grad[:, :5].abs().sum().item(), 0.)
        self.assertGreater(hidden.grad[:, 5:].abs().sum().item(), 0.)
        self.assertEqual(metrics['output']['nonfinite'], 0)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA device is not available')
class PackedGDNCUDAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.device = torch.device('cuda')

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def available_dtypes(self, module):
        result = []
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            module.to(dtype=dtype)
            report = varlen_gdn.probe(module, self.device, dtype, training=True)
            if report['available']:
                result.append((dtype, report))
        if not result:
            self.skipTest('neither FLA packed GDN nor causal-conv1d packed backward is available')
        return result

    def assert_native_matches_segmented(self, module, lengths, capability, *, checkpoint=False):
        module.zero_grad(set_to_none=True)
        ranges = _ranges(lengths)
        total = sum(lengths)
        boundaries = [0]
        for length in lengths:
            boundaries.append(boundaries[-1] + length)
        hidden = torch.linspace(-.2, .2, total * module.hidden_size,
                                device=self.device, dtype=module.in_proj_qkv.weight.dtype)
        hidden = hidden.reshape(1, total, module.hidden_size).requires_grad_()
        cu = torch.tensor(boundaries, dtype=torch.int32, device=self.device)
        prepared = varlen_gdn.prepare(
            total=total, device=self.device, cu_seqlens=cu,
            max_seqlen=max(lengths), ranges=ranges)

        def native_forward(value):
            return varlen_gdn.forward_packed(
                module, value, cu_seqlens=cu, max_seqlen=max(lengths), ranges=ranges,
                prepared=prepared, capability=capability)

        if checkpoint:
            from torch.utils.checkpoint import checkpoint

            actual = checkpoint(native_forward, hidden, use_reentrant=False)
        else:
            actual = native_forward(hidden)
        expected = torch.cat([
            varlen._unwrapped_forward(module, 'linear')(
                hidden[:, start:end], cache=None, attention_mask=None)
            for start, end in ranges
        ], dim=1)
        actual_loss = actual.float().square().mean()
        expected_loss = expected.float().square().mean()
        actual_loss.backward()
        actual_input_grad = hidden.grad.detach().clone()
        actual_parameter_grads = {
            name: parameter.grad.detach().clone() for name, parameter in module.named_parameters()}
        module.zero_grad(set_to_none=True)
        hidden.grad = None
        expected_loss.backward()
        atol, rtol = varlen_gdn._tolerances(hidden.dtype)
        output_metrics = _metrics(actual, expected)
        input_metrics = _metrics(actual_input_grad, hidden.grad)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        torch.testing.assert_close(actual_loss, expected_loss, atol=atol, rtol=rtol)
        torch.testing.assert_close(actual_input_grad, hidden.grad, atol=atol, rtol=rtol)
        parameter_metrics = {}
        for name, parameter in module.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertIsNotNone(actual_parameter_grads[name], name)
            parameter_metrics[name] = _metrics(actual_parameter_grads[name], parameter.grad)
            torch.testing.assert_close(
                actual_parameter_grads[name], parameter.grad, atol=atol, rtol=rtol, msg=name)
        return dict(output=output_metrics, input_gradient=input_metrics,
                    loss_abs=abs(actual_loss.item() - expected_loss.item()),
                    parameter_gradients=parameter_metrics)

    def test_actual_native_operators_are_called_once_per_packed_row(self):
        for moe in (False, True):
            for learned_s0 in (False, True):
                module = _module(learned_s0=learned_s0, moe=moe, device=self.device)
                for dtype, capability in self.available_dtypes(module):
                    with self.subTest(moe=moe, learned_s0=learned_s0, dtype=dtype):
                        module.to(dtype=dtype)
                        hidden = torch.randn(1, 10, module.hidden_size, device=self.device, dtype=dtype)
                        cu = torch.tensor([0, 5, 8, 10], dtype=torch.int32, device=self.device)
                        ops = varlen_gdn._ops(module)
                        with patch.object(ops, 'causal_conv1d_forward',
                                          wraps=ops.causal_conv1d_forward) as conv, patch.object(
                                ops, 'torch_chunk_gated_delta_rule',
                                wraps=ops.torch_chunk_gated_delta_rule) as gdn:
                            output = varlen_gdn.forward_packed(
                                module, hidden, cu_seqlens=cu, max_seqlen=5,
                                ranges=((0, 5), (5, 8), (8, 10)), capability=capability)
                        self.assertEqual(tuple(output.shape), (1, 10, module.hidden_size))
                        self.assertEqual(conv.call_count, 1)
                        self.assertEqual(gdn.call_count, 1)
                        self.assertIn('seq_idx', conv.call_args.kwargs)
                        self.assertEqual(gdn.call_args.kwargs['cu_seqlens'].tolist(), [0, 5, 8, 10])
                        self.assertIn('cu_seqlens_cpu', gdn.call_args.kwargs)
                        self.assertTrue(torch.isfinite(output).all().item())

    def test_native_outputs_and_gradients_match_for_available_dtypes(self):
        for moe in (False, True):
            for learned_s0 in (False, True):
                module = _module(learned_s0=learned_s0, moe=moe, device=self.device)
                for dtype, capability in self.available_dtypes(module):
                    with self.subTest(moe=moe, learned_s0=learned_s0, dtype=dtype):
                        module.to(dtype=dtype)
                        for lengths in ((10,), (5, 3, 2), (1, 1, 1), (2, 3, 7), (65, 2, 67)):
                            metrics = self.assert_native_matches_segmented(
                                module, lengths, capability)
                            self.assertEqual(metrics['output']['nonfinite'], 0)
                            self.assertEqual(metrics['input_gradient']['nonfinite'], 0)

    def test_native_inference_forward_for_available_dtypes(self):
        tested = 0
        for moe in (False, True):
            module = _module(learned_s0=True, moe=moe, device=self.device).eval()
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                module.to(dtype=dtype)
                capability = varlen_gdn.probe(module, self.device, dtype, training=False)
                if not capability['available']:
                    continue
                with self.subTest(moe=moe, dtype=dtype):
                    hidden = torch.randn(1, 10, module.hidden_size, device=self.device, dtype=dtype)
                    cu = torch.tensor([0, 5, 8, 10], dtype=torch.int32, device=self.device)
                    ranges = ((0, 5), (5, 8), (8, 10))
                    with torch.no_grad():
                        actual = varlen_gdn.forward_packed(
                            module, hidden, cu_seqlens=cu, max_seqlen=5,
                            ranges=ranges, capability=capability)
                        expected = torch.cat([
                            varlen._unwrapped_forward(module, 'linear')(
                                hidden[:, start:end], cache=None, attention_mask=None)
                            for start, end in ranges
                        ], dim=1)
                    atol, rtol = varlen_gdn._tolerances(dtype)
                    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
                    self.assertIsNone(capability['available_backward'])
                    self.assertEqual(capability['support'], 'full')
                    tested += 1
        if not tested:
            self.skipTest('no installed native packed forward-only dtype is available')

    def test_native_autocast_uses_effective_projection_dtype(self):
        module = _module(learned_s0=True, device=self.device)
        capability = varlen_gdn.probe(module, self.device, torch.bfloat16, training=True)
        if not capability['available']:
            self.skipTest('native packed BF16 autocast operators are unavailable')
        hidden = torch.randn(1, 10, module.hidden_size, device=self.device, requires_grad=True)
        cu = torch.tensor([0, 5, 8, 10], dtype=torch.int32, device=self.device)
        ranges = ((0, 5), (5, 8), (8, 10))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            with patch.object(varlen_gdn, '_capability_for',
                              wraps=varlen_gdn._capability_for) as selected:
                actual = varlen_gdn.forward_packed(
                    module, hidden, cu_seqlens=cu, max_seqlen=5, ranges=ranges)
            expected = torch.cat([
                varlen._unwrapped_forward(module, 'linear')(
                    hidden[:, start:end], cache=None, attention_mask=None)
                for start, end in ranges
            ], dim=1)
        self.assertEqual(selected.call_args.args[2], torch.bfloat16)
        actual.float().square().mean().backward()
        actual_input_grad = hidden.grad.detach().clone()
        actual_parameter_grads = {
            name: parameter.grad.detach().clone() for name, parameter in module.named_parameters()}
        module.zero_grad(set_to_none=True)
        hidden.grad = None
        expected.float().square().mean().backward()
        atol, rtol = varlen_gdn._tolerances(torch.bfloat16)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        torch.testing.assert_close(actual_input_grad, hidden.grad, atol=atol, rtol=rtol)
        for name, parameter in module.named_parameters():
            torch.testing.assert_close(
                actual_parameter_grads[name], parameter.grad, atol=atol, rtol=rtol, msg=name)

    def test_native_gradient_checkpoint_recomputation(self):
        for moe in (False, True):
            with self.subTest(moe=moe):
                module = _module(learned_s0=True, moe=moe, device=self.device)
                dtype, capability = self.available_dtypes(module)[0]
                module.to(dtype=dtype)
                self.assert_native_matches_segmented(
                    module, (5, 3, 2), capability, checkpoint=True)


if __name__ == '__main__':
    unittest.main()
