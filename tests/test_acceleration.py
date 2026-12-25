"""Offline tests for the decisions around CUDA acceleration, not GPU benchmarks."""
import argparse
from functools import wraps
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import acceleration, arguments


PACKAGES = {'flash-linear-attention': '0.6.2', 'causal-conv1d': '1.7.0'}


class AutoAcceleration(unittest.TestCase):
    def setUp(self):
        self.torch = SimpleNamespace(distributed=SimpleNamespace(is_available=lambda: False))

    def plan(self, *, package_versions=PACKAGES, failure=None, **kwargs):
        with patch.object(acceleration.qwen, 'gdn_kernel_versions', return_value=package_versions), \
                patch.object(acceleration.qwen, 'probe_gdn_kernels', side_effect=failure) as probe:
            result = acceleration.gdn_plan(self.torch, ['cuda:0'], 'bf16', **kwargs)
            return result, probe.call_count

    def test_automatic_enable_runs_backward_probe(self):
        (packages, rows), calls = self.plan()
        self.assertEqual(calls, 1)
        self.assertEqual(packages, PACKAGES)
        self.assertEqual(rows, [{'device': 'cuda:0', 'backend': 'fla+causal-conv1d', 'reason': None}])

    def test_probe_receives_selected_model_and_revision(self):
        model, revision = 'Qwen/Qwen3.5-27B', 'c' * 40
        with patch.object(acceleration.qwen, 'gdn_kernel_versions', return_value=PACKAGES), \
                patch.object(acceleration.qwen, 'probe_gdn_kernels') as probe:
            acceleration.gdn_plan(self.torch, ['cuda:0'], 'bf16', model=model, revision=revision)
        probe.assert_called_once_with('cuda:0', 'bf16', None, model=model, revision=revision)

    @unittest.skipUnless(importlib.util.find_spec('transformers'), 'requires pinned Transformers')
    def test_dense_probe_shapes_are_config_driven_and_offline(self):
        expected = {
            '0.8B': (24, 16, 6144), '2B': (24, 16, 6144),
            '4B': (32, 32, 8192), '9B': (32, 32, 8192), '27B': (64, 48, 10240),
        }
        with patch('transformers.AutoConfig.from_pretrained', side_effect=AssertionError('Hub read')):
            for model in acceleration.qwen.REVISIONS:
                size = acceleration.qwen.size_key(model)
                if size not in expected:
                    continue
                with self.subTest(model=model):
                    depth, value_heads, channels = expected[size]
                    config = acceleration.qwen.config_for_model(model)
                    shapes = acceleration.qwen.gdn_probe_shapes(config)
                    self.assertEqual(config.num_hidden_layers, depth)
                    self.assertEqual(shapes['query'], (1, 64, 16, 128))
                    self.assertEqual(shapes['key'], (1, 64, 16, 128))
                    self.assertEqual(shapes['value'], (1, 64, value_heads, 128))
                    self.assertEqual(shapes['gates'], (1, 64, value_heads))
                    self.assertEqual(shapes['beta'], (1, 64, value_heads))
                    self.assertEqual(shapes['conv'], (1, 64, channels))
                    self.assertEqual(shapes['weight'], (channels, 4))
        with self.assertRaisesRegex(ValueError, 'text config'):
            acceleration.qwen.gdn_probe_shapes(SimpleNamespace())

    def test_auto_falls_back_for_missing_and_incompatible_kernels(self):
        (_, rows), calls = self.plan(package_versions={})
        self.assertEqual(calls, 0)
        self.assertEqual(rows[0]['backend'], 'torch')
        (_, rows), calls = self.plan(failure=RuntimeError('unsupported SM version'))
        self.assertEqual(calls, 1)
        self.assertEqual(rows[0]['backend'], 'torch')
        self.assertIn('unsupported SM', rows[0]['reason'])
        self.assertEqual(acceleration.gdn_signature(
            dict(gdn_kernel_packages=PACKAGES, gdn_kernel_dispatch=rows)),
            {'gdn_reference_devices': [0]})

    def test_strict_off_and_fatal_behavior(self):
        with self.assertRaisesRegex(RuntimeError, 'Required Gated DeltaNet'):
            self.plan(required=True, package_versions={})
        with self.assertRaisesRegex(RuntimeError, 'Restart with'):
            self.plan(failure=RuntimeError('CUDA illegal memory access'))
        (_, rows), calls = self.plan(mode='off')
        self.assertEqual(calls, 0)
        self.assertIn('disabled', rows[0]['reason'])
        parser = argparse.ArgumentParser()
        arguments.add_attention_options(parser)
        ns = parser.parse_args(['--gdn-kernels', 'off'])
        self.assertEqual(ns.gdn_kernels, 'off')

    def test_ddp_bad_peer_disables_local_fast_path(self):
        state = SimpleNamespace(val=1)
        state.item = lambda: state.val
        self.torch.tensor = lambda *a, **kw: state
        self.torch.int32 = 'int32'
        self.torch.distributed = SimpleNamespace(
            is_available=lambda: True, is_initialized=lambda: True,
            ReduceOp=SimpleNamespace(MIN='min'),
            all_reduce=lambda tensor, **kw: setattr(tensor, 'val', 0))
        (_, rows), calls = self.plan()
        self.assertEqual(calls, 1)
        self.assertEqual(rows[0]['backend'], 'torch')
        self.assertIn('DDP rank', rows[0]['reason'])

    def test_fallback_changes_actual_hf_call_for_selected_device_only(self):
        def reference(x, **kwargs):
            return 'reference', kwargs

        @wraps(reference)
        def hf_wrapper(x, **kwargs):
            return 'upstream', kwargs

        module = SimpleNamespace(**{name: hf_wrapper for name in acceleration._FUNCTIONS})
        acceleration.route_gdn(module, [{'device': 'cuda:0', 'backend': 'torch'}])
        for name in acceleration._FUNCTIONS:
            fn = getattr(module, name)
            self.assertEqual(fn(SimpleNamespace(device='cuda:0'), sentinel=1), ('reference', {'sentinel': 1}))
            self.assertEqual(fn(SimpleNamespace(device='cuda:1')), ('upstream', {}))
        acceleration.route_gdn(module, [{'device': 'cuda:0', 'backend': 'fla+causal-conv1d'}])
        self.assertIs(module.torch_chunk_gated_delta_rule, hf_wrapper)

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                         'requires pinned Transformers and PyTorch')
    def test_pinned_hf_exposes_all_reference_operators(self):
        import torch
        from transformers.models.qwen3_5 import modeling_qwen3_5

        original = {name: getattr(modeling_qwen3_5, name) for name in acceleration._FUNCTIONS}
        for name, fn in original.items():
            with self.subTest(name=name):
                self.assertTrue(callable(acceleration.reference_gdn(fn)), repr(fn))

        x = torch.arange(16, dtype=torch.float32).reshape(1, 2, 8).requires_grad_()
        w = torch.ones(2, 4, requires_grad=True)
        expected = original['causal_conv1d_fn'](x, w, activation='silu')
        expected_grads = torch.autograd.grad(expected.sum(), (x, w))
        # Exercise the real pinned reference on this CPU-only runner.
        acceleration.route_gdn(modeling_qwen3_5, [{'device': 'cpu', 'backend': 'torch'}])
        try:
            actual = modeling_qwen3_5.causal_conv1d_fn(x, w, activation='silu')
            torch.testing.assert_close(actual, expected)
            for result, ref in zip(torch.autograd.grad(actual.sum(), (x, w)), expected_grads, strict=True):
                torch.testing.assert_close(result, ref)
        finally:
            acceleration.route_gdn(modeling_qwen3_5, [])
        self.assertTrue(all(getattr(modeling_qwen3_5, name) is fn for name, fn in original.items()))

    def test_kaggle_bundle_includes_runtime_module(self):
        from training.kaggle_cli import sources

        self.assertIn('training/acceleration.py', sources())


if __name__ == '__main__':
    unittest.main()
