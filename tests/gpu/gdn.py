"""Native packed delta rule, convolution, autocast and checkpoint replay."""
import unittest
from unittest.mock import patch

import torch

from kai_model import varlen, varlen_gdn
from ..fixtures.gdn import _metrics, _module, _ranges


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA device is not available')
class PackedGDNTests(unittest.TestCase):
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
        for dtype in self.dtypes():
            module.to(dtype=dtype)
            report = varlen_gdn.probe(module, self.device, dtype, training=True)
            if report['available']:
                result.append((dtype, report))
        if not result:
            self.skipTest('neither FLA packed GDN nor causal-conv1d packed backward is available')
        return result

    @staticmethod
    def dtypes():
        yield torch.float32
        yield torch.float16
        if torch.cuda.is_bf16_supported(including_emulation=False):
            yield torch.bfloat16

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
            for dtype in self.dtypes():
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
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            self.skipTest('BF16 autocast needs native BF16')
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
