"""Native packed FlashAttention call counts and backward parity."""
import unittest
from unittest.mock import patch

from ..fixtures.attention import AttentionFixture, _qkv


class NativeAttentionTests(AttentionFixture, unittest.TestCase):
    pad = 0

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
