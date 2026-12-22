"""Q4_0 proxy: reference grid, LoRA gradients and a complete tiny Qwen update."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import prepare_sft, sft
from .test_sft import tiny_model


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers')),
                     'install training/requirements-sft.txt plus PyTorch')
class QATTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('KAI_LLAMA_DIR'), 'set KAI_LLAMA_DIR for native GGML comparison')
    def test_native_q4_round_trip(self):
        """Compare 65,536 weights to the pinned build's scalar reference, not another approximation."""
        import ctypes as ct
        import torch
        from training.qat import q4_0
        lib = ct.CDLL(str((Path(os.environ['KAI_LLAMA_DIR']) / 'build/bin/libggml-base.so').resolve()))
        for op in (lib.quantize_row_q4_0_ref, lib.dequantize_row_q4_0):
            op.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64]
            op.restype = None
        # convert_hf_to_gguf writes F16 before the CPU quantizer reads it
        weights = torch.randn(2048, 32, generator=torch.Generator().manual_seed(7)).half().float()
        weights[0].zero_()
        weights[1, :2] = torch.tensor([8., -8.])
        weights[2, :2] = torch.tensor([-8., 8.])
        packed = ct.create_string_buffer(18 * (weights.numel() // 32))
        expected = torch.empty_like(weights)
        lib.quantize_row_q4_0_ref(weights.data_ptr(), packed, weights.numel())
        lib.dequantize_row_q4_0(packed, expected.data_ptr(), weights.numel())
        torch.testing.assert_close(q4_0(weights), expected, rtol=0., atol=0.)

    def test_signed_peak_ties_and_ste(self):
        import torch
        from training.qat import q4_0, StraightThrough
        w = torch.zeros(3, 32)
        w[0, :5] = torch.tensor([8., -8., 1.5, .5, -.5])
        w[1, :5] = -w[0, :5]
        y = StraightThrough.apply(w.requires_grad_())
        # First signed peak controls the direction of the asymmetric grid.
        torch.testing.assert_close(y[0, :5], torch.tensor([8., -7., 1., 0., -1.]))
        torch.testing.assert_close(y[1, :5], -y[0, :5])
        torch.testing.assert_close(y[2], torch.zeros(32))
        y.sum().backward()
        torch.testing.assert_close(w.grad, torch.ones_like(w))
        with self.assertRaisesRegex(ValueError, 'divisible'):
            q4_0(w[:, :31])
