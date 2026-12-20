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

from . import prepare_sft, sft
from .test_sft import tiny_model


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers', 'peft')),
                     'install training/requirements-sft.txt plus PyTorch')
class QATTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('LAI_LLAMA_DIR'), 'set LAI_LLAMA_DIR for native GGML comparison')
    def test_native_q4_round_trip(self):
        """Compare 65,536 weights to the pinned build's scalar reference, not another approximation."""
        import ctypes as ct
        import torch
        from .qat import q4_0
        lib = ct.CDLL(str((Path(os.environ['LAI_LLAMA_DIR']) / 'build/bin/libggml-base.so').resolve()))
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
        from .qat import q4_0, StraightThrough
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

    def test_effective_weight_not_base_only(self):
        import torch
        from peft import LoraConfig
        from peft.tuners.lora.layer import Linear
        from .qat import merged_forward, q4_0
        base = torch.nn.Linear(32, 32, bias=False)
        layer = Linear(base, 'default', LoraConfig(init_lora_weights=False), r=4, lora_alpha=2)
        x = torch.randn(3, 32)
        w = base.weight + layer.get_delta_weight('default')
        result = merged_forward(layer, x)
        torch.testing.assert_close(result, torch.nn.functional.linear(x, q4_0(w)))
        result.sum().backward()
        self.assertGreater(layer.lora_B['default'].weight.grad.abs().sum().item(), 0)

    def test_dense_sft_to_qat(self):
        import torch
        from peft import PeftModel
        from . import qwen

        self.enterContext(patch.dict(os.environ, {'HF_HUB_OFFLINE': '1'}))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        root = Path(self.enterContext(TemporaryDirectory()))
        snapshot = root / 'tiny'
        tiny_model(snapshot)
        data = root / 'sft'
        prepare_sft.main(['--output', str(data)])
        common = ['--method', 'rslora', '--model', str(snapshot), '--device', 'cpu', '--train', str(data / 'train.jsonl'),
                  '--validation', str(data / 'validation.jsonl'), '--gradient-accumulation', '1',
                  '--max-steps', '1']
        with self.assertRaisesRegex(ValueError, 'init-adapter'):
            sft.main([*common, '--stage', 'qat', '--dry-run'])
        before = sft.main([*common, '--output', str(root / 'first')])
        after = sft.main([*common, '--stage', 'qat', '--init-adapter', str(root / 'first/adapter'),
                          '--output', str(root / 'second')])
        self.assertNotEqual(before['adapter_sha256'], after['adapter_sha256'])
        sig = json.loads((root / 'second/run.json').read_text())['signature']
        self.assertGreater(sig['quantization']['frozen'], 0)
        self.assertGreater(sig['quantization']['adapted'], 0)
        self.assertEqual(sig['stage'], 'qat')
        # Saving a QAT adapter must not persist hooks or simulated base weights.
        model = PeftModel.from_pretrained(qwen.load_model(str(snapshot), dtype=torch.float32),
                                          str(root / 'second/adapter'))
        merged = model.merge_and_unload(safe_merge=True)
        self.assertFalse(hasattr(merged, '_lai_qat'))
        self.assertTrue(torch.isfinite(merged(torch.tensor([[1, 2]])).logits).all())
