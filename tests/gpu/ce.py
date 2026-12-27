"""CUDA projection parity and peak memory on a tied vocabulary."""
from importlib.util import find_spec
import unittest

from ..fixtures.projection import CHUNKED, STANDARD, ProjectionParity


class CudaProjectionTests(ProjectionParity, unittest.TestCase):
    def test_cuda_parity_and_peak(self):
        import torch
        from kai_model.projection import linear_ce
        if not torch.cuda.is_available():
            self.skipTest('requires CUDA')
        dtypes = [None, torch.float16]
        if torch.cuda.is_bf16_supported(including_emulation=False):
            dtypes.append(torch.bfloat16)
        for dtype in dtypes:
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
        if torch.cuda.is_bf16_supported(including_emulation=False):
            self.compare('cuda', torch.bfloat16, dict(backend='fused'))
