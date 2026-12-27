"""Pinned-memory activation offload and asynchronous H2D copies."""
from types import SimpleNamespace as NS
import unittest

from training import activations


class TransferTests(unittest.TestCase):
    def test_cuda_offload_and_input_stream(self):
        import torch
        from torch.utils.checkpoint import checkpoint
        from training import train
        if not torch.cuda.is_available():
            self.skipTest('requires CUDA')
        pool = activations.Offload(4096)
        call = pool.wrap(checkpoint)
        x = torch.randn(1024, device='cuda', requires_grad=True)
        y = call(torch.sin, x, use_reentrant=False)
        z = call(torch.cos, x, use_reentrant=False)
        self.assertEqual((pool.peak, pool.live), (4096, 4096))
        (y + z).sum().backward()
        torch.testing.assert_close(x.grad, x.cos() - x.sin())
        self.assertEqual(pool.live, 0)
        batch = [train.Example([1], [2, 3, 4]), train.Example([1, 3], [3])]
        model = NS(_kai_copy_stream=torch.cuda.Stream())
        rows = list(activations.prefetch(model, [batch, None, [], batch], 0))
        self.assertEqual(rows[1:3], [None, []])
        inputs, labels = train.collate(batch, 0, torch.device('cuda'))
        for item in (rows[0], rows[-1]):
            torch.testing.assert_close(item.inputs, inputs)
            torch.testing.assert_close(item.labels, labels)
