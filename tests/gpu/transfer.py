"""Pinned-memory activation offload and asynchronous H2D copies."""
from types import SimpleNamespace as NS
import unittest

from training import activations


class TransferTests(unittest.TestCase):
    def test_cuda_offload_and_input_stream(self):
        import torch
        from training import train
        if not torch.cuda.is_available():
            self.skipTest('requires CUDA')
        from copy import deepcopy
        from training.activation_offload import attach

        class Network(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.first = torch.nn.Linear(128, 256)
                self.block = torch.nn.Sequential(torch.nn.Linear(256, 512), torch.nn.GELU(),
                                                 torch.nn.Linear(512, 128))
            def forward(self, x):
                return self.block(self.first(x)).square().mean()

        base = Network().cuda()
        model = deepcopy(base)
        x = torch.randn(128, 128, device='cuda')
        pool = attach(model, 1024 << 10)
        expected = base(x)
        observed = model(x)
        torch.testing.assert_close(observed, expected)
        expected.backward()
        observed.backward()
        for a, b in zip(base.parameters(), model.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad)
        self.assertGreater(pool.peak, 0)
        self.assertLessEqual(pool.peak, pool.limit)
        self.assertEqual(pool.live, 0)
        batch = [train.Example([1], [2, 3, 4]), train.Example([1, 3], [3])]
        model = NS(_kai_copy_stream=torch.cuda.Stream())
        rows = list(activations.prefetch(model, [batch, None, [], batch], 0))
        self.assertEqual(rows[1:3], [None, []])
        inputs, labels = train.collate(batch, 0, torch.device('cuda'))
        for item in (rows[0], rows[-1]):
            torch.testing.assert_close(item.inputs, inputs)
            torch.testing.assert_close(item.labels, labels)
