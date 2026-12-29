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
        torch.cuda.synchronize()
        self.assertGreater(pool.peak, 0)
        self.assertLessEqual(pool.peak, pool.limit)
        self.assertEqual(pool.live, 0)
        batch = [train.Example([1], [2, 3, 4]), train.Example([1, 3], [3])]
        from training.benchmarking.h2d import H2DWitness
        witness = H2DWitness()
        model = NS(_kai_copy_stream=torch.cuda.Stream(), _kai_h2d_witness=witness)
        rows = []
        for item in activations.prefetch(model, [batch, None, [], batch], 0):
            rows.append(item)
            if item:
                # Exercise the microbatch's compute stream without imposing
                # any particular amount of overlap on a tiny input copy.
                item.inputs['input_ids'].float().square().sum()
        torch.cuda.synchronize()
        observed = witness.report(rank=0)
        self.assertEqual(observed['microbatches'], 2)
        self.assertEqual(observed['tensors'], 8)
        self.assertGreaterEqual(observed['copy_stream_ms'], observed['overlap_window_ms'])
        self.assertEqual(rows[1:3], [None, []])
        inputs, labels = train.collate(batch, 0, torch.device('cuda'))
        self.assertEqual(observed['bytes'], 2 * sum(t.numel() * t.element_size()
                                                    for t in (*inputs.values(), labels) if torch.is_tensor(t)))
        for item in (rows[0], rows[-1]):
            torch.testing.assert_close(item.inputs, inputs)
            torch.testing.assert_close(item.labels, labels)


    def test_cuda_restore_producer_consumer_order_and_alias_guard(self):
        import gc
        import weakref
        import torch
        if not torch.cuda.is_available():
            self.skipTest('requires CUDA')
        from training.activation_offload import SavedActivationOffload, Stored

        device = torch.device('cuda:0')
        producer = torch.cuda.Stream(device=device)
        consumer = torch.cuda.Stream(device=device)
        size = 128 << 10
        pool = SavedActivationOffload(size, min_bytes=1)
        with torch.cuda.stream(producer):
            source = torch.arange(size // 4, device=device, dtype=torch.float32, requires_grad=True) * 2
            expected = source.detach().clone()
            saved = pool.pack(source, set())
            self.assertIsInstance(saved, Stored)
            self.assertEqual(saved.anchor.untyped_storage().nbytes(), 0)
            self.assertEqual(source._version, 0)
            alias, weak = source.detach(), weakref.ref(source)
        del source
        gc.collect()
        self.assertIsNone(weak())

        # No device-wide synchronization before unpack; correctness depends
        # on D2H and H2D events and recording the actual consumer stream.
        with torch.cuda.stream(consumer):
            restored = saved.unpack()
            observed = restored.square()
        consumer.synchronize()
        producer.synchronize()
        torch.testing.assert_close(observed, expected.square())
        alias.add_(1)
        with self.assertRaisesRegex(RuntimeError, 'modified in place'):
            saved.unpack()
        del saved, restored
        gc.collect()
        torch.cuda.synchronize(device)
        stats = pool.report()
        self.assertLessEqual(stats['peak_bytes'], size)
        self.assertEqual(stats['live_bytes'], 0)
        self.assertEqual(stats['restored_bytes'], size)
        self.assertEqual(pool.device_report()['cuda:0']['moved_bytes'], size)

    def test_cuda_cross_node_restore_and_experimental_lookahead(self):
        import gc
        import torch
        if not torch.cuda.is_available():
            self.skipTest('requires CUDA')
        from training.activation_offload import SavedActivationOffload

        class Model(torch.nn.Module):
            def forward(self, x):
                a, b = x*2, x*3
                return a.sin().sum() + a.cos().sum() + b.sin().sum()

        device = torch.device('cuda:0')
        pool = SavedActivationOffload(2 << 20, min_bytes=1, prefetch=True)
        model = Model().to(device)
        for i in range(3):
            if i == 2:
                pool.freeze_lookahead()
            x = torch.arange(32768, device=device, dtype=torch.float32, requires_grad=True) / 1000
            x.retain_grad()
            with pool.context(model):
                loss = model(x)
            loss.backward()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(x.grad, 2*((2*x.detach()).cos()-(2*x.detach()).sin())+3*(3*x.detach()).cos())
            del loss, x
            gc.collect()
            stats = pool.report()
            self.assertLessEqual(stats['restore_cache_peak_bytes'], stats['restore_cache_limit_bytes'])
            self.assertLessEqual(stats['peak_bytes'], stats['limit_bytes'])
            self.assertEqual(stats['restore_cache_live_bytes'], 0)
            self.assertEqual(stats['live_bytes'], 0)
        self.assertGreater(stats['cross_node_reuses'], 0)
        self.assertGreater(stats['prefetch_copies'], 0)
        self.assertGreater(stats['prefetch_hits'], 0)
        # CUDA acceptance proves event ordering/lifetime/parity, not speed.
