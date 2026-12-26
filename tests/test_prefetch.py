"""CPU prefetch ordering, bounds, cancellation, collation, and resume regressions."""
from contextlib import nullcontext
import copy
from dataclasses import dataclass
from importlib.util import find_spec
import random
import sys
import threading
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training.prefetch import (
    PrefetchError,
    PrefetchRequest,
    Prefetcher,
    coordinate_prefetch_error,
    measure_payload,
)


def request(group, *, epoch=0, rank=0, batches=None, reserve_bytes=128):
    batches = ((group,),) if batches is None else batches
    indices = tuple(index for batch in batches if batch for index in batch)
    return PrefetchRequest(epoch, group, rank, indices, batches,
                           reserve_bytes=reserve_bytes)


def wait_until(predicate, timeout=2.0):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if predicate():
            return True
        sleep(0.002)
    return False


def prefetch_threads():
    return [thread for thread in threading.enumerate()
            if thread.name.startswith('kai-prefetch-')]


class PrefetcherTests(unittest.TestCase):
    def test_depth_zero_one_two_preserve_order_and_request_metadata(self):
        requests = tuple(request(index, epoch=index // 3, rank=index % 2)
                         for index in range(7))
        for depth in (0, 1, 2):
            with self.subTest(depth=depth):
                with Prefetcher(requests, lambda item: item.group * 10,
                                depth=depth, max_bytes=4096) as prefetcher:
                    items = list(prefetcher)
                self.assertEqual([item.value for item in items], list(range(0, 70, 10)))
                self.assertEqual([item.request for item in items], list(requests))
                self.assertEqual(prefetcher.consumed, len(requests))
                stats = prefetcher.stats()
                self.assertEqual(stats.produced, len(requests))
                self.assertEqual(stats.outstanding, 0)
                self.assertFalse(stats.thread_alive)
                self.assertEqual(stats.queued, 0)
                self.assertEqual(stats.accounted_bytes, 0)
                self.assertLessEqual(stats.max_queue_depth, depth)
                if depth == 0:
                    self.assertEqual(stats.synchronous_fetches, len(requests))
                    self.assertEqual(stats.background_fetches, 0)

    def test_depth_zero_uses_caller_thread_and_positive_depth_uses_one_worker(self):
        main_thread = threading.get_ident()
        requests = tuple(request(index) for index in range(4))
        for depth in (0, 1, 2):
            observed = []

            def fetch(item):
                observed.append(threading.get_ident())
                return item.group

            with self.subTest(depth=depth):
                with Prefetcher(requests, fetch, depth=depth, max_bytes=4096) as prefetcher:
                    list(prefetcher)
                if depth == 0:
                    self.assertEqual(observed, [main_thread] * len(requests))
                else:
                    self.assertEqual(len(set(observed)), 1)
                    self.assertNotEqual(observed[0], main_thread)

    def test_depth_and_byte_budget_include_in_flight_work(self):
        requests = tuple(request(index, reserve_bytes=128) for index in range(12))

        def slow(item):
            sleep(0.01)
            return bytearray(32)

        with Prefetcher(requests, slow, depth=2, max_bytes=512) as prefetcher:
            self.assertTrue(wait_until(lambda: prefetcher.stats().produced >= 2))
            stats = prefetcher.stats()
            self.assertLessEqual(stats.outstanding, 2)
            self.assertLessEqual(stats.accounted_bytes, 512)
            self.assertLessEqual(stats.peak_accounted_bytes, 512)
            self.assertEqual(len(list(prefetcher)), len(requests))
            stats = prefetcher.stats()
            self.assertLessEqual(stats.peak_accounted_bytes, 512)
            self.assertLessEqual(stats.max_queue_depth, 2)
            self.assertGreater(stats.peak_raw_bytes, 0)

    def test_single_oversized_payload_runs_alone_without_deadlock(self):
        requests = (request(0, reserve_bytes=128), request(1, reserve_bytes=2048))

        def fetch(item):
            sleep(0.005)
            return bytearray(16 if item.group == 0 else 1024)

        with Prefetcher(requests, fetch, depth=2, max_bytes=512) as prefetcher:
            self.assertEqual([item.value[:1] for item in prefetcher],
                             [b'\x00', b'\x00'])
            stats = prefetcher.stats()
            self.assertEqual(stats.oversized_fetches, 1)
            self.assertGreater(stats.peak_accounted_bytes, stats.max_bytes)

    def test_payload_larger_than_declared_reservation_is_not_published(self):
        for depth in (0, 1):
            with self.subTest(depth=depth):
                with self.assertRaises(PrefetchError) as caught:
                    with Prefetcher((request(0, reserve_bytes=32),),
                                    lambda _item: bytearray(128), depth=depth,
                                    max_bytes=4096) as prefetcher:
                        next(prefetcher)
                failure = caught.exception.cause
                self.assertIsInstance(failure, MemoryError)
                self.assertIn('reserve_bytes=32', str(failure))
                self.assertEqual(prefetcher.stats().queued, 0)

    def test_full_queue_close_is_repeatable_and_leaves_no_thread(self):
        requests = tuple(request(index) for index in range(32))

        def slow(item):
            sleep(0.01)
            return item.group

        for _ in range(10):
            prefetcher = Prefetcher(requests, slow, depth=2, max_bytes=4096)
            prefetcher.__enter__()
            self.assertTrue(wait_until(lambda: prefetcher.stats().max_queue_depth == 2))
            started = monotonic()
            prefetcher.close()
            self.assertLess(monotonic() - started, 1.0)
            prefetcher.close()
            self.assertFalse(prefetcher.stats().thread_alive)
        self.assertEqual(prefetch_threads(), [])

    def test_early_stop_discards_read_ahead_without_losing_resume_cursor(self):
        requests = tuple(request(index) for index in range(6))
        with Prefetcher(requests, lambda item: item.group, depth=2,
                        max_bytes=4096) as prefetcher:
            self.assertEqual([next(prefetcher).value, next(prefetcher).value], [0, 1])
            self.assertEqual(prefetcher.consumed, 2)
        self.assertFalse(prefetcher.stats().thread_alive)
        with Prefetcher(requests[2:], lambda item: item.group, depth=1,
                        max_bytes=4096) as resumed:
            self.assertEqual([item.value for item in resumed], [2, 3, 4, 5])
            self.assertEqual(resumed.consumed, 4)

    def test_context_exception_discards_read_ahead_like_a_pause(self):
        requests = tuple(request(index, epoch=index // 3) for index in range(9))
        with self.assertRaisesRegex(RuntimeError, 'pause requested'):
            with Prefetcher(requests, lambda item: item.group, depth=2,
                            max_bytes=4096) as prefetcher:
                self.assertEqual(next(prefetcher).request.epoch, 0)
                raise RuntimeError('pause requested')
        self.assertEqual(prefetcher.consumed, 1)
        self.assertFalse(prefetcher.stats().thread_alive)
        self.assertEqual(prefetcher.stats().queued, 0)
        self.assertEqual(prefetcher.stats().accounted_bytes, 0)
        self.assertEqual(prefetch_threads(), [])

    def test_cross_epoch_close_discards_only_unconsumed_future_epoch(self):
        requests = tuple(request(index, epoch=index // 3) for index in range(9))
        with Prefetcher(requests, lambda item: item.group, depth=2,
                        max_bytes=4096) as prefetcher:
            first_epoch = [next(prefetcher).value for _ in range(3)]
        self.assertEqual(first_epoch, [0, 1, 2])
        self.assertEqual(prefetcher.consumed, 3)
        resumed_requests = tuple(item for item in requests if item.epoch == 1)
        with Prefetcher(resumed_requests, lambda item: item.group, depth=1,
                        max_bytes=4096) as resumed:
            self.assertEqual([item.value for item in resumed], [3, 4, 5])
        self.assertEqual(prefetch_threads(), [])

    def test_fetch_errors_are_ordered_and_keep_source_and_cause(self):
        requests = tuple(request(index, epoch=4, rank=2) for index in range(4))
        failure = OSError('injected read failure')

        def fetch(item):
            if item.group == 2:
                raise failure
            return item.group

        with Prefetcher(requests, fetch, depth=2, max_bytes=4096) as prefetcher:
            self.assertEqual(next(prefetcher).value, 0)
            self.assertEqual(next(prefetcher).value, 1)
            with self.assertRaises(PrefetchError) as caught:
                next(prefetcher)
            self.assertIs(caught.exception.cause, failure)
            self.assertEqual(caught.exception.request, requests[2])
            self.assertEqual((caught.exception.request.epoch, caught.exception.request.rank), (4, 2))
            self.assertEqual(prefetcher.consumed, 3)
            self.assertIs(prefetcher.error, caught.exception)
        self.assertEqual(prefetcher.stats().errors, 1)

    def test_unconsumed_background_error_is_discarded_on_early_close(self):
        failure = ValueError('background failure')

        def fetch(item):
            raise failure

        with Prefetcher((request(0),), fetch, depth=1, max_bytes=4096) as prefetcher:
            self.assertTrue(wait_until(lambda: prefetcher.error is not None))
        self.assertIs(prefetcher.error.cause, failure)
        self.assertEqual(prefetcher.consumed, 0)
        self.assertEqual(prefetch_threads(), [])

    def test_repeated_create_close_does_not_leak_threads_or_change_global_rng(self):
        before = random.getstate()
        for _ in range(30):
            with Prefetcher((request(0), request(1)), lambda item: item.group,
                            depth=1, max_bytes=4096) as prefetcher:
                next(prefetcher)
        self.assertEqual(random.getstate(), before)
        self.assertEqual(prefetch_threads(), [])

    def test_none_and_empty_batch_descriptions_are_distinct_and_immutable(self):
        planned = request(0, batches=(None,))
        legacy = request(1, batches=())
        self.assertEqual(planned.batches, (None,))
        self.assertEqual(legacy.batches, ())
        with self.assertRaises((AttributeError, TypeError)):
            planned.rank = 9
        with self.assertRaisesRegex(ValueError, 'flattened'):
            PrefetchRequest(0, 0, 0, (1,), ((0,),))

    def test_payload_measurement_deduplicates_shared_raw_objects(self):
        shared = list(range(20))
        first = measure_payload(shared)
        second = measure_payload([shared, shared])
        self.assertEqual(second.raw_bytes - first.raw_bytes,
                         sys.getsizeof([shared, shared]))
        self.assertGreater(first.raw_bytes, 0)
        self.assertEqual(first.tensor_bytes, 0)

    def test_payload_measurement_supports_slotted_dataclasses(self):
        @dataclass(frozen=True, slots=True)
        class Slotted:
            values: list[int]

        measured = measure_payload(Slotted([1, 2, 3]))
        self.assertGreater(measured.raw_bytes, 0)
        self.assertEqual(measured.tensor_bytes, 0)


@unittest.skipUnless(find_spec('torch') is not None, 'install CPU PyTorch')
class TorchPrefetchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def rows(self, kind):
        from training.train import Example

        rows = []
        for index in range(9):
            if kind == 'cpt':
                prompt = [index + 1]
                target = [index + 20 + offset for offset in range(2 + index % 5)]
            else:
                prompt = [index + 1 + offset % 17 for offset in range(48 + index * 3)]
                target = [index + 80 + offset for offset in range(2 + index % 3)]
            example = Example(prompt, target)
            example.sample_id = f'sample-{index}'
            rows.append(example)
        return rows

    def plan_requests(self, rows, *, packing, world=1, rank=0, epoch=0):
        from training.token_batching import build_epoch_plan, policy_from_args

        policy = policy_from_args(SimpleNamespace(
            packing='bfd' if packing else 'off', token_budget=24,
            token_budget_scope='rank', packing_shuffle=True, seed=13,
            gradient_accumulation=1), world=world)
        plan = build_epoch_plan(rows, policy, world=world, epoch=epoch)
        requests = []
        for group in range(len(plan)):
            max_count = max(len(plan.rank_bins(group, peer)) for peer in range(world))
            real_batches = plan.rank_bins(group, rank)
            batches = real_batches + (None,) * (max_count - len(real_batches))
            indices = tuple(index for batch in real_batches for index in batch)
            reserve = sum(plan.bin_tokens(batch) for batch in real_batches) * 256 + 8192
            requests.append(PrefetchRequest(
                epoch, group, rank, indices, tuple(batches),
                fallback_indices=plan.bins[0] if len(batches) != len(real_batches) else (),
                reserve_bytes=reserve))
        return plan, tuple(requests)

    def fetch_plan(self, plan, rows):
        from training.token_batching import materialize_group

        def fetch(item):
            return materialize_group(plan, rows, item.group, item.rank)

        return fetch

    def expand(self, item, materialized):
        result = iter(materialized)
        return [next(result) if batch else None if batch is None else []
                for batch in item.request.batches]

    def prepare(self, examples, *, packing):
        import torch
        from training import train
        from training.variable import packed_collate

        device = torch.device('cpu')
        result = []
        for batch in examples:
            if batch is None or batch == []:
                result.append(batch)
            elif packing:
                result.append(packed_collate(batch, 0, device))
            else:
                result.append(train.collate(batch, 0, device))
        return result

    def assert_tree_equal(self, first, second):
        import torch

        self.assertIs(type(first), type(second))
        if isinstance(first, torch.Tensor):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        elif isinstance(first, dict):
            self.assertEqual(first.keys(), second.keys())
            for key in first:
                self.assert_tree_equal(first[key], second[key])
        elif isinstance(first, (list, tuple)):
            self.assertEqual(len(first), len(second))
            for left, right in zip(first, second, strict=True):
                self.assert_tree_equal(left, right)
        else:
            self.assertEqual(first, second)

    def sample_ids(self, examples):
        from training.variable import VariableLengthBatch

        result = []
        for batch in examples:
            if isinstance(batch, VariableLengthBatch):
                result.extend(batch.sample_ids)
            elif batch:
                result.extend(example.sample_id for example in batch)
        return tuple(result)

    def test_depth_zero_one_two_match_cpt_sft_padded_and_packed_tensors(self):
        for kind in ('cpt', 'sft'):
            rows = self.rows(kind)
            for packing in (False, True):
                reference = None
                for depth in (0, 1, 2):
                    with self.subTest(kind=kind, packing=packing, depth=depth):
                        plan, requests = self.plan_requests(rows, packing=packing)
                        observed = []
                        with Prefetcher(requests, self.fetch_plan(plan, rows),
                                        depth=depth, max_bytes=8 << 20) as prefetcher:
                            for item in prefetcher:
                                examples = self.expand(item, item.value)
                                observed.append((self.sample_ids(examples),
                                                 self.prepare(examples, packing=packing)))
                        if reference is None:
                            reference = observed
                        else:
                            self.assert_tree_equal(reference, observed)
                        self.assertGreater(len(observed), 1)  # includes a short/partial tail
                flattened_ids = [sample_id for ids, _prepared in reference for sample_id in ids]
                self.assertEqual(len(flattened_ids), len(rows))
                self.assertEqual(len(set(flattened_ids)), len(rows))

    def test_token_planned_none_tail_and_legacy_empty_tail_keep_zero_weight(self):
        import torch
        from training import distributed, train, token_batching

        rows = self.rows('cpt')[:1]
        plan, requests = self.plan_requests(rows, packing=False, world=2, rank=1)
        self.assertEqual(requests[0].batches, (None,))
        with Prefetcher(requests, self.fetch_plan(plan, rows), depth=1,
                        max_bytes=1 << 20) as prefetcher:
            item = next(prefetcher)
        examples = self.expand(item, item.value)
        self.assertEqual(examples, [None])
        fallback = token_batching.fallback_batch(plan, rows)

        variable = torch.tensor(1., requires_grad=True)
        calls = []
        wrapper = SimpleNamespace(no_sync=nullcontext)
        scaler = SimpleNamespace(scale=lambda loss: loss)
        group = SimpleNamespace(size=2)

        def fake_loss(_model, batch, *_args, **_kwargs):
            calls.append(batch)
            return variable * 9

        with (patch.object(train, 'loss_sum', side_effect=fake_loss),
              patch('torch.distributed.all_reduce')):
            distributed.backward(wrapper, examples, fallback, group, 5, scaler,
                                 0, torch.device('cpu'))
        self.assertEqual(calls, [fallback])
        torch.testing.assert_close(variable.grad, torch.tensor(0.))

        legacy = PrefetchRequest(0, 0, 0, (0,), ((0,), ()), reserve_bytes=1024)
        materialized = [[rows[0]]]
        legacy_examples = self.expand(SimpleNamespace(request=legacy), materialized)
        self.assertEqual(legacy_examples, [[rows[0]], []])
        variable.grad = None
        calls.clear()
        with (patch.object(train, 'loss_sum', side_effect=fake_loss),
              patch('torch.distributed.all_reduce')):
            distributed.backward(wrapper, legacy_examples, rows[0], group, 5, scaler,
                                 0, torch.device('cpu'))
        self.assertEqual(calls, [[rows[0]], [rows[0]]])
        torch.testing.assert_close(variable.grad, torch.tensor(9. * 2 / 5))

    def test_multi_rank_requests_read_only_their_own_real_samples(self):
        rows = self.rows('cpt')[:1]
        all_real_indices = []
        empty_requests = 0
        for rank in (0, 1):
            plan, requests = self.plan_requests(rows, packing=False, world=2, rank=rank)
            logged = []

            class RecordingRows:
                def __getitem__(self, index):
                    logged.append(index)
                    return rows[index]

            observed = []
            with Prefetcher(requests, self.fetch_plan(plan, RecordingRows()),
                            depth=2, max_bytes=8 << 20) as prefetcher:
                for item in prefetcher:
                    observed.extend(item.request.indices)
                    empty_requests += int(not item.request.indices)
            # fallback_indices is metadata only; an empty rank must not read it
            # unless the main thread explicitly materializes the fallback.
            self.assertEqual(logged, observed)
            all_real_indices.extend(observed)
        self.assertEqual(sorted(all_real_indices), list(range(len(rows))))
        self.assertEqual(len(set(all_real_indices)), len(rows))
        self.assertGreater(empty_requests, 0)

    def test_tensor_measurement_and_non_cpu_rejection(self):
        import torch

        before = torch.get_rng_state()
        with Prefetcher((request(0), request(1)), lambda item: item.group,
                        depth=2, max_bytes=4096) as prefetcher:
            list(prefetcher)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

        tensor = torch.zeros(100, dtype=torch.float32)
        measured = measure_payload([tensor, tensor])
        self.assertEqual(measured.tensor_bytes, tensor.untyped_storage().nbytes())
        self.assertGreater(measured.raw_bytes, 0)
        self.assertEqual(measured.pinned_bytes, 0)
        with self.assertRaises(PrefetchError) as caught:
            with Prefetcher((request(0),), lambda _item: torch.empty(2, device='meta'),
                            depth=0, max_bytes=4096) as prefetcher:
                next(prefetcher)
        self.assertIn('non-CPU tensors', str(caught.exception))

        @dataclass(frozen=True, slots=True)
        class SlottedTensor:
            value: object

        with self.assertRaises(PrefetchError) as caught:
            with Prefetcher((request(0),),
                            lambda _item: SlottedTensor(torch.empty(2, device='meta')),
                            depth=1, max_bytes=4096) as prefetcher:
                next(prefetcher)
        self.assertIn('non-CPU tensors', str(caught.exception))

    def test_loss_gradients_weights_and_bad_batch_resume_match_across_depth(self):
        import torch
        import torch.nn.functional as F
        from training import train

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(128, 24)
                self.projection = torch.nn.Linear(24, 128)

            def forward(self, input_ids, logits_to_keep, **_kwargs):
                hidden = self.embedding(input_ids)
                if logits_to_keep.ndim == 1:
                    selected = hidden.reshape(-1, hidden.shape[-1])[logits_to_keep]
                else:
                    index = logits_to_keep.unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
                    selected = torch.gather(hidden, 1, index).reshape(-1, hidden.shape[-1])
                return self.projection(selected)

        rows = self.rows('sft')[:6]
        order = list(range(len(rows)))
        random.Random(29).shuffle(order)
        requests = tuple(
            PrefetchRequest(0, group, 0, tuple(order[group * 2:group * 2 + 2]),
                            (tuple(order[group * 2:group * 2 + 2]),), reserve_bytes=1 << 20)
            for group in range(3))

        def fetch(item):
            return [[rows[index] for index in batch] for batch in item.batches]

        def run(depth, *, restart):
            torch.manual_seed(123)
            model = TinyModel()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
            cursor = 0
            restarted = False
            losses, gradients, weights, seen = [], [], [], []

            def new_optimizer():
                return torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

            while cursor < len(requests):
                prefetcher = Prefetcher(requests[cursor:], fetch, depth=depth,
                                        max_bytes=8 << 20)
                saved = None
                try:
                    for item in prefetcher:
                        seen.extend(item.request.indices)
                        if item.request.group == 1:
                            cursor += 1
                            if restart and not restarted and cursor == 2:
                                saved = (copy.deepcopy(model.state_dict()),
                                         copy.deepcopy(optimizer.state_dict()))
                            prefetcher.close()
                            break
                        examples = item.value
                        count = train.token_count(examples)
                        optimizer.zero_grad(set_to_none=True)
                        total = None
                        for batch in examples:
                            inputs, labels = train.collate(batch, 0, torch.device('cpu'))
                            logits = model(**inputs)
                            value = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                                    labels.flatten(), reduction='sum')
                            total = value if total is None else total + value
                        loss = total / count
                        loss.backward()
                        gradients.append([parameter.grad.detach().clone()
                                          for parameter in model.parameters()])
                        optimizer.step()
                        losses.append(loss.item())
                        weights.append([parameter.detach().clone()
                                        for parameter in model.parameters()])
                        cursor += 1
                finally:
                    prefetcher.close()
                if saved is not None:
                    model = TinyModel()
                    optimizer = new_optimizer()
                    model.load_state_dict(saved[0])
                    optimizer.load_state_dict(saved[1])
                    restarted = True
            self.assertFalse(prefetcher.stats().thread_alive)
            return losses, gradients, weights, seen

        reference = run(0, restart=False)
        self.assertEqual(reference[3], list(order))
        for depth in (0, 1, 2):
            with self.subTest(depth=depth):
                observed = run(depth, restart=True)
                self.assertEqual(observed[3], reference[3])
                self.assertEqual(observed[0], reference[0])
                for left, right in zip(observed[1], reference[1], strict=True):
                    for a, b in zip(left, right, strict=True):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                for left, right in zip(observed[2], reference[2], strict=True):
                    for a, b in zip(left, right, strict=True):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_cross_rank_exit_hook_runs_only_on_main_thread(self):
        error = OSError('rank-local read error')

        class Healthy:
            def all_finite(self, finite, _device):
                return finite

        class PeerFailure:
            def all_finite(self, finite, _device):
                return False

        coordinate_prefetch_error(None, group=Healthy(), device='cpu')
        with self.assertRaises(OSError) as caught:
            coordinate_prefetch_error(error, group=Healthy(), device='cpu')
        self.assertIs(caught.exception, error)
        with self.assertRaisesRegex(RuntimeError, 'another rank'):
            coordinate_prefetch_error(None, group=PeerFailure(), device='cpu')


if __name__ == '__main__':
    unittest.main()
