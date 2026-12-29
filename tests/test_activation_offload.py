"""CPU parity and selection tests for independent saved-activation offload."""
from copy import deepcopy
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace as NS
import argparse
import gc
import json
import unittest
from unittest.mock import patch
from weakref import ref

from training import activations
from training.activation_offload import Resident, SavedActivationOffload, Stored, Versions, attach, storage_key
from training.plan_memory import GIB, Shape, stage_estimator


class CPUCopy:
    """Exercise real saved-tensor hooks without pretending to transfer CUDA."""
    def __init__(self, fail=False):
        self.fail = fail

    def eligible(self, tensor):
        return tensor.device.type == 'cpu'

    def save(self, tensor):
        return None if self.fail else (tensor.detach().clone(), None)

    def restore(self, host, device, ready):
        return host.to(device).clone(), None

    def consume(self, value, done):
        pass

    @staticmethod
    def complete(event):
        return event.done


class PendingCopy(CPUCopy):
    def __init__(self):
        super().__init__()
        self.events = []

    def event(self):
        value = NS(done=False)
        self.events.append(value)
        return value

    def save(self, tensor):
        return tensor.detach().clone(), self.event()

    def restore(self, host, device, ready):
        return host.to(device).clone(), self.event()


class SavedHooks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError as error:
            raise unittest.SkipTest(str(error))
        cls.torch = torch

    def model(self, recompute):
        torch = self.torch
        from torch.utils.checkpoint import checkpoint

        class Network(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.first = torch.nn.Linear(16, 32)
                self.block = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.GELU(), torch.nn.Linear(64, 32))
                self.last = torch.nn.Linear(32, 4)

            def forward(self, x):
                x = self.first(x)
                x = checkpoint(self.block, x, use_reentrant=False) if recompute else self.block(x)
                return self.last(x).square().mean()

        return Network()

    def measure(self, recompute, *, limit=1 << 20, fail=False):
        torch = self.torch
        torch.manual_seed(31)
        reference = self.model(recompute)
        test = deepcopy(reference)
        x = torch.randn(5, 16)
        old = reference(x)
        old.backward()
        pool = attach(test, limit)
        pool.min_bytes = 1
        pool.transport = CPUCopy(fail=fail)
        new = test(x)
        torch.testing.assert_close(new, old, rtol=0, atol=0)
        new.backward()
        for a, b in zip(reference.parameters(), test.parameters(), strict=True):
            torch.testing.assert_close(b.grad, a.grad, rtol=0, atol=0)
        stats = pool.report()
        self.assertLessEqual(stats['peak_bytes'], limit)
        self.assertEqual(stats['live_bytes'], 0)
        self.assertGreater(stats['excluded_parameter_saves'], 0)
        return stats

    def test_no_recompute_moves_more_saved_activations_than_full_checkpoint(self):
        full = self.measure(True)
        eager = self.measure(False)
        self.assertGreater(full['moved_bytes'], 0)
        self.assertGreater(eager['moved_bytes'], full['moved_bytes'])
        self.assertGreater(eager['restored_bytes'], 0)

    def test_budget_and_allocation_fallback_retain_gradients(self):
        small = self.measure(False, limit=64)
        failed = self.measure(False, fail=True)
        self.assertGreater(small['budget_fallback_bytes'], 0)
        self.assertGreater(failed['allocation_fallback_bytes'], 0)
        self.assertEqual(failed['moved_bytes'], 0)

    def test_excludes_parameter_views_and_deduplicates_exact_source(self):
        torch = self.torch
        weight = torch.nn.Parameter(torch.randn(4, 4))
        pool = SavedActivationOffload(4096, min_bytes=1, transport=CPUCopy())
        protected = {storage_key(weight)}
        for value in (weight, weight.T, weight.clone()):
            self.assertIsInstance(pool.pack(value, protected), Resident)
        root = torch.randn(4, 4, requires_grad=True) * 2
        self.assertIsInstance(pool.pack(root[:, :2], protected), Resident)
        first, second = pool.pack(root, protected), pool.pack(root, protected)
        self.assertIs(first, second)
        self.assertEqual(pool.moves, 1)
        self.assertEqual(pool.reused, 1)
        self.assertEqual(pool.live, 64)
        torch.testing.assert_close(first.unpack(), root)
        del first, second
        gc.collect()
        self.assertEqual(pool.live, 0)
        self.assertGreater(pool.excluded_shared, 0)

    def test_alias_mutation_detected_even_when_source_wrapper_is_destroyed(self):
        torch = self.torch
        for offload in (False, True):
            pool = SavedActivationOffload(4096, min_bytes=1, transport=CPUCopy())
            x = torch.arange(4., requires_grad=True)
            context = (torch.autograd.graph.saved_tensors_hooks(
                       lambda tensor: pool.pack(tensor, set()), lambda saved: saved.unpack())
                       if offload else nullcontext())
            with context:
                activation = x * 2
                alias, weak = activation.detach(), ref(activation)
                loss = (activation * activation).sum()
            del activation
            gc.collect()
            # Standard autograd need not destroy its original Python wrapper.
            if offload:
                self.assertIsNone(weak())
                self.assertEqual(pool.moves, 1)
            alias.add_(1)
            with self.assertRaisesRegex(RuntimeError, 'modified in[- ]?place|modified by an inplace'):
                loss.backward()

    def test_anchor_keeps_counter_but_not_original_storage_or_metadata(self):
        torch = self.torch
        x = torch.arange(4., requires_grad=True)
        a = x * 2
        original_version = a._version
        original = (storage_key(a), a.shape, a.stride(), a.storage_offset(), a.dtype, a.device)
        # Standard SavedVariable constructed before offload must see no
        # spurious version bump or modified metadata from packing.
        old = (a * a).sum()
        pool = SavedActivationOffload(4096, min_bytes=1, transport=CPUCopy())
        entry = pool.pack(a, set())
        self.assertIsInstance(entry, Stored)
        self.assertEqual(a._version, original_version)
        self.assertEqual((storage_key(a), a.shape, a.stride(), a.storage_offset(), a.dtype, a.device), original)
        self.assertEqual(entry.anchor.untyped_storage().nbytes(), 0)
        old.backward()
        torch.testing.assert_close(x.grad, 8 * x.detach())

        # A weak StorageImpl reference, not merely a weak Python Tensor:
        # proves the anchor/host object do not keep the activation storage.
        a = torch.arange(4., requires_grad=True) * 2
        entry = pool.pack(a, set())
        weak_storage = a.untyped_storage()._weak_ref()
        try:
            self.assertFalse(torch.UntypedStorage._expired(weak_storage))
            del a
            gc.collect()
            self.assertTrue(torch.UntypedStorage._expired(weak_storage))
            self.assertEqual(entry.anchor.untyped_storage().nbytes(), 0)
        finally:
            torch.UntypedStorage._free_weak_ref(weak_storage)

    def test_restored_alias_also_shares_version_after_restored_wrapper_dies(self):
        torch = self.torch
        pool = SavedActivationOffload(4096, min_bytes=1, transport=CPUCopy())
        a = torch.arange(4., requires_grad=True) * 2
        saved = pool.pack(a, set())
        restored = saved.unpack()
        alias, weak = restored.detach(), ref(restored)
        del restored
        gc.collect()
        self.assertIsNone(weak())
        # A distinct restore must still share the original counter.
        saved.unpack()
        alias.add_(2)
        self.assertEqual(a._version, 1)
        with self.assertRaisesRegex(RuntimeError, 'modified in place'):
            saved.unpack()

    def test_actual_custom_backward_mutation_of_restored_saved_tensor_is_detected(self):
        torch = self.torch
        class Repeat(torch.autograd.Function):
            @staticmethod
            def forward(ctx, a):
                ctx.save_for_backward(a)
                return a.clone()
            @staticmethod
            def backward(ctx, grad):
                ctx.saved_tensors[0].detach().add_(1)
                ctx.saved_tensors  # subsequent access must detect mutation
                return grad
        pool = SavedActivationOffload(4096, min_bytes=1, transport=CPUCopy())
        with torch.autograd.graph.saved_tensors_hooks(
                lambda value: pool.pack(value, set()), lambda saved: saved.unpack()):
            a = torch.arange(4., requires_grad=True) * 2
            loss = Repeat.apply(a).sum()
        with self.assertRaisesRegex(RuntimeError, 'modified in place'):
            loss.backward()
        self.assertEqual(a._version, 1)

    def test_same_node_cache_falls_back_safely_when_unavailable_or_too_large(self):
        torch = self.torch
        for disabled in (False, True):
            pool = SavedActivationOffload(4096, min_bytes=1, transport=CPUCopy())
            if disabled:
                pool._node_api = False
            else:
                pool.cache_limit = 8
            x = torch.arange(4., requires_grad=True)
            with torch.autograd.graph.saved_tensors_hooks(
                    lambda value: pool.pack(value, set()), lambda saved: saved.unpack()):
                a = x * 2
                loss = (a * a).sum()
            loss.backward()
            torch.testing.assert_close(x.grad, 8 * x.detach())
            stats = pool.report()
            self.assertEqual(stats['restore_copies'], 2)
            self.assertEqual(stats['restore_cache_peak_bytes'], 0)

    def test_version_probe_failure_is_visible_resident_fallback(self):
        torch = self.torch
        pool = SavedActivationOffload(4096, min_bytes=1, transport=CPUCopy())
        with patch.object(Versions, '_probe', return_value=False):
            a = torch.arange(4., requires_grad=True) * 2
            self.assertIsInstance(pool.pack(a, set()), Resident)
        stats = pool.report()
        self.assertEqual(stats['moved_bytes'], 0)
        self.assertEqual(stats['excluded_version_bytes'], 16)
        self.assertEqual(stats['excluded_other_bytes'], 16)

    def test_real_backward_reuses_restore_within_node_and_retained_graph(self):
        torch = self.torch
        pool = SavedActivationOffload(4096, min_bytes=1, transport=CPUCopy())
        x = torch.arange(4., requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(
                lambda value: pool.pack(value, set()), lambda saved: saved.unpack()):
            a = x * 2
            loss = (a * a).sum()
        del a
        loss.backward(retain_graph=True)
        self.assertIsNone(pool._cache_entry)
        first = pool.report()
        self.assertEqual(first['restore_copies'], 1)
        self.assertEqual(first['reused_restores'], 1)
        self.assertEqual(first['avoided_restore_bytes'], 16)
        self.assertEqual(first['restore_cache_peak_bytes'], 16)
        self.assertEqual(first['restore_cache_live_bytes'], 0)
        self.assertLessEqual(first['restore_cache_peak_bytes'], first['restore_cache_limit_bytes'])
        torch.testing.assert_close(x.grad, 8 * x.detach())
        loss.backward()
        del loss
        gc.collect()
        second = pool.report()
        self.assertEqual(second['restore_copies'], 2)
        self.assertEqual(second['reused_restores'], 2)
        self.assertEqual(second['live_bytes'], 0)
        torch.testing.assert_close(x.grad, 16 * x.detach())

    def test_backward_exception_scope_does_not_retain_graph_and_is_cleared(self):
        torch = self.torch
        pool = SavedActivationOffload(4096, min_bytes=1, transport=CPUCopy())
        class Fails(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x, x)
                return x.clone()
            @staticmethod
            def backward(ctx, grad):
                a, b = ctx.saved_tensors
                raise RuntimeError('fixture backward error')
        with torch.autograd.graph.saved_tensors_hooks(
                lambda value: pool.pack(value, set()), lambda saved: saved.unpack()):
            x = torch.arange(4., requires_grad=True)
            a = x * 2
            y = Fails.apply(a)
        del a
        with self.assertRaisesRegex(RuntimeError, 'fixture backward error'):
            y.sum().backward()
        # On a failed node the public post-hook need not run. report/context
        # explicitly clears the bounded cache, never retaining a Node wrapper.
        if pool._cache_entry is not None:
            self.assertIsInstance(pool._cache_entry[0], tuple)
        self.assertEqual(pool.report()['restore_cache_live_bytes'], 0)
        self.assertIsNone(pool._cache_entry)
        del y
        gc.collect()
        self.assertEqual(pool.report()['live_bytes'], 0)

    def test_pending_pinned_payload_remains_charged_until_last_copy(self):
        torch = self.torch
        copy = PendingCopy()
        pool = SavedActivationOffload(16, min_bytes=1, transport=copy)
        a = torch.arange(4., requires_grad=True) * 2
        saved = pool.pack(a, set())
        self.assertIsInstance(saved, Stored)
        saved.unpack()
        del saved, a
        gc.collect()
        copy.events[0].done = True  # D2H done, H2D still pending
        self.assertEqual(pool.live, 16)
        a = torch.arange(4., requires_grad=True) * 3
        self.assertIsInstance(pool.pack(a, set()), Resident)
        self.assertEqual(pool.report()['inflight_fallback_bytes'], 16)
        copy.events[1].done = True
        self.assertEqual(pool.live, 0)
        saved = pool.pack(a, set())
        self.assertIsInstance(saved, Stored)
        stats = pool.report()
        self.assertEqual(stats['peak_bytes'], 16)
        self.assertEqual(stats['pending_peak_bytes'], 16)
        self.assertEqual(stats['budget_fallback_bytes'], 16)
        self.assertEqual(pool.device_report()['cpu']['moved_bytes'], 32)
        copy.events[-1].done = True
        del saved
        gc.collect()
        self.assertEqual(pool.live, 0)

    def test_marked_custom_activation_and_nonparameter_clone(self):
        torch = self.torch
        class Sin(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, marked):
                a = x.cos()
                if marked:
                    a._kai_offload_owned_activation = True
                ctx.save_for_backward(a)
                return x.sin()
            @staticmethod
            def backward(ctx, grad):
                return grad * ctx.saved_tensors[0], None
        for marked in (False, True):
            x = torch.randn(64, requires_grad=True)
            pool = SavedActivationOffload(4096, min_bytes=1, transport=CPUCopy())
            with torch.autograd.graph.saved_tensors_hooks(
                    lambda value: pool.pack(value, set()), lambda saved: saved.unpack()):
                y = Sin.apply(x, marked).sum()
            y.backward()
            torch.testing.assert_close(x.grad, x.detach().cos())
            stats = pool.report()
            self.assertEqual(stats['marked_activation_saves'], int(marked))
            self.assertEqual(stats['moved_bytes'], 256 if marked else 0)
            self.assertEqual(stats['excluded_leaf_bytes'], 0 if marked else 256)
        self.assertIsInstance(pool.pack(x.clone(), set()), Stored)

    def test_version_check_for_offloaded_and_resident_tensors(self):
        torch = self.torch
        pool = SavedActivationOffload(4096, min_bytes=1, transport=CPUCopy())
        root = torch.randn(4, 4, requires_grad=True) * 2
        saved = pool.pack(root, set())
        resident = Resident(root)
        with torch.no_grad():
            root.add_(1)
        for entry in (saved, resident):
            with self.assertRaisesRegex(RuntimeError, 'modified in place'):
                entry.unpack()


    def test_real_verify_worker_cpu_mock_transport_and_report(self):
        try:
            from transformers import Qwen3_5ForCausalLM
        except ImportError as error:
            self.skipTest(str(error))
        from tests.fixtures.qwen import ddp_trial_payload
        from training import activation_offload, plan_benchmark
        from training.experiment_report import render

        # Run the actual tiny Qwen synthetic CPT worker and optimizer, using
        # a CPU-copy substitute only for the CUDA transport. No CUDA claim.
        base = dict(ddp_trial_payload(), mode='single', device='cpu', samples=2, warmup_steps=1,
                    microbatches=1, verify=True, gdn_kernels='off',
                    linear_ce=dict(backend='chunked', chunk_size=16))
        control, candidate, inactive, warmup_only = [], [], [], []
        real_attach = attach
        for arm, target, fail in (('off', control, False), ('off+offload', candidate, False),
                                  ('off+offload', inactive, True), ('off+offload', warmup_only, False)):
            transports = []
            def attached(model, limit):
                pool = real_attach(model, limit)
                pool.transport = CPUCopy(fail=fail)
                transports.append(pool.transport)
                pool.min_bytes = 1
                return pool

            def phase(label, **_):
                if target is warmup_only and label == 'Measuring':
                    transports[0].fail = True

            output = StringIO()
            with patch.object(activation_offload, 'attach', side_effect=attached), redirect_stdout(output):
                plan_benchmark.train_trial(dict(base, activation_checkpointing=arm), phase=phase)
            row = json.loads(next(line[len(plan_benchmark.MARKER):] for line in output.getvalue().splitlines()
                                  if line.startswith(plan_benchmark.MARKER)))
            target.append(row)

        control, candidate, inactive, warmup_only = control[0], candidate[0], inactive[0], warmup_only[0]
        self.assertEqual(control['first_loss'], candidate['first_loss'])
        self.assertEqual(control['first_grad_norm'], candidate['first_grad_norm'])
        self.assertEqual(control['gradients'], candidate['gradients'])
        self.assertTrue(candidate['activation_offload_exercised'])
        self.assertGreater(candidate['activation_offload']['moved_bytes'], 0)
        self.assertEqual(candidate['activation_offload_by_device'][0]['device'], 'cpu')
        self.assertGreater(candidate['activation_offload_timed']['moved_bytes'], 0)
        self.assertLess(candidate['activation_offload_timed']['moved_bytes'], candidate['activation_offload']['moved_bytes'])
        self.assertEqual(candidate['activation_offload_timed']['moved_bytes'],
                         candidate['activation_offload_by_device'][0]['timed']['moved_bytes'])
        self.assertEqual(inactive['status'], 'failed')
        self.assertFalse(inactive['activation_offload_exercised'])
        self.assertGreater(inactive['activation_offload']['allocation_fallback_bytes'], 0)
        self.assertGreater(warmup_only['offloaded_bytes'], 0)
        self.assertEqual(warmup_only['activation_offload_timed']['moved_bytes'], 0)
        self.assertFalse(warmup_only['activation_offload_exercised'])
        self.assertEqual(warmup_only['status'], 'failed')
        report = render('verify', [], dict(focus='checkpoint', ok=False, runs=[
            dict(candidate, name='offload', status='passed', activation_checkpointing='off+offload'),
            dict(inactive, name='inactive', activation_checkpointing='off+offload')]))
        for label in ('restore copies', 'Excluded saved bytes', 'Rank 0 cpu', 'host allocation fallback',
                      'did not move a saved activation', 'Timed updates only'):
            self.assertIn(label, report)


class PolicyTests(unittest.TestCase):
    def test_independent_cli_and_legacy_mapping(self):
        p = argparse.ArgumentParser()
        activations.add_options(p)
        for words, expected in [
            (['--activation-checkpointing', 'off', '--activation-offload', 'on'], ('off', True)),
            (['--activation-checkpointing', 'offload'], ('full', True)),
            (['--activation-checkpointing', 'alternate'], ('alternate', False)),
        ]:
            args = p.parse_args(words)
            self.assertEqual(activations.split_policy(args.activation_checkpointing, args.activation_offload), expected)
            activations.check(p, args)
        args = p.parse_args(['--activation-checkpointing', 'offload', '--activation-offload', 'off'])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            activations.check(p, args)

    def test_verify_ablation_preserves_recompute_policy(self):
        from time import perf_counter
        from training.verification.options import parse
        from training.verification.recipe import recipes

        _, args = parse(['cpt', '--focus', 'combo', '--parallelism', 'single', '--activation-checkpointing',
                         'off', '--activation-offload', 'on', '--ablate', 'activation-offload'],
                        started=perf_counter(), description='fixture')
        recipe, controls = recipes(args, [0], {'model_type': 'qwen3_5_text'}, 'off')
        self.assertEqual(recipe['checkpointing'], 'off+offload')
        self.assertEqual(controls['activation-offload']['checkpointing'], 'off')
        self.assertEqual({k for k in recipe if recipe[k] != controls['activation-offload'][k]}, {'checkpointing'})

    def test_memory_estimate_bounds_credit_and_keeps_optimizer_floor(self):
        shape = Shape(hidden=1024, intermediate=3584, vocab=248320, attention_heads=8,
                      attention_head_dim=256, delta_heads=16, delta_key_dim=128, delta_value_dim=128,
                      head_elements=248320*1024, shared_elements=248320*1024,
                      layer_elements=(10000000,)*4, layer_types=('linear_attention',)*3+('full_attention',),
                      checkpoint_groups=tuple((i,) for i in range(4)), kv_heads=2)
        def peak(policy, cap):
            stage = stage_estimator(shape, mode='single', batch_size=1, max_length=1024,
                                    mixed_precision='off', activation_checkpointing=policy,
                                    activation_offload_mib=cap, linear_ce={'backend':'chunked','chunk_size':128})
            return stage(0, 0, 4, (4*GIB, 1*GIB))
        full, full_offload = peak('full', 1024), peak('offload', 1024)
        eager, eager_offload = peak('off', 1024), peak('off+offload', 1024)
        self.assertEqual(eager.floor, eager_offload.floor)
        self.assertGreater(eager.backward-eager_offload.backward, full.backward-full_offload.backward)
        self.assertLessEqual(eager.backward-eager_offload.backward, GIB)
        self.assertEqual(eager.backward, peak('off+offload', 0).backward)

    def test_planner_keeps_nonrecompute_with_offload_when_plain_does_not_fit(self):
        from training.planning import candidates, hardware
        shape = Shape(hidden=1024, intermediate=3584, vocab=248320, attention_heads=8,
                      attention_head_dim=256, delta_heads=16, delta_key_dim=128, delta_value_dim=128,
                      head_elements=248320*1024, shared_elements=248320*1024,
                      layer_elements=(10000000,)*4, layer_types=('linear_attention',)*3+('full_attention',),
                      checkpoint_groups=tuple((i,) for i in range(4)), kv_heads=2)
        state = (4*GIB, 1*GIB)
        policy = {'backend': 'chunked', 'chunk_size': 128}
        def required(mode):
            stage = stage_estimator(shape, mode='single', batch_size=1, max_length=1024,
                                    mixed_precision='off', activation_checkpointing=mode,
                                    activation_offload_mib=1024, linear_ce=policy)
            return stage(0, 0, 4, state).required
        free = (required('off') + required('off+offload')) // 2
        self.assertGreater(required('off'), free)
        self.assertLess(required('off+offload'), free)
        card = hardware.GPU(0, 'fixture', free, free + GIB, False, False, False, 40)
        budget = dict(shape=shape, single=state, linear_ce=policy)
        layout, = candidates.layouts([card], budget, goal='throughput', optimizer='adafactor',
                                     batch_size=1, max_length=1024, mixed_precision='off', nccl=False,
                                     auto_activations=True, auto_offload=True, activation_offload_mib=1024)
        self.assertNotIn('off', dict(layout.activation_options))
        self.assertIn('off+offload', dict(layout.activation_options))
        pinned, = candidates.layouts([card], budget, goal='throughput', optimizer='adafactor',
                                     batch_size=1, max_length=1024, mixed_precision='off', nccl=False,
                                     activation_checkpointing='off+offload', activation_offload_mib=1024)
        self.assertEqual(pinned.activation_checkpointing, 'off+offload')



if __name__ == '__main__':
    unittest.main()
