"""CPU parity and selection tests for independent saved-activation offload."""
from copy import deepcopy
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace as NS
import argparse
import gc
import unittest

from training import activations
from training.activation_offload import Resident, SavedActivationOffload, attach, storage_key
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
        return host.to(device)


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
