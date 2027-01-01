"""CPU gates for Liger's configurable public workspace, not CUDA kernel tests."""

from .fixtures.profile_bridge import live_expected
from contextlib import nullcontext, redirect_stderr
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
from math import ceil
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from kai_model import loss_config as loss
from training import plan_memory, plan_search
from training.data_cache_compat import LIGER_WORKSPACE, SHARED_CE, HYBRID_CE, pre_cpt_tokens_match


class WorkspaceTests(unittest.TestCase):
    def test_shape_policy_reduces_weight_products_without_unbounded_tile(self):
        rows = (767, 575, 191, 383)
        auto = loss.liger_policy('0.8.7')
        legacy = dict(backend='fused', liger_version='0.8.7')
        def tiles(policy):
            return [loss.liger_tile_rows(n, 1024, 248320, policy) for n in rows]
        self.assertEqual(tiles(legacy), [4, 4, 1, 2])
        self.assertEqual(tiles(auto), [128] * 4)
        self.assertEqual(sum(ceil(n/tile) for n, tile in zip(rows, tiles(legacy))), 719)
        self.assertEqual(sum(ceil(n/tile) for n, tile in zip(rows, tiles(auto))), 16)
        # Small vocabulary or very long batches can exceed the cap even at C=1.
        self.assertEqual(loss.liger_chunk_mem_const(4096, 256, 512, auto), 1)
        self.assertEqual(loss.liger_tile_rows(4096, 256, 512, auto), 2048)
        self.assertEqual(loss.liger_tile_rows(0, 256, 512, auto), 0)
        self.assertEqual(plan_memory.liger_tile_rows(767, 1024, 248320, auto), 128)

    def test_resolution_and_exact_resume(self):
        legacy = dict(backend='fused', liger_version='0.8.7')
        with patch.object(loss, 'version', return_value='0.8.7'):
            fresh = loss.resolve(NS(loss_backend='fused', device='cuda'))
            self.assertEqual(fresh, loss.liger_policy('0.8.7'))
            self.assertEqual(loss.resolve(NS(device='cuda'), dict(linear_ce=legacy)), legacy)
            self.assertEqual(loss.resolve(NS(device='cuda', liger_chunk_mem_const=1),
                                          dict(linear_ce=legacy)), legacy)
            self.assertEqual(loss.resolve(NS(device='cuda'), dict(linear_ce=fresh)), fresh)
            with self.assertRaisesRegex(ValueError, 'Resume mismatch'):
                loss.resolve(NS(device='cuda', liger_chunk_mem_const='auto'), dict(linear_ce=legacy))
            with self.assertRaisesRegex(ValueError, 'Resume mismatch'):
                loss.resolve(NS(device='cuda', liger_chunk_mem_const=16), dict(linear_ce=fresh))
        now = {name: pair[1] for name, pair in LIGER_WORKSPACE.items()}
        before = {name: pair[0] for name, pair in LIGER_WORKSPACE.items()}
        for name, digest in now.items():
            self.assertEqual(digest, SHARED_CE[name][0])
            self.assertEqual(SHARED_CE[name][1], HYBRID_CE[name][0])
            self.assertEqual(live_expected(name, HYBRID_CE[name][1]), sha256((Path('kai_model') / name).read_bytes()).hexdigest())
        for policy in (legacy, dict(backend='chunked', chunk_size=128)):
            current = dict(stage='cpt', linear_ce=policy, source_sha256=now)
            previous = dict(current, source_sha256=before)
            self.assertTrue(pre_cpt_tokens_match(previous, current))
            self.assertFalse(pre_cpt_tokens_match(previous, dict(current, linear_ce=fresh)))
            self.assertFalse(pre_cpt_tokens_match(previous, dict(current, source_sha256={**now, 'projection.py': 'changed'})))
        pinned = dict(stage='cpt', linear_ce=fresh, source_sha256=now)
        self.assertFalse(pre_cpt_tokens_match(dict(pinned, source_sha256=before), pinned))

    def test_integrated_source_bridges_preserve_only_legacy_policies(self):
        from training.data_cache_compat import PHYSICAL_PADDED_BFD, PACKING_RUNTIME, PACKED_PROJECTION_BATCH, PLAN_STORAGE_SHA256
        pairs = {**LIGER_WORKSPACE, **PHYSICAL_PADDED_BFD}
        new = {name: pair[1] for name, pair in pairs.items()}
        old = {name: pair[0] for name, pair in pairs.items()}
        for name, digest in new.items():
            folder = 'kai_model' if name in LIGER_WORKSPACE else 'training'
            for changes in (SHARED_CE, PACKING_RUNTIME, HYBRID_CE, PACKED_PROJECTION_BATCH):
                if name in changes:
                    self.assertEqual(digest, changes[name][0])
                    digest = changes[name][1]
            new[name] = digest
            self.assertEqual(sha256((Path(folder) / name).read_bytes()).hexdigest(), live_expected(name, digest))
        policy = dict(backend='fused', liger_version='0.8.7')
        current = dict(stage='cpt', batching=dict(grouping='length-v1'), linear_ce=policy,
                       source_sha256=dict(new, **{'plan_storage.py': PLAN_STORAGE_SHA256}))
        previous = dict(current, source_sha256=dict(old, **{'plan_storage.py': PLAN_STORAGE_SHA256}))
        self.assertTrue(pre_cpt_tokens_match(previous, current))
        for key in pairs:
            changed = dict(current, source_sha256={**current['source_sha256'], key: 'unknown'})
            self.assertFalse(pre_cpt_tokens_match(previous, changed))
        self.assertFalse(pre_cpt_tokens_match(previous, dict(current, batching=dict(grouping='physical-bfd-v1'))))
        self.assertFalse(pre_cpt_tokens_match(previous, dict(current, linear_ce=loss.liger_policy('0.8.7'))))

    def test_public_cli_and_plan_policy(self):
        from training.verification import options
        from training.planning import options as plan_options
        _, args = options.parse(['cpt', '--kai', '--parallelism', 'mp', '--mp-size', '2',
                                 '--checks', 'ce', 'packing', '--liger-chunk-mem-const', '1'],
                                started=0, description='')
        self.assertEqual(args.liger_chunk_mem_const, 1)
        self.assertEqual(args.loss_backend, 'chunked')
        _, plan_args = plan_options.parse(['cpt', '--loss-backend', 'fused',
                                           '--liger-chunk-mem-const', '16'])
        with patch.object(loss, 'version', return_value='0.8.7'):
            policy = loss.resolve(plan_args)
            self.assertEqual(policy['chunk_mem_const'], 16)
            self.assertEqual(plan_search.policies(plan_args, policy, 768, 1), [policy])
        self.assertIn('--liger-chunk-mem-const', loss.flags(plan_args))
        for flags in (['cpt', '--checks', 'packing', '--liger-chunk-mem-const', '1'],
                      ['cpt', '--checks', 'ce', '--liger-chunk-mem-const', '0']):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                options.parse(flags, started=0, description='')

    def test_verify_fit_budgets_both_variants_without_changing_control(self):
        from kai_model import ce
        from training.verification import options, fit
        from tests.test_plan_training import PlanTests
        _, args = options.parse(['cpt', '--dense', '--parallelism', 'single', '--checks', 'ce',
                                 '--max-length', '768', '--liger-chunk-mem-const', '1'],
                                started=0, description='')
        model = dict(PlanTests.budget, config={'model_type': 'qwen3_5_text'},
                     mtp_depth=0, parameters=100)
        with patch.object(ce, 'fused_availability', return_value=dict(installed=True, version='0.8.7')):
            planned = fit._estimate(args, model, 'single', (0,), (64 << 30,), False, 768)
        self.assertIn('fused', planned.memory)
        self.assertIn('fused-1', planned.memory)
        self.assertGreater(planned.memory['fused'][0], planned.memory['fused-1'][0])
        self.assertEqual(args.loss_backend, 'chunked')
        self.assertEqual(args.liger_chunk_mem_const, 1)

    @unittest.skipUnless(find_spec('torch'), 'CPU Torch required')
    def test_actual_projection_public_api_keeps_dtype_loss_and_shared_gradient(self):
        import torch
        from torch.nn import functional as F
        from kai_model import projection
        torch.manual_seed(73)
        head = torch.nn.Linear(8, 320, bias=False)
        x = torch.randn(160, 8, requires_grad=True)
        y = torch.arange(160) % 320
        y[3] = -100
        seen = []
        def functional(inputs, weight, targets, **kwargs):
            seen.append((inputs.shape[0], inputs.dtype, weight.dtype, kwargs))
            # CPU stand-in checks API routing, shared-head gradients and reduction;
            # this intentionally does not claim the Triton kernel ran.
            return F.cross_entropy(F.linear(inputs, weight).float(), targets,
                                   reduction=kwargs['reduction'], ignore_index=kwargs['ignore_index'])
        def run(policy):
            head.zero_grad(set_to_none=True)
            x.grad = None
            objective = (projection.linear_ce(head, x, y, policy, multiple_heads=True)
                         + .3 * projection.linear_ce(head, x[2:], y[2:], policy, multiple_heads=True))
            objective.backward()
            return objective.detach(), x.grad.clone(), head.weight.grad.clone()
        expected = run(dict(backend='chunked', chunk_size=128))
        with (patch.object(torch.Tensor, 'is_cuda', new=property(lambda self: True)),
              patch.object(torch.cuda, 'device', side_effect=lambda _: nullcontext()),
              patch.object(projection, 'liger_functional', return_value=functional)):
            actual = run(loss.liger_policy('0.8.7'))
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
        self.assertEqual(len(seen), 2)
        for n, input_dtype, weight_dtype, kwargs in seen:
            self.assertEqual((input_dtype, weight_dtype, kwargs['accum_dtype']),
                             (torch.float32, torch.float32, torch.float32))
            self.assertEqual(kwargs['chunk_mem_const'],
                             loss.liger_chunk_mem_const(n, 8, 320, loss.liger_policy('0.8.7')))
            self.assertEqual(kwargs['reduction'], 'sum')


if __name__ == '__main__':
    unittest.main()
