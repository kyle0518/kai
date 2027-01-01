"""Hybrid CE uses the real training path; CUDA Liger itself is not emulated as a GPU benchmark."""

from .fixtures.profile_bridge import live_expected
from contextlib import contextmanager, nullcontext, redirect_stdout, redirect_stderr
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from kai_model import hybrid_ce, loss_config, projection


class PublicTokenFixture(torch.autograd.Function):
    """Stand-in for the public Liger scalar CE, including disposable-logit overwrite."""
    @staticmethod
    def forward(ctx, logits, targets):
        logp = F.log_softmax(logits, dim=-1)
        loss = F.nll_loss(logp, targets, reduction='sum', ignore_index=-100)
        grad = logp.exp_()
        grad.scatter_add_(1, targets.clamp_min(0)[:, None], grad.new_full((len(targets), 1), -1))
        grad.masked_fill_(targets.eq(-100)[:, None], 0)
        logits.copy_(grad)
        ctx.save_for_backward(logits.detach())
        return loss

    @staticmethod
    def backward(ctx, scale):
        return ctx.saved_tensors[0] * scale, None


@contextmanager
def public_kernel_fixture(calls):
    def token_loss(logits, targets):
        calls.append((tuple(logits.shape), logits.dtype, logits.requires_grad))
        return PublicTokenFixture.apply(logits, targets)
    with (patch.object(hybrid_ce, 'token_loss', return_value=token_loss),
          patch.object(hybrid_ce, '_require_cuda'),
          patch.object(torch.cuda, 'device', side_effect=lambda _: nullcontext())):
        yield


class HybridTests(unittest.TestCase):
    def test_tile_fixture_one_shared_head_gradient_and_no_backward_reprojection(self):
        torch.manual_seed(8)
        head = torch.nn.Linear(16, 127, bias=False)
        x = torch.randn(1, 13, 16, requires_grad=True)
        y = torch.arange(13).reshape(1, -1)
        y[0, 3] = -100
        no_targets = torch.full_like(y[:, :1], -100)
        items = [(x, y, (13,)), (x[:, :-1], y[:, 1:], (12,)), (x[:, :1], no_targets, (0,))]
        base = [projection.linear_ce(head, a, b, dict(backend='chunked', chunk_size=4), c,
                                     multiple_heads=True) for a, b, c in items]
        expected = base[0] + .15 * (base[1] + base[2])
        expected_grad = torch.autograd.grad(expected / 23, (x, head.weight))
        original = head.weight.detach().clone()
        calls, saved = [], []
        def pack(t):
            saved.append(tuple(t.shape))
            return t
        with public_kernel_fixture(calls), torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            actual, parts = projection.grouped_cross_entropy(
                head, items, loss_config.hybrid_policy('0.8.7', 4), .15)
            count = len(calls)
            grad1 = torch.autograd.grad(actual / 23, (x, head.weight), retain_graph=True)
            grad2 = torch.autograd.grad(actual / 23, (x, head.weight))
        self.assertEqual(saved.count((127, 16)), 1)
        self.assertEqual(len(calls), count)
        self.assertEqual(count, 7)  # ceil(13/4) + ceil(12/4); empty horizon skips kernel
        self.assertTrue(all(shape[0] <= 4 and shape[1] == 127 and dtype == torch.float32 and requires
                            for shape, dtype, requires in calls))
        torch.testing.assert_close((actual, parts, *grad1, *grad2),
                                   (expected, torch.stack((base[0], base[1] + base[2])), *expected_grad, *expected_grad))
        torch.testing.assert_close(head.weight, original, rtol=0, atol=0)
        self.assertIsNone(head.weight.grad)  # autograd.grad, never manual .grad mutation
        with self.assertRaisesRegex(ValueError, 'requires CUDA'):
            projection.grouped_cross_entropy(head, items, loss_config.hybrid_policy('0.8.7', 4), .15)

    def test_dense_and_no_grad_and_fully_empty_group(self):
        torch.manual_seed(2)
        head = torch.nn.Linear(4, 8, bias=False)
        hidden = torch.randn(1, 3, 4, requires_grad=True)
        labels = torch.tensor([[1, -100, 7]])
        policy = loss_config.hybrid_policy('0.8.7', 2)
        ref = projection.linear_ce(head, hidden, labels, dict(backend='chunked', chunk_size=2), (3,))
        expected = torch.autograd.grad(ref, (hidden, head.weight))
        calls = []
        with public_kernel_fixture(calls):
            actual = projection.linear_ce(head, hidden, labels, policy, (3,))
            grad = torch.autograd.grad(actual, (hidden, head.weight))
            torch.testing.assert_close((actual, *grad), (ref, *expected))
            count = len(calls)
            with torch.no_grad():
                measured = projection.linear_ce(head, hidden, labels, policy, (3,))
            torch.testing.assert_close(measured, ref)
            self.assertTrue(all(not requires for _, _, requires in calls[count:]))
            count = len(calls)
            empty, parts = projection.grouped_cross_entropy(
                head, [(hidden, labels, (0,)), (hidden, labels, (0,))], policy, .15)
            grad = torch.autograd.grad(empty, (hidden, head.weight))
            self.assertEqual(len(calls), count)
            self.assertTrue(all(t.count_nonzero() == 0 for t in (empty, parts, *grad)))
            with torch.autocast('cpu', dtype=torch.bfloat16), self.assertRaisesRegex(ValueError, 'FP32'):
                projection.linear_ce(head, hidden, labels, policy, (3,))

    @unittest.skipUnless(find_spec('transformers'), 'requires offline Transformers')
    def test_real_tiny_tied_mtp_trainer_both_depths_and_accumulation(self):
        from kai_model import mtp
        from training import qwen, train
        from tests.fixtures.qwen import tiny_model
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            tiny_model(folder)
            model = qwen.load_model(folder, dtype=torch.float32)
            model.config.mtp_num_hidden_layers = 1
            model.config.mtp_use_dedicated_embeddings = False
            mtp.attach(model, mtp.Predictor(model.config), .3, 2)
            model.train()
            self.assertIs(model.model.embed_tokens.weight, model.lm_head.weight)
            batches = [[train.Example([1, 2], [3, 4, 5, 6]), train.Example([7], [8])],
                       [train.Example([1, 2, 3], [4, 5, 6])]]
            tokens = sum(train.token_count(batch) for batch in batches)
            def run(policy, depth):
                projection.attach(model, policy)
                model.zero_grad(set_to_none=True)
                metrics = []
                for batch in batches:
                    value, parts = train.loss_sum(model, batch, 0, torch.device('cpu'),
                                                  track_components=True, mtp_depth=depth)
                    metrics.append((value.detach(), parts))
                    (value / tokens).backward()
                return metrics, {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
            for depth in (1, 2):
                base = run(dict(backend='chunked', chunk_size=2), depth)
                calls = []
                with public_kernel_fixture(calls):
                    actual = run(loss_config.hybrid_policy('0.8.7', 2), depth)
                self.assertGreater(len(calls), 0)
                torch.testing.assert_close(actual, base, rtol=3e-5, atol=3e-6)

    def test_policy_plan_verify_catalog_and_memory(self):
        from training import plan_search
        from training.planning import options as plan_options
        from training.verification import options, selection
        from training.plan_memory import stage_estimator
        from tests.test_plan_training import PlanTests
        from tests.test_verify_defaults import VerificationDefaultTests
        fake = dict(installed=True, version='0.8.7', reason=None)
        _, args = plan_options.parse(['cpt', '--kai', '--mixed-precision', 'off',
                                      '--loss-backend', 'fused-hybrid', '--logit-chunk-size', '256'])
        with patch.object(loss_config, 'version', return_value='0.8.7'):
            selected = loss_config.resolve(args)
            self.assertEqual(selected, loss_config.hybrid_policy('0.8.7', 256))
            self.assertEqual(plan_search.policies(args, selected, 768, 1), [selected])
            resumed = NS(device='cuda')
            self.assertEqual(loss_config.resolve(resumed, dict(linear_ce=selected)), selected)
            self.assertEqual(resumed.mixed_precision, 'off')
            with self.assertRaises(ValueError):
                loss_config.resolve(NS(device='cuda',mixed_precision='off',loss_backend='chunked'),
                                    dict(linear_ce=selected))
        _, auto = plan_options.parse(['cpt', '--kai', '--mixed-precision', 'off', '--compare-hybrid'])
        with patch.object(plan_search.ce, 'fused_availability', return_value=fake):
            choices = plan_search.policies(auto, dict(backend='chunked', chunk_size=128), 768, 1)
            self.assertIn(loss_config.hybrid_policy('0.8.7', 128), choices)
            auto.compare_hybrid = False
            self.assertFalse(any(p['backend'] == 'fused-hybrid'
                                 for p in plan_search.policies(auto, dict(backend='chunked', chunk_size=128), 768, 1)))
        _, verify = options.parse(['cpt', '--kai', '--trials', 'fused-hybrid', '--mixed-precision', 'off'],
                                  started=0, description='')
        self.assertEqual(verify._trial_selection['included'], ['fused-hybrid'])
        self.assertIn('fused-hybrid', selection.catalog(verify))
        report, calls = VerificationDefaultTests().invoke(
            ['--dense', '--trials', 'fused-hybrid', '--mixed-precision', 'off'], expected_exit=1)
        self.assertEqual(report['coverage']['requested_unverified'], ['fused-hybrid'])
        self.assertTrue(all(p['linear_ce']['backend'] == 'chunked' for p in calls))
        for flags in (['cpt','--mixed-precision','bf16','--loss-backend','fused-hybrid'],
                      ['cpt','--mixed-precision','auto','--compare-hybrid']):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                plan_options.parse(flags)
        shape = PlanTests.shape
        def peak(policy):
            f = stage_estimator(shape,mode='single',batch_size=1,max_length=768,mixed_precision='off',
                                mtp_depth=2,linear_ce=policy,tiled_fused=True)
            return f(0,0,len(shape.layer_types),PlanTests.budget['single']).backward
        self.assertEqual(peak(loss_config.hybrid_policy('0.8.7',128)), peak(loss_config.streamed_policy(128,mtp=True)))
        self.assertLess(peak(loss_config.hybrid_policy('0.8.7',128)), peak(loss_config.liger_policy('0.8.7')))

    def test_source_pin_bridge_refuses_unknown_or_new_hybrid(self):
        from training.data_cache_compat import CONTEXT_DEFAULT, HYBRID_CE, pre_cpt_tokens_match
        old = {n: a for n, (a,b) in HYBRID_CE.items()}
        new = {n: b for n, (a,b) in HYBRID_CE.items()}
        for n,b in new.items():
            path = Path('training' if n.startswith('engine/') else 'kai_model') / n
            if n in CONTEXT_DEFAULT:
                self.assertEqual(b, CONTEXT_DEFAULT[n][0])
                b = CONTEXT_DEFAULT[n][1]
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), live_expected(n, b))
        for p in (dict(backend='chunked',chunk_size=128), loss_config.streamed_policy(128,mtp=True),
                  loss_config.liger_policy('0.8.7',mode='deferred')):
            before = dict(stage='cpt',linear_ce=p,source_sha256=old)
            now = dict(before,source_sha256=new)
            self.assertTrue(pre_cpt_tokens_match(before,now))
            self.assertFalse(pre_cpt_tokens_match(before,dict(now,source_sha256={**new,'engine/devices.py':'unknown'})))
        p = loss_config.hybrid_policy('0.8.7',128)
        self.assertFalse(pre_cpt_tokens_match(dict(stage='cpt',linear_ce=p,source_sha256=old),
                                            dict(stage='cpt',linear_ce=p,source_sha256=new)))


if __name__ == '__main__':
    unittest.main()
