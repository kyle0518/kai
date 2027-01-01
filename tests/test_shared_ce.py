"""CPU regressions for one weighted tied-head gradient and per-depth evidence."""

from .fixtures.profile_bridge import live_expected
from contextlib import nullcontext, redirect_stdout
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from kai_model import loss_config as loss


@unittest.skipUnless(find_spec('torch'), 'requires CPU Torch')
class SharedCETests(unittest.TestCase):
    def test_shared_objectives_keep_gradients_metrics_and_retained_graphs(self):
        import torch
        from kai_model import mtp, projection
        torch.manual_seed(29)
        vocab, hidden = 127, 16
        embedding = torch.nn.Embedding(vocab, hidden)
        head = torch.nn.Linear(hidden, vocab, bias=False)
        head.weight = embedding.weight
        ids = torch.arange(19).reshape(1, -1)
        labels = ids.clone()
        labels[:, 4] = -100
        depth = 2

        def run(policy, grouped, dtype=None):
            head.zero_grad(set_to_none=True)
            x = torch.randn(1, 19, hidden, generator=torch.Generator().manual_seed(8)).requires_grad_()
            saved = set()
            def pack(t):
                if t.shape == head.weight.shape and t.untyped_storage().data_ptr() != head.weight.untyped_storage().data_ptr():
                    saved.add(t.untyped_storage().data_ptr())
                return t
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                with torch.autocast('cpu', enabled=dtype is not None, dtype=dtype):
                    connected = x + embedding(ids)
                    objectives = [(connected[:, :-i] if i else connected,
                                   labels[:, i:], (19-i,)) for i in range(depth+1)]
                    if grouped:
                        result, parts = projection.grouped_cross_entropy(head, objectives, policy, .15)
                    else:
                        terms = [mtp.projected_cross_entropy(head, *item[:2], policy, item[2])
                                 for item in objectives]
                        parts = torch.stack((terms[0], terms[1]+terms[2])).detach()
                        result = terms[0]+.15*(terms[1]+terms[2])
                self.assertFalse(parts.requires_grad)
                (result / 23).backward(retain_graph=True)
                first = (head.weight.grad.clone(), x.grad.clone())
                (result / 23).backward()
                torch.testing.assert_close(head.weight.grad, first[0]*2)
                torch.testing.assert_close(x.grad, first[1]*2)
            return result.detach(), parts, *first, len(saved)
        legacy = dict(backend='streamed', chunk_size=7)
        shared = loss.streamed_policy(7, mtp=True)
        expected, actual = run(legacy, False), run(shared, True)
        torch.testing.assert_close(actual[:4], expected[:4], rtol=2e-5, atol=2e-6)
        self.assertEqual((expected[-1], actual[-1]), (3, 1))
        bf_reference, bf_actual = run(legacy, False, torch.bfloat16), run(shared, True, torch.bfloat16)
        torch.testing.assert_close(bf_actual[:4], bf_reference[:4], rtol=.04, atol=.004)

    def test_empty_group_connects_all_inputs_and_head(self):
        import torch
        from kai_model.projection import grouped_cross_entropy
        head = torch.nn.Linear(4, 8, bias=False)
        xs = [torch.randn(1, 1, 4, requires_grad=True) for _ in range(3)]
        labels = torch.full((1, 1), -100)
        total, raw = grouped_cross_entropy(head, [(x, labels, (0,)) for x in xs],
                                           loss.streamed_policy(3, mtp=True), .15)
        total.backward()
        self.assertEqual(total.item(), 0)
        self.assertEqual(raw.count_nonzero(), 0)
        for grad in [head.weight.grad, *(x.grad for x in xs)]:
            self.assertIsNotNone(grad)
            self.assertEqual(grad.count_nonzero(), 0)

    def test_deferred_liger_public_api_one_vector_with_weighted_gradient(self):
        import torch
        from torch.nn import functional as F
        from kai_model import mtp, projection
        torch.manual_seed(7)
        head = torch.nn.Linear(16, 127, bias=False)
        x = torch.randn(1, 13, 16, requires_grad=True)
        labels = torch.arange(13).reshape(1,-1)
        labels[:,3] = -100
        items = [(x, labels, (13,)), (x[:, :-1], labels[:,1:], (12,)),
                 (x[:, :-2], labels[:,2:], (11,))]
        terms = [mtp.projected_cross_entropy(head, a, b, {'backend':'chunked','chunk_size':4}, c)
                 for a,b,c in items]
        reference = terms[0]+.15*(terms[1]+terms[2])
        expected = torch.autograd.grad(reference/19, (x,head.weight))
        seen = []
        def token_losses(inputs, weight, labels, **kwargs):
            seen.append((inputs.shape, weight.dtype, kwargs))
            return F.cross_entropy(F.linear(inputs,weight),labels,ignore_index=-100,reduction=kwargs['reduction'])
        with (patch.object(torch.Tensor, 'is_cuda', new=property(lambda self: True)),
              patch.object(torch.cuda, 'device', side_effect=lambda _: nullcontext()),
              patch.object(projection, 'liger_functional', return_value=token_losses)):
            actual, raw = projection.grouped_cross_entropy(head, items,
                                loss.liger_policy('0.8.7', mode='deferred'), .15)
        gradients = torch.autograd.grad(actual/19, (x,head.weight))
        torch.testing.assert_close((actual,raw,*gradients), (reference,
                                   torch.stack((terms[0],terms[1]+terms[2])),*expected))
        self.assertEqual(len(seen), 1)
        shape,dtype,kwargs = seen[0]
        self.assertEqual(shape, (36,16))
        self.assertEqual((dtype, kwargs['accum_dtype'], kwargs['reduction']),
                         (torch.float32, torch.float32, 'none'))

    @unittest.skipUnless(find_spec('transformers'), 'requires offline Transformers')
    def test_real_mtp_trainer_depths_and_accumulation(self):
        import torch
        from kai_model import mtp, projection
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
            batches = [[train.Example([1,2], [3,4,5,6]), train.Example([7],[8])],
                       [train.Example([1,2,3],[4,5,6])]]
            tokens=sum(train.token_count(batch) for batch in batches)
            def run(policy, depth):
                projection.attach(model, policy)
                model.zero_grad(set_to_none=True)
                results=[]
                for batch in batches:
                    value, parts = train.loss_sum(model, batch, 0, torch.device('cpu'),
                                                  track_components=True, mtp_depth=depth)
                    results.append((value.detach(),parts))
                    (value/tokens).backward()
                gradients={k:p.grad.clone() for k,p in model.named_parameters() if p.grad is not None}
                return results, gradients
            for depth in (1,2):
                base=run(dict(backend='chunked',chunk_size=2),depth)
                other=run(loss.streamed_policy(2,mtp=True),depth)
                torch.testing.assert_close(other,base,rtol=3e-5,atol=3e-6)


    @unittest.skipUnless(find_spec('transformers'), 'requires offline Transformers')
    def test_public_verify_executes_shared_ce_and_both_depth_witnesses(self):
        import json
        from statistics import mean, median
        from tests.fixtures.qwen import tiny_model
        from training import cli, plan_benchmark
        from training.verification.evidence import valid_mtp_witness

        def inline(layout, visible, *, payload, **kwargs):
            # Actual trainer and synthetic model; only process transport is
            # replaced so CI does not depend on Linux process-watchdog access.
            buf = StringIO()
            with redirect_stdout(buf):
                plan_benchmark.train_trial(payload)
            marker = [line for line in buf.getvalue().splitlines()
                      if line.startswith(plan_benchmark.MARKER)][-1]
            row = json.loads(marker[len(plan_benchmark.MARKER):])
            self.assertTrue(valid_mtp_witness(payload, row))
            self.assertEqual(set(row['mtp_depth_evidence']), {'1','2'})
            average = mean if payload.get('quick_verify') else median
            return dict(status='passed', tokens_per_second=row['tokens_per_step']/average(row['step_seconds']), **row)

        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            tiny_model(folder)
            config_file = Path(folder)/'config.json'
            config = json.loads(config_file.read_text())
            config['text_config'].update(mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False)
            config_file.write_text(json.dumps(config))
            output = Path(folder)/'verify.json'
            with patch.object(plan_benchmark, 'worker_command', side_effect=inline):
                cli.main(['verify','cpt','--model',folder,'--device','cpu','--mtp',
                          '--mtp-min-depth','1','--mtp-max-depth','2','--checks','ce','--synthetic-shapes','mixed',
                          '--max-length','16','--examples','2','--chunk-size','4','--gdn-kernels','off','--json',str(output)])
            report = json.loads(output.read_text())
            row = next(r for r in report['runs'] if r['name']=='streamed')
            self.assertTrue(report['ok'])
            self.assertEqual(row['policy']['shared_mtp'],'v1')
            self.assertEqual(row['comparison']['mtp_depth_parity']['checked'],[1,2])
            self.assertTrue(row['comparison']['mtp_depth_parity']['parity'])
            self.assertTrue(row['comparison']['mtp_depth_parity']['complete'])
            self.assertFalse(any('gradients' in w for w in row['mtp_depth_evidence'].values()))


class PolicyAndEvidenceTests(unittest.TestCase):
    def test_plan_and_resume_policies(self):
        from training import plan_search
        from training.planning import options
        fake = dict(installed=True, version='0.8.7')
        a=NS(loss_backend='streamed',device='cpu',mtp=True)
        self.assertEqual(loss.resolve(a),loss.streamed_policy(128,mtp=True))
        old=dict(backend='streamed',chunk_size=128)
        self.assertEqual(loss.resolve(a,dict(linear_ce=old)),old)
        _, args=options.parse(['cpt','--mtp','--loss-backend','fused','--liger-ce-mode','deferred'])
        with patch.object(loss,'version',return_value='0.8.7'):
            policy=loss.resolve(args)
            self.assertEqual(policy['liger_mode'],'deferred')
            with self.assertRaisesRegex(ValueError,'Resume mismatch'):
                loss.resolve(NS(device='cuda',liger_ce_mode='forward'),dict(linear_ce=policy))
        self.assertIn('--liger-ce-mode',loss.flags(args))
        auto=NS(goal='throughput',stage='cpt',mtp=True)
        with patch.object(plan_search.ce,'fused_availability',return_value=fake):
            choices=plan_search.policies(auto,dict(backend='chunked',chunk_size=128),768,1)
        self.assertTrue(any(p.get('shared_mtp')=='v1' for p in choices))
        self.assertTrue(any(p.get('liger_mode')=='deferred' for p in choices))
        self.assertTrue(any(p['backend']=='fused' and 'liger_mode' not in p for p in choices))

    def test_memory_estimates_use_one_accumulator_instead_of_three(self):
        from tests.test_plan_training import PlanTests
        from training.plan_memory import stage_estimator
        shape=PlanTests.shape
        def peak(policy):
            estimate=stage_estimator(shape,mode='single',batch_size=1,max_length=768,
                                     mixed_precision='off',mtp_depth=2,linear_ce=policy,tiled_fused=True)
            return estimate(0,0,len(shape.layer_types),PlanTests.budget['single']).backward
        removed=2*4*shape.head_elements
        self.assertGreaterEqual(peak(loss.streamed_policy(128))-peak(loss.streamed_policy(128,mtp=True)),removed)
        self.assertGreaterEqual(peak(loss.liger_policy('0.8.7'))-
                                peak(loss.liger_policy('0.8.7',mode='deferred')),removed)

    def test_exact_source_bridge_only_old_execution(self):
        from training.data_cache_compat import SHARED_CE, PACKING_RUNTIME, HYBRID_CE, PACKED_PROJECTION_BATCH, pre_cpt_tokens_match
        before = {name:a for name,(a,b) in SHARED_CE.items()}
        after = {name:b for name,(a,b) in SHARED_CE.items()}
        for name, b in after.items():
            for bridge in (PACKING_RUNTIME, HYBRID_CE, PACKED_PROJECTION_BATCH):
                if name in bridge:
                    self.assertEqual(b, bridge[name][0])
                    b = after[name] = bridge[name][1]
            self.assertEqual(live_expected(name, b),sha256((Path('kai_model')/name).read_bytes()).hexdigest())
        current = dict(stage='cpt',mtp={'depth':2},linear_ce=dict(backend='streamed',chunk_size=128),source_sha256=after)
        previous = dict(current,source_sha256=before)
        self.assertTrue(pre_cpt_tokens_match(previous,current))
        self.assertFalse(pre_cpt_tokens_match(previous,dict(current,linear_ce=loss.streamed_policy(128,mtp=True))))
        self.assertFalse(pre_cpt_tokens_match(previous,dict(current,source_sha256={**after,'mtp.py':'tampered'})))

    def test_per_depth_evidence_rejects_late_mismatch(self):
        from training.verification import evidence, screen
        payload = dict(verify=True,quick_verify=True,mtp_depth=2,mtp_min_depth=1,warmup_steps=1)
        times=[1.,1.,1.]
        depths=screen.depths(payload,1,len(times))
        sample = dict(first_loss=1.0,first_grad_norm=2.0,gradients=[.5,.5])
        def row():
            return dict(**sample,quick_verify=True,mtp_depths=depths,mtp_depth_range=[1,2],warmup_steps=1,
                        mtp_depth_evidence={str(d):dict(step=depths.index(d),**sample) for d in set(depths)},
                        step_seconds=times,tokens_per_second=100.,supervised_tokens=100,effective_tokens=100,
                        measured_peak_bytes=[100],screen_peak_bytes=[100])
        a,b=row(),row()
        self.assertTrue(evidence.valid_mtp_witness(payload,a))
        self.assertEqual(evidence.compare(a,b,'off')['mtp_depth_parity']['checked'],[1,2])
        b['mtp_depth_evidence']['1']['gradients']=[.8,.8]
        self.assertFalse(evidence.compare(a,b,'off')['parity'])
        del b['mtp_depth_evidence']['1']
        self.assertFalse(evidence.valid_mtp_witness(payload,b))


if __name__ == '__main__':
    unittest.main()
