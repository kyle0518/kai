"""CPU-only regression of the actual Qwen shape and feasibility combinations."""
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
from contextlib import redirect_stdout
import io
from unittest.mock import patch

from training import cli, kernels, plan_benchmark, plan_search, plan_training
from training.plan_memory import GIB, estimate
from training.planning import candidates, hardware, options, search
from training.planning.batch_search import screen
from training.planning.recipes import worker_payload


class MemoryCombinations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from transformers import Qwen3_5ForCausalLM
        except ImportError as error:
            raise unittest.SkipTest(str(error))
        cls.torch = torch

    def arguments(self, *flags):
        _, args = options.parse(['cpt','--goal','throughput','--model','Qwen/Qwen3.5-0.8B',
                                 '--batch-size','1',*flags])
        args._global_units = 16
        return args

    def memory(self, *flags):
        args = self.arguments(*flags)
        _, budget = hardware.model_budget(args, self.torch)
        return args,budget

    def gpu(self, i, free, bf16=True):
        return hardware.GPU(i, 'simulated CUDA', int(free*GIB), int((free+1)*GIB), bf16,
                            True, bf16, 40)

    def layouts(self,budget,length,free,**overrides):
        opts = dict(goal='throughput',optimizer='adafactor',batch_size=1,max_length=length,nccl=False,
                    mixed_precision='bf16',activation_checkpointing='full',activation_offload_mib=1024,
                    auto_activations=True,flash_rescue=lambda *_: ('flash_attention_2',))
        return list(candidates.layouts([self.gpu(0,free)],budget,**dict(opts,**overrides)))

    def test_flash_and_activation_offload_are_joint_feasibility_candidate(self):
        _,budget = self.memory('--optimizer','adafactor','--max-length','8192','--loss-backend','chunked',
                               '--logit-chunk-size','128')
        profiles = self.layouts(budget,8192,10.499)
        self.assertTrue(all(p.spare < 0 for p in profiles if not p.required_attention))
        fused, = [p for p in profiles if p.required_attention=='flash_attention_2' and p.spare>=0]
        self.assertEqual(fused.activation_checkpointing,'offload')
        self.assertAlmostEqual(fused.peaks[0].required/GIB,10.327,places=2)
        # Both choices individually remain infeasible.
        self.assertFalse(any(p.spare >= 0 for p in self.layouts(
            budget,8192,10.499,auto_activations=False,activation_checkpointing='full')))
        self.assertFalse(any(p.spare >= 0 for p in self.layouts(
            budget,8192,10.499,flash_rescue=None)))
        # A worker recipe pins both measured requirements.
        args = self.arguments('--optimizer','adafactor','--max-length','8192','--loss-backend','chunked',
                              '--logit-chunk-size','128')
        spec = dict(kind='fixed-synthetic')
        payload = worker_payload(args,fused,budget,spec,microbatches=2,startup_timeout=100,
                                 measurement_timeout=100,snapshot_path=None,reuse_snapshot=False)
        self.assertEqual(payload['attention_backend'],'flash_attention_2')
        self.assertEqual(payload['activation_checkpointing'],'offload')

    def test_flash_unlocks_no_recompute_even_if_sdpa_full_fits(self):
        _,budget = self.memory('--optimizer','adafactor','--max-length','2048','--loss-backend','chunked',
                               '--logit-chunk-size','128')
        profiles = self.layouts(budget,2048,23.147)
        regular,flash = profiles
        self.assertGreaterEqual(regular.spare,0)
        self.assertNotIn('off',dict(regular.activation_options))
        self.assertIn('off',dict(flash.activation_options))
        self.assertAlmostEqual(dict(flash.activation_options)['off'][0].required/GIB,21.874,places=2)
        # Same width/CE does not erase this independent memory backend.
        reps = list(plan_search.representatives(profiles,regular,'throughput'))
        self.assertEqual({p.required_attention for p in reps},{None,'flash_attention_2'})

    def test_narrow_ce_unlocks_four_ddp_replicas_after_two_fit(self):
        args,budget = self.memory('--optimizer','mix','--max-length','1024','--no-compare-fused','--no-compare-streamed')
        cards = [self.gpu(i,free,False) for i,free in enumerate((18,18,14.46,14.46))]
        space = search.SearchSpace(args,cards,True,None,budget,('mix',),candidates.layouts,lambda *_:None)
        profiles = [x.layout for x in space.for_strategy(args,1024,1)]
        ddp = [p for p in profiles if p.mode=='ddp' and p.mixed_precision=='off']
        self.assertTrue(any(p.replicas==2 and p.linear_ce.get('chunk_size')==128 and p.spare>=0 for p in ddp))
        self.assertTrue(any(p.replicas==4 and p.linear_ce.get('chunk_size')==128 and p.spare<0 for p in ddp))
        winner, = [p for p in ddp if p.replicas==4 and p.linear_ce.get('chunk_size')==64 and p.spare>=0]
        self.assertAlmostEqual(winner.peaks[0].required/GIB,14.425,places=2)

    def test_packed_native_and_segmented_have_distinct_eligible_arms(self):
        _,budget = self.memory('--optimizer','adafactor','--max-length','8192','--loss-backend','chunked',
                               '--logit-chunk-size','128')
        budget = dict(budget,packed_attention='auto')
        profiles = self.layouts(budget,8192,12,token_batching=True,
                                token_memory_shape=lambda *_:(1,8192,1))
        segmented,native = profiles
        self.assertEqual(segmented.required_varlen_attention,'segmented')
        self.assertEqual(native.required_varlen_attention,'native')
        self.assertLess(segmented.spare,0)
        self.assertGreaterEqual(native.spare,0)
        self.assertEqual(native.required_attention,None)

    def test_live_probe_can_rescue_without_claiming_estimate_fits(self):
        calls=[]
        def worker(layout, visible, *, payload, **kwargs):
            calls.append(payload.copy())
            self.assertTrue(layout.probe_only)
            self.assertEqual(payload['fused_ops'],'liger')
            return dict(status='passed',tokens_per_second=120,
                        measured_peak_bytes=[int(7.5*GIB)],startup_peak_bytes=[int(7.5*GIB)])
        cards=[self.gpu(0,9.40)]
        flags=['plan','cpt','--goal','throughput','--json','--model','Qwen/Qwen3.5-0.8B',
               '--optimizer','adafactor','--max-length','2048','--batch-size','1',
               '--loss-backend','chunked','--logit-chunk-size','128','--compile','off',
               '--tf32','off','--float8','off','--gdn-kernels','off',
               '--prefetch-depth','0','--async-checkpoint-mib','0']
        with (patch.object(plan_training,'detect',return_value=(cards,1,False,[])),
              patch.object(kernels,'installed',side_effect=lambda name:'fixture' if name in ('liger-kernel','triton') else None),
              patch.object(kernels,'for_model',return_value=()),
              patch.object(plan_benchmark,'worker_command',side_effect=worker),redirect_stdout(io.StringIO())):
            doc=cli.main(flags)
        self.assertTrue(calls)
        self.assertEqual(doc['recommendation'],'single')
        self.assertIn('--fused-ops liger',doc['recommended_usage'])
        self.assertTrue(doc['memory_probe_measured'])
        self.assertGreater(doc['original_required_bytes'][0],cards[0].free)
        self.assertGreaterEqual(doc['spare_bytes'],0)
        # No worker evidence, no recommendation, even when the probe
        # otherwise claims a high speed.
        with (patch.object(plan_training,'detect',return_value=(cards,1,False,[])),
              patch.object(kernels,'installed',side_effect=lambda name:'fixture' if name in ('liger-kernel','triton') else None),
              patch.object(kernels,'for_model',return_value=()),
              patch.object(plan_benchmark,'worker_command',return_value=dict(status='passed',tokens_per_second=999)),
              redirect_stdout(io.StringIO())):
            failed=cli.main(flags)
        self.assertIsNone(failed['recommendation'])
        self.assertNotIn('recommended_usage',failed)

    def test_flash_offload_reaches_real_plan_worker_and_command(self):
        calls=[]
        # Actual Plan defaults to multiple microbatches. Use a synthetic
        # capacity between the corrected joint (11.005 GiB) and Flash-only
        # (11.361 GiB) forecasts, so only the joint recipe is estimated to fit.
        cards=[self.gpu(0,11.18)]
        def worker(layout, visible, *, payload, **kwargs):
            calls.append(payload.copy())
            if (payload['attention_backend'],payload['activation_checkpointing'])==('flash_attention_2','offload'):
                return dict(status='passed',tokens_per_second=150,
                            measured_peak_bytes=[int(8.5*GIB)],startup_peak_bytes=[int(8.5*GIB)],offloaded_bytes=256<<20)
            return dict(status='oom',error='simulated uncombined trial')
        flags=['plan','cpt','--goal','throughput','--json','--model','Qwen/Qwen3.5-0.8B',
               '--optimizer','adafactor','--max-length','8192','--batch-size','1',
               '--loss-backend','chunked','--logit-chunk-size','128','--compile','off',
               '--tf32','off','--float8','off','--gdn-kernels','off','--fused-ops','torch',
               '--prefetch-depth','0','--async-checkpoint-mib','0']
        with (patch.object(plan_training,'detect',return_value=(cards,1,False,[])),
              patch.object(kernels,'for_model',return_value=('flash_attention_2',)),
              patch.object(plan_benchmark,'worker_command',side_effect=worker),redirect_stdout(io.StringIO())):
            doc=cli.main(flags)
        self.assertTrue(any(p['attention_backend']=='flash_attention_2' and p['activation_checkpointing']=='offload'
                            for p in calls))
        self.assertIn('--attention-backend flash_attention_2',doc['recommended_usage'])
        self.assertIn('--activation-offload on',doc['recommended_usage'])

    def test_four_replica_chunk64_reaches_worker_and_command(self):
        cards=[self.gpu(i,free,False) for i,free in enumerate((18,18,14.46,14.46))]
        seen=[]
        def worker(layout,visible,*,payload,**kwargs):
            policy=payload['linear_ce']
            seen.append((layout.replicas,policy))
            rate=400 if layout.replicas==4 and policy.get('chunk_size')==64 else 100
            return dict(status='passed',tokens_per_second=rate,
                        measured_peak_bytes=[8*GIB]*len(layout.cards))
        flags=['plan','cpt','--json','--goal','throughput','--model','Qwen/Qwen3.5-0.8B',
               '--optimizer','mix','--parallelism','ddp','--max-length','1024','--batch-size','1',
               '--no-compare-fused','--no-compare-streamed','--compile','off','--gdn-kernels','off',
               '--float8','off','--fused-ops','torch','--prefetch-depth','0','--async-checkpoint-mib','0']
        with (patch.object(plan_training,'detect',return_value=(cards,4,True,[])),
              patch.object(plan_benchmark,'worker_command',side_effect=worker),redirect_stdout(io.StringIO())):
            doc=cli.main(flags)
        self.assertIn((4,dict(backend='chunked',chunk_size=64)),seen)
        self.assertIn('--nproc 4',doc['recommended_usage'])
        self.assertIn('--logit-chunk-size 64',doc['recommended_usage'])
