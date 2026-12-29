"""Exercise complete automatic execution tuning through the public Plan CLI."""
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest.mock import patch

from training import cli, plan_benchmark, plan_eta, plan_training
from training import kernels
from training.planning import checkpoint_trials, workload


class CompleteOptimizations(unittest.TestCase):
    def run_plan(self, rate, *flags, fp8=True, devices=1, prepared=False, automatic_prefetch=False, automatic_checkpoint=False, optimizer='adafactor'):
        from .test_plan_training import PlanTests, card, patched_torch
        from types import SimpleNamespace as NS

        cards = [replace(card(i, 64), float8=fp8) for i in range(devices)]
        config = dict(model_type='qwen3_5_text', hidden_size=3072, intermediate_size=8192,
                      layer_types=['full_attention'], num_attention_heads=16,
                      num_key_value_heads=4, head_dim=128, attention_dropout=0)
        model = dict(PlanTests.budget, parameters=790000000, config=config,
                     linear_ce=dict(backend='standard'))
        calls = []
        with tempfile.TemporaryDirectory() as directory:
            if prepared:
                Path(directory, 'train.jsonl').touch()
            lengths = [63] * 160
            targets = plan_eta.Targets(len(lengths), sum(lengths), lengths.__getitem__)
            def worker(layout, visible, *, payload, **kw):
                calls.append(payload.copy())
                spec = payload['workload']
                speed = rate(payload)
                tokens = spec['supervised_tokens']
                result = dict(status='passed', tokens_per_second=speed,
                              effective_tokens=spec['effective_tokens'], supervised_tokens=tokens,
                              step_seconds=[tokens/speed] * payload.get('samples', 2),
                              measured_peak_bytes=[100] * len(layout.cards), startup_peak_bytes=[100] * len(layout.cards),
                              warmup_seconds=0., gdn_dispatch=['torch' if payload['gdn_kernels']=='off' else 'fla+causal-conv1d'],
                              cache='off')
                if payload.get('fsdp_cpu_offload'):
                    result['fsdp_cpu_offload'] = True
                if payload.get('float8') not in (None, 'off'):
                    result['float8'] = dict(recipe=payload['float8'], modules=1)
                if payload.get('prefetch_depth'):
                    result['cpu_prefetch'] = dict(background_fetches=3)
                if payload.get('compile_mode') in ('mlp','block'):
                    result['compile'] = dict(graphs=1)
                if checkpoint := payload.get('checkpoint_trial'):
                    Path(checkpoint['path']).write_bytes(b'fixture')
                    result.update(checkpoint_cycle_seconds=3 if checkpoint['mib'] else 10,
                                  checkpoint_bytes=7)
                    if checkpoint['mib']:
                        result['checkpoint_writer'] = dict(completed=1, synchronous_fallbacks=0,
                                                           peak_staged_tensor_bytes=64)
                return result

            defaults = {'--search':'thorough', '--float8': 'auto', '--compile':'off', '--loss-backend':'standard',
                        '--activation-checkpointing':'full', '--h2d-prefetch':'off',
                        '--fused-ops':'torch', '--attention-backend':'sdpa', '--prefetch-depth':'0',
                        '--async-checkpoint-mib':'0', '--batch-size':'1', '--max-steps':'10',
                        '--gdn-kernels':'auto'}
            if automatic_prefetch:
                defaults.pop('--prefetch-depth')
            if automatic_checkpoint:
                defaults.pop('--async-checkpoint-mib')
            base = [x for name, value in defaults.items() if name not in flags for x in (name,value)]
            with (patched_torch(NS(optim=NS())), patch.object(plan_training,'detect',return_value=(cards,devices,devices>1,[])),
                  patch.object(plan_training,'model_budget',return_value=('rev',model)),
                  patch.object(plan_eta,'prepared_targets',return_value=nullcontext(targets)),
                  patch.object(kernels,'installed',side_effect=lambda name: 'test' if name=='torchao' else None),
                  patch.object(plan_benchmark,'worker_command',side_effect=worker),
                  patch.object(checkpoint_trials,'available_host_bytes',return_value=1<<40),
                  patch.object(checkpoint_trials.shutil,'disk_usage',return_value=NS(free=1<<40)),
                  redirect_stdout(io.StringIO())):
                doc = cli.main(['plan','cpt','--goal','throughput','--optimizer',optimizer,'--max-length','64',
                                '--json','--data',directory,'--output',str(Path(directory,'run')),*base,*flags])
            self.assertTrue(doc['recommended_usage'])
            self.assertEqual(sum(r.get('selected', False) for r in doc['benchmark']['runs']), 1)
            argv = shlex.split(doc['recommended_usage'])
            start = argv.index('./kai')
            # Exercise the real train argument validation, without launching
            # training or resolving the dummy model revision.
            from training import arguments, distributed, lineage, timebox
            from training.engine import options as training_options
            with (patch.object(arguments,'require_model_source'), patch.object(arguments,'resolve_split'),
                  patch.object(timebox,'configure',return_value=(None,None)),
                  patch.object(lineage,'training_model',return_value=('fixture','rev')),
                  patch.object(distributed,'launch',return_value='distributed')):
                parsed = training_options.launch(argv[start+3:], stage='cpt', prog='kai train cpt',
                                                 run=lambda options: options)
                self.assertIsNotNone(parsed)
            return doc,calls

    def test_float8_recipes_are_timed_and_winner_emitted(self):
        doc, calls = self.run_plan(lambda p: {'rowwise':200, 'tensorwise':140}.get(p.get('float8'),100),
                                   '--gdn-kernels','off')
        self.assertEqual({'tensorwise','rowwise'}, {p['float8'] for p in calls if p.get('float8')})
        self.assertEqual(doc['float8']['recipe'], 'rowwise')
        self.assertIn('--float8 rowwise', doc['recommended_usage'])
        doc, calls = self.run_plan(lambda p: 100, '--float8','off', '--gdn-kernels','off')
        self.assertFalse(any(p.get('float8') for p in calls))
        doc, calls = self.run_plan(lambda p: 100, '--gdn-kernels','off', fp8=False)
        self.assertFalse(any(p.get('float8') for p in calls))

    def test_auto_gdn_competes_against_reference_and_manual_pin(self):
        doc, calls = self.run_plan(lambda p: 180 if p['gdn_kernels']=='off' else 100,'--float8','off')
        self.assertEqual({'off','auto'}, {p['gdn_kernels'] for p in calls})
        self.assertIn('--gdn-kernels off', doc['recommended_usage'])
        doc, calls = self.run_plan(lambda p: 100,'--float8','off','--require-gdn-kernels')
        self.assertTrue(all(p['gdn_kernels']=='auto' for p in calls))
        self.assertIn('--require-gdn-kernels', doc['recommended_usage'])

    def test_explicit_compile_is_never_replaced_by_eager(self):
        doc, calls = self.run_plan(lambda p: 100,'--compile','mlp','--float8','off','--gdn-kernels','off')
        self.assertTrue(all(p['compile_mode']=='mlp' for p in calls))
        self.assertIn('--compile mlp',doc['recommended_usage'])

    def test_both_fsdp_lookahead_depths_are_measured(self):
        doc,calls = self.run_plan(lambda p: 190 if p.get('fsdp_prefetch_depth')==1 else 130 if p.get('fsdp_prefetch_depth')==2 else 100,
                                 '--parallelism','fsdp2','--fsdp-policy','full','--float8','off','--gdn-kernels','off',devices=2)
        self.assertEqual({0,1,2}, {p.get('fsdp_prefetch_depth',0) for p in calls})
        self.assertIn('--fsdp-prefetch-depth 1',doc['recommended_usage'])

    def test_auto_cpu_prefetch_carries_measured_depth_into_train(self):
        doc,calls = self.run_plan(lambda p: 180 if p.get('prefetch_depth')==2 else 100,
                                 '--float8','off','--gdn-kernels','off',
                                 prepared=True, automatic_prefetch=True)
        self.assertEqual({0,1,2},{p.get('prefetch_depth',0) for p in calls})
        self.assertIn('--prefetch-depth 2',doc['recommended_usage'])

    def test_periodic_checkpoint_is_independent_of_update_throughput(self):
        doc,calls = self.run_plan(lambda p: 100,'--float8','off','--gdn-kernels','off','--max-steps','100',
                                 automatic_checkpoint=True)
        report = doc['benchmark']['checkpoint_trial']
        self.assertEqual(report['status'],'measured')
        self.assertGreater(report['selected_mib'],0)
        self.assertIn('--async-checkpoint-mib',doc['recommended_usage'])
        self.assertEqual(doc['tokens_per_second'],100)
        self.assertEqual(len([p for p in calls if p.get('checkpoint_trial')]),2)
        self.assertTrue(all(p['end_by'] is None for p in calls))
        self.assertIsNone(doc['benchmark']['budget_seconds'])

    def test_auto_tf32_measures_off_and_pins_winner(self):
        doc,calls = self.run_plan(lambda p: 170 if not p['tf32'] else 100,
                                 '--float8','off','--gdn-kernels','off')
        self.assertEqual({False,True},{p['tf32'] for p in calls})
        self.assertIn('--tf32 off',doc['recommended_usage'])

    def test_adamw_fsdp_cpu_state_offload_is_measured_and_forwarded(self):
        doc,calls = self.run_plan(lambda p: 180 if p.get('fsdp_cpu_offload') else 100,
                                 '--parallelism','fsdp2','--float8','off','--gdn-kernels','off',
                                 devices=2, optimizer='adamw')
        self.assertTrue(any(p.get('fsdp_cpu_offload') for p in calls))
        self.assertTrue(any(not p.get('fsdp_cpu_offload') for p in calls))
        self.assertTrue(doc['fsdp_cpu_offload'])
        self.assertIn('--fsdp-cpu-offload',doc['recommended_usage'])
        doc,calls = self.run_plan(lambda p: 100,'--parallelism','fsdp2','--float8','off','--gdn-kernels','off',
                                 '--no-fsdp-cpu-offload', devices=2, optimizer='adamw')
        self.assertFalse(any(p.get('fsdp_cpu_offload') for p in calls))

    def test_cached_sample_queue_materializes_identical_supervision(self):
        from types import SimpleNamespace as NS
        args = NS(stage='cpt', max_length=16, batch_size=1, seed=42, token_budget=None, packing=None)
        spec = workload.workload(args, world=1, accumulation=2, microbatches=2)
        baseline, fallback, _ = workload.materialize(spec,0,128)
        for depth in (0,1,2):
            with workload.update_queue(spec,0,128,depth,256,3) as q:
                for _ in range(3):
                    rows,tail = q.take().value
                    self.assertEqual((rows,tail),(baseline,fallback))
                self.assertEqual(q.stats().consumed,3)
                if depth:
                    self.assertGreater(q.stats().background_fetches,0)

    def test_real_cpu_worker_prefetch_and_completed_checkpoint(self):
        from importlib.util import find_spec
        if not all(find_spec(n) for n in ('torch','transformers')):
            self.skipTest('CPU training dependencies unavailable')
        from types import SimpleNamespace as NS
        from .fixtures.qwen import ddp_trial_payload
        args = NS(stage='cpt', max_length=16, batch_size=1, seed=42, token_budget=None, packing=None)
        spec = workload.workload(args, world=1, accumulation=2, microbatches=2)
        base = dict(ddp_trial_payload(), mode='single',device='cpu',workload=spec,microbatches=2,
                    gdn_kernels='off', samples=2, prefetch_mib=4)
        import json
        with tempfile.TemporaryDirectory() as tmp:
            for depth, mib in ((0,0),(1,4)):
                out = io.StringIO()
                path = Path(tmp,f'{depth}.pt')
                with redirect_stdout(out):
                    plan_benchmark.train_trial(dict(base,prefetch_depth=depth,
                                                     checkpoint_trial=dict(path=str(path),mib=mib)))
                row = json.loads(next(line[len(plan_benchmark.MARKER):] for line in out.getvalue().splitlines()
                                      if line.startswith(plan_benchmark.MARKER)))
                self.assertEqual(row['supervised_tokens'],spec['supervised_tokens'])
                self.assertGreater(row['checkpoint_cycle_seconds'],0)
                self.assertGreater(path.stat().st_size,0)
                if depth:
                    self.assertGreater(row['cpu_prefetch']['background_fetches'],0)
                    self.assertEqual(row['checkpoint_writer']['completed'],1)
