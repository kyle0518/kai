"""Selected Verify phase fusion, lane-local evidence and runtime diagnostics."""
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from io import StringIO
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from training import cli, kernels, plan_benchmark, precision, qwen
from training.benchmarking import weights
from training.experiment_report import render
from training.planning import hardware
from training.verification import diagnostics, fit, options, parallel, selection, sweep
from training.verification.request import Arm

TRIALS = ('streamed', 'fused', 'fused-deferred', 'fused-hybrid', 'compile-mlp', 'compile-block',
          'liger-ops', 'offload', 'offload-no-recompute', 'bfd-padded',
          'padding-free', 'padding-free-matched', 'bucket', 'h2d-prefetch')


class PhaseFusionTests(unittest.TestCase):
    def invoke(self, explicit=False):
        import torch
        from kai_model import ce
        from transformers import Qwen3_5TextConfig

        cfg = Qwen3_5TextConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
                                num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
                                head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                                linear_num_key_heads=2, linear_num_value_heads=2,
                                layer_types=['linear_attention'] * 3 + ['full_attention'])
        flags = ['verify', 'cpt', '--dense', '--model', 'fixture', '--max-length', '768',
                 '--trials', *TRIALS, '--gdn-kernels', 'off']
        if explicit:
            flags += ['--checks', 'ce', 'compile', 'kernels', 'transfer', 'checkpoint', 'packing']
        calls = []
        free = 48 << 30

        def capacity(exp, model, native, arm):
            if arm.policy['backend'] in ('streamed', 'fused', 'fused-hybrid') or arm.checkpointing == 'off+offload':
                return free + 1
            return 1 << 30

        def placement(args, torch, count, model):
            # Retain real experiment.prepare and worker dispatch. Only fitting
            # is mocked to reproduce the reported dual-T4 topology.
            if args.checks == ['ce']:
                mode, devices, cuts = 'fsdp2', (0, 1), ()
            elif args.checks == ['checkpoint']:
                mode, devices, cuts = 'mp', (0, 1), (2,)
            else:
                mode, devices, cuts = 'single', (0,), ()
            return fit.Fit(mode, devices, args.max_length, cuts,
                           {'combined': [1 << 30] * len(devices)}, (free,) * len(devices), 1)

        def worker(layout, visible, *, payload, **kwargs):
            cards, spec = tuple(layout.cards), payload['workload']
            calls.append((cards, payload))
            rate = 100. * (cards[0] + 1)
            if payload['compile_mode'] == 'block':
                rate *= 1.003  # Small positive noise-sized speed must not imply payback.
            varlen = {kind: dict(backend='segmented', reason='fixture') for kind in ('attention', 'gdn')} if spec['packing'] == 'bfd' else {}
            row = dict(status='passed', gradients=[1., 2.], first_loss=4., first_grad_norm=3.,
                       varlen=varlen, tokens_per_second=rate, effective_tokens_per_second=rate,
                       measured_peak_bytes=[100] * len(cards), gdn_dispatch=['torch'],
                       supervised_tokens=spec['supervised_tokens'], effective_tokens=spec['effective_tokens'],
                       step_seconds=[spec['supervised_tokens'] / rate] * payload['samples'],
                       quick_verify=True, warmup_seconds=1., setup_seconds=.5)
            if payload['compile_mode'] != 'off':
                row['compile'] = dict(mode=payload['compile_mode'], graphs=2, stable=True, coverage_verified=True)
                row['warmup_seconds'] = 5.
            if 'offload' in payload['activation_checkpointing']:
                row['offloaded_bytes'] = 256
            if payload['mode'] == 'split':
                row['stage_ends'] = [*payload['mp_cuts'], cfg.num_hidden_layers]
            return row

        ready = dict(installed=True, version='0.8.7', reason=None)
        with (redirect_stdout(StringIO()), patch.object(torch.cuda, 'device_count', return_value=2),
              patch.object(torch.cuda, 'mem_get_info', return_value=(free, free)),
              patch.object(torch.cuda, 'get_device_name', side_effect=lambda i: f'fixture-{i}'),
              patch.object(precision, 'capable', return_value=NS(bf16=False, fp16=True)),
              patch.object(torch.distributed, 'is_nccl_available', return_value=True),
              patch.object(hardware, 'model_revision', return_value='fixture-revision'),
              patch.object(qwen, 'config_for_model', return_value=cfg),
              patch.object(ce, 'fused_availability', return_value=ready),
              patch.object(ce, 'cut_availability', return_value=dict(installed=False, version=None, reason='fixture')),
              patch.object(kernels, 'for_model', return_value=()),
              patch.object(kernels, 'installed', return_value=False),
              patch.object(weights, 'snapshot', return_value=nullcontext(None)),
              patch.object(fit, 'choose', side_effect=placement),
              patch.object(parallel, '_required', side_effect=capacity),
              patch.object(plan_benchmark, 'worker_command', side_effect=worker)):
            report = cli.main(flags)
        return report, calls

    def test_actual_cli_coalesces_single_groups_and_drops_only_redundant_control(self):
        reduced, calls = self.invoke()
        ordered, ordered_calls = self.invoke(explicit=True)
        self.assertEqual(len(reduced['phase_timing']['phases']), 3)
        self.assertEqual(len(ordered['phase_timing']['phases']), 4)
        self.assertEqual(len(calls), len(ordered_calls) - 1)
        # Actual request payloads inherit the phase share for both GDN
        # and Inductor child pools, not a GDN-only manual worker cap.
        concurrent = [(cards, payload) for cards, payload in calls if len(cards) == 1]
        self.assertTrue(concurrent)
        self.assertTrue(all(payload['cpu_compile_lanes'] == 2 for _, payload in concurrent))
        self.assertEqual({payload['cpu_compile_lane_index'] for _, payload in concurrent}, {0, 1})
        self.assertTrue(all(payload['gdn_compile_workers'] is None for _, payload in concurrent))
        self.assertTrue(all(payload['cpu_compile_lanes'] == 1 for cards, payload in calls if len(cards) == 2))
        self.assertEqual(sum(r['name'].startswith('chunked@') for r in reduced['runs']), 4)
        self.assertEqual(sum(r['name'].startswith('chunked@') for r in ordered['runs']), 5)
        self.assertEqual(reduced['coverage']['requested_measured'], len(TRIALS))
        self.assertEqual(ordered['coverage']['requested_measured'], len(TRIALS))
        devices = {lane['id']: lane for lane in reduced['lanes']}
        singles = [lane for lane in reduced['lanes'] if lane['parallelism'] == 'single']
        self.assertEqual(len(singles), 2)
        self.assertEqual(singles[0]['id'].split('-')[0], singles[1]['id'].split('-')[0])
        self.assertEqual({g for lane in singles for g in lane['groups']}, {'packing','compile','kernels','transfer'})
        self.assertEqual(sorted(len(lane['groups']) for lane in singles), [2,2])
        ce_lane = next(lane for lane in reduced['lanes'] if lane['parallelism'] == 'fsdp2')
        self.assertEqual(ce_lane['examples'], 8)
        self.assertEqual(ce_lane['supervised_tokens'], 2808)
        self.assertEqual(ce_lane['microbatches_per_rank'], [4,4])
        self.assertEqual(ce_lane['decoder_length_frequencies'], [2,2,2,2])
        self.assertEqual(singles[0]['decoder_lengths'], [95,255,287,767])
        self.assertTrue(all(lane['supervised_tokens'] == 1404 for lane in singles))
        by_name = {row['name']: row for row in reduced['runs']}
        for row in reduced['runs']:
            if row.get('control') and row.get('comparison'):
                original = by_name[row['control']]
                self.assertEqual(row['lane'], original['lane'])
                self.assertEqual(row['cuda_indices'], original['cuda_indices'])
                self.assertEqual(row['supervised_tokens'], original['supervised_tokens'])
        self.assertEqual(by_name['compile-block']['comparison']['verdict'], 'SIMILAR')
        self.assertIsNone(by_name['compile-block']['break_even_updates'])
        for lane in devices.values():
            self.assertIsNotNone(lane['timing']['setup_seconds'])
            self.assertIsNotNone(lane['timing']['warmup_seconds'])
            self.assertIsNotNone(lane['timing']['timed_seconds'])
        text = render('verify', [], reduced)
        for label in ('Verify time breakdown', 'supervised 2808', 'critical lane', 'Own supervised tok/s',
                      'Paired speed:', 'not established by a material speed gain'):
            self.assertIn(label, text)

    def test_control_requires_same_exact_workload(self):
        args = options.parse(['cpt', '--dense', '--trials', 'streamed', 'compile-block'],
                             started=0, description='')[1]
        exp = NS(layout='single', precision='off', indices=[0], revision='r', model_options={},config={},
                 args=args, rows=[[0,16,15]], token_budget=32,batch_size=1)
        different = NS(**{**vars(exp), 'rows': [[0,17,16]]})
        self.assertFalse(parallel._same_control(exp, different))
        self.assertTrue(parallel._same_control(exp, exp))

    def test_incompatible_workloads_on_same_card_stay_in_separate_lanes(self):
        from training.verification.experiment import Experiment

        args = options.parse(['cpt', '--dense', '--trials', 'streamed', 'compile-block'],
                             started=0, description='')[1]
        args._verify_model_budget = ('r', {'shape': True})
        exp = Experiment(args, 'all', 'single', 'off', 'r', {}, {}, 2, [0], [[0,16,15]],
                         32, True, float('inf'), None)
        other = replace(exp, rows=[[0,17,16]])
        base = sweep.baseline_arm(exp)
        cases = dict(ce=[sweep.Candidate('ce','streamed',replace(base,policy={'backend':'streamed'}))],
                     compile=[sweep.Candidate('compile','compile-block',replace(base,compile_mode='block'))])
        choices = {g: [(e,cases[g],1,1,2,3)] for g,e in [('ce',exp),('compile',other)]}
        def metadata(e,*_):
            return {'memory_fit':e.args._memory_fit}
        with (patch.object(parallel,'_single_options',return_value=choices),
              patch.object(parallel.experiment,'_metadata',side_effect=metadata)):
            phases=parallel.plan(exp,args,NS(),clock=lambda:0)
        self.assertEqual([[l.groups for l in p] for p in phases], [[['ce']],[['compile']]])
        self.assertEqual([p[0].spec.rows for p in phases], [exp.rows,other.rows])

    def test_explicit_checks_order_also_orders_same_lane_trials(self):
        args = options.parse(['cpt', '--dense','--trials','compile-block','streamed',
                              '--checks','ce','compile'], started=0, description='')[1]
        base=Arm(policy={'backend':'chunked','chunk_size':256})
        candidates=[sweep.Candidate('compile','compile-block',replace(base,compile_mode='block')),
                    sweep.Candidate('ce','streamed',replace(base,policy={'backend':'streamed','chunk_size':256}))]
        self.assertEqual([c.name for c in selection.selected_cases(args,candidates)], ['streamed','compile-block'])

    def test_combined_exact_ce_and_packed_resume_bridges(self):
        from training.data_cache_compat import HYBRID_CE, PACKED_PROJECTION_BATCH, pre_cpt_tokens_match
        from kai_model.loss_config import hybrid_policy
        pairs={**HYBRID_CE, **PACKED_PROJECTION_BATCH}
        prior={name: pair[0] for name,pair in pairs.items()}
        live={name: pair[1] for name,pair in pairs.items()}
        old=dict(stage='cpt', architecture={'lastkv_chunk_size':256}, mtp={'depth':2},
                 linear_ce={'backend':'chunked','chunk_size':128}, source_sha256=prior)
        now=dict(old,source_sha256=live)
        self.assertTrue(pre_cpt_tokens_match(old,now))
        for name in live:
            with self.subTest(name=name):
                self.assertFalse(pre_cpt_tokens_match(old,dict(now,source_sha256={**live,name:'tampered'})))
        self.assertFalse(pre_cpt_tokens_match(old,dict(now,linear_ce=hybrid_policy('0.8.7',128))))
        missing={name: value for name,value in live.items() if name!='mtp.py'}
        self.assertFalse(pre_cpt_tokens_match(old,dict(now,source_sha256=missing)))

    def test_unknown_time_is_not_zero_and_paired_prefix_is_explicit(self):
        summary = diagnostics.lane_timing([dict(status='skipped'),dict(elapsed_seconds=3.,step_seconds=[1.])], 4)
        self.assertEqual(summary['workers'],1)
        self.assertEqual(summary['timed_seconds'],1)
        self.assertIsNone(summary['setup_seconds'])
        self.assertNotIn('other_worker_seconds',summary)
        self.assertEqual(diagnostics.matched_rates(dict(control_tokens_per_second=100.,speed_delta=.01,matched_updates=2)),
                         '100.0 → 101.0 supervised tok/s (2 matched updates)')


if __name__ == '__main__':
    unittest.main()
