"""Read-only layout selection, pinned model metadata and public launcher."""
from contextlib import chdir, contextmanager, nullcontext, redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import cli, mp_pipeline, plan_benchmark, plan_training as plan, precision, progress_style, qwen
from training.plan_memory import Peak, Shape, fsdp_state
from .fixtures.qwen import ddp_trial_payload

ENTRY = Path(__file__).resolve().parents[1] / 'kai'
GIB = plan.GIB


def setUpModule():
    # Load the real optional stack before any test substitutes sys.modules['torch'].
    if all(find_spec(name) for name in ('torch', 'transformers')):
        import torch  # noqa: F401
        import transformers  # noqa: F401


@contextmanager
def patched_torch(module):
    """Replace Torch without unloading unrelated modules imported by the test."""
    missing = object()
    previous = sys.modules.get('torch', missing)
    sys.modules['torch'] = module
    try:
        yield
    finally:
        if previous is missing:
            sys.modules.pop('torch', None)
        else:
            sys.modules['torch'] = previous


def card(index, free, bf16=True, name='fixture'):
    return plan.GPU(index, name, int(free * GIB), max(24, free + 1) * GIB, bf16)


class PlanTests(unittest.TestCase):
    shape = Shape(2048, 6144, 248320, 8, 256, 16, 128, 128, 509198336, 510000000,
                  (70000000,) * 4, ('linear_attention', 'full_attention') * 2,
                  ((0,), (1,), (2,), (3,)), ())
    budget = dict(single=(14*GIB, 2*GIB), split=((7*GIB, 2*GIB), (8*GIB, GIB // 8)),
                  cut=2, shape=shape, shapes=((24576, 12288),))

    def select(self, cards, *, goal='fit', optimizer='adafactor', budget=None, nccl=True):
        return plan.recommend(cards, budget or self.budget, goal=goal, optimizer=optimizer,
                              batch_size=1, max_length=128, nccl=nccl)

    def test_auto_optimizer_is_stage_sensitive_and_keeps_user_values(self):
        gpu = [card(0, 45)]
        fake_torch = SimpleNamespace(optim=SimpleNamespace(Muon=object()))
        base = dict(self.budget, parameters=100)
        budgets = dict(base, by_optimizer={k: base for k in ('muon','adamw','adafactor')})

        def raw(stage, *flags):
            argv = ['plan', stage, '--no-benchmark', '--json', *flags]
            with (patched_torch(fake_torch),
                  patch.object(plan, 'detect', return_value=(gpu, 1, False, [])),
                  patch.object(plan, 'model_budget', return_value=(qwen.BASE_REVISION, budgets)),
                  redirect_stdout(io.StringIO())):
                return cli.main(argv)

        with TemporaryDirectory() as tmp:
            custom = str(Path(tmp) / 'run choice')
            cpt = raw('cpt')
            self.assertEqual((cpt['optimizer'], cpt['mixed_precision'], cpt['tf32']), ('muon','bf16',True))
            self.assertEqual((cpt['requested_optimizer'], cpt['requested_max_length']), ('auto',None))
            sft = raw('sft', '--optimizer','adafactor','--mixed-precision','off','--tf32','off',
                      '--batch-size','2','--max-length','128','--data','my data','--output',custom,'--warmup-steps','12')
            cmd = shlex.split(sft['recommended_usage'])
            for key, value in (('optimizer','adafactor'),('mixed-precision','off'),('tf32','off'),('max-length','128'),
                               ('batch-size','2'),('data','my data'),('output',custom),('warmup-steps','12')):
                self.assertEqual(cmd[cmd.index('--'+key)+1], value)
            auto = raw('sft', '--max-length', '128', '--warmup')
            self.assertEqual(auto['optimizer'], 'adamw')
            flags = shlex.split(auto['recommended_usage'])
            self.assertIn('--warmup', flags)
            self.assertNotIn('--warmup-steps', flags)
            Path(custom).mkdir()
            reused = raw('cpt', '--output',custom)
            child = str(Path(custom)/'run-0001')
            self.assertEqual(shlex.split(reused['recommended_usage'])[shlex.split(reused['recommended_usage']).index('--output')+1], child)
            self.assertTrue(any(child in note for note in reused['notes']))
            self.assertFalse((Path(custom)/'run-0001').exists())
            (Path(custom)/'run-0001').mkdir()
            (Path(custom)/'run-0002').mkdir()
            (Path(custom)/'.run-0003.pending').touch()
            self.assertEqual(plan.unused_output(custom, 'cpt'), str(Path(custom)/'run-0004'))

    def test_plan_preserves_batching_policy_and_computes_length_metrics(self):
        from training import plan_eta

        gpu = [card(0, 64)]
        counts = [20, 12, 8, 4]
        targets = plan_eta.Targets(len(counts), sum(counts), counts.__getitem__)
        budgets = dict(self.budget, parameters=100, config={})

        def run(*flags):
            out = io.StringIO()
            with (patch.dict(sys.modules, {'torch': SimpleNamespace(optim=SimpleNamespace(Muon=object()))}),
                  patch.object(plan, 'detect', return_value=(gpu, 1, False, [])),
                  patch.object(plan, 'model_budget', return_value=(qwen.BASE_REVISION, budgets)),
                  patch.object(plan_eta, 'has_training_file', return_value=True),
                  patch.object(plan_eta, 'prepared_targets', return_value=nullcontext(targets)) as prepared,
                  redirect_stdout(out)):
                result = cli.main(['plan', 'cpt', '--no-benchmark', '--json', '--max-length', '128',
                                   '--optimizer', 'adafactor', *flags])
            return result, json.loads(out.getvalue()), prepared

        legacy, _, prepared = run()
        self.assertNotIn('batching', legacy)
        self.assertNotIn('--packing', shlex.split(legacy['recommended_usage']))
        prepared.assert_not_called()
        result, doc, prepared = run(
            '--packing', 'bfd', '--token-budget', '64', '--token-budget-scope', 'global',
            '--gradient-accumulation', '2', '--no-packing-shuffle')
        self.assertEqual(result, doc)
        prepared.assert_called_once()
        self.assertEqual(doc['batching'], dict(
            mode='packed', token_budget=32, requested_token_budget=64,
            token_budget_scope='global', shuffle=False, seed=42,
            gradient_accumulation=2, automatic_microbatch_size=True))
        metrics = doc['batching_metrics']
        self.assertEqual((metrics['packed_batches'], metrics['valid_tokens'], metrics['padding_ratio']),
                         (2, 44, 0.0))
        self.assertEqual(metrics['supervised_tokens'], 44)
        self.assertAlmostEqual(metrics['packing_utilization'], 44 / 64)
        self.assertEqual((metrics['epoch'], metrics['optimizer_steps']), (0, 1))
        command = shlex.split(doc['recommended_usage'])
        for flag, value in (('--packing', 'bfd'), ('--token-budget', '64'),
                            ('--token-budget-scope', 'global')):
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertIn('--no-packing-shuffle', command)
        text = io.StringIO()
        with redirect_stdout(text):
            plan.print_report(doc)
        self.assertIn('Token batching: packed', text.getvalue())
        self.assertIn('padding 0.0%', text.getvalue())
        self.assertIn('packing utilization 68.8%', text.getvalue())

    def test_plan_batching_policy_uses_data_parallel_world_and_skips_missing_lengths(self):
        args = SimpleNamespace(packing='bfd', token_budget=128, token_budget_scope='global',
                               packing_shuffle=True, seed=7)
        policy = plan.batching_policy(args, world=2, accumulation=4)
        self.assertEqual((policy.token_budget, policy.requested_token_budget), (16, 128))
        self.assertIsNone(plan.batching_policy(SimpleNamespace(), world=2, accumulation=4))
        with (patch.object(plan.plan_eta, 'has_training_file', return_value=False),
              patch.object(plan.plan_eta, 'prepared_targets', side_effect=AssertionError('read missing data'))):
            self.assertIsNone(plan.batching_metrics(args, None, policy, world=2, accumulation=4))

        padded_args = SimpleNamespace(stage='cpt', data='unused', model='fixture', max_length=128,
                                      packing='off', token_budget=16, token_budget_scope='rank',
                                      packing_shuffle=False, seed=7, gradient_accumulation=1)
        counts = [20, 12, 8, 4]
        targets = plan.plan_eta.Targets(len(counts), sum(counts), counts.__getitem__)
        padded = plan.batching_policy(padded_args, world=1, accumulation=1)
        with (patch.object(plan.plan_eta, 'has_training_file', return_value=True),
              patch.object(plan.plan_eta, 'prepared_targets', return_value=nullcontext(targets))):
            metrics = plan.batching_metrics(padded_args, None, padded, world=1, accumulation=1)
        self.assertEqual(padded.record()['mode'], 'padded-tokens')
        self.assertEqual((metrics['packed_batches'], metrics['valid_tokens']), (3, 44))
        self.assertAlmostEqual(metrics['padding_ratio'], 4 / 48)
        self.assertAlmostEqual(metrics['packing_utilization'], 44 / 52)

        budget_args = SimpleNamespace(**{**vars(padded_args), 'packing': 'bfd', 'epochs': 2, 'max_steps': 2})
        planned = plan.batching_policy(budget_args, world=1, accumulation=1)
        with (patch.object(plan.plan_eta, 'has_training_file', return_value=True),
              patch.object(plan.plan_eta, 'prepared_targets', return_value=nullcontext(targets))):
            updates, tokens = plan.batching_update_budget(budget_args, None, planned, world=1)
        self.assertEqual((updates, tokens), (2, 36))

    def test_plan_sft_batching_metrics_use_prompt_and_answer_lengths(self):
        from training.engine import examples as reader

        args = SimpleNamespace(stage='sft', data='unused', model='fixture', max_length=128,
                               packing='bfd', token_budget=12, token_budget_scope='rank',
                               packing_shuffle=True, seed=7, gradient_accumulation=1)
        examples = [SimpleNamespace(prompt=[1] * 10, target=[2] * 4, length=14),
                    SimpleNamespace(prompt=[1] * 2, target=[2] * 10, length=12)]
        policy = plan.batching_policy(args, world=1, accumulation=1)
        with (patch.object(plan.plan_eta, 'has_training_file', return_value=True),
              patch.object(plan.qwen, 'load_tokenizer', return_value=object()) as tokenizer,
              patch.object(reader, 'verify_inputs'),
              patch.object(reader, 'read_split', return_value=examples) as read):
            metrics = plan.batching_metrics(args, None, policy, world=1, accumulation=1)
        tokenizer.assert_called_once_with('fixture', None)
        read.assert_called_once_with(Path('unused') / 'train.jsonl', tokenizer.return_value, 128)
        self.assertEqual((metrics['packed_batches'], metrics['valid_tokens'], metrics['supervised_tokens']),
                         (2, 24, 14))
        self.assertEqual(metrics['padding_ratio'], 0.0)
        self.assertAlmostEqual(metrics['packing_utilization'], 24 / 25)

    def test_token_batching_memory_envelope_accounts_for_padded_rectangles(self):
        self.assertEqual(plan.batching_memory_shape(128, 64, packing=True), (1, 128))
        self.assertEqual(plan.batching_memory_shape(128, 256, packing=True), (1, 256))
        # No dataset metadata: bound the worst possible positive-length bin.
        self.assertEqual(plan.batching_memory_shape(128, 64, packing=False), (1, 1056))
        self.assertEqual(plan.batching_memory_shape(128, 256, packing=False), (1, 16512))
        # One long row plus many unit rows fits the token budget but forms a
        # much larger padded rectangle; the fallback bound must still cover it.
        self.assertEqual(plan.batching_memory_shape(2048, 4096, packing=False), (1, 4196352))
        # Prepared lengths give the actual BFD rectangle instead of that worst case.
        args = SimpleNamespace(stage='cpt', data='unused', model='fixture', max_length=99, seed=42)
        with (patch.object(plan.plan_eta, 'has_training_file', return_value=True),
              patch.object(plan, 'batching_lengths', return_value=((100, 3, 3), (99, 2, 2)))):
            self.assertEqual(plan.batching_memory_shape(
                99, 103, packing=False, args=args, revision=None), (1, 297))


    def test_only_unspecified_context_can_be_shortened(self):
        gpu = [card(0, 23)]
        configs_trace = []
        def synthetic(_cards, _budget, **kw):
            configs_trace.append((kw['max_length'], kw['batch_size'], kw['optimizer']))
            good = kw['max_length'] <= 512
            peak = Peak(8*GIB, (12 if good else 28)*GIB, GIB)
            yield plan.Layout('single', tuple(gpu), (peak,), 'bf16', True)

        def raw(*flags):
            with (patched_torch(SimpleNamespace()),
                  patch.object(plan, 'detect', return_value=(gpu, 1, False, [])),
                  patch.object(plan, 'model_budget', return_value=(
                      qwen.BASE_REVISION, dict(self.budget, parameters=100))),
                  patch.object(plan, 'layouts', side_effect=synthetic),
                  redirect_stdout(io.StringIO())):
                return cli.main(['plan','cpt','--no-benchmark','--batch-size','2',*flags])

        adjusted = raw()
        self.assertEqual((adjusted['max_length'], adjusted['batch_size']), (512,2))
        self.assertEqual(configs_trace, [(4096,2,'adafactor'), (2048,2,'adafactor'), (1024,2,'adafactor'), (512,2,'adafactor')])
        explicit = raw('--max-length','2048')
        self.assertEqual(explicit['requested_max_length'],2048)
        self.assertNotIn('recommended_usage', explicit)
        self.assertEqual(explicit['alternative_settings'], dict(max_length=512,batch_size=2))

    def test_explicit_pipeline_never_returns_non_mp_layout(self):
        pair = (card(0, 64),card(1, 64))
        choices = list(plan.layouts(pair, self.budget, goal='throughput', optimizer='adafactor',
                                    batch_size=1, max_length=128, nccl=True, pipeline=True))
        self.assertTrue(choices)
        self.assertTrue(all(c.mode == 'split' and c.mp_pipeline for c in choices))

    def test_token_batching_excludes_pipeline_from_automatic_layouts(self):
        pair = (card(0, 64), card(1, 64))
        legacy = list(plan.layouts(pair, self.budget, goal='throughput', optimizer='adafactor',
                                   batch_size=1, max_length=128, nccl=True))
        planned = list(plan.layouts(pair, self.budget, goal='throughput', optimizer='adafactor',
                                    batch_size=1, max_length=128, nccl=True, token_batching=True))
        self.assertTrue(any(c.mp_pipeline for c in legacy))
        self.assertTrue(planned)
        self.assertTrue(all(not c.mp_pipeline for c in planned))

    def test_global_token_budget_memory_shape_uses_each_layout_world(self):
        gpus = [card(0, 64), card(1, 64)]
        budgets = dict(self.budget, parameters=100, config={})
        estimates = []

        def estimate(shape, states, **kwargs):
            estimates.append((kwargs['mode'], len(states), kwargs['max_length']))
            return (Peak(GIB, GIB, GIB),) * len(states)

        with (patch.dict(sys.modules, {'torch': SimpleNamespace(optim=SimpleNamespace(Muon=object()))}),
              patch.object(plan, 'detect', return_value=(gpus, 2, True, [])),
              patch.object(plan, 'model_budget', return_value=(qwen.BASE_REVISION, budgets)),
              patch.object(plan, 'estimate', side_effect=estimate),
              redirect_stdout(io.StringIO())):
            result = cli.main(['plan', 'cpt', '--parallelism', 'ddp', '--optimizer', 'adafactor',
                               '--packing', 'bfd', '--token-budget', '8192', '--token-budget-scope', 'global',
                               '--gradient-accumulation', '8', '--max-length', '2048',
                               '--no-benchmark', '--json'])
        self.assertEqual(result['batching']['token_budget'], 512)
        self.assertTrue(estimates)
        self.assertTrue(all(mode == 'ddp' and world == 2 and length == 2048
                            for mode, world, length in estimates), estimates)

    def test_single_by_default_and_ddp_for_throughput(self):
        cards = [card(0, 22), card(1, 23)]
        self.assertEqual(self.select(cards).mode, 'single')
        self.assertEqual(self.select(cards, goal='throughput').mode, 'ddp')
        self.assertEqual(self.select(cards, goal='throughput', nccl=False).mode, 'single')
        self.assertEqual(self.select([cards[0], card(1, 23, False)], goal='throughput').mode, 'single')

    def test_fused_ce_candidates_require_explicit_opt_in(self):
        from training import plan_search

        baseline = dict(backend='chunked', chunk_size=256)
        args = SimpleNamespace(goal='throughput', loss_backend=None, logit_chunk_size=None,
                               mtp=False, compare_fused=False)
        installed = dict(installed=True, version='fixture')
        with patch.object(plan_search.ce, 'fused_availability', return_value=installed):
            self.assertFalse(any(p['backend'] == 'fused' for p in plan_search.policies(args, baseline, 2048, 1)))
            args.compare_fused = True
            choices = plan_search.policies(args, baseline, 2048, 1)
            self.assertIn(dict(backend='fused', liger_version='fixture', chunk_mem_const='auto'), choices)
            args.loss_backend = 'standard'
            baseline = dict(backend='standard')
            self.assertEqual([p['backend'] for p in plan_search.policies(args, baseline, 2048, 1)],
                             ['standard', 'fused'])
            args.loss_backend = 'fused'
            baseline = dict(backend='fused', liger_version='fixture')
            self.assertEqual(plan_search.policies(args, baseline, 2048, 1), [baseline])
            baseline = dict(backend='fused')
            self.assertEqual(plan_search.policies(args, baseline, 2048, 1), [baseline])
        args.loss_backend = 'standard'
        baseline = dict(backend='standard')
        with patch.object(plan_search.ce, 'fused_availability',
                          return_value=dict(installed=False, version=None, reason='missing')):
            self.assertFalse(any(p['backend'] == 'fused' for p in plan_search.policies(args, baseline, 2048, 1)))

    def test_explicit_chunked_keeps_the_full_projection_candidate(self):
        from training import plan_search

        args = SimpleNamespace(goal='throughput', loss_backend='chunked', logit_chunk_size=None,
                               mtp=False, compare_fused=False)
        baseline = dict(backend='chunked', chunk_size=256)
        for length, size in ((256, 256), (512, 512), (2048, 2048), (2049, 2048)):
            with self.subTest(length=length):
                choices = plan_search.policies(args, baseline, length, 1)
                self.assertIn(dict(backend='chunked', chunk_size=size), choices)
                self.assertFalse(any(policy['backend'] == 'standard' for policy in choices))
        choices = plan_search.policies(args, baseline, 2050, 1)
        self.assertIn(dict(backend='chunked', chunk_size=2048), choices)

    def test_compare_fused_requires_measured_throughput_trials(self):
        cases = [
            (['--goal', 'fit', '--compare-fused'], '--compare-fused requires --goal throughput'),
            (['--goal', 'throughput', '--compare-fused', '--no-benchmark'],
             '--compare-fused requires synthetic trials'),
            (['--goal', 'throughput', '--compare-fused', '--mixed-precision', 'fp16'],
             '--compare-fused requires BF16 or FP32'),
        ]
        for flags, message in cases:
            with (self.subTest(flags=flags), redirect_stderr(io.StringIO()) as err,
                  self.assertRaises(SystemExit) as outcome):
                cli.main(['plan', 'cpt', *flags])
            self.assertEqual(outcome.exception.code, 2)
            self.assertIn(message, err.getvalue())

    def test_fused_unavailable_note_matches_explicit_request(self):
        missing = dict(backend='fused', installed=False, version=None, reason='liger-kernel is not installed')
        for backend, wording in ((None, 'was not benchmarked'), ('fused', 'is unavailable')):
            flags = ['plan', '--json', '--goal', 'throughput', '--compare-fused']
            if backend:
                flags.extend(('--loss-backend', backend))
            out = io.StringIO()
            with (self.subTest(backend=backend),
                  patched_torch(SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))),
                  patch.object(plan.ce, 'fused_availability', return_value=missing), redirect_stdout(out)):
                doc = cli.main(flags)
            self.assertIn(f'Liger fused CE {wording}', ' '.join(doc['notes']))

    def test_measured_throughput_gates_vram_and_compares_matching_precision(self):
        a, b = card(0, 16), card(1, 16)
        mem = (Peak(7*GIB, 9*GIB, GIB),) * 2
        mp, fsdp = (plan.Layout(mode, (a,b), mem) for mode in ('split', 'fsdp2'))
        bad = plan.Layout('fsdp2', (a,b), (Peak(20*GIB, 20*GIB, GIB),) * 2)
        ddp = plan.Layout('ddp', (a,b), mem, 'fp16')
        args = SimpleNamespace(goal='throughput', stage='cpt', model=qwen.BASE_ID, architecture='dualloop',
                               optimizer='adafactor', max_length=2048, batch_size=1)
        self.assertEqual(plan.choose([mp, fsdp, ddp], 'throughput'), ddp)
        budget = dict(config={'vocab_size': 248320}, parameters=1000000)
        p = lambda rate: dict(status='passed', tokens_per_second=rate)
        with (patch.object(plan_benchmark, 'worker_command', side_effect=[p(220), p(310)]) as worker,
              patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '2,4'}), redirect_stderr(io.StringIO())):
            chosen, report = plan.compare_layouts(args, mp, [mp, fsdp], budget, 2)
        self.assertEqual(chosen, fsdp)
        self.assertEqual(report['decision'], 'faster')
        self.assertEqual([x['mode'] for x in report['runs']], ['split', 'fsdp2'])
        self.assertTrue(all(c.args[1] == '2,4' and c.kwargs['payload']['max_length'] == 2048
                            and c.kwargs['payload']['optimizer'] == 'adafactor' for c in worker.call_args_list))
        with patch.object(plan_benchmark, 'worker_command', return_value=p(400)) as worker:
            chosen, report = plan.compare_layouts(args, ddp, [ddp, mp, fsdp], budget, 2)
        self.assertEqual(chosen, ddp)
        self.assertEqual([x['mode'] for x in report['runs']], ['ddp'])
        self.assertEqual(worker.call_args.kwargs['payload']['mixed_precision'], 'fp16')
        with patch.object(plan_benchmark, 'worker_command', side_effect=AssertionError('unexpected trial')):
            self.assertEqual(plan.compare_layouts(args, mp, [mp, bad], budget, 2), (mp, None))
            args.no_benchmark = True
            self.assertEqual(plan.compare_layouts(args, mp, [mp, fsdp], budget, 2), (mp, None))
        args.no_benchmark = False
        with redirect_stderr(io.StringIO()):
            for responses, expected, decision in (
                ([p(299), p(302)], fsdp, 'near_tie'),
                ([dict(status='oom'), p(302)], fsdp, 'only_completed'),
                ([dict(status='oom'), dict(status='timeout')], None, 'failed'),
            ):
                with patch.object(plan_benchmark, 'worker_command', side_effect=responses):
                    actual, report = plan.compare_layouts(args, mp, [mp, fsdp], budget, 2)
                self.assertEqual((actual, report['decision']), (expected, decision))

    def test_public_plan_recommends_only_a_successful_measured_layout(self):
        cards = [card(0, 64), card(1, 64)]
        peaks = (Peak(7 * GIB, 9 * GIB, GIB),) * 2
        modes = [plan.Layout('ddp', tuple(cards), peaks),
                 plan.Layout('split', tuple(cards), peaks),
                 plan.Layout('split', tuple(cards), peaks, mp_pipeline=True),
                 plan.Layout('fsdp2', tuple(cards), peaks)]

        def run(responses, *tail):
            config = dict(self.budget, config={}, parameters=100)
            stdout = io.StringIO()
            with (patched_torch(SimpleNamespace(optim=SimpleNamespace())),
                  patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0,1'}),
                  patch.object(plan, 'detect', return_value=(cards, 2, True, [])),
                  patch.object(plan, 'model_budget', return_value=(qwen.MODEL_REVISION, config)),
                  patch.object(plan, 'layouts', side_effect=lambda *a, **_kw: iter(modes)),
                  patch.object(plan_benchmark, 'worker_command', side_effect=responses) as worker,
                  redirect_stdout(stdout)):
                cli.main(['plan', 'cpt', '--goal', 'throughput', '--search', 'thorough', '--optimizer', 'adafactor',
                          '--batch-size', '1', '--max-length', '128', '--json', *tail])
            return json.loads(stdout.getvalue()), worker.call_args_list

        def result(rate):
            return dict(status='passed', tokens_per_second=rate)

        # A failed collective gives a viable serial MP family its first
        # turn before more collective layouts. Preserve the same per-layout
        # simulated rates: serial 300, FSDP2 220, pipeline 250.
        doc, calls = run([dict(status='failed', error='NCCL failed'), result(300), result(220), result(250)])
        self.assertEqual([(x.kwargs['payload']['mode'], x.kwargs['payload']['mp_pipeline']) for x in calls],
                         [('ddp', False), ('split', False), ('fsdp2', False), ('split', True)])
        self.assertEqual(doc['parallelism'], 'mp')
        self.assertEqual(doc['layout_options'][0]['status'], 'trial_failed')
        self.assertIn('--parallelism mp', doc['recommended_usage'])

        doc, _ = run([result(296), result(300), result(220), result(210)])
        self.assertEqual(doc['parallelism'], 'fsdp2')
        self.assertEqual(doc['benchmark']['decision'], 'near_tie')

        doc, calls = run([dict(status='oom')] * 4)
        self.assertEqual(len(calls), 4)
        self.assertIsNone(doc['recommendation'])
        self.assertNotIn('recommended_usage', doc)

        doc, calls = run([], '--no-benchmark')
        self.assertFalse(calls)
        self.assertEqual(doc['parallelism'], 'ddp')
        self.assertNotIn('benchmark', doc)

    def test_pipeline_has_a_memory_gate_and_unselected_reasons(self):
        cards = (card(0, 13), card(1, 13))
        opts = dict(goal='throughput', optimizer='adafactor', batch_size=1, max_length=768, nccl=True)
        layouts = list(plan.layouts(cards, self.budget, **opts))
        mp = next(x for x in layouts if x.mode == 'split' and x.cards == cards and not x.mp_pipeline)
        pipeline = next(x for x in layouts if x.mode == 'split' and x.cards == cards and x.mp_pipeline)
        self.assertTrue(all(a.required < b.required for a,b in zip(mp.peaks,pipeline.peaks,strict=True)))
        args = SimpleNamespace(goal='throughput', mixed_precision='auto', mp_pipeline=None, no_benchmark=False)
        fsdp = plan.Layout('fsdp2', cards, mp.peaks)
        ddp = plan.Layout('ddp', cards, (Peak(17*GIB, 19*GIB, GIB),) * 2)
        comparison = dict(runs=[
            dict(mode='split', mp_pipeline=True, status='passed', tokens_per_second=250),
            dict(mode='split', mp_pipeline=False, status='passed', tokens_per_second=200),
            dict(mode='fsdp2', mp_pipeline=False, status='oom', error='CUDA out of memory'),
        ])
        options = plan.layout_options(args, [mp,pipeline,fsdp,ddp], pipeline, comparison, nccl=True, cards=cards)
        self.assertEqual([option['status'] for option in options],
                         ['insufficient_vram','selected','slower','trial_failed'])
        out = io.StringIO()
        with redirect_stdout(out):
            plan.print_other_options(dict(layout_options=options))
        self.assertEqual(out.getvalue(), 'Not chosen: DDP (VRAM); MP serial (slower); FSDP2 (trial VRAM OOM).\n')

    def test_pipeline_benchmarks_serial_baseline_and_does_not_promise_its_win(self):
        cards = (card(0, 16), card(1, 16))
        peaks = (Peak(6*GIB, 8*GIB, GIB),) * 2
        serial = plan.Layout('split', cards, peaks)
        pipeline = plan.Layout('split', cards, peaks, mp_pipeline=True)
        args = SimpleNamespace(goal='throughput', stage='cpt', model=qwen.BASE_ID, architecture='dualloop',
                               optimizer='adafactor', max_length=1024, batch_size=1, gdn_compile_workers=3)
        with (patch.object(plan_benchmark, 'worker_command', side_effect=[
               dict(status='passed', tokens_per_second=400),
               dict(status='passed', tokens_per_second=350)]) as worker, redirect_stderr(io.StringIO())):
            choice, comparison = plan.compare_layouts(args, pipeline, [serial, pipeline],
                                                         dict(config={}, parameters=1000), 2)
        self.assertTrue(all(c.kwargs['payload']['gdn_compile_workers'] == 3 for c in worker.call_args_list))
        self.assertIs(choice, serial)
        self.assertEqual(comparison['decision'], 'faster')
        self.assertEqual([c.kwargs['payload']['mp_pipeline'] for c in worker.call_args_list], [False, True])

    def test_pipeline_scheduler_bounds_lookahead_preserves_order(self):
        trace = []
        def launch(slot, items):
            trace.append(('decode', slot, items))
            return items
        def finish(slot, items):
            trace.append(('backward', slot, items))
        mp_pipeline.schedule(range(5), launch, finish)
        self.assertEqual(trace, [
            ('decode', 0, 0), ('decode', 1, 1),
            ('backward', 0, 0), ('decode', 0, 2),
            ('backward', 1, 1), ('decode', 1, 3),
            ('backward', 0, 2), ('decode', 0, 4),
            ('backward', 1, 3), ('backward', 0, 4),
        ])
        # A final single-item or empty queue also drains correctly.
        trace.clear()
        mp_pipeline.schedule([0], launch, finish)
        self.assertEqual(trace, [('decode',0,0),('backward',0,0)])
        trace.clear()
        mp_pipeline.schedule([], launch, finish)
        self.assertEqual(trace, [])

    @unittest.skipUnless(find_spec('torch'), 'requires the CPU training stack')
    def test_full_graph_pipeline_uses_one_stream_per_device_and_preserves_gradients(self):
        import copy
        import weakref
        import torch

        waits, lifetimes = [], []

        class Stream:
            def __init__(self, device):
                self.device = device

            def wait_stream(self, other):
                waits.append((self, other))

        class Cuda:
            def __init__(self):
                self.active = {torch.device(f'cuda:{i}'): Stream(torch.device(f'cuda:{i}')) for i in range(2)}
                self.created = []

            def Stream(self, *, device):
                result = Stream(device)
                self.created.append(result)
                return result

            def current_stream(self, device):
                return self.active[device]

            @contextmanager
            def stream(self, stream):
                previous = self.active[stream.device]
                self.active[stream.device] = stream
                try:
                    yield
                finally:
                    self.active[stream.device] = previous

            def device(self, _):
                return nullcontext()

        cuda = Cuda()
        caller = tuple(cuda.active.values())
        pipeline = mp_pipeline.Pipeline(SimpleNamespace(cuda=cuda, device=torch.device, is_tensor=torch.is_tensor))
        self.assertEqual(len(cuda.created), len(caller))
        # The real CPU autograd graph shares a tied parameter across all live
        # flights; fake CUDA contexts observe stream ownership, not GPU math.
        model = torch.nn.Module()
        model.embed = torch.nn.Embedding(7, 4)
        model.decoder = torch.nn.Linear(4, 4)
        model.lm_head = torch.nn.Linear(4, 7, bias=False)
        model.lm_head.weight = model.embed.weight
        serial = copy.deepcopy(model)
        groups = [[SimpleNamespace(prompt=[i], target=[(i + 1) % 7])] for i in range(5)]
        def decode(m, rows, _pad, _device):
            ids = torch.tensor([r.prompt for r in rows])
            labels = torch.tensor([r.target for r in rows]).flatten()
            hidden = m.decoder(m.embed(ids)).reshape(-1, 4)
            if m is model:
                self.assertEqual(tuple(cuda.active.values()), pipeline.compute)
                lifetimes.append(weakref.ref(hidden))
            return hidden, None, labels

        def project(m, decoded, _lengths):
            if m is model:
                self.assertEqual(tuple(cuda.active.values()), pipeline.compute)
            h, _, labels = decoded
            return torch.nn.functional.cross_entropy(m.lm_head(h), labels, reduction='sum')

        expected = 0.
        for rows in groups:
            loss = project(serial, decode(serial, rows, 0, None), (1,)) / len(groups)
            loss.backward()
            expected += loss.detach()
        recorded = []
        scaler = SimpleNamespace(scale=lambda x: x)
        with (patch.object(mp_pipeline, 'decoder_batch', new=decode),
              patch.object(mp_pipeline, 'projection_loss', new=project),
              patch.object(torch.Tensor, 'record_stream', new=lambda _t, st: recorded.append(st))):
            actual = pipeline.backward(model, groups, 0, len(groups), scaler)
            self.assertIsNone(actual.grad_fn)
            torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
            self.assertTrue(all(ref() is None for ref in lifetimes))
            self.assertEqual(tuple(cuda.active.values()), caller)
            self.assertEqual(recorded, [caller[0]])
            self.assertEqual(waits, [*zip(pipeline.compute, caller), *zip(caller, pipeline.compute)])
            for a, b in zip(serial.parameters(), model.parameters(), strict=True):
                torch.testing.assert_close(a.grad, b.grad, rtol=0., atol=0.)
            for m in (serial, model):
                torch.optim.SGD(m.parameters(), lr=.01).step()
            for a, b in zip(serial.parameters(), model.parameters(), strict=True):
                torch.testing.assert_close(a, b, rtol=0., atol=0.)
            waits.clear()
            with patch.object(mp_pipeline, 'projection_loss', side_effect=RuntimeError('fixture error')):
                with self.assertRaisesRegex(RuntimeError, 'fixture error'):
                    pipeline.backward(model, groups, 0, len(groups), scaler)
            self.assertEqual(tuple(cuda.active.values()), caller)
            self.assertEqual(waits, [*zip(pipeline.compute, caller), *zip(caller, pipeline.compute)])

    def test_probes_are_isolated_and_compare_tokens_not_step_time(self):
        gpus = (card(0, 16), card(1, 16))
        payload = dict(parameters=1000)
        marker = plan_benchmark.MARKER + '{"tokens_per_step": 2048, "step_seconds": [1.5, 2.5]}'
        fake = SimpleNamespace(returncode=0, communicate=lambda **_: (marker, None))
        for mode in ('ddp', 'fsdp2'):
            with (self.subTest(mode=mode),
                  patch.object(plan_benchmark.os, 'sysconf', side_effect=AssertionError('RAM preflight must not gate a trial')),
                  patch.object(plan_benchmark.subprocess, 'Popen', return_value=fake) as popen):
                layout = plan.Layout(mode, gpus, ())
                result = plan_benchmark.worker_command(layout, '3,5', payload=payload)
                self.assertEqual(result['tokens_per_second'], 1024)
                self.assertIn('--nproc-per-node=2', popen.call_args.args[0])
                self.assertIn('--standalone', popen.call_args.args[0])
                self.assertIn('--local-addr=127.0.0.1', popen.call_args.args[0])
                self.assertTrue(popen.call_args.kwargs['start_new_session'])
                self.assertEqual(popen.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '3,5')
                self.assertEqual(popen.call_args.kwargs['env']['HF_HUB_OFFLINE'], '1')

    def test_trial_reports_real_cpu_ram_cuda_vram_and_killed_workers_separately(self):
        layout = plan.Layout('fsdp2', (card(0, 16), card(1, 16)), ())
        for code, message, expected in (
                (1, "DefaultCPUAllocator: cannot allocate memory", 'host_oom'),
                (1, 'torch.OutOfMemoryError: CUDA out of memory', 'oom'),
                (-9, '', 'terminated'),
                (1, 'Signal 9 (SIGKILL) received by process 471', 'terminated'),
                (1, 'Warning: FP16 can overflow.\nTypeError: unexpected keyword argument', 'failed'),
                (1, 'FloatingPointError: Persistent FP16 overflow', 'nonfinite')):
            proc = SimpleNamespace(returncode=code, communicate=lambda **_: (message, None))
            with patch.object(plan_benchmark.subprocess, 'Popen', return_value=proc):
                result = plan_benchmark.worker_command(layout, '0,1', payload={})
            self.assertEqual(result['status'], expected)

    def test_explicit_plan_modes_only_emit_the_new_request_or_no_command(self):
        def run(mode, devices, *tail):
            out = io.StringIO()
            fixture = SimpleNamespace(optim=SimpleNamespace())
            with (patched_torch(fixture),
                  patch.object(plan, 'detect', return_value=(devices, len(devices), True, [])),
                  patch.object(plan, 'model_budget', return_value=(
                      qwen.MODEL_REVISION, dict(self.budget, parameters=100, config={}))),
                  patch.object(plan_benchmark, 'worker_command',
                               return_value=dict(status='passed', tokens_per_second=200)) as worker,
                  patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ','.join(str(i) for i in range(len(devices)))}),
                  redirect_stdout(out)):
                cli.main(['plan', 'cpt', '--parallelism', mode, '--optimizer', 'adafactor',
                          '--batch-size', '1', '--max-length', '128', '--json', *tail])
            result = json.loads(out.getvalue())
            if mode == 'ddp' and result['recommendation']:
                worker.assert_called_once()
                self.assertEqual(worker.call_args.args[0].mode, 'ddp')
                self.assertEqual(len(worker.call_args.args[0].cards), 3)
                self.assertEqual(result['benchmark']['runs'][0]['status'], 'passed')
            return result
        devices = [card(i, 32) for i in range(4)]
        for mode in ('ddp', 'fsdp2', 'mp', 'mp-pipeline'):
            with self.subTest(mode=mode):
                tail = ('--nproc', '3') if mode in ('ddp', 'fsdp2') else ()
                doc = run(mode, devices, *tail)
                tokens = shlex.split(doc['recommended_usage'])
                self.assertEqual(doc['requested_parallelism'], mode)
                self.assertEqual(tokens[tokens.index('--parallelism') + 1], mode)
                self.assertTrue(set(tokens).isdisjoint({'--fsdp2','--ddp','--split-model',
                                                        '--mp-pipeline','--no-mp-pipeline'}))
                if tail:
                    self.assertEqual(tokens[tokens.index('--nproc') + 1], '3')
                    self.assertEqual(len(doc['selected_gpus']), 3)
        small = [card(i, 13) for i in range(2)]
        doc = run('ddp', small)
        self.assertIsNone(doc['recommendation'])
        self.assertEqual(doc['closest_layout']['mode'], 'ddp')
        self.assertNotIn('recommended_usage', doc)
        doc = run('fsdp2', small, '--nproc', '3')
        self.assertIsNone(doc['recommendation'])
        self.assertIn('needs 3 readable CUDA GPUs', doc['reason'])

    def test_wrapped_benchmark_failure_reports_the_worker_cause_and_hides_it_in_summary(self):
        layout = plan.Layout('split', (card(0, 16), card(1, 16)), ())
        cause = "TypeError: create_causal_mask() got an unexpected keyword argument 'cache'"
        child = (plan_benchmark.ERROR_MARKER + json.dumps({
            'rank': 0, 'detail': 'Running warm-up update: ' + cause
        }) + '\nTraceback (most recent call last):\nChildFailedError: trainer did not complete\n')
        proc = SimpleNamespace(returncode=1, communicate=lambda **_: (child, None))
        with patch.object(plan_benchmark.subprocess, 'Popen', return_value=proc):
            result = plan_benchmark.worker_command(layout, '0,1', payload={})
        self.assertEqual(result['status'], 'failed')
        self.assertIn(cause, result['detail'])
        self.assertNotIn('ChildFailedError', result['detail'])
        doc = dict(gpus=[], notes=[], recommendation=None, reason='No split layout completed.',
                   benchmark=dict(runs=[dict(mode='split', mp_pipeline=True, gpus=[0, 1],
                                             mixed_precision='off', tf32=False, **result)]),
                   layout_options=[dict(mode='split', mp_pipeline=True, status='trial_failed')])
        short, verbose = io.StringIO(), io.StringIO()
        with redirect_stdout(short):
            plan.print_report(doc)
        with redirect_stdout(verbose):
            plan.print_report(doc, details=True)
        self.assertNotIn(cause, short.getvalue())
        self.assertIn('Use --details', short.getvalue())
        self.assertIn('MP pipeline: CUDA devices', verbose.getvalue())
        self.assertIn(cause, verbose.getvalue())
        self.assertNotIn('Use --details', verbose.getvalue())

    def test_worker_diagnostic_is_bounded_and_recommends_pinned_interpreter(self):
        with patch.object(plan_benchmark, 'version', return_value='5.99.0'), \
                patch.object(plan_benchmark, 'expected_transformers', return_value='5.27.1'):
            error = TypeError("create_causal_mask() got an unexpected keyword argument 'cache'")
            detail = plan_benchmark.exception_diagnostic(error, 'Running warm-up update')['detail']
        self.assertIn("keyword argument 'cache'", detail)
        self.assertIn('Transformers: 5.99.0 (KAI pins 5.27.1)', detail)
        self.assertIn('.venv/bin/python kai plan', detail)
        raw = '\x1b[31mRuntimeError: hf_abcd1234567890000000000000000\x1b[0m ' + 'A' * 4000
        bounded = plan_benchmark.worker_detail(raw)
        self.assertNotIn('\x1b', bounded)
        self.assertNotIn('hf_abcd', bounded)
        self.assertIn('[redacted]', bounded)
        self.assertLessEqual(len(bounded), plan_benchmark.DETAIL_CHARS)
        self.assertIn('RuntimeError: meaningful failure', plan_benchmark.worker_detail(
            'Traceback (most recent call last):\n  File "trainer.py", line 5\n'
            'RuntimeError: meaningful failure\nChildFailedError: generic wrapper'))

    def test_split_trial_deadlines_start_measurement_only_after_warmup(self):
        def phase(name, *, at, completed=None, timing=False):
            return plan_benchmark.PHASE_MARKER + json.dumps(
                dict(name=name, at=at, completed=completed, timing=timing)) + '\n'

        def simulate(events, *, finish=None, startup=9, timeout=3):
            clock = [0.]
            class Worker:
                def communicate(self, timeout):
                    target = clock[0] + timeout
                    if finish is not None:
                        target = min(finish, target)
                    clock[0] = target
                    out = ''.join(line for at, line in events if at <= target)
                    if finish is not None and target == finish:
                        return out, None
                    raise subprocess.TimeoutExpired('synthetic fixture', timeout, output=out.encode())

            def kill():
                stopped.append(clock[0])
                return ''.join(line for at, line in events if at <= clock[0])

            stopped, display = [], io.StringIO()
            with patch.object(plan_benchmark, 'perf_counter', side_effect=lambda: clock[0]), redirect_stderr(display):
                progress = plan.CommandProgress('Plan', 4)
                progress.stage(4, 'Layout trials', 'Trial 1/2 MP serial')
                output, failure = plan_benchmark.wait_for_trial(
                    Worker(), kill, started=0, startup_timeout=startup, timeout=timeout, show_progress=progress.update)
            return output, failure, stopped, display.getvalue()

        setup = phase('Creating the synthetic model and checking kernels', at=1)
        warm = phase('Running warm-up', at=4, completed=0)
        ready = phase('Measuring update 1/2', at=8, completed=1, timing=True)
        complete = phase('Finished trial', at=10, completed=3)
        output, failure, stopped, display = simulate([(1,setup),(4,warm),(8,ready),(10,complete)], finish=10)
        self.assertIsNone(failure)
        self.assertFalse(stopped)
        self.assertIn('Finished trial', output)
        warm_display = next(line for line in display.splitlines() if 'Running warm-up' in line)
        self.assertNotIn('timed updates', warm_display)
        self.assertIn('0/2 timed updates', display)
        self.assertIn('2/2 timed updates', display)

        _, failure, stopped, display = simulate([(1,setup),(4,warm),(8,ready)])
        self.assertEqual(stopped, [11])
        self.assertEqual(failure['timeout_phase'], 'measurement')
        self.assertEqual(failure['last_stage'], 'Measuring update 1/2')
        self.assertNotIn('2/2 timed updates', display)

        _, failure, stopped, display = simulate([(1,setup),(4,warm)])
        self.assertEqual(stopped, [9])
        self.assertEqual(failure['timeout_phase'], 'startup')
        self.assertIn('startup/warm-up limit', failure['error'])
        self.assertNotIn('2/2 timed updates', display)

    def test_real_subprocess_phase_marker_survives_timeout_polling(self):
        code = """
import json, sys, time
def phase(name, **kw):
    print(sys.argv[1] + json.dumps(dict(name=name, at=time.perf_counter(), **kw)), flush=True)
phase('Preparing test worker')
time.sleep(1.0)
phase('Measuring test update', timing=True, completed=1)
time.sleep(0.05)
phase('Done', completed=3)
print('result-marker', flush=True)
"""
        from time import perf_counter
        started = perf_counter()
        proc = subprocess.Popen([sys.executable, '-c', code, plan_benchmark.PHASE_MARKER],
                                stdout=subprocess.PIPE, text=True)
        buf = io.StringIO()
        try:
            with patch.object(plan_benchmark, 'POLL_SECONDS', .1), redirect_stderr(buf):
                progress = plan.CommandProgress('Plan', 4)
                progress.stage(4, 'Layout trials', 'Trial fixture')
                output, failure = plan_benchmark.wait_for_trial(
                    proc, lambda: (proc.kill(), proc.communicate()[0])[1],
                    started=started, startup_timeout=5, timeout=.75, show_progress=progress.update)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
        self.assertIsNone(failure)
        self.assertIn('result-marker', output)
        self.assertIn('Preparing test worker', buf.getvalue())
        self.assertIn('2/2 timed updates', buf.getvalue())

    def test_plan_bounds_benchmark_deadlines(self):
        for flag in ('--benchmark-startup-timeout', '--benchmark-timeout'):
            err = io.StringIO()
            with self.subTest(flag=flag), redirect_stderr(err), self.assertRaises(SystemExit):
                cli.main(['plan', flag, '0'])
            self.assertIn('at least one second', err.getvalue())

    def test_t4_dual_goes_to_split_not_ddp(self):
        t4 = [card(0, 13.9, False, 'Tesla T4'), card(1, 14.2, False, 'Tesla T4')]
        for goal in ('fit', 'throughput'):
            choice = self.select(t4, goal=goal)
            self.assertEqual(choice.mode, 'split')
            self.assertGreaterEqual(choice.spare, 0)
        muon = self.select(t4, optimizer='muon')
        self.assertEqual(muon.mode, 'split')
        self.assertEqual(muon.muon_compute_dtype, 'fp32')

    def test_precision_plan_prefers_bf16_and_detects_tf32_independently(self):
        args = dict(goal='fit', optimizer='adafactor', batch_size=1, max_length=128, nccl=True)
        bf16 = plan.recommend([card(0, 23)], self.budget, **args)
        self.assertEqual((bf16.mixed_precision, bf16.tf32), ('bf16', True))
        strict = plan.recommend([card(0, 23)], self.budget, **args, mixed_precision='off', tf32='off')
        self.assertEqual((strict.mixed_precision, strict.tf32), ('off', False))
        t4 = [card(0, 23, False)]
        choice = plan.recommend(t4, self.budget, **args, stage='sft')
        self.assertEqual((choice.mixed_precision, choice.tf32), ('off', False))
        self.assertIsNone(plan.recommend(t4, self.budget, **args, mixed_precision='bf16'))
        self.assertIsNone(plan.recommend(t4, self.budget, **args, tf32='on'))

    def test_fp16_fallback_is_cpt_only_and_never_suggested_for_fsdp2(self):
        caps = precision.Capabilities(bf16=False, fp16=True, tf32=False)
        self.assertEqual(precision.plan_modes(caps, 'auto', 'cpt', sharded=False), ('off', 'fp16'))
        self.assertEqual(precision.plan_modes(caps, 'auto', 'sft', sharded=False), ('off',))
        self.assertEqual(precision.plan_modes(caps, 'fp16', 'sft', sharded=False), ('fp16',))
        self.assertEqual(precision.plan_modes(caps, 'fp16', 'sft', sharded=True), ())
        cards = [card(0, 14, False), card(1, 14, False)]
        base = dict(goal='fit', optimizer='adafactor', batch_size=1, max_length=128, nccl=True)
        choices = list(plan.layouts(cards, self.budget, **base))
        self.assertTrue(any(x.mixed_precision == 'fp16' for x in choices))
        self.assertTrue(all(x.mixed_precision != 'fp16' for x in choices if x.mode == 'fsdp2'))
        single = [x for x in choices if x.mode == 'single' and x.cards[0].index == 0]
        estimate = {x.mixed_precision: x.peaks[0].backward for x in single}
        self.assertNotEqual(estimate['fp16'], estimate['off'])

    def test_tf32_honors_explicit_environment_disablement(self):
        c = precision.Capabilities(True, True, True)
        with patch.dict(os.environ, NVIDIA_TF32_OVERRIDE='0'):
            self.assertFalse(precision.resolve_tf32(c, 'auto'))
            with self.assertRaisesRegex(ValueError, 'NVIDIA_TF32_OVERRIDE'):
                precision.resolve_tf32(c, 'on')
        with patch.dict(os.environ, {'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE': '1', 'NVIDIA_TF32_OVERRIDE': '1'}):
            with self.assertRaisesRegex(ValueError, 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'):
                precision.resolve_tf32(c, 'off')

    def test_runtime_toggles_amp_and_tf32_independently(self):
        mm, conv = SimpleNamespace(fp32_precision='ieee'), SimpleNamespace(fp32_precision='ieee')
        torch = SimpleNamespace(float32='torch.float32', bfloat16='torch.bfloat16', float16='torch.float16',
                                backends=SimpleNamespace(cuda=SimpleNamespace(matmul=mm),
                                                         cudnn=SimpleNamespace(conv=conv)))
        device = SimpleNamespace(type='cuda', index=0)
        hw = {}
        args = SimpleNamespace(mixed_precision='off', tf32='on', stage='cpt')
        with (patch.object(precision, 'capable', return_value=precision.Capabilities(True, True, True)),
              patch.dict(os.environ, {'NVIDIA_TF32_OVERRIDE': '1', 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE': '0'}),
              redirect_stderr(io.StringIO())):
            self.assertEqual(precision.runtime(torch, args, device, hw), torch.float32)
            self.assertEqual((mm.fp32_precision, conv.fp32_precision), ('tf32', 'tf32'))
            self.assertEqual(hw['tf32'], dict(matmul=True, convolution=True))
            args.mixed_precision, args.tf32 = 'bf16', 'off'
            self.assertEqual(precision.runtime(torch, args, device, hw), torch.bfloat16)
            self.assertEqual((mm.fp32_precision, conv.fp32_precision), ('ieee', 'ieee'))
            self.assertEqual(hw['tf32'], dict(matmul=False, convolution=False))

    def test_plan_fp16_outputs_warning_and_explicit_precision_flags(self):
        cards = [card(0, 30, False)]
        with (patch.object(plan, 'detect', return_value=(cards, 1, False, [])),
              patch.object(plan, 'model_budget', return_value=(qwen.BASE_REVISION, dict(self.budget, parameters=1))),
              patched_torch(SimpleNamespace())):
            out = io.StringIO()
            with redirect_stdout(out):
                cli.main(['plan','sft','--data','data/sft','--mixed-precision','fp16','--tf32','off'])
        result = out.getvalue()
        self.assertIn('--mixed-precision fp16 --tf32 off', result)
        self.assertIn(precision.BF16_WARNING, result)
        self.assertIn('FP16 can overflow', result)
        self.assertIn('TF32: off', result)

    def test_all_optimizers_can_recommend_fsdp_without_swapping_optimizer(self):
        b = dict(self.budget, single=(22*GIB, 2*GIB), split=((14*GIB, 2*GIB), (15*GIB, GIB // 8)),
                 muon_masks=(True,))
        pair = [card(0, 13), card(1, 13)]
        for optimizer in ('adamw', 'adafactor', 'muon'):
            with self.subTest(optimizer=optimizer):
                choice = self.select(pair, optimizer=optimizer, budget=b)
                self.assertEqual(choice.mode, 'fsdp2')
                self.assertIsNone(self.select(pair, optimizer=optimizer, budget=b, nccl=False))
                args = SimpleNamespace(stage='cpt', architecture='dualloop', model=qwen.BASE_ID, revision=None,
                                       optimizer=optimizer, max_length=128, batch_size=1,
                                       data='data/cpt', output='runs/plan-fixture')
                parts = shlex.split(plan.command(args, qwen.BASE_REVISION, choice, 2, None))
                self.assertEqual(parts[parts.index('--parallelism') + 1], 'fsdp2')
                self.assertNotIn('--fsdp2', parts)
                self.assertEqual(parts[parts.index('--optimizer') + 1], optimizer)

    def test_shard_budget_distinguishes_factored_state_and_gathered_muon_update(self):
        shapes = ((9, 5), (9,), (9, 2, 3))
        adam = fsdp_state(shapes, 2, 'adamw')
        factor = fsdp_state(shapes, 2, 'adafactor')
        muon = fsdp_state(shapes, 2, 'muon', muon_masks=(True, False, False))
        self.assertEqual((adam[0], factor[0], muon[0]), (960, 640, 860))
        self.assertGreater(muon[1], adam[1])

    def test_no_command_below_peak_plus_margin_even_if_floor_passes(self):
        self.assertIsNone(self.select([card(0, 15.9)]))
        self.assertIsNone(self.select([card(0, 16.1)]))
        result = self.select([card(0, 19)])
        self.assertEqual(result.mode, 'single')
        self.assertGreaterEqual(result.spare, 0)
        self.assertIsNone(self.select([card(0, 14), card(1, 14, False)]))

    def test_more_tokens_or_larger_microbatch_raise_required_vram(self):
        cards = [card(0, 18), card(1, 17)]
        def need(length, batch):
            return next(x for x in plan.layouts(cards, self.budget, goal='fit', optimizer='adafactor',
                                                batch_size=batch, max_length=length, nccl=True)
                        if x.mode == 'split')
        a, b, c = need(512, 1), need(1024, 1), need(1024, 2)
        for i in range(2):
            self.assertLess(a.peaks[i].required, b.peaks[i].required)
            self.assertLess(b.peaks[i].required, c.peaks[i].required)
        # The large vocabulary projection runs on the first split card.
        self.assertGreater(c.peaks[0].backward - b.peaks[0].backward,
                           c.peaks[1].backward - b.peaks[1].backward)

    def test_suggestions_prefer_one_parameter_but_can_change_both(self):
        args = SimpleNamespace(goal='fit', optimizer='adafactor', batch_size=8, max_length=2048)
        def alternative(predicate):
            def fits(_cards, _budget, **opts):
                return object() if predicate(opts['max_length'], opts['batch_size']) else None
            with patch.object(plan, 'recommend', side_effect=fits):
                return plan.smaller_settings(args, (), self.budget, True)
        self.assertEqual(alternative(lambda l, b: b <= 4),
                         dict(max_length=2048, batch_size=4))
        self.assertEqual(alternative(lambda l, b: l <= 512),
                         dict(max_length=512, batch_size=8))
        self.assertEqual(alternative(lambda l, b: l <= 1024 and b == 1),
                         dict(max_length=1024, batch_size=1))
        self.assertIsNone(alternative(lambda l, b: False))

    def test_uneven_split_assigns_head_to_card_with_more_room(self):
        cards = [card(0, 11, False), card(1, 16, False)]
        choice = plan.recommend(cards, self.budget, goal='fit', optimizer='adafactor',
                                batch_size=1, max_length=1536, nccl=True)
        self.assertEqual(choice.mode, 'split')
        self.assertEqual(tuple(g.index for g in choice.cards), (1, 0))

    def test_recommended_usage_preserves_cuda_mapping_and_does_not_override_training(self):
        root = Path(self.enterContext(TemporaryDirectory(prefix='kai planner ')))
        used = root / 'already exists'
        used.mkdir()
        destination = str(root / 'chosen path')
        args = SimpleNamespace(stage='cpt', architecture='dualloop', model=qwen.BASE_ID, revision=None,
                               optimizer='adafactor', max_length=128, batch_size=1,
                               data=str(root / 'my 資料'), output=destination)
        choice = plan.Layout('split', (card(1, 15), card(0, 14)), (Peak(8*GIB, 9*GIB, GIB),) * 2)
        tokens = shlex.split(plan.command(args, qwen.BASE_REVISION, choice, 2, '3,5'))
        self.assertEqual(tokens[0], 'CUDA_VISIBLE_DEVICES=5,3')
        self.assertIn(tokens[tokens.index('--parallelism') + 1], ('mp', 'mp-pipeline'))
        self.assertNotIn('--split-model', tokens)
        self.assertNotIn('--no-mp-pipeline', tokens)
        self.assertNotIn('--nproc', tokens)
        self.assertNotIn('--revision', tokens)
        self.assertEqual(tokens[tokens.index('--data')+1], args.data)
        self.assertEqual(tokens[tokens.index('--output')+1], destination)
        self.assertEqual(plan.unused_output(str(used), 'cpt'), str(used / 'run-0001'))
        self.assertFalse((used / 'run-0001').exists())
        args.esc = True
        self.assertIn('--esc', shlex.split(plan.command(args, qwen.BASE_REVISION, choice, 2, '3,5')))
        for flag in ('--max-steps', '--gradient-accumulation', '--validation-windows',
                     '--no-hf-upload', '--no-wandb'):
            self.assertNotIn(flag, tokens)
        args.revision = 'override-tag'
        args.gdn_compile_workers = 2
        override = shlex.split(plan.command(args, 'e' * 40, choice, 2, '3,5'))
        self.assertEqual(override[override.index('--revision') + 1], 'e' * 40)
        self.assertEqual(override[override.index('--gdn-compile-workers') + 1], '2')
        self.assertEqual(list(root.iterdir()), [used])
        self.assertEqual(plan.selected_visibility((0, 1), 2, '3,5'), '3,5')

    def test_recommended_usage_advances_the_existing_run_number(self):
        root = Path(self.enterContext(TemporaryDirectory(prefix='kai planner runs ')))
        gpu = [card(0, 24)]
        fake_torch = SimpleNamespace()

        def recommended(stage, *opts):
            out = io.StringIO()
            with (chdir(root), patched_torch(fake_torch),
                  patch('training.checkpoint_storage.shutil.disk_usage', return_value=SimpleNamespace(free=100*GIB)),
                  patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0'}), redirect_stdout(out),
                  patch.object(plan, 'detect', return_value=(gpu, 1, False, [])),
                  patch.object(plan, 'model_budget', return_value=(
                      qwen.BASE_REVISION, dict(self.budget, parameters=100)))):
                cli.main(['plan', stage, '--no-benchmark', '--max-length', '128', *opts])
            lines = out.getvalue().splitlines()
            self.assertEqual(lines[0], 'Recommended usage:')
            command = shlex.split(lines[1])
            return command[command.index('--output') + 1]

        runs = root / 'runs'
        self.assertEqual(recommended('cpt'), 'runs/cpt-01')
        self.assertEqual(recommended('sft'), 'runs/sft-01')
        self.assertFalse(runs.exists())
        (runs / 'cpt-01').mkdir(parents=True)
        self.assertEqual(recommended('cpt'), 'runs/cpt-02')
        (runs / 'cpt-02').symlink_to(runs / 'nonexistent')
        self.assertEqual(recommended('cpt'), 'runs/cpt-03')
        self.assertEqual(recommended('cpt', '--output', 'runs/cpt-09'), 'runs/cpt-09')
        (runs / 'cpt-09').touch()
        with chdir(root), self.assertRaisesRegex(ValueError, 'Output exists but is not a directory'):
            plan.unused_output('runs/cpt-09', 'cpt')
        self.assertEqual(recommended('sft', '--output', 'runs/my sft'), 'runs/my sft')
        self.assertEqual({p.name for p in runs.iterdir()}, {'cpt-01', 'cpt-02', 'cpt-09'})

    def test_detection_reclaims_before_the_first_vram_snapshot(self):
        calls = []
        def read():
            calls.append('read GPU memory')
            return 12 * GIB, 16 * GIB
        fake_cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2,
                                    device=lambda _i: nullcontext(), mem_get_info=read,
                                    empty_cache=lambda: calls.append('clear unused CUDA cache'),
                                    get_device_name=lambda _i: 'fixture')
        torch = SimpleNamespace(cuda=fake_cuda, distributed=SimpleNamespace(is_available=lambda: False))
        caps = precision.Capabilities(bf16=False, fp16=True, tf32=False)
        with (patch.object(plan.gc, 'collect', side_effect=lambda: calls.append('collect Python objects')),
              patch.object(precision, 'capable', return_value=caps)):
            cards, count, _nccl, notes = plan.detect(torch)
        self.assertEqual(calls, ['collect Python objects', 'clear unused CUDA cache',
                                 'read GPU memory', 'read GPU memory'])
        self.assertEqual((len(cards), count, notes), (2, 2, []))

    def test_detection_collects_on_cpu_and_survives_cuda_cleanup_failure(self):
        fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with patch.object(plan.gc, 'collect') as collect:
            self.assertEqual(plan.detect(fake), ([], 0, False, []))
        collect.assert_called_once()
        def bad_cleanup():
            raise RuntimeError('fixture: allocator error')
        fake.cuda = SimpleNamespace(is_available=lambda: True, empty_cache=bad_cleanup,
                                    device_count=lambda: 1, device=lambda _i: nullcontext(),
                                    mem_get_info=lambda: (12 * GIB, 16 * GIB), get_device_name=lambda _i: 'fixture')
        fake.distributed = SimpleNamespace(is_available=lambda: False)
        with patch.object(precision, 'capable', return_value=precision.Capabilities(False, True, False)):
            cards, count, _nccl, notes = plan.detect(fake)
        self.assertEqual((len(cards), count), (1, 1))
        self.assertIn('Could not release unused memory in this process', notes[0])

    def test_public_plan_without_gpu_reports_action_and_does_not_read_model(self):
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        out, err = io.StringIO(), io.StringIO()
        with (patched_torch(fake_torch), redirect_stdout(out), redirect_stderr(err),
              patch.object(plan, 'model_budget', side_effect=AssertionError('model was read'))):
            cli.main(['plan', '--json'])
        self.assertEqual(err.getvalue(), '')
        doc = json.loads(out.getvalue())
        self.assertIsNone(doc['recommendation'])
        self.assertIn('doctor', doc['reason'])
        self.assertNotIn('recommended_usage', doc)

        out, err = io.StringIO(), io.StringIO()
        with (patched_torch(fake_torch), redirect_stdout(out), redirect_stderr(err),
              patch.object(plan.plan_eta, 'has_training_file', return_value=False)):
            cli.main(['plan', '--esc'])
        self.assertIn('No recommended training command.', out.getvalue())
        self.assertIn('Plan [1/4] Python & CUDA | [WARN] Could not read any CUDA GPU.', err.getvalue())
        self.assertNotIn('Plan [2/4]', err.getvalue())
        self.assertNotIn('\x1b', err.getvalue())

    def test_progress_live_uses_one_row_and_counts_survive_narrow_terminals(self):
        class Terminal(io.StringIO):
            def isatty(self):
                return True

            def fileno(self):
                return 2

        stream = Terminal()
        with (patch.dict(os.environ, {'TERM': 'xterm', 'NO_COLOR': '1'}),
              patch.object(os, 'get_terminal_size', return_value=os.terminal_size((55, 24))),
              plan.CommandProgress('Plan', 4, stream=stream) as progress):
            progress.stage(4, 'Layout trials', 'A synthetic training worker is starting')
            progress.update('Timing optimizer update on the second layout', count=(1, 2, 'timed updates'))
            self.assertNotIn('\n', stream.getvalue())
            progress.finish('Timing recorded.', count=(2, 2, 'timed updates'))
        screen = stream.getvalue()
        self.assertIn('\r\x1b[2K', screen)
        self.assertIn('[━━───] 1/2 timed updates', screen)
        self.assertIn('2/2 timed updates', screen)
        self.assertNotIn('\x1b[36m', screen)
        self.assertEqual(screen.count('\n'), 1)

    def test_public_plan_removes_success_progress_from_terminal_notebook_and_pipes(self):
        class Terminal(io.StringIO):
            def isatty(self):
                return True

        doc = dict(gpus=[], recommendation='single', spare_bytes=GIB, stage='cpt',
                   recommended_usage='./kai train cpt --output runs/cpt-01')
        displayed = []
        def report(_args, _torch, *, progress):
            progress.finish('CUDA fixture ready.')
            displayed.append(output.getvalue())
            progress.stage(2, 'Model shape', 'Reading test configuration')
            progress.finish('Dimensions ready.')
            return doc

        for render in ('terminal', 'notebook-shell', 'notebook-pipe', 'pipe',
                       'notebook-kernel', 'notebook-relay', 'json'):
            with self.subTest(render=render):
                env = {'TERM': 'xterm', 'NO_COLOR': '1'}
                if render in ('notebook-shell', 'notebook-pipe'):
                    env['KAGGLE_KERNEL_RUN_TYPE'] = 'Interactive'
                if render == 'notebook-relay':
                    env['KAI_NOTEBOOK_PROGRESS'] = 'events'
                output = Terminal() if render in ('terminal', 'notebook-shell') else io.StringIO()
                progress_messages = []
                def display(value, *, display_id):
                    progress_messages.append(('display', value))
                    return SimpleNamespace(update=lambda x: progress_messages.append(('update', x)))
                view = (progress_style.NotebookView(output, str, display)
                        if render == 'notebook-kernel' else None)
                with (patch.dict(os.environ, env, clear=True), patched_torch(SimpleNamespace()),
                      redirect_stdout(output), redirect_stderr(output),
                      patch.object(progress_style, 'notebook_view', return_value=view),
                      patch.object(plan, 'report', side_effect=report)):
                    if render != 'json':
                        print('Earlier output')
                    cli.main(['plan', '--no-benchmark', *(['--json'] if render == 'json' else [])])

                text = output.getvalue()
                if render == 'json':
                    self.assertEqual(json.loads(text), doc)
                    continue
                if render == 'terminal':
                    self.assertIn('Plan [1/4]', text)
                    self.assertIn('Dimensions ready.', text)
                    earlier, rest = text.split('\n', 1)
                    self.assertNotIn('\n', rest.split('Recommended usage:', 1)[0])
                    self.assertTrue(rest.split('\r\x1b[2K')[-1].startswith('Recommended usage:'))
                    self.assertEqual(earlier, 'Earlier output')
                elif render == 'notebook-shell':
                    self.assertIn('CUDA fixture ready.', displayed[-1])
                    self.assertNotIn('Recommended usage:', displayed[-1])
                    self.assertIn('Dimensions ready.', text)
                    # A terminal-backed notebook stream replaces text at the
                    # carriage return; pad shorter frames so no tail survives.
                    lines = []
                    for line in text.split('\n'):
                        rendered = ''
                        for frame in line.split('\r'):
                            rendered = frame + rendered[len(frame):]
                        lines.append(rendered.rstrip())
                    text = '\n'.join(lines).replace('Earlier output\n\n', 'Earlier output\n', 1)
                elif render == 'notebook-relay':
                    sink = io.StringIO()
                    relay = progress_style.NotebookView(sink, str, display)
                    for line in text.splitlines(keepends=True):
                        relay.relay(line)
                    text = sink.getvalue()
                if render == 'notebook-pipe':
                    self.assertNotIn('\r', text)
                    self.assertNotIn('CUDA fixture ready.', displayed[-1])
                if render != 'terminal':
                    self.assertTrue(text.startswith('Earlier output\nRecommended usage:\n'))
                    self.assertNotIn('Dimensions ready.', text)
                    self.assertNotIn('\x1b', text)
                    self.assertNotIn(progress_style.NOTEBOOK_PREFIX, text)
                if render in ('notebook-kernel', 'notebook-relay'):
                    self.assertEqual([kind for kind, _ in progress_messages].count('display'), 1)
                    self.assertIn('Dimensions ready.', progress_messages[-2][1])
                    self.assertEqual(progress_messages[-1], ('update', ''))

    def test_public_plan_keeps_buffered_notes_when_there_is_no_recommendation(self):
        for error in (False, True):
            with self.subTest(error=error):
                def report(_args, _torch, *, progress):
                    progress.finish('CUDA milestone.')
                    if error:
                        raise ValueError('configuration fixture failed')
                    return dict(gpus=[], recommendation=None, reason='No GPU fits.', optimizer='auto')
                output = io.StringIO()
                with (patch.dict(os.environ, {'KAGGLE_KERNEL_RUN_TYPE': 'Interactive'}, clear=True),
                      patched_torch(SimpleNamespace()), redirect_stdout(output),
                      redirect_stderr(output), patch.object(plan, 'report', side_effect=report),
                      patch.object(progress_style, 'notebook_view', return_value=None)):
                    if error:
                        with self.assertRaises(SystemExit):
                            cli.main(['plan', '--no-benchmark'])
                    else:
                        cli.main(['plan', '--no-benchmark'])
                text = output.getvalue()
                self.assertIn('CUDA milestone.', text)
                self.assertIn('configuration fixture failed' if error else 'No GPU fits.', text)
                self.assertNotIn('Recommended usage:', text)
                self.assertNotIn('\x1b', text)

    def test_default_display_leads_with_the_command_and_details_are_optional(self):
        doc = dict(gpus=[dict(index=0, name='test', free=3*GIB, total=4*GIB)], recommendation='single',
                   selected_gpus=[0], estimated_peak_bytes=[GIB], required_bytes=[2*GIB], spare_bytes=GIB,
                   reason='Enough free memory', notes=['Full VRAM note'], stage='cpt',
                   recommended_usage='./kai train cpt --output runs/cpt-01')
        out = io.StringIO()
        with redirect_stdout(out):
            plan.print_report(doc)
        self.assertTrue(out.getvalue().startswith('Recommended usage:\n./kai train cpt --output runs/cpt-01\n'))
        self.assertIn('1.00 GiB spare on the tightest GPU', out.getvalue())
        self.assertNotIn('VRAM details:', out.getvalue())
        self.assertNotIn('Full VRAM note', out.getvalue())
        out = io.StringIO()
        with redirect_stdout(out):
            plan.print_report(doc, details=True)
        self.assertTrue(out.getvalue().startswith('Recommended usage:\n./kai train cpt --output runs/cpt-01\n'))
        self.assertIn('VRAM details:', out.getvalue())
        self.assertIn('cuda:0 (test): 3.00 GiB of 4.00 GiB free', out.getvalue())
        self.assertIn('Full VRAM note', out.getvalue())

    def test_default_rejection_explains_actual_bottleneck_not_just_first_gpu(self):
        doc = dict(gpus=[dict(index=0, name='fixture A', free=9*GIB), dict(index=1, name='fixture B', free=8*GIB)],
                   recommendation=None, max_length=2048, batch_size=1,
                   closest_layout=dict(mode='split', selected_gpus=[0, 1], required_bytes=[9*GIB, 10*GIB]),
                   alternative_settings=dict(max_length=1024, batch_size=1))
        out = io.StringIO()
        with redirect_stdout(out):
            plan.print_report(doc)
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0], 'No recommended training command.')
        self.assertIn('cuda:1 (fixture B)', lines[1])
        self.assertIn('10.00 GiB', lines[1])
        self.assertIn('only 8.00 GiB is free', lines[1])
        self.assertIn('Try lowering --max-length, then re-run plan.', lines[2])
        self.assertNotIn('1024', lines[2])
        self.assertNotIn('--batch-size', lines[2])
        self.assertEqual(len(lines), 3)
        del doc['alternative_settings']
        out = io.StringIO()
        with redirect_stdout(out):
            plan.print_report(doc)
        self.assertIn('No smaller window or batch checked here fits.', out.getvalue())
        self.assertIn('--model and omit --loop', out.getvalue())


@unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers')), 'requires training dependencies')
class RealModelPlan(unittest.TestCase):
    def setUp(self):
        # These tests substitute hypothetical GPUs; isolate GPU feasibility
        # from the actual CI host's RAM. Host RAM has its own real-model test.
        self.enterContext(patch('training.host_memory.available_bytes', return_value=64*GIB))

    def test_both_pinned_models_are_constructed_on_meta_offline(self):
        import torch
        from transformers import AutoConfig, Qwen3_5ForCausalLM

        for size, expected, low, high, mode in (
                ('0.8B', 752393024, 6, 8, 'single'), ('2B', 1881825088, 14, 17, 'split')):
            for suffix in ('', '-Base'):
                model = f'Qwen/Qwen3.5-{size}{suffix}'
                pin = qwen.REVISIONS[model]
                args = SimpleNamespace(model=model, revision=None, max_length=128,
                                   architecture='dense', optimizer='adafactor')
                with (self.subTest(model=model),
                      patch.object(AutoConfig, 'from_pretrained', side_effect=AssertionError('network/cache read')),
                      patch.object(Qwen3_5ForCausalLM, 'from_pretrained', side_effect=AssertionError('weight load'))):
                    revision, budget = plan.model_budget(args, torch)
                    self.assertEqual(revision, pin)
                    self.assertEqual(budget['parameters'], expected)
                    self.assertTrue(low*GIB < sum(budget['single']) < high*GIB)
                    gpu = [plan.GPU(i, 'Tesla T4', int(14.5*GIB), 16*GIB, False) for i in range(2)]
                    selected = plan.recommend(gpu, budget, goal='fit', optimizer='adafactor', max_length=128,
                                              batch_size=1, nccl=True)
                    self.assertEqual(selected.mode, mode)

    def dual_t4_plan(self, length, measure, *flags):
        cards = [plan.GPU(i, 'Tesla T4', int(14.46*GIB), int(14.56*GIB), False) for i in range(2)]
        with (patch.object(plan, 'detect', return_value=(cards, 2, True, [])),
              patch.object(plan.plan_eta, 'has_training_file', return_value=False),
              patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0,1'}),
              patch.object(plan_benchmark, 'worker_command', side_effect=measure),
              redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            return cli.main(['plan', 'cpt', '--model', 'Qwen/Qwen3.5-0.8B', '--max-length', str(length),
                             '--goal', 'throughput', '--json', *flags])

    def test_throughput_selects_chunked_ddp_when_standard_exceeds_vram(self):
        def measure(layout, _, *, payload):
            self.assertEqual(payload['linear_ce'], layout.linear_ce)
            self.assertEqual(payload['microbatches'] * layout.replicas, 4)
            self.assertEqual(payload['mixed_precision'], 'off')
            self.assertGreaterEqual(layout.spare, 0)
            size = layout.linear_ce.get('chunk_size')
            if layout.mode == 'ddp':
                return dict(status='passed', tokens_per_second={512: 620, 256: 610, 128: 550}[size],
                            measured_peak_bytes=[p.estimated for p in layout.peaks])
            return dict(status='passed', tokens_per_second=380,
                        measured_peak_bytes=[p.estimated for p in layout.peaks])

        doc = self.dual_t4_plan(4096, measure, '--batch-size', '1', '--no-compare-streamed', '--no-compare-fused', '--fused-ops', 'torch', '--compile', 'off')
        runs = doc['benchmark']['runs']
        self.assertLess(len(runs), len(doc['ce_candidates']))
        self.assertEqual({(r['mode'], r['mp_pipeline']) for r in doc['ce_candidates']},
                         {('ddp', False), ('single', False), ('split', False), ('split', True), ('fsdp2', False),
                          ('cp', False), ('cp-fsdp2', False)})
        self.assertEqual({r['global_batch_size'] for r in runs}, {16})
        self.assertEqual({r['trial_global_batch_size'] for r in runs}, {4})
        self.assertEqual({r['linear_ce']['chunk_size'] for r in runs if r['mode'] == 'ddp'}, {512})
        standard = next(row for row in doc['ce_candidates']
                        if row['mode'] == 'ddp' and row['linear_ce']['backend'] == 'standard')
        self.assertEqual(standard['status'], 'insufficient_vram')
        self.assertGreater(min(standard['required_bytes']), 14.46 * GIB)
        self.assertEqual(doc['tokens_per_second'], 620)
        self.assertEqual(doc['linear_ce'], dict(backend='chunked', chunk_size=512))
        self.assertEqual([r['mode'] for r in runs if r.get('selected')], ['ddp'])
        for flag in ('--parallelism ddp --nproc 2', '--loss-backend chunked --logit-chunk-size 512',
                     '--gradient-accumulation 8'):
            self.assertIn(flag, doc['recommended_usage'])
        out = io.StringIO()
        with redirect_stdout(out):
            plan.print_report(doc, details=True)
        self.assertIn('DDP standard', out.getvalue())
        self.assertIn('skipped, insufficient VRAM', out.getvalue())
        self.assertIn('* DDP', out.getvalue())
        self.assertIn('chunked/512', out.getvalue())

    def test_throughput_compares_standard_mp_with_chunked_ddp_at_fixed_global_batch(self):
        def measure(layout, _, *, payload):
            self.assertEqual(payload['microbatches'] * layout.replicas, 6)
            if layout.mode == 'ddp' and layout.linear_ce.get('chunk_size') == 512:
                return dict(status='oom')
            fast = layout.mode == 'split' and not layout.mp_pipeline and layout.linear_ce['backend'] == 'standard'
            return dict(status='passed', tokens_per_second=500 if fast else 400)

        doc = self.dual_t4_plan(2048, measure, '--batch-size', '1', '--global-batch-size', '6')
        self.assertEqual(doc['parallelism'], 'mp')
        self.assertEqual(doc['linear_ce'], dict(backend='standard'))
        self.assertIn('--loss-backend standard', doc['recommended_usage'])
        self.assertNotIn('--logit-chunk-size', doc['recommended_usage'])
        self.assertIn('--gradient-accumulation 6', doc['recommended_usage'])
        runs = doc['benchmark']['runs']
        self.assertEqual({r['global_batch_size'] for r in runs}, {6})
        self.assertTrue(any(r['status'] == 'oom' for r in runs))
        self.assertFalse(any(r['mode'] == 'ddp' and r['linear_ce']['backend'] == 'standard' for r in runs))

    def test_throughput_can_measure_and_recommend_fused_ce(self):
        from training import plan_search

        def measure(layout, _, *, payload):
            self.assertEqual(payload['linear_ce'], layout.linear_ce)
            if layout.linear_ce['backend'] == 'fused':
                return dict(status='passed', tokens_per_second=900)
            return dict(status='passed', tokens_per_second=400)

        availability = dict(backend='fused', installed=True, version='fixture', reason=None)
        with patch.object(plan_search.ce, 'fused_availability', return_value=availability):
            doc = self.dual_t4_plan(512, measure, '--compare-fused')
        self.assertEqual(doc['fused_ce'], availability)
        self.assertTrue(any(run['linear_ce']['backend'] == 'fused' for run in doc['benchmark']['runs']))
        self.assertTrue(any(row['linear_ce']['backend'] == 'fused' for row in doc['ce_candidates']))
        self.assertEqual(doc['linear_ce']['backend'], 'fused')
        self.assertIn('--loss-backend fused', doc['recommended_usage'])
        self.assertIn('--liger-chunk-mem-const auto', doc['recommended_usage'])
        self.assertNotIn('--logit-chunk-size', doc['recommended_usage'])

    def test_throughput_honors_pinned_ce_and_indivisible_batch(self):
        def measure(layout, _, *, payload):
            self.assertEqual(layout.replicas, 1)
            self.assertEqual(payload['linear_ce'], dict(backend='chunked', chunk_size=192))
            return dict(status='passed', tokens_per_second=450 if layout.mode == 'single' else 200)

        flags = ('--global-batch-size', '3', '--logit-chunk-size', '192')
        doc = self.dual_t4_plan(2048, measure, *flags)
        self.assertEqual(doc['recommendation'], 'single')
        self.assertEqual(doc['layout_options'][0]['status'], 'incompatible_batch')
        # Batch is not pinned; quick may measure a filled batch of 3 or
        # accumulate 3 single-example microbatches. The global work is fixed.
        self.assertEqual(doc['gradient_accumulation'] * doc['batch_size'], 3)
        self.assertIn('--logit-chunk-size 192', doc['recommended_usage'])
        rejected = self.dual_t4_plan(2048, AssertionError('unexpected trial'), '--parallelism', 'ddp', *flags)
        self.assertIsNone(rejected['recommendation'])
        self.assertIn('replica count', rejected['reason'])
        for extra in (('--gradient-accumulation', '2'), ('--batch-size', '2'),
                      ('--parallelism', 'fsdp2', '--nproc', '2')):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.dual_t4_plan(2048, AssertionError('invalid flags'), *flags, *extra)

    def test_kaggle_oom_replay_does_not_recommend_2048_but_1024_clears(self):
        cards = [plan.GPU(i, 'Tesla T4', int(14.46*GIB), int(14.56*GIB), False) for i in range(2)]
        # The hardware observation used the full, unchunked vocabulary projection.
        def run(length, batch=1, json_output=True, loss=('--loss-backend', 'standard')):
            out = io.StringIO()
            flags = ['plan', 'cpt', '--model', 'Qwen/Qwen3.5-2B', '--data', 'data/cpt', '--goal', 'throughput', *loss,
                     '--optimizer', 'adafactor', '--max-length', str(length), '--batch-size', str(batch), '--no-benchmark']
            with (patch.object(plan, 'detect', return_value=(cards, 2, True, [])),
                  patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0,1'}), redirect_stdout(out)):
                cli.main([*flags, *(['--json'] if json_output else [])])
            return json.loads(out.getvalue()) if json_output else out.getvalue()

        rejected = run(2048)
        self.assertIsNone(rejected['recommendation'])
        self.assertNotIn('recommended_usage', rejected)
        self.assertEqual(rejected['max_length'], 2048)
        self.assertEqual(rejected['alternative_settings'], dict(max_length=1024, batch_size=1))
        near = rejected['closest_layout']
        self.assertEqual(near['mode'], 'split')
        self.assertGreater(near['required_bytes'][0], 15.03*GIB)
        chunked = run(2048, loss=('--loss-backend', 'chunked', '--logit-chunk-size', '256'))
        self.assertEqual(chunked['linear_ce'], dict(backend='chunked', chunk_size=256))
        self.assertLess(chunked['required_bytes'][0], near['required_bytes'][0])
        self.assertIn('--loss-backend chunked --logit-chunk-size 256', chunked['recommended_usage'])
        self.assertGreater(near['required_bytes'][0], cards[0].free)
        rejected_text = run(2048, json_output=False)
        self.assertTrue(rejected_text.startswith('No recommended training command.\n'))
        self.assertIn('only 14.46 GiB is free', rejected_text)
        self.assertIn('Try lowering --max-length, then re-run plan.', rejected_text)
        self.assertNotIn('1024', rejected_text)
        self.assertNotIn('Recommended usage:', rejected_text)
        self.assertNotIn('VRAM details:', rejected_text)

        accepted = run(1024)
        self.assertEqual(accepted['recommendation'], 'split')
        self.assertTrue(run(1024, json_output=False).startswith('Recommended usage:\n'))
        tokens = shlex.split(accepted['recommended_usage'])
        self.assertIn(tokens[tokens.index('--parallelism') + 1], ('mp', 'mp-pipeline'))
        self.assertNotIn('--split-model', tokens)
        self.assertNotIn('--no-mp-pipeline', tokens)
        self.assertEqual(tokens[tokens.index('--max-length') + 1], '1024')
        self.assertEqual(tokens[tokens.index('--batch-size') + 1], '1')
        self.assertTrue(all(needed <= gpu.free for needed, gpu in zip(accepted['required_bytes'], cards)))
        self.assertEqual(run(1024, 2)['alternative_settings'], dict(max_length=1024, batch_size=1))

    def test_unpinned_hub_model_plans_latest_sha_and_passes_same_pin_to_train(self):
        from transformers import AutoConfig
        from training import distributed, train

        repo = 'fixture/other'
        sha = 'a' * 40
        config = plan.pinned_text_config()
        config.hidden_size, config.intermediate_size = 1024, 3584
        cards = [card(i, 64) for i in range(2)]
        with (patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0,1'}),
              patch.object(plan, 'detect', return_value=(cards, 2, True, [])),
              patch.object(AutoConfig, 'from_pretrained', return_value=config) as read_config,
              patch('huggingface_hub.HfApi') as api,
              patch.object(qwen, 'load_model', side_effect=AssertionError('planner read model weights')),
              redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            lookup = api.return_value.model_info
            lookup.return_value.sha = sha.upper()
            result = cli.main(['plan', 'cpt', '--data', 'data/cpt', '--model', repo,
                               '--max-length', '2048', '--goal', 'throughput',
                               '--loop', '--no-benchmark', '--json'])
            lookup.assert_called_once_with(repo, timeout=15)
            read_config.assert_called_once_with(repo, revision=sha, trust_remote_code=False)
            self.assertEqual(result['revision'], sha)
            command = shlex.split(result['recommended_usage'])
            self.assertEqual(command[command.index('--revision') + 1], sha)
            self.assertEqual(command[command.index('--model') + 1], repo)
            # The generated command carries the exact pin even if upstream has
            # since advanced. Parse through train, but do not start training.
            with (patch.object(train, 'run', side_effect=lambda args: args),
                  patch.object(distributed, 'launch', side_effect=lambda stage, flags, *_a, **_kw: flags)):
                applied = cli.main(command[command.index('./kai') + 1:])
            if isinstance(applied, list):
                self.assertEqual(applied[applied.index('--revision') + 1], sha)
            else:
                self.assertEqual(applied.revision, sha)
            lookup.assert_called_once()

    def test_latest_revision_does_not_replace_local_builtin_or_explicit_pins(self):
        model = 'fixture/other'
        commit = '2' * 40
        root = Path(self.enterContext(TemporaryDirectory()))
        with patch('huggingface_hub.HfApi') as api:
            self.assertIsNone(plan.model_revision(root, None))
            with self.assertRaisesRegex(ValueError, 'local snapshot directory OR'):
                plan.model_revision(root, commit)
            self.assertEqual(plan.model_revision(qwen.MODEL_ID, None), qwen.MODEL_REVISION)
            self.assertEqual(plan.model_revision(qwen.BASE_ID, None), qwen.BASE_REVISION)
            self.assertEqual(plan.model_revision(model, commit), commit)
            api.assert_not_called()
            api.return_value.model_info.return_value.sha = commit
            self.assertEqual(plan.model_revision(model, 'training-tag'), commit)
            api.return_value.model_info.assert_called_once_with(model, revision='training-tag', timeout=15)

    def test_latest_revision_errors_are_actionable_and_do_not_use_an_unpinned_config(self):
        from huggingface_hub.errors import OfflineModeIsEnabled
        from transformers import AutoConfig

        repo = 'fixture/other'
        gpu = [card(0, 64)]
        flags = ['plan', '--model', repo, '--no-benchmark']
        with (patch.object(plan, 'detect', return_value=(gpu, 1, False, [])),
              patch.object(AutoConfig, 'from_pretrained') as read_config,
              patch('huggingface_hub.HfApi') as api):
            lookup = api.return_value.model_info
            for bad, diagnostic in [(OfflineModeIsEnabled('offline'), 'pass --revision'),
                                    (None, 'Hub did not return a commit SHA')]:
                lookup.side_effect = bad
                lookup.return_value.sha = 'main'
                with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as failed:
                    cli.main(flags)
                self.assertEqual(failed.exception.code, 1)
                self.assertIn(diagnostic, stderr.getvalue())
                self.assertNotIn('Traceback', stderr.getvalue())
            read_config.assert_not_called()

    def test_ddp_trial_runs_real_optimizer_with_ddp_backward_contract(self):
        import torch
        from training import distributed, fsdp2, full, train

        payload = ddp_trial_payload()
        seen, initial = [], []
        cpu = torch.device('cpu')
        original_optimizer = full.optimizer

        class Wrapper(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.module = model

            def forward(self, **kw):
                return self.module(**kw)

            def no_sync(self):
                seen.append('no_sync')
                return nullcontext()

        def wrap(model, device):
            self.assertIs(device, cpu)
            seen.append('wrap')
            return Wrapper(model)

        def optimizer(model, rate, kind):
            initial.extend([model.lm_head.weight, model.lm_head.weight.detach().clone()])
            return original_optimizer(model, rate, kind)

        group = SimpleNamespace(rank=0, local=0, size=2, wrap=wrap, numbers=lambda n, d: [n, n],
                                all_finite=lambda finite, device: finite)
        out = io.StringIO()
        with (patch.object(distributed.Group, 'open', return_value=group),
              patch.object(train, 'configure_device', return_value=(cpu, torch.float32, {})),
              patch.object(precision, 'runtime', return_value=torch.float32),
              patch.object(torch.cuda, 'synchronize'),
              patch.object(torch.distributed, 'barrier'),
              patch.object(torch.distributed, 'all_reduce', side_effect=lambda tensor: tensor.mul_(2)),
              patch.object(fsdp2, 'wrap', side_effect=AssertionError('DDP trial called FSDP2')),
              patch.object(full, 'optimizer', side_effect=optimizer), redirect_stdout(out)):
            plan_benchmark.train_trial(payload)
        row = json.loads(next(line[len(plan_benchmark.MARKER):] for line in out.getvalue().splitlines()
                              if line.startswith(plan_benchmark.MARKER)))
        self.assertEqual(row['tokens_per_step'], 2 * (16 - 1) * plan_benchmark.MICROBATCHES)
        self.assertEqual(len(row['step_seconds']), plan_benchmark.SAMPLES)
        self.assertEqual(seen, ['wrap'] + ['no_sync'] * (plan_benchmark.WARMUP + plan_benchmark.SAMPLES))
        self.assertFalse(torch.equal(*initial))

    def test_cpt_training_time_uses_real_windows_and_each_layout_workload(self):
        import random
        from training import cpt, cpt_tokens, plan_eta, prepare_stage, train
        from .test_sft import tiny_model

        root = Path(self.enterContext(TemporaryDirectory()))
        model, data, destination = root / 'tiny', root / 'cpt', root / 'train'
        self.enterContext(patch.dict(os.environ, {'HF_HUB_OFFLINE': '1', 'CUDA_VISIBLE_DEVICES': '0,1'}))
        tiny_model(model)
        prepare_stage.prepare('cpt', data)
        tok = qwen.load_tokenizer(str(model))
        corpus = cpt.Corpus(data / 'train.jsonl', tok, 32)
        self.addCleanup(corpus.close)
        def actual_batches(size):
            for epoch in range(2):
                order = list(range(len(corpus)))
                random.Random(19 + epoch).shuffle(order)
                yield from train.batches(order, size)

        flags = ['--model', str(model), '--data', str(data), '--max-length', '32', '--optimizer','adafactor', '--batch-size','1', '--gradient-accumulation','3',
                 '--epochs','2', '--max-steps','3', '--seed','19', '--output', str(destination)]
        cards = [card(0,64), card(1,64)]
        rates = {('single', False):110, ('ddp', False):160, ('split', False):100,
                 ('split', True):120, ('cp', False):95}

        def measure(layout, _, *, payload, **__):
            self.assertEqual(payload['microbatches'], 3)
            rate = rates.get((layout.mode, layout.mp_pipeline))
            return (dict(status='passed', tokens_per_second=rate) if rate else
                    dict(status='timeout', error='test injected timeout'))

        def run():
            with (patch.object(plan, 'detect', return_value=(cards, 2, True, [])),
                  patch.object(plan_benchmark, 'worker_command', side_effect=measure),
                  patch.object(qwen, 'load_model', side_effect=AssertionError('ETA loaded weights')),
                  redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
                return cli.main(['plan','cpt','--goal','throughput','--search','thorough','--json',*flags])

        first = run()
        self.assertFalse(destination.exists())
        cpt_tokens.build(data, str(model))
        self.assertEqual(first['training_time'], run()['training_time'])
        eta = first['training_time']
        self.assertEqual((eta['status'], eta['supervised_tokens_per_epoch'], eta['examples']),
                         ('estimated', train.token_count(corpus), len(corpus)))
        for row in eta['layouts']:
            with self.subTest(mode=row['mode'], pipeline=row['mp_pipeline']):
                if row['mode'] in ('fsdp2','cp-fsdp2'):
                    self.assertEqual(row['trial_status'], 'timeout')
                    self.assertNotIn('estimated_training_seconds', row)
                    continue
                group = 6 if row['mode'] == 'ddp' else 3
                from itertools import islice
                used = islice(actual_batches(group), 3)
                expected = sum(len(corpus[i].target) for batch in used for i in batch)
                self.assertEqual(row['supervised_tokens'], expected)
                self.assertEqual(row['updates'], 3)
                self.assertAlmostEqual(row['estimated_training_seconds'], expected / row['tokens_per_second'])
        command = shlex.split(first['recommended_usage'])
        for flag, value in (('--epochs','2'),('--max-steps','3'),('--gradient-accumulation','3'),('--seed','19')):
            self.assertEqual(command[command.index(flag)+1], value)

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cli.main(['train','cpt','--device','cpu','--validation-windows','1','--no-wandb','--no-hf-upload',*flags])
        seen = sum(json.loads(x)['supervised_tokens'] for x in (destination/'metrics.jsonl').read_text().splitlines())
        single = next(x for x in eta['layouts'] if x['mode'] == 'single')
        self.assertEqual(seen, single['supervised_tokens'])
        text = io.StringIO()
        with redirect_stdout(text):
            plan.print_training_time(eta)
        self.assertIn('FSDP2: unavailable (timeout)',text.getvalue())
        self.assertIn('excludes data preparation, validation, checkpoints and uploads',text.getvalue())

    def test_sft_training_time_counts_answer_tokens_and_single_gpu(self):
        from training import prepare_sft, train
        from .test_sft import tiny_model

        root = Path(self.enterContext(TemporaryDirectory()))
        model = root / 'tiny'
        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE='1', CUDA_VISIBLE_DEVICES='0'))
        tiny_model(model)
        data = root / 'sft'
        with redirect_stderr(io.StringIO()):
            prepare_sft.main(['--output', str(data)])
        tok = qwen.load_tokenizer(str(model))
        examples = train.read_split(data/'train.jsonl', tok, 1024)
        self.assertGreater(sum(e.length for e in examples), train.token_count(examples))
        cards = [card(0,64)]
        flags = ['--model', str(model), '--data', str(data), '--max-length','1024',
                 '--optimizer','adafactor','--epochs','2']
        with (patch.object(plan, 'detect', return_value=(cards, 1, False, [])),
              patch.object(plan_benchmark, 'worker_command',
                           return_value=dict(status='passed', tokens_per_second=250)) as worker,
              redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO())):
            doc = cli.main(['plan','sft','--goal','fit','--json',*flags])
            estimate_only = cli.main(['plan','sft','--json','--no-benchmark',*flags])
        self.assertEqual(estimate_only['training_time']['status'], 'unavailable')
        worker.assert_called_once()
        self.assertEqual(worker.call_args.args[0].mode,'single')
        self.assertEqual(worker.call_args.kwargs['payload']['microbatches'],2)
        eta = doc['training_time']
        item = eta['layouts'][0]
        self.assertEqual(item['supervised_tokens'],2 * train.token_count(examples))
        self.assertEqual(item['estimated_training_seconds'],item['supervised_tokens']/250)
        self.assertEqual((eta['gradient_accumulation'],eta['trial_microbatches']), (16,2))
        with (patch.object(train, 'run', side_effect=lambda args: args), redirect_stderr(io.StringIO()),
              redirect_stdout(io.StringIO())):
            train_args = cli.main(['train','sft','--device','cpu','--output',str(root/'unused'),*flags])
        self.assertEqual(eta['gradient_accumulation'], train_args.gradient_accumulation)

    def test_eta_missing_data_does_not_open_tokenizer_or_block_a_tested_plan(self):
        from training import plan_eta

        args = SimpleNamespace(data=str(Path(self.enterContext(TemporaryDirectory()))/'nothing'), stage='cpt')
        benchmark = dict(microbatches_per_step=2, runs=[dict(status='passed')])
        with patch.object(plan_eta, 'prepared_targets', side_effect=AssertionError('unexpected tokenizer read')):
            report = plan_eta.report(args, None, benchmark)
        self.assertEqual(report['status'], 'unavailable')
        self.assertIn('train.jsonl', report['reason'])

    def test_synthetic_probe_model_runs_real_loss_backward_and_optimizer(self):
        import torch
        from training import full, train
        from kai_model.architecture_config import architecture_settings
        from transformers import Qwen3_5TextConfig

        config = Qwen3_5TextConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                                   head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                                   linear_num_key_heads=2, linear_num_value_heads=2,
                                   layer_types=['linear_attention', 'full_attention'],
                                   tie_word_embeddings=True, eos_token_id=0,
                                   rope_parameters=dict(rope_type='default', rope_theta=10000000,
                                                        mrope_section=[1, 1, 0], partial_rotary_factor=.25))
        args = SimpleNamespace(method='full', device='cpu', model='unused', revision=None, optimizer='adafactor',
                               architecture_config=architecture_settings('dense'), attention_backend='sdpa')
        device = torch.device('cpu')
        with patch.object(qwen, 'load_model', side_effect=lambda *a, dtype, attention_backend:
                          plan_benchmark.random_model(config, dtype, attention_backend)):
            model = train.create_model(args, torch.float32, device, {})
        tensor = model.lm_head.weight
        before = tensor.detach().clone()
        loss, _ = train.update(model, full.optimizer(model, 3e-4), torch.amp.GradScaler('cuda', enabled=False),
                               [train.Example([1], [2,3,4])], 1, 0, device)
        self.assertGreater(loss, 0)
        self.assertFalse(torch.equal(tensor, before))
        self.assertIs(tensor, model.model.embed_tokens.weight)

    def test_deferred_head_matches_real_uneven_and_full_cpt_batches(self):
        import copy
        import torch
        from training import train
        from transformers import Qwen3_5TextConfig

        config = Qwen3_5TextConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                                   head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                                   linear_num_key_heads=2, linear_num_value_heads=2,
                                   layer_types=['linear_attention','full_attention'], tie_word_embeddings=True,
                                   rope_parameters=dict(rope_type='default', rope_theta=10000000,
                                                        mrope_section=[1, 1, 0], partial_rotary_factor=.25))
        for same in (False, True):
            a = plan_benchmark.random_model(config, torch.float32, 'sdpa')
            b = copy.deepcopy(a)
            rows = [train.Example([1,2], [3,4]), train.Example([1], [5,6,7] if same else [5,6])]
            device = torch.device('cpu')
            s = train.loss_sum(a, rows, 0, device)
            p = mp_pipeline.projection_loss(b, mp_pipeline.decoder_batch(b, rows, 0, device))
            torch.testing.assert_close(s, p)
            s.backward()
            p.backward()
            for x, y in zip(a.parameters(), b.parameters(), strict=True):
                torch.testing.assert_close(x.grad, y.grad, atol=1e-6, rtol=1e-5)

    def test_public_plan_builds_a_real_model_config_for_the_trials(self):
        cards = [plan.GPU(i, 'Tesla T4', int(14.46*GIB), int(14.56*GIB), False) for i in range(2)]
        out = io.StringIO()
        rates = {('single', False):100, ('ddp', False):125, ('split', False):130,
                 ('split', True):180, ('fsdp2', False):110, ('cp', False):90, ('cp-fsdp2', False):80}
        def simulate(layout, visibility, *, payload):
            self.assertEqual(payload['config']['vocab_size'], 248320)
            self.assertEqual(payload['config']['num_hidden_layers'], 24)
            self.assertEqual(payload['max_length'], 128)
            return dict(status='passed', tokens_per_second=rates[(layout.mode, layout.mp_pipeline)])
        with (patch.object(plan, 'detect', return_value=(cards, 2, True, [])),
              patch.object(plan_benchmark, 'worker_command', side_effect=simulate) as worker,
              patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0,1'}),
              redirect_stdout(out), redirect_stderr(io.StringIO())):
            # The expected split winner was calibrated against the larger
            # 2B model. Explicitly select it now that the default is 0.8B.
            cli.main(['plan', 'cpt', '--model', 'Qwen/Qwen3.5-2B', '--goal', 'throughput',
                      '--max-length', '128', '--json'])
        doc = json.loads(out.getvalue())
        self.assertGreaterEqual(worker.call_count, 2)
        self.assertEqual(doc['recommendation'], 'split')
        self.assertTrue(doc['mp_pipeline'])
        self.assertEqual((doc['model'], doc['revision']), ('Qwen/Qwen3.5-2B', qwen.REVISIONS['Qwen/Qwen3.5-2B']))
        argv = shlex.split(doc['recommended_usage'])
        self.assertEqual(argv[argv.index('--model') + 1], 'Qwen/Qwen3.5-2B')
        self.assertNotIn('--revision', argv)
        self.assertEqual(argv[argv.index('--parallelism') + 1], 'mp-pipeline')
        self.assertNotIn('--mp-pipeline', argv)

    def test_public_plan_still_accepts_explicit_base(self):
        cards = [card(0, 30)]
        out = io.StringIO()
        with (patch.object(plan, 'detect', return_value=(cards, 1, False, [])),
              patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0'}),
              redirect_stdout(out)):
            cli.main(['plan', 'sft', '--model', qwen.BASE_ID, '--max-length', '128', '--no-benchmark', '--json'])
        doc = json.loads(out.getvalue())
        self.assertEqual((doc['model'], doc['revision']), (qwen.BASE_ID, qwen.BASE_REVISION))
        argv = shlex.split(doc['recommended_usage'])
        self.assertEqual(argv[argv.index('--model') + 1], qwen.BASE_ID)
        self.assertNotIn('--revision', argv)

    def test_mtp_plan_counts_one_shared_head_and_emits_resolved_depth(self):
        import torch
        from kai_model import mtp_config

        args = SimpleNamespace(model=qwen.MODEL_ID, revision=None, max_length=128,
                               architecture='dualloop', optimizer='adafactor', mtp=False)
        _, base = plan.model_budget(args, torch)
        args.mtp, args.mtp_depth = True, 2
        _, first = plan.model_budget(args, torch)
        args.mtp_depth = 3
        _, third = plan.model_budget(args, torch)
        self.assertGreater(first['parameters'], base['parameters'])
        self.assertEqual(third['parameters'], first['parameters'])
        self.assertEqual(third['mtp_depth'], 3)
        self.assertEqual(third['config']['mtp_num_hidden_layers'], 1)

        out = io.StringIO()
        cards = [plan.GPU(i, 'Tesla T4', int(14.46*GIB), int(14.56*GIB), False) for i in range(2)]
        with (patch.object(plan, 'detect', return_value=(cards, 2, True, [])),
              patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0,1'}), redirect_stdout(out)):
            result = cli.main(['plan','cpt','--mtp','--mtp-depth','3','--max-length','128',
                               '--parallelism','mp','--no-benchmark','--json'])
        cmd = shlex.split(result['recommended_usage'])
        self.assertEqual(result['mtp'], mtp_config.signature(3, .3))
        self.assertIn('--mtp', cmd)
        self.assertEqual(cmd[cmd.index('--mtp-depth')+1], '3')
        self.assertNotIn('mp-pipeline', cmd)

    def test_real_mp_benchmark_worker_reports_no_cuda_not_just_exit_one(self):
        layout = plan.Layout('split', (card(0, 16), card(1, 16)), ())
        payload = dict(mode='split', stage='cpt', model=qwen.MODEL_ID, architecture='dense',
                       config=plan.pinned_text_config().to_dict(), optimizer='adafactor',
                       mixed_precision='off', tf32=False, batch_size=1, max_length=16)
        result = plan_benchmark.worker_command(layout, '', payload=payload, timeout=40)
        self.assertEqual(result['status'], 'failed', result)
        self.assertIn('RuntimeError: CUDA unavailable', result['detail'])
        self.assertIn('Worker Python:', result['detail'])
        self.assertIn('Transformers:', result['detail'])

    def test_real_launcher_with_no_visible_cuda(self):
        result = subprocess.run([sys.executable, str(ENTRY), 'plan', '--json'],
                                env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'HF_HUB_OFFLINE': '1'},
                                text=True, capture_output=True, check=True, timeout=35)
        self.assertIsNone(json.loads(result.stdout)['recommendation'])
