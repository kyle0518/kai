"""Exercise the checkout entry point from a separate working directory, including mounted paths."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
import json
from importlib.util import find_spec
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import cli, container_runtime as runtime, train

ENTRY = Path(__file__).resolve().parents[1] / 'kai'


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory(prefix='kai container ')))

    def command(self, *args, success=True, env=None):
        environment = {**os.environ, 'PATH': str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH'],
                       'HF_HUB_OFFLINE': '1', 'KAI_LOG_FORMAT': 'json', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
        if env:
            environment.update(env)
        result = subprocess.run([str(ENTRY), *map(str, args)], cwd=self.work, text=True,
            env=environment, capture_output=True)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return result

    def test_help_and_input_contract(self):
        for command in ('setup', 'doctor', 'plan', 'smoke', 'clean', 'eval'):
            self.command(command, '--help')
        for stage in cli.STAGES:
            self.assertIn('--data', self.command('train', stage, '--help').stdout)
            self.command('prepare', stage, '--help')
        result = self.command('train', 'sft', '--output', 'runs/a', success=False)
        self.assertIn('--data', result.stderr)
        self.command('train', 'sft', '--data', 'one', '--stage', 'cpt', success=False)
        self.command('train', 'unknown', '--help', success=False)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            train.main(['--data', 'one', '--train', 'two/train.jsonl', '--dry-run'])

    def test_hidden_parallelism_flags_remain_exclusive_and_help_formats(self):
        # CPython 3.10 argparse crashes while formatting a mutually-exclusive
        # group where every flag has help=SUPPRESS (including invalid usage).
        for stage in ('cpt', 'sft', 'qat'):
            with self.subTest(stage=stage):
                help_text = self.command('train', stage, '--help').stdout
                self.assertIn('--parallelism', help_text)
                self.assertNotRegex(help_text, r'(?m)^  --(?:ddp|fsdp2)(?:\s|$)')
                result = self.command('train', stage, '--data', 'unused',
                                      '--ddp', '--fsdp2', success=False)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn('--ddp cannot be combined with --fsdp2', result.stderr)
                self.assertNotIn('Traceback', result.stderr)
                result = self.command('train', stage, '--output', 'runs/a', success=False)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn('--data', result.stderr)
                self.assertNotIn('Traceback', result.stderr)

    def test_training_benchmark_is_available(self):
        self.assertIn('bench-train', self.command('--help').stdout)
        help_text = self.command('bench-train', '--help').stdout
        for term in ('bench-train', '--lengths', '--chunks', '--kai', '--lastkv-chunk-size', '--mp-cuts'):
            self.assertIn(term, help_text)
        for name in ('bench-forward', 'bench-generate', 'export'):
            result = self.command(name, '--help', success=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn(f"invalid choice: '{name}'", result.stderr)

    def test_training_benchmark_requires_an_explicit_model(self):
        result = self.command('bench-train', '--device', 'cpu', '--loop', success=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn('the following arguments are required: --model', result.stderr)
        self.assertNotIn('Loading', result.stderr)

    def test_training_benchmark_validates_ple_and_mtp_before_loading(self):
        for flags, error in (
            (('--ple-groups', '1,3,5'), '--ple-groups requires --ple'),
            (('--mtp-depth', '2'), '--mtp-depth requires --mtp'),
            (('--mtp-max-depth', '2'), '--mtp-max-depth requires --mtp'),
            (('--mtp', '--mtp-min-depth', '3', '--mtp-max-depth', '2'), 'must satisfy'),
            (('--mtp', '--mtp-depth', '2', '--mtp-max-depth', '2'), 'cannot be combined'),
            (('--mtp', '--mtp-depth', '2', '--stage', 'sft', '--max-length', '4'), 'supervised target at each MTP depth'),
            (('--ple', '--parallelism', 'mp-pipeline'), 'use --parallelism single or mp'),
            (('--mtp', '--parallelism', 'mp-pipeline'), 'use --parallelism single or mp'),
            (('--kai', '--parallelism', 'mp-pipeline'), 'requires --parallelism single or mp'),
            (('--kai', '--max-length', '128'), 'LastKV needs at least two chunks'),
            (('--baseline-lastkv-chunk-size', '1'), '--lastkv-chunk-size must be at least 2'),
            (('--baseline-ple', '--baseline-parallelism', 'mp-pipeline'), 'serial MP baseline'),
            (('--baseline-mtp', '--chunks', '256'), 'Omit --baseline-* options'),
            (('--mp-cuts', '12'), 'require --parallelism mp or mp-pipeline'),
            (('--mp-cuts', '8,16', '--mp-size', '2', '--parallelism', 'mp'), 'one boundary'),
        ):
            with self.subTest(flags=flags):
                result = self.command('bench-train', '--model', 'unused', *flags, success=False)
                self.assertEqual(result.returncode, 2)
                self.assertIn(error, result.stderr)
                self.assertNotIn('Loading', result.stderr)

    def test_benchmark_architecture_controls_keep_shared_defaults(self):
        from evaluation.training_speed import parse_args

        for flags, chunk in ((['--kai'], 128), (['--baseline-mtp'], 128),
                             (['--kai', '--baseline-mtp'], None),
                             (['--kai', '--baseline-loss-backend', 'standard'], None),
                             (['--kai', '--logit-chunk-size', '64'], 64)):
            with self.subTest(flags=flags):
                args = parse_args(['--model', 'unused', *flags])
                self.assertEqual(args.logit_chunk_size, chunk)
        args = parse_args(['--model', 'unused', '--kai', '--parallelism', 'mp', '--mp-cuts', '12'])
        self.assertEqual((args.mp_size, args.mp_cuts), (2, (12,)))

    def test_token_batching_flags_are_shared_and_validated(self):
        for prefix in (('train', 'cpt'), ('train', 'sft'), ('plan',), ('doctor',), ('bench-train',)):
            with self.subTest(prefix=prefix):
                help_text = self.command(*prefix, '--help').stdout
                for flag in ('--packing', '--token-budget', '--token-budget-scope',
                             '--packing-shuffle', '--no-packing-shuffle'):
                    self.assertIn(flag, help_text)
        for flags, message in (
            (('doctor', '--packing', 'bfd'), '--packing bfd requires --token-budget'),
            (('doctor', '--token-budget', '0'), '--token-budget must be positive'),
            (('train', 'cpt', '--packing', 'bfd'), '--packing bfd requires --token-budget'),
            (('train', 'sft', '--token-budget', '0'), '--token-budget must be positive'),
            (('plan', '--packing', 'bfd'), '--packing bfd requires --token-budget'),
            (('plan', '--packing', 'bfd', '--token-budget', '32', '--parallelism', 'mp-pipeline'),
             'token batching does not support --parallelism mp-pipeline'),
            (('plan', '--token-budget', '32', '--global-batch-size', '64'),
             'token batching cannot be combined with --global-batch-size'),
            (('bench-train', '--model', 'unused', '--baseline-packing', 'bfd'),
             '--baseline-packing bfd requires --baseline-token-budget'),
            (('bench-train', '--model', 'unused', '--lengths', '128', '--token-budget', '128'),
             'token batching plans require paired full updates'),
            (('bench-train', '--model', 'unused', '--chunks', '256', '--token-budget', '128'),
             'token batching plans require paired full updates'),
        ):
            with self.subTest(flags=flags):
                result = self.command(*flags, success=False)
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)
                self.assertNotIn('Traceback', result.stderr)
        with (patch.object(runtime, 'check_environment') as check,
              patch('training.acceptance.run') as smoke,
              redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO())):
            runtime.doctor(['--packing', 'bfd', '--token-budget', '128',
                            '--token-budget-scope', 'global', '--no-packing-shuffle'])
        args = check.call_args.args[0]
        self.assertEqual(args.gpu_smoke, 'tiny')
        smoke.assert_called_once()
        self.assertEqual((args.packing, args.token_budget, args.token_budget_scope, args.packing_shuffle),
                         ('bfd', 128, 'global', False))

    def test_train_preserves_legacy_and_forwards_token_batching_policy(self):
        from training.token_batching import policy_from_args

        base = ['train', 'cpt', '--data', 'unused', '--model', 'fixture', '--dry-run']
        with patch.object(train, 'run', side_effect=lambda args: args):
            legacy = cli.main(base)
            self.assertIsNone(policy_from_args(legacy, world=1))
            planned = cli.main([*base, '--packing', 'bfd', '--token-budget', '128',
                                '--token-budget-scope', 'global', '--gradient-accumulation', '4',
                                '--no-packing-shuffle'])
            packed_split = cli.main([*base, '--split-model', '--packing', 'bfd', '--token-budget', '128'])
        self.assertFalse(packed_split.mp_pipeline)
        policy = policy_from_args(planned, world=2)
        self.assertEqual(policy.record(), dict(
            mode='packed', token_budget=16, requested_token_budget=128,
            token_budget_scope='global', shuffle=False, seed=42,
            gradient_accumulation=4, automatic_microbatch_size=True))
        with (patch('training.distributed.launch') as launch,
              patch.object(train.lineage, 'training_model', return_value=('fixture', 'a' * 40))):
            cli.main(['train', 'cpt', '--data', 'unused', '--output', 'new-run', '--model', 'fixture',
                      '--parallelism', 'ddp', '--nproc', '2', '--packing', 'bfd',
                      '--token-budget', '128', '--token-budget-scope', 'global',
                      '--no-packing-shuffle'])
        worker = launch.call_args.args[1]
        for flag, value in (('--packing', 'bfd'), ('--token-budget', '128'),
                            ('--token-budget-scope', 'global')):
            self.assertEqual(worker[worker.index(flag) + 1], value)
        self.assertIn('--no-packing-shuffle', worker)
        with patch.object(train, 'main', side_effect=lambda argv, **_kwargs: argv) as resumed_main:
            resumed = cli.main(['train', 'cpt', '--data', 'unused', '--model', 'fixture',
                                '--resume=checkpoint.pt', '--packing', 'bfd', '--dry-run'])
        self.assertIn('--resume=checkpoint.pt', resumed)
        resumed_main.assert_called_once()

    def test_bench_train_records_candidate_and_baseline_batching_plans(self):
        from evaluation import training_speed as speed
        from training.token_batching import policy_from_args

        config = SimpleNamespace(vocab_size=64)
        args = speed.parse_args(['--model', 'unused', '--device', 'cpu', '--max-length', '16',
                                 '--batch-size', '2', '--gradient-accumulation', '2',
                                 '--baseline-token-budget', '8',
                                 '--packing', 'bfd', '--token-budget', '16'])
        policy, metrics = speed.batching_report(args, config)
        self.assertEqual((policy['mode'], policy['token_budget'], policy['automatic_microbatch_size']),
                         ('packed', 16, True))
        self.assertEqual((metrics['packed_batches'], metrics['valid_tokens'], metrics['padding_ratio']),
                         (4, 60, 0.0))
        self.assertAlmostEqual(metrics['packing_utilization'], 60 / 64)
        legacy = speed.parse_args(['--model', 'unused', '--device', 'cpu'])
        self.assertIsNone(speed.batching_report(legacy, config))

        def measure(_torch, measured, *_args, **_kwargs):
            policy = policy_from_args(measured, world=1)
            rows = speed.synthetic_rows(config, measured, 0)
            supervised = sum(len(row.target) for row in rows)
            effective = sum(row.length - 1 for row in rows)
            return dict(effective_tokens_per_second=100, median_ms=1,
                        supervised_tokens_per_update=supervised,
                        effective_tokens_per_update=effective,
                        hardware={'partitions': []}, peak_allocated_bytes_by_device={},
                        **({'batching': policy.record()} if policy else {}))

        with (patch.object(speed, 'benchmark_revision', return_value='a' * 40),
              patch.object(speed, 'measure', side_effect=measure) as measured):
            report = speed.run(args)
        self.assertEqual(report['baseline']['batching']['mode'], 'padded-tokens')
        self.assertEqual(report['candidate']['batching']['mode'], 'packed')
        self.assertIsNone(measured.call_args_list[0].args[1].packing)
        self.assertEqual(measured.call_args_list[0].args[1].token_budget, 8)
        self.assertEqual(measured.call_args_list[1].args[1].packing, 'bfd')
        self.assertFalse(report['same_execution_settings'])

        def unmatched(_torch, measured, *_args, **_kwargs):
            result = measure(_torch, measured, *_args, **_kwargs)
            if measured.packing == 'bfd':
                result['supervised_tokens_per_update'] -= 1
            return result

        with (patch.object(speed, 'benchmark_revision', return_value='a' * 40),
              patch.object(speed, 'measure', side_effect=unmatched),
              self.assertRaisesRegex(RuntimeError, 'Unmatched supervised_tokens_per_update')):
            speed.run(args)

    def test_train_rejects_files_and_symlinks_as_output(self):
        checkpoint = self.work / 'checkpoint.pt'
        checkpoint.write_bytes(b'old-checkpoint')
        broken = self.work / 'existing-link'
        broken.symlink_to('missing')
        for stage, output in (('cpt', checkpoint), ('sft', broken), ('rl', checkpoint), ('qat', broken)):
            with self.subTest(stage=stage):
                stage_opts = (('--init-full', 'missing-parent') if stage in ('rl', 'qat')
                              else ('--model', 'unavailable-model'))
                path = output.name
                output_flags = (f'--output={path}',) if stage == 'sft' else ('--output', path)
                result = self.command('train', stage, '--data', 'missing-data', *stage_opts,
                                      *output_flags, success=False)
                self.assertEqual(result.returncode, 2)
                self.assertIn('must not be a symlink' if output == broken else 'not a directory', result.stderr)
                self.assertIn(path, result.stderr)
                self.assertNotIn('Traceback', result.stderr)
                self.assertNotIn('FileExistsError', result.stderr)
        self.assertEqual(checkpoint.read_bytes(), b'old-checkpoint')
        self.assertTrue(broken.is_symlink())
        self.assertFalse((self.work / 'missing').exists())

    def test_train_reports_output_created_after_preflight(self):
        out = self.work / 'new'

        def race(args):
            out.mkdir()
            (out / 'owner.txt').write_text('other run', encoding='utf-8')
            args.output.mkdir()

        error = io.StringIO()
        with (patch.object(train, 'run', side_effect=race), redirect_stderr(error),
              self.assertRaises(SystemExit) as stopped):
            cli.main(['train', 'cpt', '--data', 'unused', '--model', 'fixture', '--output', str(out)])
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn(str(out), error.getvalue())
        self.assertNotIn('Traceback', error.getvalue())
        self.assertEqual((out / 'owner.txt').read_text(encoding='utf-8'), 'other run')

    def test_layer_splitting_is_explicit_for_all_training_stages(self):
        from training import rl

        for stage in cli.STAGES:
            with self.subTest(stage=stage):
                help_text = self.command('train', stage, '--help').stdout
                options = 'ddp,fsdp2,mp,mp-pipeline' + (',cp,cp-fsdp2' if stage == 'cpt' else '')
                self.assertIn('--parallelism {' + options + '}', help_text)
                self.assertNotIn('--split-model', help_text)
                stage_opts = (['--init-full', 'parent'] if stage in ('qat', 'rl')
                              else ['--model', 'Qwen/Qwen3.5-2B'])
                command = ['train', stage, '--data', 'unused', '--output', 'new-run', *stage_opts]
                runner = rl if stage == 'rl' else train
                with patch.object(runner, 'run', side_effect=lambda args: args):
                    self.assertFalse(cli.main(command).split_model)
                    self.assertTrue(cli.main([*command, '--split-model']).split_model)

    def test_unified_parallelism_normalizes_to_the_established_training_paths(self):
        from training import cli, train

        base = ['train', 'cpt', '--data', 'unused', '--output', 'new-run', '--model', 'not-a-real-model']
        with patch.object(train, 'run', side_effect=lambda args: args):
            one = cli.main(base)
            self.assertFalse(one.split_model or one.ddp or one.fsdp2)
            self.assertIsNone(one.nproc)
            for mode, pipelined in (('mp', False), ('mp-pipeline', True)):
                args = cli.main([*base, '--parallelism', mode])
                self.assertTrue(args.split_model)
                self.assertIs(args.mp_pipeline, pipelined)
                self.assertIsNone(args.nproc)
            # Legacy split commands remain valid, and legacy no flag auto-pipelines
            # under the same conditions as before.
            args = cli.main([*base, '--split-model'])
            self.assertTrue(args.split_model)
            self.assertIsNone(args.mp_pipeline)
        for mode in ('ddp', 'fsdp2'):
            with (patch('training.distributed.launch') as launch,
                  patch.object(train.lineage, 'training_model', return_value=('fixture', 'a'*40))):
                cli.main([*base, f'--parallelism={mode}', '--nproc', '3'])
                stage, worker, ranks, device = launch.call_args.args
                self.assertEqual((stage, ranks, device), ('cpt', 3, 'cuda'))
                self.assertFalse(any(x.startswith('--parallelism') for x in worker))
                self.assertEqual(launch.call_args.kwargs['fsdp2'], mode == 'fsdp2')
                cli.main([*base, '--parallelism', mode])
                self.assertEqual(launch.call_args.args[2], 2)
            with patch.dict(os.environ, {'LOCAL_RANK': '0'}), patch.object(train, 'run', side_effect=lambda args: args):
                args = cli.main([*base, '--parallelism', mode])
                self.assertIsNone(args.nproc)
                self.assertIs(args.ddp, mode == 'ddp')
                self.assertIs(args.fsdp2, mode == 'fsdp2')

    def test_fsdp2_timer_and_stop_are_accepted_and_forwarded(self):
        from training import train

        base = ['train', 'cpt', '--data', 'unused', '--output', 'new-run', '--model', 'fixture',
                '--parallelism', 'fsdp2', '--nproc', '2', '--stop-after', '100',
                '--upload-buffer', '10', '--hf-repo', 'org/private']
        with (patch('training.distributed.launch') as launch,
              patch.object(train.lineage, 'training_model', return_value=('fixture', 'a' * 40))):
            cli.main(base)
        worker = launch.call_args.args[1]
        self.assertEqual(worker[worker.index('--stop-after') + 1], '100')
        self.assertEqual(worker[worker.index('--upload-buffer') + 1], '10')
        self.assertEqual(worker[worker.index('--hf-repo') + 1], 'org/private')
        self.assertTrue(launch.call_args.kwargs['fsdp2'])
        timer = base[:base.index('--stop-after')] + ['--checkpoint-after', '100']
        with (patch('training.distributed.launch') as launch,
              patch.object(train.lineage, 'training_model', return_value=('fixture', 'a' * 40))):
            cli.main(timer)
        worker = launch.call_args.args[1]
        self.assertEqual(worker[worker.index('--checkpoint-after') + 1], '100')
        self.assertNotIn('--upload-buffer', worker)

    def test_parallelism_rejects_conflicts_before_model_load(self):
        for opts, message in (
            (('--parallelism','mp','--nproc','2'), 'one process and two GPUs'),
            (('--parallelism','mp-pipeline','--split-model'), 'cannot be combined'),
            (('--parallelism','ddp','--no-mp-pipeline'), 'cannot be combined'),
            (('--parallelism','mp','--device','cpu'), 'requires CUDA'),
        ):
            result = self.command('train', 'cpt', '--data','unused', '--output','new-run',
                                  *opts, success=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn(message, result.stderr)

    def test_layer_split_rejects_incompatible_device_and_parallel_modes_up_front(self):
        for stage in cli.STAGES:
            base = ['train', stage, '--data', 'unused', '--output', 'new-run', '--split-model']
            if stage in ('qat','rl'):
                base.extend(['--init-full','parent'])
            candidates = [('--device','cpu'), ('--device','tpu')]
            if stage != 'rl':
                candidates.extend([('--nproc','2'), ('--ddp',)])
            for extra in candidates:
                with self.subTest(stage=stage, extra=extra):
                    result = self.command(*base, *extra, success=False)
                    self.assertIn('--split-model', result.stderr)
                    self.assertNotIn('Traceback', result.stderr)
    def test_model_switches_are_independent_opt_in_flags(self):
        from training import train

        defaults = dict(architecture='dense', ple=False, gated_residual=False, esc=False, mtp=False, s0=False, block_attnres=False)
        flags = {'--loop': ('architecture', 'loop'), '--ple': ('ple', True),
                 '--block-attnres': ('block_attnres', True), '--s0': ('s0', True),
                 '--gated-residual': ('gated_residual', True), '--esc': ('esc', True), '--mtp': ('mtp', True)}
        for extra in ([], *([flag] for flag in flags), list(flags)):
            with self.subTest(flags=extra), patch.object(train, 'run', side_effect=lambda args: args):
                args = cli.main(['train', 'cpt', '--model', 'Qwen/Qwen3.5-2B', '--device', 'cpu',
                                 '--data', 'unused', '--dry-run', *extra])
                expected = dict(defaults)
                expected.update(flags[flag] for flag in extra)
                self.assertEqual({name: getattr(args, name) for name in defaults}, expected)
        for prefix in (('plan', 'cpt'), ('train', 'cpt'), ('smoke',), ('doctor',)):
            options = self.command(*prefix, '--help').stdout
            self.assertIn('--loop', options)
            self.assertNotIn('--architecture', options)
            if prefix != ('doctor',):
                for flag in flags:
                    self.assertIn(flag, options)
            for flag in ('--no-ple', '--no-gated-residual', '--no-mtp', '--no-loop'):
                self.assertNotIn(flag, options)

    def test_retired_architecture_and_adapter_options_are_not_launched(self):
        for stage in ('cpt', 'sft', 'qat'):
            help_text = self.command('train', stage, '--help').stdout
            self.assertIn('--loop', help_text)
            self.assertNotIn('--init-adapter', help_text)
            self.assertNotIn('--method', help_text)
        for prefix, flags in (
            (('train', 'cpt'), ('--architecture', 'loopres')),
            (('train', 'sft'), ('--architecture', 'moe')),
            (('train', 'cpt'), ('--no-ple',)),
            (('train', 'cpt'), ('--no-mtp',)),
            (('train', 'cpt'), ('--no-gated-residual',)),
            (('train', 'cpt'), ('--no-loop',)),
            (('plan', 'cpt'), ('--architecture', 'loopres')),
            (('bench-train',), ('--model', 'unused', '--baseline-architecture', 'loopres')),
            (('train', 'sft'), ('--data', 'unused', '--method', 'rslora')),
            (('train', 'rl'), ('--init-adapter', 'unused')),
            (('eval',), ('--adapter', 'unused')),
        ):
            with self.subTest(command=prefix, flags=flags):
                result = self.command(*prefix, *flags, success=False)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn('Traceback', result.stderr)

    def test_plan_help_lists_option_defaults(self):
        result = self.command('plan', '--help')
        help_text = ' '.join(result.stdout.split())
        for value in ('default: cpt', 'omit for the original Dense backbone', 'default: auto',
                      'auto uses throughput', 'try 4096', 'default: 1',
                      'data/<stage>', 'runs/<stage>-01', '--json'):
            self.assertIn(value, help_text)

    def test_device_precision_controls_are_validated_before_loading_weights(self):
        base = ('train', 'cpt', '--data', 'any', '--output', 'out', '--model', 'tiny')
        for flags, reason in (
            (('--device','cpu','--mixed-precision','bf16'), 'CPU training uses FP32'),
            (('--device','cpu','--tf32','on'), 'needs supported CUDA GPUs'),
            (('--fsdp2','--nproc','2','--mixed-precision','fp16'), 'validated sharded GradScaler'),
        ):
            with self.subTest(flags=flags):
                run = self.command(*base, *flags, success=False)
                self.assertIn(reason, run.stderr)
                self.assertNotIn('Traceback', run.stderr)

    def test_new_sharding_flags_fail_closed_before_loading_weights(self):
        base = ('train', 'cpt', '--data', 'any', '--output', 'out', '--model', 'tiny')
        for flags, reason in [
            (('--fsdp2',), 'needs --nproc'),
            (('--fsdp2', '--nproc', '2', '--split-model'), '--split-model cannot'),
            (('--fsdp2', '--nproc', '2', '--fsdp-cpu-offload', '--optimizer', 'adafactor'),
             '--fsdp-cpu-offload is currently supported with --optimizer adamw'),
            (('--fsdp-cpu-offload',), 'requires --fsdp2'),
        ]:
            with self.subTest(flags=flags):
                result = self.command(*base, *flags, success=False)
                self.assertIn(reason, result.stderr)
                self.assertNotIn('Traceback', result.stderr)

    def test_prepare_only_rebuilds_when_explicitly_requested(self):
        self.command('prepare', 'cpt', '--smoke', '--output', 'my split')
        self.command('prepare', 'cpt', '--check', '--output', 'my split')
        manifest = json.loads((self.work / 'my split/manifest.json').read_text())
        self.assertGreater(manifest['files']['train']['rows'], 0)
        cmd = ('prepare', 'cpt', '--smoke', '--output', 'my split')
        failed = self.command(*cmd, success=False)
        self.assertEqual(failed.returncode, 2)
        self.assertIn('--check', failed.stderr)
        self.assertIn('--overwrite', failed.stderr)
        self.assertNotIn('Traceback', failed.stderr)
        self.assertEqual(json.loads((self.work / 'my split/manifest.json').read_text()), manifest)
        result = self.command(*cmd, '--seed', 73, '--overwrite', '--preview', '1')
        self.assertIn('train.jsonl', result.stderr)
        self.assertEqual(json.loads((self.work / 'my split/manifest.json').read_text())['seed'], 73)
        self.command('prepare', 'cpt', '--check', '--overwrite', '--output', 'my split', success=False)
        self.command('prepare', 'cpt', '--check', '--output', 'my split')

    def test_clean_requires_an_explicit_txt_folder(self):
        ignored = self.work / 'data/zh-tw/raw'
        ignored.mkdir(parents=True)
        picked = self.work / '我的 語料'
        picked.mkdir()
        text = ('清晨的海風穿過窗邊，旅人慢慢走進市場。\n'
                '遠處的漁船靠岸，碼頭上的人忙著整理貨物。\n'
                '店家把新鮮水果排進木箱，等第一批客人來。')
        (ignored / '不該讀.txt').write_text(text, encoding='utf-8')
        (picked / '選定來源.txt').write_text(text, encoding='utf-8')
        output = self.work / 'chosen.jsonl'
        failed = self.command('clean', '--output', str(output), success=False)
        self.assertIn('--input is required', failed.stderr)
        self.assertFalse(output.exists())

        self.command('clean', '--input', str(picked), '--output', str(output))
        rows = [json.loads(line) for line in output.read_text(encoding='utf-8').splitlines()]
        self.assertEqual([row['doc_id'] for row in rows], ['選定來源'])
        self.command('clean', '--check', '--output', str(output))
        failed = self.command('clean', '--input', picked, '--output', output, success=False)
        self.assertIn('--overwrite', failed.stderr)
        self.assertIn('--check', failed.stderr)
        self.assertNotIn('Traceback', failed.stderr)
        (picked / '選定來源.txt').write_text(text.replace('清晨', '傍晚'), encoding='utf-8')
        self.command('clean', '--input', picked, '--output', output, '--overwrite')
        self.assertIn('傍晚', output.read_text(encoding='utf-8'))
        self.command('clean', '--check', '--output', output)

    def test_clean_prunes_environment_folders_and_reports_absolute_conflicts(self):
        picked = self.work / '語料庫'
        text = '第一段正文。\n第二段正文。\n第三段正文。'
        for name in ('第一卷/正文.txt', '第二卷/另一篇.txt', '.venv/lib/正文.txt',
                     '.git/info/正文.txt', '第二卷/.venv/正文.txt', '第二卷/.git/info/另一篇.txt'):
            path = picked / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding='utf-8')
        self.command('clean', '--input', picked.name, '--output', 'corpus.jsonl')
        rows = [json.loads(line) for line in (self.work / 'corpus.jsonl').read_text(
            encoding='utf-8').splitlines()]
        self.assertEqual({Path(row['source']) for row in rows},
                         {Path('第一卷/正文.txt'), Path('第二卷/另一篇.txt')})

        (picked / '第二卷/正文.txt').write_text(text, encoding='utf-8')
        result = self.command('clean', '--input', picked.name, '--output', 'clash.jsonl',
                              success=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn('Duplicate document names', result.stderr)
        self.assertIn(str(picked / '第一卷/正文.txt'), result.stderr)
        self.assertIn(str(picked / '第二卷/正文.txt'), result.stderr)
        self.assertNotIn(str(picked / '.venv/lib/正文.txt'), result.stderr)
        self.assertNotIn('Traceback', result.stderr)
        self.assertFalse((self.work / 'clash.jsonl').exists())

    def test_setup_and_doctor_explain_the_old_system_python(self):
        for operation in (runtime.setup, runtime.doctor):
            err = io.StringIO()
            with (self.subTest(operation=operation.__name__), redirect_stderr(err),
                  patch.object(runtime.sys, 'version_info', (3, 9, 12)),
                  patch.object(runtime.sys, 'executable', '/usr/bin/python3'),
                  patch.object(runtime, 'version') as package_probe):
                with self.assertRaises(SystemExit) as caught:
                    operation([])
                self.assertEqual(caught.exception.code, 1)
                self.assertIn('Python 3.9.12 (/usr/bin/python3)', err.getvalue())
                self.assertIn('bash training/setup-uv.sh', err.getvalue())
                package_probe.assert_not_called()

    def test_doctor_lists_and_checks_compile_worker_flag(self):
        help_text = self.command('doctor', '--help').stdout
        self.assertIn('--gdn-compile-workers', help_text)
        self.assertIn('auto CPU/RAM', ' '.join(help_text.split()))
        self.assertIn('--check-ce', help_text)
        self.assertIn('--mixed-precision', help_text)
        self.assertIn('--gpu-smoke', help_text)
        self.assertIn('--output', help_text)
        self.assertIn('--json', help_text)
        self.assertIn('--device', help_text)
        result = self.command('doctor', '--device', 'cpu', success=False)
        self.assertIn('--device cpu requires --gpu-smoke', result.stderr)
        result = self.command('doctor', '--device', 'cpu', '--gpu-smoke', '--mixed-precision', 'bf16', success=False)
        self.assertIn('--device cpu requires --mixed-precision off or auto', result.stderr)
        result = self.command('doctor', '--check-ce', '--loss-backend', 'streamed',
                              '--mixed-precision', 'fp16', success=False)
        self.assertIn('require BF16 or FP32', result.stderr)
        self.assertIn('--loss-backend', help_text)
        self.assertIn('--logit-chunk-size', help_text)
        result = self.command('doctor', '--gdn-compile-workers', '0', success=False)
        self.assertIn('--gdn-compile-workers must be a positive integer', result.stderr)
        result = self.command('doctor', '--loss-backend', 'standard', success=False)
        self.assertIn('require --check-ce', result.stderr)
        result = self.command('doctor', '--check-ce', '--loss-backend', 'standard',
                              '--logit-chunk-size', '4', success=False)
        self.assertIn('--logit-chunk-size requires', result.stderr)

    def test_doctor_cpu_acceptance_writes_portable_report(self):
        from training import acceptance

        output = self.work / 'reports' / 'doctor.json'
        environment = {'device': 'cpu', 'gpus': [{'index': None, 'name': 'CPU', 'dtype': 'float32'}]}

        def check(_args, _progress, *, report=None):
            report['environment'] = environment
            return environment

        def smoke(_args, _environment, _progress, report):
            report['checks'].append({
                'name': 'cpu.tiny_update', 'status': 'passed', 'changed_parameters': 1})
            return report

        stdout, stderr = io.StringIO(), io.StringIO()
        with (patch.object(runtime, 'check_environment', side_effect=check),
              patch.object(acceptance, 'run', side_effect=smoke) as smoke_run,
              redirect_stdout(stdout), redirect_stderr(stderr)):
            runtime.doctor(['--device', 'cpu', '--gpu-smoke', 'tiny', '--output', str(output)])
        report = json.loads(output.read_text(encoding='utf-8'))
        self.assertEqual(report['schema'], 'kai-doctor-acceptance-v1')
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['options']['device'], 'cpu')
        self.assertEqual(report['options']['gpu_smoke'], 'tiny')
        self.assertEqual([row['name'] for row in report['checks']], ['environment', 'cpu.tiny_update'])
        self.assertEqual(report['checks'][-1]['changed_parameters'], 1)
        self.assertEqual(smoke_run.call_count, 1)
        self.assertIn('Doctor report:', stdout.getvalue())

    def test_doctor_failure_still_writes_portable_report(self):
        output = self.work / 'reports' / 'failed-doctor.json'
        result = self.command('doctor', '--device', 'cpu', '--gpu-smoke', 'tiny',
                              '--output', output, success=False, env={'WORLD_SIZE': '2'})
        report = json.loads(output.read_text(encoding='utf-8'))
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(report['checks'][-1]['status'], 'failed')
        self.assertIn('Run doctor once before launching DDP workers', report['error']['message'])
        self.assertIn('Multiple worker processes detected', result.stderr)
        self.assertIn('Doctor report:', result.stdout)

    def test_gdn_compile_workers_shared_by_gpu_commands(self):
        for flags in (('bench-train', '--model', 'tiny'), ('train', 'cpt', '--model', 'tiny',
                      '--data', 'any', '--output', 'out'), ('smoke', '--output', 'out'), ('plan', 'cpt')):
            with self.subTest(flags=flags):
                result = self.command(*flags, '--gdn-compile-workers', '0', success=False)
                self.assertIn('--gdn-compile-workers must be a positive integer', result.stderr)

    def test_doctor_precision_tracks_native_support_and_explicit_selection(self):
        from training import precision

        torch = SimpleNamespace(float16='fp16', float32='fp32', bfloat16='bf16')
        with patch.object(precision, 'capable', return_value=precision.Capabilities(False, True, False)):
            self.assertEqual(runtime.probe_dtype(torch, 0, 'auto'), 'fp32')
            self.assertEqual(runtime.probe_dtype(torch, 0, 'fp16'), 'fp16')
            with self.assertRaisesRegex(ValueError, 'cuda:1.*bf16'):
                runtime.probe_dtype(torch, 1, 'bf16')
        with patch.object(precision, 'capable', return_value=precision.Capabilities(True, True, True)):
            self.assertEqual(runtime.probe_dtype(torch, 0, 'auto'), 'bf16')
            self.assertEqual(runtime.probe_dtype(torch, 0, 'off'), 'fp32')

    def test_doctor_flushes_current_stage_before_a_gpu_probe(self):
        from kai_model import ce
        from training import acceleration, cpu_resources, dependency_profiles, gpu_kernels, prep_workers, triton_warmup

        profile = SimpleNamespace(name='primary', transformers='5.27.1',
                                  package_pins=lambda: {'fixture-one': '1', 'fixture-two': '2'})
        flushed = []
        class Output(io.StringIO):
            def flush(self):
                if self.getvalue():
                    flushed.append(self.getvalue().splitlines()[-1])

        class Tensor:
            @property
            def grad(self):
                return self

            def __matmul__(self, other):
                return self

            def backward(self):
                pass

            def mean(self):
                return self

            all = abs = sum = float = mean

            def item(self):
                return 1

        def packages():
            self.assertIn('GPU checks | Checking Gated DeltaNet packages', flushed[-1])

        def memory(index):
            self.assertIn(f'{index}/2 GPUs', flushed[-1])
            self.assertIn(f'cuda:{index}: Testing memory and gradients', flushed[-1])
            return 10 * 2**30, 16 * 2**30

        def sdpa(*args, **kwargs):
            self.assertIn('Testing memory and gradients', flushed[-1])
            return Tensor()

        stop_on_second = True

        def gdn(_torch, devices, _dtype, **kwargs):
            self.assertIn(f'{devices[0]}: Testing Gated DeltaNet (may compile)', flushed[-1])
            if stop_on_second and devices[0] == 'cuda:1':
                raise RuntimeError('end of probe fixture')
            return {}, {}

        torch = SimpleNamespace(__version__='fixture', version=SimpleNamespace(cuda='13.0'),
                                autograd=SimpleNamespace(set_multithreading_enabled=nullcontext),
                                cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 2,
                                                     mem_get_info=memory, get_device_capability=lambda: (7, 5),
                                                     device=nullcontext, is_bf16_supported=lambda **k: False,
                                                     get_device_name=lambda _: 'fixture GPU'),
                                ones=lambda *a, **k: Tensor(), isfinite=lambda x: x,
                                device=lambda kind, i: f'{kind}:{i}',
                                float16='float16', float32='float32', bfloat16='bfloat16',
                                nn=SimpleNamespace(functional=SimpleNamespace(scaled_dot_product_attention=sdpa)))
        stdout, stderr = io.StringIO(), Output()
        with (patch.dict(sys.modules, torch=torch), patch.dict(os.environ, WORLD_SIZE='1'),
              patch.object(dependency_profiles, 'profile_for_runtime', return_value=profile),
              patch.object(gpu_kernels, 'check_installed', side_effect=packages),
              patch.object(acceleration, 'gdn_plan', side_effect=gdn),
              patch.object(prep_workers.os, 'sched_getaffinity', return_value=set(range(12)), create=True),
              patch.object(prep_workers, '_cpu_quotas', return_value=()),
              patch.object(cpu_resources, 'available_ram', return_value=(64 * cpu_resources.GIB, None)),
              patch.object(triton_warmup, '_triton_runtime',
                           return_value=(SimpleNamespace(prune_configs=None, _bench=None), None, None, None)),
              redirect_stdout(stdout), redirect_stderr(stderr), self.assertRaises(SystemExit) as outcome):
            cli.main(['doctor'])
        self.assertEqual(outcome.exception.code, 1)
        self.assertIn('end of probe fixture', stderr.getvalue())
        display = stderr.getvalue()
        self.assertIn('Doctor [1/5] Python & CUDA | Importing PyTorch', display)
        self.assertIn('up to 12 CPU workers for Triton', display)
        self.assertIn('Looking for CUDA GPUs', display)
        self.assertIn('0/2 GPUs', display)
        self.assertIn('1/2 GPUs', display)
        self.assertNotIn('2/2 GPUs', display)
        self.assertNotIn('Doctor [3/5]', display)
        self.assertNotIn('Doctor [', stdout.getvalue())

        stop_on_second = False
        fake_packages = dict(torch=torch, transformers=SimpleNamespace(Qwen3_5ForCausalLM=object()))
        torch.optim = fake_packages['torch.optim'] = SimpleNamespace(Adafactor=object(), Muon=object())
        ce_report = dict(ok=True, liger=dict(version=None), backends={
            name: dict(status='ok' if name != 'fused' else 'unavailable', max_abs_delta=dict(loss=0.))
            for name in ('standard', 'chunked', 'fused')})
        flushed.clear()
        stdout, stderr = io.StringIO(), Output()
        with (patch.dict(sys.modules, fake_packages), patch.dict(os.environ, WORLD_SIZE='1'),
              patch.object(gpu_kernels, 'check_installed', side_effect=packages),
              patch.object(acceleration, 'gdn_plan', side_effect=gdn),
              patch.object(dependency_profiles, 'profile_for_runtime', return_value=profile),
              patch.object(runtime, 'version', side_effect=['1', '2']),
              patch.object(ce, 'probe', return_value=ce_report) as ce_probe,
              patch.object(ce, 'format_probe', return_value='standard=ok; chunked=ok; fused=unavailable'),
              redirect_stdout(stdout), redirect_stderr(stderr)):
            runtime.doctor(['--check-ce', '--gpu-smoke', 'off'])
        self.assertEqual(ce_probe.call_count, 2)
        for index, call in enumerate(ce_probe.call_args_list):
            self.assertEqual(call.args, (torch, f'cuda:{index}', 'float32'))
            # The CE probe explicitly forwards the optional Liger tile
            # and mode controls; unset controls preserve automatic defaults.
            self.assertEqual(call.kwargs, dict(requested=None, chunk_size=256,
                                               liger_chunk_mem_const=None, liger_ce_mode=None))
        self.assertIn('CE standard=ok; chunked=ok; fused=unavailable', stdout.getvalue())
        self.assertIn('CE checks passed', stdout.getvalue())
        self.assertIn('probe dtype float32', stdout.getvalue())
        display = stderr.getvalue()
        self.assertRegex(display, r'2/2 GPUs\s+100% \| \[OK\] All GPU probes finished\.')
        self.assertRegex(display, r'2/2 packages\s+100% \| \[OK\] All pinned versions match\.')
        self.assertIn('Doctor [4/4] Training imports | [OK] Training packages imported.', display)
        self.assertNotIn('Checking fixture-', display)
        self.assertNotIn('\x1b', display)
        self.assertIn('GPU environment checks passed.', stdout.getvalue())

    def test_setup_constraints_and_cpu_refusal(self):
        calls = []
        def spy(argv, check):
            self.assertTrue(check)
            calls.append(list(argv))
            if '-c' in argv:
                self.assertEqual(Path(argv[argv.index('-c') + 1]).read_text(), 'torch===2.12.0+cu130\n')
        torch = SimpleNamespace(version=SimpleNamespace(cuda='13.0'))
        with (patch.dict(sys.modules, torch=torch), patch.object(runtime.sys, 'version_info', (3, 12, 16)),
              patch.object(runtime, 'version', return_value='2.12.0+cu130'),
              patch.object(runtime.subprocess, 'run', side_effect=spy), redirect_stdout(io.StringIO())):
            cli.main(['setup', '--wheelhouse', '/mnt/wheels'])
            self.assertIn('--no-index', calls[0])
            self.assertEqual(calls[1][-2:], ['--wheelhouse', '/mnt/wheels'])
            self.assertTrue(calls[1][1].endswith('/gpu_kernels.py'))
            torch.version.cuda = None
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                runtime.setup([])
            self.assertEqual(len(calls), 2)

    def test_existing_cuda_setup_reuses_one_wheel_without_disabling_index(self):
        wheel = self.work / 'renamed wheel'
        wheel.touch()
        torch = SimpleNamespace(version=SimpleNamespace(cuda='13.0'))
        with (patch.dict(sys.modules, torch=torch), patch.object(runtime.sys, 'version_info', (3, 12, 16)),
              patch.object(runtime, 'version', return_value='2.12.0+cu130'),
              patch.object(runtime.subprocess, 'run') as run, redirect_stdout(io.StringIO())):
            cli.main(['setup', '--causal-wheel', str(wheel)])
            calls = [c.args[0] for c in run.call_args_list]
            self.assertEqual(len(calls), 2)
            self.assertTrue(all('--no-index' not in cmd for cmd in calls))
            self.assertEqual(calls[1][-2:], ['--causal-wheel', str(wheel.resolve())])
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                runtime.setup(['--causal-wheel', str(wheel), '--wheelhouse', str(self.work)])
            self.assertEqual(run.call_count, 2)

    @unittest.skipUnless(all(find_spec(x) for x in ('torch', 'transformers')), 'requires training stack')
    def test_real_tiny_update_resume_and_stage_transfer(self):
        from .test_sft import tiny_model
        tiny_model(self.work / 'tiny')
        cpu = ['--device', 'cpu', '--model', 'tiny']
        self.command('smoke', '--output', 'runs/first', *cpu)
        self.command('prepare', 'sft', '--output', 'data/sft')
        checkpoint = self.work / 'runs/first/checkpoint.pt'
        first_bytes = checkpoint.read_bytes()
        self.command('train', 'sft', '--data', 'data/sft', '--output', 'runs/first', '--dry-run', *cpu)
        first = self.command('train', 'sft', '--data', 'data/sft', '--output', 'runs/first',
                             '--max-steps', '1', '--gradient-accumulation', '1', *cpu)
        self.assertIn('KAI run output: runs/first/run-0001', first.stderr)
        child_summary = json.loads((self.work / 'runs/first/run-0001/summary.json').read_text())
        self.assertEqual((child_summary['start_step'], child_summary['step']), (0, 1))
        result = self.command('train', 'sft', '--data', 'data/sft', '--output', 'runs/first',
                              '--resume', 'runs/first/checkpoint.pt', '--max-steps', '2',
                              '--gradient-accumulation', '1', *cpu)
        summary = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual((summary['start_step'], summary['step']), (1, 2))
        self.assertTrue(summary['supervised_tokens_this_run'] > 0 and math.isfinite(summary['validation_loss_after']))
        self.assertEqual(checkpoint.read_bytes(), first_bytes)
        self.assertIn('KAI resume output: runs/first/resume-0001', result.stderr)
        self.command('train', 'qat', '--data', 'data/sft', '--init-full', 'runs/first/resume-0001',
                     '--output', 'runs/qat', '--max-steps', '1', '--gradient-accumulation', '1', *cpu)
        info = json.loads((self.work / 'runs/qat/run.json').read_text())
        self.assertEqual(info['signature']['parent']['checkpoint_sha256'], summary['checkpoint_sha256'])
        self.assertGreater(info['hardware']['trainable_parameters'], 0)
        self.assertEqual(info['hardware']['trainable_parameters'], info['hardware']['total_parameters'])


    @unittest.skipUnless(all(find_spec(x) for x in ('torch', 'transformers')), 'requires training stack')
    def test_muon_cpt_updates_both_parameter_groups_and_resumes(self):
        import torch
        from training import qwen
        from training.optimizers import hidden_matrices
        from .test_sft import tiny_model

        tiny_model(self.work / 'tiny')
        raw = self.work / 'data/zh-tw/raw'
        raw.mkdir(parents=True)
        sources = [
            ("山路", "天色慢慢亮起，遠方山脈在潮濕的空氣中顯出清楚的輪廓。\n"
                     "旅人走過石板小路，沿途聽見竹葉在風中輕輕摩擦。\n"
                     "孩子在山徑轉彎的地方拾起種子，準備帶回家栽種。"),
            ("港口", "漁船靠岸時，碼頭邊的人們忙著整理繩索與清晨捕獲的漁貨。\n"
                     "漁夫打開船艙，把整理好的漁獲交給等候多時的店家。\n"
                     "海風午後轉強，幾隻鳥停在路燈上等待浪潮慢慢退去。"),
        ]
        for name, content in sources:
            (raw / f'{name}.txt').write_text(content, encoding='utf-8')
        self.command('clean', '--input', str(raw), '--output', 'data/corpus.jsonl')
        self.command('prepare', 'cpt', '--input', 'data/corpus.jsonl',
                     '--output', 'data/cpt')
        base = ['train', 'cpt', '--data', 'data/cpt', '--device', 'cpu', '--model', 'tiny',
                '--optimizer', 'muon', '--gradient-accumulation', '1', '--epochs', '2']
        # oneDNN's CPU convolution backward is not bitwise reproducible across a
        # fresh process and a resumed process when causal_conv1d is unavailable.
        # Keep the exact-resume assertions, but use the deterministic CPU path.
        (self.work / 'sitecustomize.py').write_text(
            'import torch\ntorch.backends.mkldnn.enabled = False\n', encoding='utf-8')
        env = {'PYTHONPATH': str(self.work) + os.pathsep + os.environ.get('PYTHONPATH', '')}
        self.command(*base, '--output', 'one', '--max-steps', '1', env=env)
        self.command(*base, '--output', 'resumed', '--resume', 'one/checkpoint.pt', env=env)
        self.command(*base, '--output', 'reference', env=env)
        mismatch = self.command(*base, '--optimizer', 'adamw', '--output', 'wrong',
                                '--resume', 'one/checkpoint.pt', success=False, env=env)
        self.assertIn('Resume mismatch', mismatch.stderr)

        def load(name):
            return torch.load(self.work / name / 'checkpoint.pt', weights_only=True, map_location='cpu')

        initial = qwen.load_model(str(self.work / 'tiny'), dtype=torch.float32)
        matrices = hidden_matrices(initial)
        canonical = dict(initial.named_parameters())
        one = load('one')
        self.assertEqual(one['signature']['optimizer'], 'torch-muon-adamw-rms-fp32-v1')
        self.assertEqual(one['signature']['lr'], 2e-5)
        groups = one['optimizer']['param_groups']
        self.assertEqual([group['kai_update'] for group in groups], ['muon', 'adamw'])
        for group, muon_group in zip(groups, (True, False), strict=True):
            names = [name for name, p in canonical.items() if (id(p) in matrices) == muon_group]
            states = dict(zip(names, (one['optimizer']['state'][i] for i in group['params']), strict=True))
            self.assertTrue(all(('momentum_buffer' if muon_group else 'exp_avg_sq') in s
                                for s in states.values()))
            name = ('model.layers.0.mlp.down_proj.weight' if muon_group else 'model.embed_tokens.weight')
            self.assertIn(name, states)
            self.assertFalse(torch.equal(canonical[name], one['full'][name]), name)
        self.assertEqual(load('reference')['step'], 2)
        torch.testing.assert_close(load('reference')['full'], load('resumed')['full'], atol=0, rtol=0)
        reference, resumed = load('reference')['optimizer'], load('resumed')['optimizer']
        self.assertEqual(reference['param_groups'], resumed['param_groups'])
        torch.testing.assert_close(reference['state'], resumed['state'], atol=0, rtol=0)


    @unittest.skipUnless(all(find_spec(x) for x in ('torch', 'transformers')), 'requires training stack')
    def test_cpt_default_uses_long_windows_and_trains_one_full_pass(self):
        from training import qwen
        from .test_sft import tiny_model

        tiny_model(self.work / 'tiny')
        raw = self.work / 'data/zh-tw/raw'
        raw.mkdir(parents=True)
        stories = [
            ('山居', ['山裡的霧跟著溪水緩緩升起，遮住屋外幾棵筆直的松樹。',
                      '銀白色的鳥停在窗邊，年輕的旅人安靜地望著遠方。',
                      '午後雨勢逐漸轉小，他沿著路徑尋找過夜的地方。']),
            ('海港', ['碼頭的燈光映照在海面，漁船靠岸時激起一圈圈浪花。',
                      '店家忙著把魚貨搬到攤位，帶著鮮味的海風吹過街道。',
                      '黃昏將至，石堤旁的孩童把手中的紙船放入水裡。']),
        ]
        for title, paragraphs in stories:
            (raw / f'{title}.txt').write_text('\n'.join(line * 30 for line in paragraphs),
                                             encoding='utf-8')
        self.command('clean', '--input', str(raw), '--output', 'data/corpus.jsonl')
        self.command('prepare', 'cpt', '--input', 'data/corpus.jsonl',
                     '--output', 'data/cpt')
        tok = qwen.load_tokenizer(str(self.work / 'tiny'))
        rows = (self.work / 'data/cpt/train.jsonl').read_text().splitlines()
        count = sum(len(tok.encode(json.loads(row)['text'], add_special_tokens=False)) + 1
                    for row in rows)
        self.assertGreater(count, 4096)

        base = ['train', 'cpt', '--data', 'data/cpt', '--model', 'tiny', '--device', 'cpu']
        result = self.command(*base, '--output', 'runs/cpt')
        info = json.loads((self.work / 'runs/cpt/run.json').read_text())
        summary = json.loads(result.stdout.splitlines()[-1])
        signature = info['signature']
        self.assertEqual((info['epochs'], signature['max_length']), (1, 4096))
        self.assertEqual((signature['batch_size'], signature['gradient_accumulation']), (1, 16))
        self.assertEqual(signature['data']['train']['max_tokens'], 4096)
        self.assertGreater(signature['data']['train']['used_windows'], 1)
        self.assertEqual(summary['supervised_tokens_this_run'], count)
        self.assertTrue((self.work / 'runs/cpt/checkpoint.pt').is_file())

        custom = self.command(*base, '--max-length', '1024', '--dry-run')
        split = json.loads(custom.stdout.splitlines()[-1])['train']
        self.assertEqual(split['max_tokens'], 1024)
        self.assertEqual(split['supervised_tokens'], count)


    @unittest.skipUnless(all(find_spec(x) for x in ('torch', 'transformers')), 'requires training stack')
    def test_sft_and_qat_default_preserves_long_dialogue_history(self):
        from training import qwen
        from .test_sft import tiny_model

        tiny_model(self.work / 'tiny')
        scenarios = [
            ('旅行', '我打算先搭火車再轉公車，沿途希望有時間吃午餐。', '轉車', '留半小時轉車。'),
            ('植栽', '陽臺有一小塊空地，我想選適合臺灣夏天的盆栽。', '澆水', '在早晨檢查盆土再澆水。'),
        ]
        rows = [dict(family_id=topic, messages=[
            dict(role='user', content=background * 35),
            dict(role='assistant', content='我會把這些條件納入規劃。'),
            dict(role='user', content=f'關於{question}，請只回覆一條建議。'),
            dict(role='assistant', content=answer),
        ]) for topic, background, question, answer in scenarios]
        data = self.work / 'dialogue.jsonl'
        data.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
        self.command('prepare', 'sft', '--input', 'dialogue.jsonl', '--reviewed',
                     '--output', 'data/sft')

        opts = ['--data', 'data/sft', '--model', 'tiny', '--device', 'cpu']
        legacy = self.command('train', 'sft', *opts, '--max-length', '512', '--dry-run', success=False)
        self.assertIn('increase --max-length', legacy.stderr)
        self.command('train', 'sft', *opts, '--output', 'runs/sft')
        self.command('train', 'qat', *opts, '--init-full', 'runs/sft', '--output', 'runs/qat')

        tok = qwen.load_tokenizer(str(self.work / 'tiny'))
        rows = (self.work / 'data/sft/train.jsonl').read_text().splitlines()
        targets = [train.encode(tok, json.loads(row)['messages']) for row in rows]
        expected = sum(len(example.target) for example in targets)
        longest = max(example.length for example in targets)
        self.assertGreater(longest, 2048)
        self.assertLessEqual(longest, 4096)
        for stage in ('sft', 'qat'):
            run = json.loads((self.work / f'runs/{stage}/run.json').read_text())
            summary = json.loads((self.work / f'runs/{stage}/summary.json').read_text())
            self.assertEqual(run['max_length'], 4096)
            self.assertEqual(run['signature']['max_length'], 4096)
            self.assertEqual(run['signature']['data']['train']['max_tokens'], longest)
            self.assertEqual(summary['supervised_tokens_this_run'], expected)


if __name__ == '__main__':
    unittest.main()
