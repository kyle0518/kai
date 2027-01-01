"""Token-only epoch planning, rank balance, and deterministic resume regressions."""

from .fixtures.profile_bridge import live_expected
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import qwen, sft, train
from training.token_batching import (
    build_epoch_plan,
    epoch_metrics,
    fallback_batch,
    materialize,
    policy_from_args,
)


def dataset(lengths, supervised=None):
    """Build length metadata from decoder-input lengths."""
    if supervised is None:
        supervised = lengths
    return SimpleNamespace(example_lengths=lambda: tuple(length + 1 for length in lengths),
                           supervised_lengths=lambda: tuple(supervised))


def options(**overrides):
    values = dict(packing='bfd', token_budget=16, token_budget_scope='rank',
                  packing_shuffle=True, seed=42, gradient_accumulation=2)
    values.update(overrides)
    return SimpleNamespace(**values)


class PolicyTests(unittest.TestCase):
    def test_legacy_policy_stays_disabled(self):
        self.assertIsNone(policy_from_args(SimpleNamespace(), world=1))
        self.assertIsNone(policy_from_args(options(packing='off', token_budget=None), world=2))

    def test_rank_and_global_budget_semantics(self):
        rank = policy_from_args(options(token_budget=128), world=2)
        self.assertEqual((rank.token_budget, rank.requested_token_budget, rank.scope), (128, 128, 'rank'))
        global_policy = policy_from_args(options(token_budget=128, token_budget_scope='global',
                                                 gradient_accumulation=4), world=2)
        self.assertEqual((global_policy.token_budget, global_policy.requested_token_budget,
                          global_policy.scope), (16, 128, 'global'))
        # A global budget smaller than the number of workers cannot create a
        # fractional or zero-token microbatch.
        tiny = policy_from_args(options(token_budget=3, token_budget_scope='global',
                                        gradient_accumulation=2), world=2)
        self.assertEqual(tiny.token_budget, 1)

    def test_invalid_policies_fail_before_data_is_read(self):
        cases = [
            (options(packing='bfd', token_budget=None), 1, 'requires --token-budget'),
            (options(token_budget=0), 1, 'positive integer'),
            (options(token_budget=True), 1, 'positive integer'),
            (options(token_budget_scope='other'), 1, 'rank or global'),
            (options(), 0, 'world'),
            (options(gradient_accumulation=0), 1, 'accumulation'),
        ]
        for args, world, message in cases:
            with self.subTest(args=args, world=world), self.assertRaisesRegex(ValueError, message):
                policy_from_args(args, world)


class EpochPlanTests(unittest.TestCase):
    def test_plan_is_complete_deterministic_and_repacked_per_epoch(self):
        rows = dataset([9, 8, 8, 7, 6, 5, 4, 4, 3, 2, 2, 1])
        policy = policy_from_args(options(token_budget=10, gradient_accumulation=2), world=2)
        first = build_epoch_plan(rows, policy, world=2, epoch=0)
        again = build_epoch_plan(rows, policy, world=2, epoch=0)
        second = build_epoch_plan(rows, policy, world=2, epoch=1)
        self.assertEqual(first, again)
        self.assertNotEqual(first.bins, second.bins)
        self.assertEqual(len(first), len(second))
        for plan in (first, second):
            flattened = [index for bin_ in plan.bins for index in bin_]
            self.assertCountEqual(flattened, range(len(rows.example_lengths())))
            self.assertEqual(len(flattened), len(set(flattened)))
            self.assertTrue(all(plan.bin_tokens(bin_) <= policy.token_budget for bin_ in plan.bins))
            for group_index in range(len(plan)):
                self.assertCountEqual(plan.group_indices(group_index),
                                      [index for bin_ in plan.group_bins(group_index) for index in bin_])

    def test_over_budget_sample_is_a_complete_singleton(self):
        rows = dataset([20, 4, 3])
        policy = policy_from_args(options(token_budget=10, packing_shuffle=False,
                                          gradient_accumulation=1), world=1)
        plan = build_epoch_plan(rows, policy, world=1, epoch=0)
        self.assertEqual(plan.bins, ((0,), (1, 2)))
        self.assertEqual(epoch_metrics(plan)['valid_tokens'], 27)
        self.assertAlmostEqual(epoch_metrics(plan)['packing_utilization'], 27 / 30)

    def test_rank_assignment_balances_valid_and_supervised_work(self):
        # Valid-token-only balancing puts 11/10 decoder tokens on the ranks.
        # Supervision-aware balancing instead reaches 11/11 combined work while
        # keeping the same two-microbatch count on each rank.
        rows = dataset([6, 5, 5, 5], [1, 1, 2, 1])
        policy = policy_from_args(options(token_budget=4, packing_shuffle=False,
                                          gradient_accumulation=2), world=2)
        plan = build_epoch_plan(rows, policy, world=2, epoch=0)
        metrics = plan.metrics(0)
        self.assertEqual(metrics['rank_valid_tokens'], [11, 10])
        self.assertEqual(metrics['rank_supervised_tokens'], [2, 3])
        self.assertEqual(metrics['rank_workload'], [13, 13])
        self.assertEqual(metrics['rank_workload_difference'], 0)
        self.assertEqual(metrics['rank_valid_token_difference'], 1)
        self.assertEqual(metrics['rank_supervised_token_difference'], 1)
        self.assertEqual(metrics['rank_tokens'], metrics['rank_valid_tokens'])
        self.assertEqual([len(plan.rank_bins(0, rank)) for rank in range(2)], [2, 2])

    def test_global_budget_covers_one_full_optimizer_step(self):
        # Nine-token samples cannot share a 16-token bin, so the planner emits
        # exactly world * accumulation microbatches for this layout.
        rows = dataset([9] * 8)
        policy = policy_from_args(options(token_budget=128, token_budget_scope='global',
                                          gradient_accumulation=4), world=2)
        plan = build_epoch_plan(rows, policy, world=2, epoch=0)
        self.assertEqual(policy.token_budget, 16)
        self.assertEqual(len(plan), 1)
        self.assertEqual([len(plan.rank_bins(0, rank)) for rank in range(2)], [4, 4])
        self.assertEqual(sum(max(plan.token_budget, plan.bin_tokens(bin_))
                             for bin_ in plan.group_bins(0)), 128)

    def test_empty_tail_rank_has_zero_work_and_deterministic_fallback(self):
        rows = dataset([7], [3])
        policy = policy_from_args(options(token_budget=8, packing_shuffle=False,
                                          gradient_accumulation=1), world=2)
        plan = build_epoch_plan(rows, policy, world=2, epoch=0)
        metrics = plan.metrics(0)
        self.assertEqual(metrics['rank_valid_tokens'], [7, 0])
        self.assertEqual(metrics['rank_supervised_tokens'], [3, 0])
        self.assertEqual(metrics['rank_workload_difference'], 10)
        self.assertIsNone(metrics['rank_workload_ratio'])
        first = fallback_batch(plan, [train.Example([1], [2, 3, 4, 5, 6, 7, 8])])
        second = fallback_batch(plan, [train.Example([1], [2, 3, 4, 5, 6, 7, 8])])
        self.assertEqual(first.sample_ids, second.sample_ids)
        self.assertEqual(first.sample_ids, ('sample-0',))

    def test_padded_and_packed_materialization_preserve_samples(self):
        rows = [train.Example([1], [2, 3]), train.Example([4], [5, 6, 7])]
        packed = materialize(rows, ((0, 1),), packing=True)
        self.assertEqual(packed[0].sample_ids, ('sample-0', 'sample-1'))
        self.assertEqual(packed[0].num_tokens, 5)
        padded = materialize(rows, ((0, 1),), packing=False)
        self.assertEqual(padded, [rows])


class LegacyVariableLengthResumeTests(unittest.TestCase):
    def test_exact_nonpacked_sources_bridge_to_the_pre_packing_signature(self):
        from hashlib import sha256
        from training import data_cache_compat

        pairs = data_cache_compat.VARIABLE_LENGTH_LEGACY
        validation_pairs = data_cache_compat.MULTI_DATASET_VALIDATION
        root = Path(__file__).resolve().parents[1]
        current_sources = {name: pair[1] for name, pair in pairs.items()}
        current_sources.update({name: pair[1] for name, pair in validation_pairs.items()})
        current_sources.update({name: data_cache_compat.INTEGRATED_EXECUTION[name]
                                for name in ('train.py', 'update_stream.py', 'prefetch.py')})
        current_sources.update({k: v for k, v in data_cache_compat.ENGINE_SPLIT.items() if k != 'rl.py'})
        current_sources['engine/policy.py'] = data_cache_compat.LENGTH_BUCKETS['engine/policy.py'][1]
        current_sources['activations.py'] = data_cache_compat.NWAY_HELPERS['activations.py']
        current_sources['loss_config.py'] = data_cache_compat.LINEAR_CE_SOURCES['loss_config.py']
        for changes in (data_cache_compat.NWAY_MP, data_cache_compat.FSDP_POLICIES,
                        data_cache_compat.LASTKV_OFF, data_cache_compat.CPT_EXECUTION,
                        data_cache_compat.CHECKPOINT_CONSISTENCY, data_cache_compat.PHYSICAL_PADDED_BFD,
                        data_cache_compat.PLAN_PREFETCH_DEFAULTS, data_cache_compat.INDEPENDENT_OFFLOAD,
                        data_cache_compat.LIGER_WORKSPACE,
                        data_cache_compat.SHARED_CE, data_cache_compat.LASTKV_COMPILE_SEAM,
                        data_cache_compat.LIGER_OPS_COVERAGE, data_cache_compat.PACKING_RUNTIME,
                        data_cache_compat.HYBRID_CE, data_cache_compat.PACKED_PROJECTION_BATCH,
                        data_cache_compat.CHECKPOINT_STORAGE, data_cache_compat.MODEL_RUNTIME_FIXES,
                        data_cache_compat.CPT_CONTINUATION_SOURCES, data_cache_compat.LR_TELEMETRY,
                        data_cache_compat.CPT_WANDB_CONTINUOUS, data_cache_compat.CHECKPOINT_TIMER,
                        data_cache_compat.CONTEXT_DEFAULT):
            for name in current_sources.keys() & changes.keys():
                old, new = changes[name]
                self.assertEqual(current_sources[name], old)
                current_sources[name] = new
        for name, current_hash in current_sources.items():
            directory = 'kai_model' if name in ('forward.py', 'projection.py', 'mtp.py', 'loss_config.py', 'lastkv.py') else 'training'
            self.assertEqual(sha256((root / directory / name).read_bytes()).hexdigest(), live_expected(name, current_hash), name)
        previous = dict(stage='sft', source_sha256={name: pair[0] for name, pair in pairs.items()})
        previous['source_sha256']['loss_config.py'] = data_cache_compat.LINEAR_CE_SOURCES['loss_config.py']
        previous['source_sha256']['validation_sampling.py'] = validation_pairs['validation_sampling.py'][0]
        current = dict(stage='sft', source_sha256=current_sources)
        self.assertTrue(data_cache_compat.pre_cpt_tokens_match(previous, current))
        transitional = dict(previous, source_sha256={**previous['source_sha256'],
                                                      'qwen.py': pairs['qwen.py'][1]})
        self.assertTrue(data_cache_compat.pre_cpt_tokens_match(transitional, current))
        variable_current = dict(current, source_sha256={name: pair[1] for name, pair in pairs.items()})
        changed = dict(variable_current, source_sha256={**variable_current['source_sha256'],
                                                        'qwen.py': 'unreviewed'})
        self.assertIsNone(data_cache_compat.before_variable_length(changed))

    def test_bridge_never_applies_to_a_recorded_packed_path(self):
        from training import data_cache_compat

        pairs = data_cache_compat.VARIABLE_LENGTH_LEGACY
        sources = {name: pair[1] for name, pair in pairs.items()}
        for marker in ({'batching': {'mode': 'packed'}}, {'packed_execution': {}},
                       {'source_sha256': {**sources, 'varlen.py': 'recorded'}}):
            with self.subTest(marker=marker):
                current = dict(stage='sft', source_sha256=sources)
                current.update(marker)
                self.assertIsNone(data_cache_compat.before_variable_length(current))


@unittest.skipUnless(find_spec('torch') is not None, 'install PyTorch')
class DistributedFallbackTests(unittest.TestCase):
    def test_legacy_empty_tail_wraps_fallback_and_stays_zero_weight(self):
        from contextlib import nullcontext
        import torch
        from training import distributed, train

        variable = torch.tensor(1., requires_grad=True)
        real = [object()]
        fallback = train.Example([1], [2])
        calls = []
        wrapper = SimpleNamespace(no_sync=nullcontext)
        scaler = SimpleNamespace(scale=lambda loss: loss)
        group = SimpleNamespace(size=2)

        def fake_loss(_model, rows, *_args, **_kwargs):
            calls.append(rows)
            return variable * 9

        with (patch.object(train, 'loss_sum', side_effect=fake_loss),
              patch('torch.distributed.all_reduce')):
            distributed.backward(wrapper, [real, []], fallback, group, 5, scaler,
                                 0, torch.device('cpu'))
        self.assertEqual(calls, [real, [fallback]])
        torch.testing.assert_close(variable.grad, torch.tensor(9. * 2 / 5))

    def test_none_tail_keeps_token_planned_fallback_unwrapped(self):
        from contextlib import nullcontext
        import torch
        from training import distributed, train

        variable = torch.tensor(1., requires_grad=True)
        fallback = object()
        calls = []
        wrapper = SimpleNamespace(no_sync=nullcontext)
        scaler = SimpleNamespace(scale=lambda loss: loss)
        group = SimpleNamespace(size=2)

        def fake_loss(_model, rows, *_args, **_kwargs):
            calls.append(rows)
            return variable * 9

        with (patch.object(train, 'loss_sum', side_effect=fake_loss),
              patch('torch.distributed.all_reduce')):
            distributed.backward(wrapper, [[object()], None], fallback, group, 5, scaler,
                                 0, torch.device('cpu'))
        self.assertIs(calls[1], fallback)
        torch.testing.assert_close(variable.grad, torch.tensor(9. * 2 / 5))


@unittest.skipUnless(all(find_spec(name) for name in ('torch', 'transformers', 'tokenizers')),
                     'install training/requirements-sft.txt plus PyTorch')
class TokenBatchingResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from .test_sft import tiny_model

        env = patch.dict(os.environ, {'HF_HUB_OFFLINE': '1'})
        env.start()
        cls.addClassCleanup(env.stop)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.snapshot = cls.root / 'tiny'
        tiny_model(cls.snapshot)
        cls.tokenizer = qwen.load_tokenizer(str(cls.snapshot))
        cls.data = cls.root / 'data'
        source = cls.root / 'dialogs.json'
        dialogs = [dict(instruction=q, output=a) for q, a in [
            ('你好', '你好！'), ('早安', '早安！'), ('明天見', '再見。'),
            ('今天？', '今天！'), ('晚安！', '晚安。'), ('我想問你', '你好。')]]
        source.write_text(json.dumps(dialogs), encoding='utf-8')
        with redirect_stdout(io.StringIO()):
            from training import prepare_sft
            prepare_sft.main(['--input', str(source), '--reviewed', '--output', str(cls.data)])
        cls.base = ['--model', str(cls.snapshot), '--data', str(cls.data),
                    '--device', 'cpu', '--max-length', '128',
                    '--packing', 'bfd', '--token-budget', '4',
                    '--gradient-accumulation', '1', '--epochs', '2', '--eval-every', '0',
                    '--save-every', '1', '--skip-bad-batch', '--no-hf-upload', '--no-wandb']

    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory()))

    def run_train(self, name, *extra, fail_first=False, inherit_batching=False):
        calls = []
        argv = list(self.base)
        if inherit_batching:
            for flag in ('--packing', '--token-budget'):
                position = argv.index(flag)
                del argv[position:position + 2]

        def update(*args, **kwargs):
            examples = args[3]
            calls.append(tuple(sample_id for batch in examples for sample_id in batch.sample_ids))
            if fail_first and len(calls) == 1:
                raise train.NonFiniteLoss('injected packed bad batch')
            return self.real_update(*args, **kwargs)

        output = self.work / name
        with (patch.object(train, 'update', side_effect=update),
              redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            summary = sft.main([*argv, '--output', str(output), *extra])
        return output, summary, calls

    def test_padded_token_plan_executes_pre_grouped_microbatches(self):
        output = self.work / 'padded'
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            summary = sft.main([*self.base, '--output', str(output), '--packing', 'off',
                                '--token-budget', '16', '--max-steps', '1'])
        self.assertEqual(summary['step'], 1)
        self.assertEqual(summary['batching']['mode'], 'padded-tokens')
        self.assertGreaterEqual(summary['batching_metrics']['padding_ratio'], 0.0)
        self.assertGreater(summary['batching_metrics']['valid_tokens'], 0)

    def test_bucket_and_legacy_padded_checkpoints_restore_the_original_policy(self):
        import torch
        from training import data_cache_compat as compat

        argv = list(self.base)
        for flag in ('--packing', '--token-budget'):
            index = argv.index(flag)
            del argv[index:index + 2]
        for mode in ('bucket', 'off', 'legacy'):
            flags = [] if mode == 'bucket' else ['--packing', 'off']
            output = self.work / mode
            from contextlib import nullcontext
            real_resolve = train.resolve_batching_args

            def legacy_policy(args, saved=None, **kwargs):
                result = real_resolve(args, saved, **kwargs)
                result._kai_legacy_padded_bfd = True
                return result

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                with (patch.object(train, 'resolve_batching_args', side_effect=legacy_policy)
                      if mode == 'legacy' else nullcontext()):
                    first = sft.main([*argv, *flags, '--token-budget', '64', '--max-steps', '1',
                                      '--output', str(output)])
                checkpoint = output / 'checkpoint.pt'
                self.assertEqual(first['batching'].get('grouping'), {'bucket': 'length-v1', 'off': 'physical-bfd-v1', 'legacy': None}[mode])
                if mode == 'legacy':
                    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
                    # Recreate the complete pre-bucketing source set (f73deb1).
                    # Replacing only the batching files mixes two releases.
                    from training.runtime_profile_compat import before_profile
                    state['signature'] = before_profile({'source_sha256': {}}, state['signature'])
                    self.assertIsNotNone(state['signature'])
                    state['signature'] = compat.before_context_default(state['signature'], {})
                    self.assertIsNotNone(state['signature'])
                    sources = state['signature']['source_sha256']
                    for changes in (compat.CHECKPOINT_TIMER, compat.CPT_WANDB_CONTINUOUS, compat.LR_TELEMETRY, compat.CPT_CONTINUATION_SOURCES,
                                    compat.MODEL_RUNTIME_FIXES, compat.CHECKPOINT_STORAGE,
                                    compat.PACKED_PROJECTION_BATCH, compat.HYBRID_CE, compat.PACKING_RUNTIME,
                                    compat.LASTKV_COMPILE_SEAM, compat.LIGER_OPS_COVERAGE,
                                    compat.SHARED_CE, compat.INDEPENDENT_OFFLOAD, compat.PLAN_PREFETCH_DEFAULTS,
                                    compat.LIGER_WORKSPACE, compat.PHYSICAL_PADDED_BFD, compat.CHECKPOINT_CONSISTENCY,
                                    compat.CPT_EXECUTION, compat.LASTKV_OFF, compat.FSDP_POLICIES,
                                    compat.NWAY_MP, compat.LENGTH_BUCKETS):
                        for name in changes.keys() & sources.keys():
                            old, new = changes[name]
                            self.assertEqual(sources[name], new)
                            sources[name] = old
                    self.assertEqual(sources.pop('activations.py'), compat.NWAY_HELPERS['activations.py'])
                    torch.save(state, checkpoint)
                resumed = sft.main([*argv, '--resume', str(checkpoint), '--max-steps', '2',
                                    '--output', str(self.work / (mode + '-resumed'))])
            self.assertEqual(resumed['batching'], first['batching'])
            self.assertEqual((resumed['start_step'], resumed['step']), (1, 2))

    def test_checkpoint_pins_scalable_packing_sources(self):
        from copy import deepcopy
        import torch
        from training import prepare_sft

        self.real_update = staticmethod(train.update)
        output, _, _ = self.run_train('signature', '--max-steps', '1')
        checkpoint = output / 'checkpoint.pt'
        signature = torch.load(checkpoint, map_location='cpu', weights_only=True)['signature']
        for name in ('variable.py', 'token_batching.py', 'plan_storage.py', 'varlen.py'):
            with self.subTest(source=name):
                path = Path(train.__file__).resolve().parent / name
                if name == 'varlen.py':
                    path = path.parents[1] / 'kai_model' / name
                self.assertEqual(signature['source_sha256'][name], prepare_sft.file_hash(path))
        changed = deepcopy(signature)
        changed['source_sha256']['plan_storage.py'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'Resume mismatch'):
            train.resume(checkpoint, changed, None, None, None)

    def test_bad_batch_attempt_cursor_resumes_the_same_deterministic_plan(self):
        self.real_update = staticmethod(train.update)
        first, first_summary, first_calls = self.run_train('first', '--max-steps', '1', fail_first=True)
        self.assertEqual((first_summary['step'], first_summary['attempt']), (1, 2))
        self.assertEqual(len(first_calls), 2)

        # Omit every batching flag on resume: the checkpoint must restore the
        # complete policy before the signature and epoch plan are built.
        resumed, summary, resumed_calls = self.run_train(
            'resumed', '--resume', str(first / 'checkpoint.pt'), '--max-steps', '2',
            inherit_batching=True)
        self.assertEqual((summary['start_step'], summary['start_attempt']), (1, 2))
        self.assertEqual((summary['step'], summary['attempt']), (2, 3))
        self.assertEqual(len(resumed_calls), 1)

        examples = train.read_split(self.data / 'train.jsonl', self.tokenizer, 128)
        rows = dataset([example.length for example in examples],
                       [len(example.target) for example in examples])
        policy = policy_from_args(options(token_budget=4, gradient_accumulation=1), world=1)
        plans = [build_epoch_plan(rows, policy, world=1, epoch=epoch) for epoch in range(2)]
        self.assertEqual(len(plans[0]), len(plans[1]))
        expected = []
        for attempt in range(3):
            epoch, group_index = divmod(attempt, len(plans[0]))
            expected.append(tuple(f'sample-{index}' for index in plans[epoch].group_indices(group_index)))
        self.assertEqual(first_calls + resumed_calls, expected)


if __name__ == '__main__':
    unittest.main()
