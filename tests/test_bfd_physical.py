"""Budget-correct padded BFD and honest same-update Verify controls."""
from contextlib import nullcontext, redirect_stdout
import io
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from training import data_cache_compat, token_batching, plan_benchmark, qwen, verify
from training.engine.policy import resolve_batching_args
from training.verification.workload import spec_for, padded_positions
from training.benchmarking import weights
from training.planning import hardware


class PhysicalBFDTests(unittest.TestCase):
    def test_t4_mixed_lengths_use_physical_budget_and_fair_paired_targets(self):
        import torch
        from training.verification.workload import batch_shapes, same_groups
        from training.planning.workload import materialize
        from training import activations
        from kai_model.mtp import positions_and_labels

        lengths = [767, 575, 191, 383]
        rows = [[i, n + 1, n] for i, n in enumerate(lengths)]
        budget = 960
        control = spec_for(rows, 1, False, budget, False, batch_size=1)
        bucket = spec_for(rows, 1, False, budget, False, bucket=True)
        padded = spec_for(rows, 1, False, budget, False, grouped=True)
        packed = spec_for(rows, 1, True, budget, False)
        matched = spec_for(rows, 1, True, budget, False, grouped=True)
        assert same_groups(control, bucket)
        assert batch_shapes(padded) == [[(1, 767), (1, 575), (2, 383)]]
        assert batch_shapes(packed) == [[(1, 958), (1, 958)]]
        assert padded_positions(padded) == 2108 and padded['effective_tokens'] == 1916
        assert same_groups(padded, matched) and not same_groups(padded, packed)
        for spec in (padded, packed, matched):
            assert all(b * n <= budget for rank in batch_shapes(spec) for b, n in rank)
        args = NS(packing='off', token_budget=budget, packing_shuffle=False, gradient_accumulation=4)
        policy = token_batching.policy_from_args(resolve_batching_args(args), 1)
        assert policy.record()['grouping'] == 'physical-bfd-v1'
        dataset = NS(example_lengths=lambda: [n + 1 for n in lengths], supervised_lengths=lambda: lengths)
        epoch = token_batching.build_epoch_plan(dataset, policy, world=1, epoch=0)
        assert list(map(list, epoch.bins)) == [[0], [1], [3, 2]]
        from training.planning.workload import workload
        planned = workload(NS(**{**vars(args), 'stage': 'cpt', 'max_length': 768, 'batch_size': 1}),
                           world=1, accumulation=4, microbatches=4,
                           prepared=([n + 1 for n in lengths], lengths), matched=True)
        assert planned['ranks'] == padded['ranks']

        reference = None
        for spec in (control, bucket, padded, packed, matched):
            examples, _, _ = materialize(spec, 0, 8192)
            observed = [[], [], []]
            for batch in examples:
                prepared = activations.collate(batch, 0, torch.device('cpu'))
                if prepared.packed:
                    positions, labels, counts = activations.packed_selection(prepared)
                    _, aux = activations.packed_mtp(positions, labels, counts, 2)
                else:
                    labels = prepared.labels
                    _, aux = positions_and_labels(prepared.inputs, labels, 2)
                for values, targets in zip((labels, *aux), observed, strict=True):
                    targets.extend(values[values != -100].tolist())
            observed = [sorted(values) for values in observed]
            assert list(map(len, observed)) == [1916, 1912, 1908]
            if reference is None:
                reference = observed
            else:
                assert observed == reference


    def test_historical_padded_grouping_and_checkpoint_pins(self):
        compat = data_cache_compat
        new_hashes = {key: after for key, (_, after) in compat.PHYSICAL_PADDED_BFD.items()}
        old_hashes = {key: before for key, (before, _) in compat.PHYSICAL_PADDED_BFD.items()}
        sources = dict(old_hashes, **{'plan_storage.py': compat.PLAN_STORAGE_SHA256})
        lengths = [767, 575, 191, 383]
        data = NS(example_lengths=lambda: [n+1 for n in lengths], supervised_lengths=lambda: lengths)
        args = NS(packing='off', token_budget=960, packing_shuffle=False, gradient_accumulation=4)
        fresh = token_batching.policy_from_args(resolve_batching_args(args), 1)
        old_record = {k: v for k, v in fresh.record().items() if k != 'grouping'}
        old = dict(stage='cpt', batching=old_record, source_sha256=sources)
        current = dict(old, source_sha256={**sources, **new_hashes})
        assert compat.pre_cpt_tokens_match(old, current)
        assert not compat.pre_cpt_tokens_match(old, dict(current, batching=fresh.record()))
        assert not compat.pre_cpt_tokens_match(old, dict(current, source_sha256={**current['source_sha256'], 'token_batching.py': 'unknown'}))
        restored = token_batching.policy_from_args(resolve_batching_args(NS(gradient_accumulation=4), old), 1)
        assert restored.record() == old_record
        plan = token_batching.build_epoch_plan(data, restored, world=1, epoch=0)
        assert list(map(list, plan.bins)) == [[0, 2], [1, 3]]

    def test_full_kai_verify_entry_point_reports_physical_and_matched_groups(self):
        config = dict(num_hidden_layers=24, max_position_embeddings=4096, model_type='qwen3_5_text')
        requests = []

        def worker(layout, visible, *, payload, **kwargs):
            requests.append(payload)
            spec = payload['workload']
            varlen = {kind: dict(backend='segmented', reason='LastKV')
                      for kind in ('attention', 'gdn')} if spec['packing'] == 'bfd' else {}
            return dict(status='passed', gradients=[.1], first_loss=4., first_grad_norm=3.,
                        tokens_per_second=100., effective_tokens_per_second=100.,
                        measured_peak_bytes=[], supervised_tokens=spec['supervised_tokens'],
                        effective_tokens=spec['effective_tokens'], gdn_dispatch=['torch'], varlen=varlen,
                        step_seconds=[1.] * payload['samples'], warmup_seconds=1.)

        with (patch.object(hardware, 'model_revision', return_value='rev'),
              patch.object(qwen, 'config_for_model', return_value=NS(to_dict=lambda: config)),
              patch.object(weights, 'snapshot', return_value=nullcontext(None)),
              patch.object(plan_benchmark, 'worker_command', side_effect=worker),
              redirect_stdout(io.StringIO())):
            report = verify.main(['cpt', '--model', 'fixture', '--kai', '--device', 'cpu',
                                  '--parallelism', 'single', '--mixed-precision', 'off',
                                  '--checks', 'packing', '--max-length', '768', '--examples', '4',
                                  '--token-budget', '960', '--repeats', '3'])
        runs = {row['name']: row for row in report['runs']}
        assert report['ok'] and runs['bucket']['status'] == 'skipped'
        assert runs['bfd-padded']['physical_positions'] == 2108
        assert runs['padding-free']['physical_positions'] == 1916
        assert runs['padding-free']['control'] == 'chunked'
        assert runs['padding-free-matched']['control'] == 'bfd-padded'
        assert requests[1]['workload']['ranks'] == requests[3]['workload']['ranks']
        assert all(p['lastkv_chunk_size'] == 256 and p['mtp_depth'] == 2 for p in requests)

        # Exercise the same combined command Kyle will use on his GPUs.
        # The CPU fixture must keep the padded/packed controls and list both
        # Liger workspace variants as unavailable, never claim CUDA success.
        requests.clear()
        with (patch.object(hardware, 'model_revision', return_value='rev'),
              patch.object(qwen, 'config_for_model', return_value=NS(to_dict=lambda: config)),
              patch.object(weights, 'snapshot', return_value=nullcontext(None)),
              patch.object(plan_benchmark, 'worker_command', side_effect=worker),
              redirect_stdout(io.StringIO())):
            combined = verify.main(['cpt', '--model', 'fixture', '--kai', '--device', 'cpu',
                                    '--parallelism', 'single', '--mixed-precision', 'off',
                                    '--checks', 'ce', 'packing', '--liger-chunk-mem-const', '1',
                                    '--max-length', '768', '--examples', '4',
                                    '--token-budget', '960', '--repeats', '3'])
        checks = {row['name']: row['status'] for row in combined['checks']}
        assert checks['fused'] == checks['fused-1'] == 'unavailable'
        runs = {row['name']: row for row in combined['runs']}
        assert runs['bfd-padded']['physical_positions'] == 2108
        assert runs['padding-free-matched']['control'] == 'bfd-padded'

    def test_combo_regrouped_pair_and_fit_estimate(self):
        from training.verification import fit, options
        config = dict(num_hidden_layers=24, max_position_embeddings=4096, model_type='qwen3_5_text')
        calls = []

        def worker(layout, visible, *, payload, **kwargs):
            calls.append(payload)
            spec = payload['workload']
            return dict(status='passed', gradients=[.1], first_loss=4., first_grad_norm=3.,
                        tokens_per_second=100., effective_tokens_per_second=100.,
                        measured_peak_bytes=[], supervised_tokens=spec['supervised_tokens'],
                        effective_tokens=spec['effective_tokens'], gdn_dispatch=['torch'],
                        step_seconds=[1.] * payload['samples'], warmup_seconds=1.)

        argv = ['cpt', '--model', 'fixture', '--kai', '--device', 'cpu', '--optimizer', 'mix',
                '--parallelism', 'single', '--mixed-precision', 'off', '--max-length', '768',
                '--examples', '4', '--token-budget', '960', '--repeats', '3']
        with (patch.object(hardware, 'model_revision', return_value='rev'),
              patch.object(qwen, 'config_for_model', return_value=NS(to_dict=lambda: config)),
              patch.object(weights, 'snapshot', return_value=nullcontext(None)),
              patch.object(plan_benchmark, 'worker_command', side_effect=worker),
              redirect_stdout(io.StringIO())):
            report = verify.main([*argv, '--focus', 'combo', '--packing', 'bfd',
                                  '--activation-checkpointing', 'full', '--ablate', 'packing'])
        assert report['ok'] and report['effects'][0]['parity']
        assert [p['microbatches'] for p in calls] == [2, 3]
        assert report['effects'][0]['comparison_scope'] == 'same examples and physical budget; grouping may differ'

        _, args = options.parse([*argv, '--checks', 'packing'], started=0., description='fixture')
        model = dict(config=config, shape=NS(lastkv_chunk_size=256, layer_types=['full_attention'] * 24),
                     mtp_depth=2, single=(0, 0))
        seen = []

        def estimator(shape, *, batch_size, max_length, padded_rows=None, attention_max_length=None, **kwargs):
            seen.append((batch_size, max_length, padded_rows, attention_max_length))
            return lambda *_: NS(required=batch_size * max_length)

        with patch.object(fit.plan_memory, 'stage_estimator', side_effect=estimator):
            result = fit._estimate(args, model, 'single', (0,), (10000,), False, 768)
        assert (2, 384, None, None) in seen and (1, 959, 2, 768) in seen
        assert result.memory['bfd-padded'] == [768] and result.memory['padding-free'] == [959]
