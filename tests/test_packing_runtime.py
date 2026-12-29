"""Offline regression of Verify geometry and the unchanged full KAI objectives."""
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch
import math

import torch

from training import data_cache_compat, token_batching
from training.verification import fit, options, workload
from training.benchmarking import h2d


def test_quick_fit_and_verify_use_same_rows_and_rank_assignment():
    _, args = options.parse(['cpt', '--model', 'fixture', '--kai', '--device', 'cpu',
                             '--checks', 'packing', '--max-length', '768',
                             '--token-budget', '960', '--parallelism', 'single'],
                            started=0., description='fixture')
    config = dict(num_hidden_layers=24, max_position_embeddings=4096, model_type='qwen3_5_text')
    model = dict(config=config, shape=NS(lastkv_chunk_size=256, layer_types=['full_attention'] * 24),
                 mtp_depth=2, single=(0, 0))
    seen = []

    def estimator(shape, *, batch_size, max_length, padded_rows=None, attention_max_length=None, **kwargs):
        seen.append((batch_size, max_length, padded_rows, attention_max_length))
        return lambda *_: NS(required=batch_size * max_length)

    with patch.object(fit.plan_memory, 'stage_estimator', side_effect=estimator):
        result = fit._estimate(args, model, 'single', (0,), (10000,), False, 768)
    assert (3, 288, None, None) in seen
    assert (1, 863, 2, 768) in seen
    assert result.memory['bfd-padded'] == [864]

    # Distributed Verify uses the actual trainer's rank workload balance,
    # not round-robin bins; the isolated packed arm keeps padded membership.
    workload.configure_combo_workload(args, world=2, layout='fsdp2', varied=True, selected=['packing'])
    rows = workload.shapes(args, None)
    assert [n - 1 for _, n, _ in rows] == [767, 767, 287, 287, 255, 255, 95, 95]
    data = NS(example_lengths=lambda: [n for _, n, _ in rows],
              supervised_lengths=lambda: [t for _, _, t in rows])
    for packing, settings in [('bucket', {'bucket': True}), ('off', {'grouped': True}), ('bfd', {})]:
        policy = token_batching.policy_from_args(NS(packing=packing, token_budget=960,
                                                   packing_shuffle=False, gradient_accumulation=8), 2)
        plan = token_batching.build_epoch_plan(data, policy, world=2, epoch=0)
        spec = workload.spec_for(rows, 2, packing == 'bfd', 960, False, **settings)
        assert spec['ranks'] == [[[rows[i] for i in b] for b in plan.rank_bins(0, rank)] for rank in range(2)]
        if packing == 'off':
            matched = workload.spec_for(rows, 2, True, 960, False, grouped=True)
            assert spec['ranks'] == matched['ranks']


def test_mask_cache_is_forward_only_and_replay_rebuilds():
    from kai_model import lastkv

    x = torch.randn(2, 5, 8)
    valid = torch.arange(13)[None, :] < torch.tensor([13, 10])[:, None]
    cache = lastkv._ChunkMasks()
    with patch.object(lastkv, '_attention_mask', wraps=lastkv._attention_mask) as mask:
        first = cache.get(x, valid, 8, 'sdpa')
        assert cache.get(x, valid, 8, 'sdpa') is first
        assert mask.call_count == 1
        cache.finish()
        assert not cache.active and cache.cache == {}
        replay = cache.get(x, valid, 8, 'sdpa')
        again = cache.get(x, valid, 8, 'sdpa')
        assert mask.call_count == 3 and cache.cache == {}
        torch.testing.assert_close(first, replay, atol=0, rtol=0)
        torch.testing.assert_close(replay, again, atol=0, rtol=0)


def test_h2d_witness_measures_stream_window_intersection_and_actual_bytes():
    stats = h2d.summarize([(0., 2., 64), (2., 4., 32), (5., 6., 16)], [(1., 3.), (4., 7.)])
    assert stats['bytes'] == 112 and stats['tensors'] == 3
    assert stats['copy_stream_ms'] == 5. and stats['compute_window_ms'] == 5.
    assert stats['overlap_window_ms'] == 3. and stats['overlap_fraction'] == .6
    assert h2d.summarize([(0., 1., 16)], [(2., 3.)])['overlap_observed'] is False

    # Exercise instrumentation through the real prefetch generator. CPU
    # mocks accept the nonblocking transfer/event APIs, never fabricate a
    # hardware overlap or CUDA throughput measurement.
    from training import activations, train
    class Stream:
        device = torch.device('cpu')
        def wait_event(self, event):
            pass
        def record_event(self):
            return object()
    compute, copy = Stream(), Stream()
    model = NS(_kai_copy_stream=copy, _kai_h2d_witness=h2d.H2DWitness())
    times = iter(range(100))
    class Event:
        def __init__(self):
            self.ms = float(next(times))
        def elapsed_time(self, other):
            return other.ms - self.ms
    witness = model._kai_h2d_witness
    rows = [[train.Example([1], [2, 3])], [train.Example([1], [4, 5, 6])]]
    with (patch.object(torch.cuda, 'current_stream', return_value=compute),
          patch.object(torch.cuda, 'stream', return_value=nullcontext()),
          patch.object(torch.Tensor, 'pin_memory', lambda self: self),
          patch.object(torch.Tensor, 'record_stream', lambda *_: None),
          patch.object(witness, 'event', side_effect=lambda _: Event())):
        batches = list(activations.prefetch(model, rows, 0))
    assert [int(b.labels.numel()) for b in batches] == [2, 3]
    report = witness.report(rank=0)
    assert report['bytes'] == (2+3)*4*8 and report['tensors'] == 8
    assert report['microbatches'] == 2 and report['scope'] == 'first untimed warmup update'


def test_full_kai_packed_mtp_and_mixed_optimizer_match_original_path():
    """Actual 24-layer hybrid KAI, with tiny hidden/vocab/PLE sizes, no Hub."""
    from training import execution, full, qwen, train
    from training.plan_benchmark import random_model
    from training.planning.workload import materialize
    from kai_model import architecture, lastkv, mtp, ple, ple_config, projection, varlen

    config_cls, _ = qwen.text_classes('qwen3_5_text')
    config = config_cls(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=24,
                        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
                        linear_num_value_heads=2, layer_types=(['linear_attention'] * 3 + ['full_attention']) * 6,
                        tie_word_embeddings=True, eos_token_id=0, mtp_num_hidden_layers=1,
                        mtp_use_dedicated_embeddings=False,
                        rope_parameters=dict(rope_type='default', rope_theta=10000000,
                                             mrope_section=[1, 1, 0], partial_rotary_factor=.25))
    cpu = torch.device('cpu')
    # Include a one-token decoder row: no auxiliary supervision at depth 2.
    lengths = [31, 23, 15, 1]
    rows = [[i, n+1, n] for i, n in enumerate(lengths)]
    isolated = workload.spec_for(rows, 1, False, 40, False, batch_size=1)
    padded = workload.spec_for(rows, 1, False, 40, False, grouped=True)
    matched = workload.spec_for(rows, 1, True, 40, False, grouped=True)
    assert padded['ranks'] == matched['ranks']

    predict = mtp.Predictor._predict
    def old_predict(self, hidden, embedding, attention_mask, rotary, *, start,
                    cache=None, cu_seqlens=None, seq_ranges=None):
        if cu_seqlens is None and seq_ranges is None:
            return predict(self, hidden, embedding, attention_mask, rotary, start=start, cache=cache)
        output = hidden * 0
        connected = False
        for left, right in seq_ranges:
            stop = right - start
            if stop > left:
                output[:, left:stop] = predict(self, hidden[:, left:stop], embedding[:, left:stop],
                                               None, rotary, start=start)
                connected = True
        if not connected:
            output = output + predict(self, hidden[:, :1], embedding[:, :1], None, rotary, start=start) * 0
        return output

    def run(spec, original=False, shared_ce=False):
        torch.manual_seed(319)
        model = random_model(config, torch.float32, 'sdpa').train()
        mtp.attach(model, mtp.Predictor(model.config), .3, 2)
        architecture.apply_architecture(model, 'loop', loop_lora=True, block_attnres=True, s0=True,
                                        gated_residual=True, esc=True, lastkv_chunk_size=8)
        batches, _, lookup = materialize(spec, 0, config.vocab_size, ple=True)
        index = ple_config.build(lookup, NS(all_special_ids=[], eos_token_id=None, pad_token_id=0), (1, 3, 5))
        ple.attach(model, index)
        varlen.attach(model)
        from kai_model.loss_config import streamed_policy
        projection.attach(model, streamed_policy(8, mtp=True) if shared_ce else dict(backend='chunked', chunk_size=8))
        # Exercise KAI residuals/PLE gates even before their normal training warmup.
        with torch.no_grad():
            for name, p in model.named_parameters():
                if ('kai_' in name or 'loop_lora' in name) and p.is_floating_point():
                    p.normal_(std=.02)
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={'use_reentrant': False})
        model._kai_muon_compute_dtype = 'fp32'
        execution.configure(model, NS(packing=spec['packing'], gdn_kernels='off',
                                     attention_backend='sdpa', activation_checkpointing='full'),
                            torch.float32, cpu, {})
        optimizer = full.optimizer(model, full.default_lr('cpt', 'mix'), 'mix', stage='cpt')
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        metrics, steps = {}, []
        hook = optimizer.register_step_post_hook(lambda *_: steps.append(1))
        from contextlib import ExitStack
        with ExitStack() as context:
            if original:
                context.enter_context(patch.object(mtp.Predictor, '_predict', old_predict))
                context.enter_context(patch.object(mtp, '_all_valid_lastkv_rows', return_value=False))
                context.enter_context(patch.object(lastkv._ChunkMasks, 'get',
                                                   lambda _, *a: lastkv._attention_mask(*a)))
            loss, norm = train.update(model, optimizer, scaler, batches, 1, 0, cpu,
                                      loss_metrics=metrics, mtp_depth=2)
        hook.remove()
        assert len(steps) == 1 and math.isfinite(norm) and all(p.grad is not None for p in model.parameters())
        grad = torch.cat([p.grad.detach().flatten() for p in model.parameters()])
        weights = torch.cat([p.detach().flatten() for p in model.parameters()])
        return loss, norm, metrics, grad, weights

    with patch.object(ple_config, 'ROWS', 512), patch.dict(ple_config.ROWS_BY_VERSION, {2: 512}):
        ref = run(matched, original=True)
        for spec, shared in ((matched, False), (padded, False), (isolated, False),
                             (matched, True), (isolated, True)):
            result = run(spec, shared_ce=shared)
            assert abs(result[0] - ref[0]) < 1e-4
            assert abs(result[1] / ref[1] - 1) < 1e-3
            for key in ('ntp_loss', 'mtp_loss'):
                assert abs(result[2][key] - ref[2][key]) < 1e-4
            assert float((result[3] - ref[3]).norm() / ref[3].norm()) < 1e-3
            assert float((result[4] - ref[4]).norm() / ref[4].norm()) < 1e-4


def test_exact_source_bridge_does_not_accept_unknown_runtime():
    c = data_cache_compat
    pinned = dict(stage='cpt', architecture={'lastkv_chunk_size': 8}, mtp={'depth': 2},
                  batching={'mode': 'packed'}, source_sha256={
                      **{n: pair[1] for n, pair in c.PACKING_RUNTIME.items()},
                      'plan_storage.py': c.PLAN_STORAGE_SHA256})
    prior = dict(pinned, source_sha256={**pinned['source_sha256'],
                                       **{n: pair[0] for n, pair in c.PACKING_RUNTIME.items()}})
    assert c.pre_cpt_tokens_match(prior, pinned)
    older = dict(prior, source_sha256={**prior['source_sha256'],
                                     'activations.py': c.INDEPENDENT_OFFLOAD['activations.py'][0]})
    assert c.pre_cpt_tokens_match(older, pinned)
    for name in c.PACKING_RUNTIME:
        broken = dict(pinned, source_sha256={**pinned['source_sha256'], name: 'unknown'})
        assert not c.pre_cpt_tokens_match(prior, broken)
    assert not c.pre_cpt_tokens_match(prior, dict(pinned, mtp={'depth': 1}))
