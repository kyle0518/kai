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

    def run(spec, original=False, shared_ce=False, depth=2, compact=True):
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
            if not compact:
                context.enter_context(patch.object(mtp.Predictor, '_can_compact_packed', return_value=False))
                model.model._kai_equal_lastkv_rows = False
                context.enter_context(patch.object(mtp, '_right_padded_lastkv_rows', return_value=False))
            if original:
                context.enter_context(patch.object(mtp.Predictor, '_predict', old_predict))
                context.enter_context(patch.object(mtp, '_right_padded_lastkv_rows', return_value=False))
                context.enter_context(patch.object(lastkv._ChunkMasks, 'get',
                                                   lambda _, *a: lastkv._attention_mask(*a)))
            compact_stats = model.mtp._kai_packing_witness = dict(compact_calls=0, compact_documents=0, segmented_calls=0)
            lastkv_stats = model.model._kai_packing_witness = dict(exact_equal_batches=0, batched_documents=0, segmented_batches=0)
            with patch.object(model.model, 'run_decoder', wraps=model.model.run_decoder) as decoder:
                loss, norm = train.update(model, optimizer, scaler, batches, 1, 0, cpu,
                                          loss_metrics=metrics, mtp_depth=depth)
            compact_stats['decoder_calls'] = decoder.call_count
        hook.remove()
        assert len(steps) == 1 and math.isfinite(norm) and all(p.grad is not None for p in model.parameters())
        grad = torch.cat([p.grad.detach().flatten() for p in model.parameters()])
        weights = torch.cat([p.detach().flatten() for p in model.parameters()])
        return loss, norm, metrics, grad, weights, compact_stats, lastkv_stats

    def parity(result, ref):
        assert abs(result[0] - ref[0]) < 1e-4
        assert abs(result[1] / ref[1] - 1) < 1e-3
        for key in ('ntp_loss', 'mtp_loss'):
            assert abs(result[2][key] - ref[2][key]) < 1e-4
        assert float((result[3] - ref[3]).norm() / ref[3].norm()) < 1e-3
        assert float((result[4] - ref[4]).norm() / ref[4].norm()) < 1e-4

    with patch.object(ple_config, 'ROWS', 512), patch.dict(ple_config.ROWS_BY_VERSION, {2: 512}):
        ref = run(matched, original=True)
        for spec, shared in ((matched, False), (padded, False), (isolated, False),
                             (matched, True), (isolated, True)):
            result = run(spec, shared_ce=shared)
            parity(result, ref)
        # Mixed packing, exact equal-length packing, and genuine SFT-shaped
        # right padding compare to the unchanged independently executed path.
        mixed = workload.spec_for([[i, n+1, n] for i,n in enumerate([31,23,15,7,1])],
                                  1, True, 40, False)
        equal = workload.spec_for([[i,16,15] for i in range(3)], 1, True, 48, False)
        sft_padded = workload.spec_for([[0,32,31],[1,26,7],[2,16,12],[3,8,3]],
                                       1, False, 64, False, grouped=True)
        for depth in (1, 2):
            baseline = run(mixed, compact=False, depth=depth)
            candidate = run(mixed, depth=depth)
            parity(candidate, baseline)
            assert candidate[5]['compact_calls'] > 0 and baseline[5]['compact_calls'] == 0
            assert candidate[6]['exact_equal_batches'] == baseline[6]['exact_equal_batches'] == 0
            baseline = run(equal, compact=False, depth=depth)
            candidate = run(equal, depth=depth)
            parity(candidate, baseline)
            assert candidate[6]['exact_equal_batches'] == 1 and candidate[6]['batched_documents'] == 3
            assert candidate[5]['decoder_calls'] * 3 == baseline[5]['decoder_calls']
            parity(run(sft_padded, depth=depth), run(sft_padded, compact=False, depth=depth))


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



def test_compact_predictor_keeps_document_boundaries_and_short_horizons():
    from kai_model import mtp, varlen
    from training import plan_benchmark
    from transformers import Qwen3_5TextConfig
    from tests.fixtures.qwen import ddp_trial_payload
    import pytest

    cfg = Qwen3_5TextConfig.from_dict(ddp_trial_payload()['config'])
    cfg.mtp_num_hidden_layers = 1
    cfg.mtp_use_dedicated_embeddings = False
    model = plan_benchmark.random_model(cfg, torch.float32, 'sdpa').train()
    pred = mtp.Predictor(model.config)
    varlen.attach(pred)
    pred.layers[0].self_attn.kai_varlen_attention_backend = 'segmented-sdpa'
    rotary = model.model.rotary_emb
    torch.manual_seed(12)
    for lengths in ([767, 95], [287,255,95], [1,9,2,5], [1,1,1]):
        bounds = [0]
        for n in lengths:
            bounds.append(bounds[-1] + n)
        ranges = tuple(zip(bounds[:-1], bounds[1:]))
        cu = torch.tensor(bounds, dtype=torch.int32)
        for depth in (1, 2):
            h = torch.randn(1, bounds[-1]-depth, cfg.hidden_size, requires_grad=True)
            e = torch.randn_like(h, requires_grad=True)
            args = (h, e, None, rotary, depth, cu, ranges)
            with patch.object(pred, '_can_compact_packed', return_value=False), patch.object(pred.fc, 'forward', wraps=pred.fc.forward) as fc:
                ref = pred(*args)
                old_calls = fc.call_count
                grad = torch.autograd.grad(ref.square().sum(), (h, e, *pred.parameters()))
            with patch.object(pred.fc, 'forward', wraps=pred.fc.forward) as fc:
                out = pred(*args)
                calls = fc.call_count
                actual = torch.autograd.grad(out.square().sum(), (h, e, *pred.parameters()))
            torch.testing.assert_close(out, ref, atol=3e-5, rtol=2e-4)
            for a,b in zip(actual,grad,strict=True):
                torch.testing.assert_close(a,b,atol=3e-5,rtol=2e-4)
            active = sum(n > depth for n in lengths)
            if active >= 2:
                assert old_calls == active and calls == 1
                shifted = h.detach().clone()
                shifted[:, :lengths[0]] += 10
                changed = pred(shifted, e, None, rotary, depth, cu, ranges)
                torch.testing.assert_close(out[:, lengths[0]:], changed[:, lengths[0]:], atol=0, rtol=0)
            else:
                assert calls == old_calls == 1  # one isolated or dummy graph
    with pytest.raises(ValueError, match='sample ranges'):
        pred(h,e,None,rotary,depth,cu,((0,1),(2,3)))
    pred.layers[0].self_attn.kai_varlen_attention_backend = 'native'
    assert not pred._can_compact_packed()


def test_only_canonical_prepared_right_padding_can_choose_mask_free():
    from kai_model.mtp import _right_padded_lastkv_rows
    from training import activations, train

    rows = [train.Example([1], [2, 3, 4]), train.Example([1,2], [3])]
    prepared = activations.collate(rows, 0, torch.device('cpu'))
    assert prepared.layout == 'right-padded'
    assert prepared.inputs['attention_mask'].tolist() == [[1,1,1],[1,1,0]]
    base = NS(model=NS(kai_lastkv_chunk_size=2, _kai_right_padding_causal=True))
    assert _right_padded_lastkv_rows(base, prepared.inputs['input_ids'],
                                    prepared.inputs['attention_mask'], prepared.labels, True)
    manual = activations.Prepared(prepared.inputs, prepared.labels, prepared.lengths, False)
    assert manual.layout is None
    arbitrary = torch.tensor([[0,1,1],[1,0,1]])
    assert not _right_padded_lastkv_rows(base, prepared.inputs['input_ids'], arbitrary,
                                       prepared.labels, manual.layout == 'right-padded')
    base.model._kai_right_padding_causal = False
    assert not _right_padded_lastkv_rows(base, prepared.inputs['input_ids'],
                                       prepared.inputs['attention_mask'], prepared.labels, True)


def test_plan_verify_real_worker_records_packing_dispatch():
    from contextlib import redirect_stdout
    from io import StringIO
    import json
    from kai_model import ple_config
    from training import plan_benchmark
    from tests.fixtures.qwen import ddp_trial_payload

    payload = ddp_trial_payload()
    payload['config'].update(num_hidden_layers=24,
                             layer_types=(['linear_attention']*3+['full_attention'])*6,
                             mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False)
    rows = [[i, 16, 15] for i in range(3)]
    spec = workload.spec_for(rows, 1, True, 48, False)
    payload.update(mode='single', device='cpu', optimizer='mix', architecture='loop',
                   max_length=16, microbatches=1, gdn_kernels='off', samples=1,
                   warmup_steps=1, verify=True, workload=spec, mtp_depth=2,
                   mtp_min_depth=1, mtp_weight=.3, lastkv_chunk_size=8,
                   s0=True, ple_groups=[1,3,5], loop_lora=True, gated_residual=True,
                   block_attnres=True, esc=True, linear_ce=dict(backend='chunked',chunk_size=8))
    out = StringIO()
    with (patch.object(ple_config,'ROWS',512),
          patch.dict(ple_config.ROWS_BY_VERSION,{2:512}),
          redirect_stdout(out)):
        plan_benchmark.train_trial(payload)
    result = json.loads(next(line[len(plan_benchmark.MARKER):] for line in out.getvalue().splitlines()
                             if line.startswith(plan_benchmark.MARKER)))
    witness = result['packed_execution_witness']
    assert witness['rank'] == 0
    assert witness['lastkv']['exact_equal_batches'] == 1
    assert witness['lastkv']['batched_documents'] == 3
    assert witness['mtp']['compact_calls'] > 0
    assert result['supervised_tokens'] == spec['supervised_tokens']
    assert result['first_loss'] > 0 and result['first_grad_norm'] > 0


def test_compact_source_bridge_requires_exact_pins():
    c = data_cache_compat
    before = {name: pair[0] for name, pair in c.PACKED_PROJECTION_BATCH.items()}
    after = {name: pair[1] for name, pair in c.PACKED_PROJECTION_BATCH.items()}
    sig = dict(stage='cpt', architecture={'lastkv_chunk_size':8}, mtp={'depth':2},
               source_sha256={**after, 'plan_storage.py': c.PLAN_STORAGE_SHA256},
               packed_execution={'full_attention':'segmented-sdpa'})
    prior = dict(sig, source_sha256={**before,'plan_storage.py':c.PLAN_STORAGE_SHA256})
    assert c.pre_cpt_tokens_match(prior,sig)
    for name in after:
        assert not c.pre_cpt_tokens_match(prior,dict(sig,source_sha256={**sig['source_sha256'],name:'modified'}))
        assert not c.pre_cpt_tokens_match(prior,dict(sig,source_sha256={n:d for n,d in sig['source_sha256'].items() if n!=name}))
    assert not c.pre_cpt_tokens_match(prior,dict(sig,mtp={'depth':1}))

def test_packed_equal_lastkv_estimate_bounds_batched_chunk_workspace():
    from training.plan_memory import Shape, stage_estimator

    shape = Shape(1024, 3072, 128, 8, 128, 8, 64, 64, 128*1024, 128*1024,
                  (1024, 1024), ('linear_attention','full_attention'), ((0,),(1,)),
                  lastkv_chunk_size=8, kv_heads=2, delta_key_heads=8)
    options = dict(mode='single', mixed_precision='off',
                   linear_ce=dict(backend='chunked',chunk_size=8))
    padded = stage_estimator(shape, batch_size=3, max_length=16, **options)
    packed = stage_estimator(shape, batch_size=1, max_length=48, padded_rows=3,
                             attention_max_length=16, **options)
    # Same real token count; the packed envelope cannot pretend that only
    # one of three row-local recurrent scratch buffers is alive at a time.
    assert packed(0,0,2,(0,0)).backward >= padded(0,0,2,(0,0)).backward
    with_mtp = stage_estimator(shape, batch_size=1,max_length=48,padded_rows=3,
                               attention_max_length=16,mtp_depth=2,**options)
    assert with_mtp(0,0,2,(0,0)).backward > packed(0,0,2,(0,0)).backward
