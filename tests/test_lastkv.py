"""LastKV reference equations, recurrent state, isolation, and training integration."""
from copy import deepcopy

import pytest
import torch

from kai_model import varlen
from kai_model.hf_compat import cache_kw, output_cache, enable_checkpointing
from kai_model.architecture import apply_architecture
from kai_model.architecture_config import architecture_settings
from training import qwen, train
from training.variable import VariableLengthBatch, VariableLengthExample
from .test_sft import tiny_model


@pytest.fixture(scope='module')
def hybrid(tmp_path_factory):
    path = tmp_path_factory.mktemp('lastkv')
    tiny_model(path, ('linear_attention', 'full_attention') * 2)
    return path


def load(path, backend='sdpa'):
    return qwen.load_model(str(path), dtype=torch.float32, attention_backend=backend).train()


def reference(model, ids, size):
    """Explicit per-query softmax. No KAI cache, chunk runner or SDPA masks."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    trunk = model.model
    embedding = trunk.embed_tokens(ids)
    positions = torch.arange(ids.size(1)).view(1, 1, -1).expand(3, ids.size(0), -1)
    cos, sin = trunk.rotary_emb(embedding, positions)
    completed, outputs = [], []
    for start in range(0, ids.size(1), size):
        x = embedding[:, start:start + size]
        current = []
        for i, layer in enumerate(trunk.layers):
            y = layer.input_layernorm(x)
            a = layer.self_attn
            head = (*y.shape[:2], -1, a.head_dim)
            q, output_gate = a.q_proj(y).view(*head[:-1], a.head_dim * 2).chunk(2, -1)
            q = a.q_norm(q).transpose(1, 2)
            k = a.k_norm(a.k_proj(y).view(head)).transpose(1, 2)
            v = a.v_proj(y).view(head).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos[:, start:start + size], sin[:, start:start + size])
            current.append((k, v))
            history = [chunk[-1] for chunk in completed[:-1]]
            if completed:
                alpha = (layer.kai_lastkv_gate.sigmoid().view(1, -1, 1, 1)
                         if i + 1 < len(trunk.layers) else 1.)
                previous = completed[-1]
                history.append(tuple((1 - alpha) * local + alpha * deep
                                     for local, deep in zip(previous[i], previous[-1], strict=True)))
            keys, values = [torch.cat(parts, dim=2).repeat_interleave(a.num_key_value_groups, dim=1)
                            for parts in zip(*history, current[-1], strict=True)]
            tokens = []
            for j in range(x.size(1)):
                stop = start + j + 1
                weights = q[:, :, j:j + 1] @ keys[:, :, :stop].transpose(-1, -2) * a.scaling
                tokens.append(weights.softmax(dim=-1) @ values[:, :, :stop])
            mix = torch.cat(tokens, dim=2).transpose(1, 2) * output_gate.sigmoid()
            x = x + a.o_proj(mix.flatten(2))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        completed.append(current)
        outputs.append(trunk.norm(x))
    return torch.cat(outputs, dim=1)


@pytest.mark.parametrize('backend', ['eager', 'sdpa'])
def test_attention_and_all_gradients_match_reference(backend):
    config_cls, model_cls = qwen.text_classes('qwen3_5_text')
    config = config_cls(vocab_size=32, hidden_size=32, intermediate_size=48, head_dim=8,
                        num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=3,
                        layer_types=['full_attention'] * 3, attn_implementation=backend,
                        rope_parameters=dict(rope_type='default', rope_theta=10000,
                                             mrope_section=[1, 1, 0], partial_rotary_factor=.5))
    torch.manual_seed(19)
    model = apply_architecture(model_cls(config).train(), lastkv_chunk_size=3)
    for layer in model.model.layers[:-1]:
        assert torch.equal(layer.kai_lastkv_gate.sigmoid(), torch.tensor([.5, .5]))
        with torch.no_grad():
            layer.kai_lastkv_gate.copy_(torch.tensor([-.9, 1.2]))
    ids = torch.arange(1, 11).unsqueeze(0)
    varlen.attach(model)
    expected = reference(model, ids, 3)
    actual = model.model(ids, use_cache=False).last_hidden_state
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    params = tuple(model.model.parameters())
    grad = torch.randn_like(actual)
    truth = torch.autograd.grad(expected, params, grad)
    observed = torch.autograd.grad(actual, params, grad)
    torch.testing.assert_close(observed, truth, atol=2e-5, rtol=5e-5)


def test_hybrid_single_chunk_causality_and_no_cache_leak(hybrid):
    base = load(hybrid)
    model = apply_architecture(deepcopy(base), lastkv_chunk_size=4)
    ids = torch.arange(1, 14).unsqueeze(0)
    first = model(ids[:, :4], use_cache=False).logits
    torch.testing.assert_close(first, base(ids[:, :4], use_cache=False).logits)
    first.sum().backward()
    gate = model.model.layers[1].kai_lastkv_gate
    assert gate.grad is not None and gate.grad.count_nonzero() == 0
    model.zero_grad(set_to_none=True)
    out = model.model(ids).last_hidden_state
    different = ids.clone()
    different[:, 6:] += 10
    other = model.model(different).last_hidden_state
    torch.testing.assert_close(other[:, :6], out[:, :6])
    torch.testing.assert_close(model.model(ids).last_hidden_state, out)
    out[0, -1, 0].backward()
    assert gate.grad.norm() > 0
    assert model.model.embed_tokens.weight.grad[1].norm() > 0
    with pytest.raises(ValueError, match='eval mode'):
        model.model(ids, use_cache=True)
    with pytest.raises(ValueError, match='eval mode'):
        model.model(ids, past_key_values=object())


def test_gdn_convolution_and_recurrence_cross_chunk_gradients(hybrid):
    # Isolate the first GDN before any LastKV feedback. Use chunks shorter
    # than the conv kernel, a one-token tail and an explicitly learned S0.
    model = apply_architecture(load(hybrid), lastkv_chunk_size=2, s0=True)
    layer = model.model.layers[0].linear_attn
    with torch.no_grad():
        layer.kai_s0.normal_(std=.1)
    ids = torch.arange(1, 10).unsqueeze(0)
    hidden = model.model.embed_tokens(ids)
    expected = layer(model.model.layers[0].input_layernorm(hidden))
    pieces = []
    handle = layer.register_forward_hook(lambda _, args, output: pieces.append(output))
    try:
        model.model(inputs_embeds=hidden)
    finally:
        handle.remove()
    actual = torch.cat(pieces, dim=1)[:, :ids.size(1)]
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=3e-5)
    params = (hidden, *layer.parameters())
    grad = torch.randn_like(expected)
    truth = torch.autograd.grad(expected, params, grad)
    observed = torch.autograd.grad(actual, params, grad)
    torch.testing.assert_close(observed, truth, atol=5e-5, rtol=5e-5)


def gradients(model, loss):
    model.zero_grad(set_to_none=True)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())
    return loss.detach(), {name: p.grad.detach().clone() for name, p in model.named_parameters()}


def test_packed_padded_and_distributed_dummy_match_isolated(hybrid):
    from kai_model import projection
    from training import execution
    from types import SimpleNamespace

    model = apply_architecture(load(hybrid), lastkv_chunk_size=3)
    projection.attach(model, dict(backend='chunked', chunk_size=3))
    device = torch.device('cpu')
    report = execution.configure(model, SimpleNamespace(packing='bfd'), torch.float32, device, {})
    assert all(report[k]['backend'] == 'segmented' for k in ('attention', 'gdn'))
    rows = [train.Example([1, 2], list(range(3, 11))), train.Example([11], [12]),
            train.Example([15, 16, 17], list(range(18, 24)))]
    batch = VariableLengthBatch.from_examples([
        VariableLengthExample.from_example(ex, sample_index=i, document_index=i) for i, ex in enumerate(rows)])
    expected = gradients(model, sum(train.loss_sum(model, [row], 0, device) for row in rows))
    enable_checkpointing(model)
    for inputs in (rows, batch):
        result = gradients(model, train.loss_sum(model, inputs, 0, device))
        torch.testing.assert_close(result, expected, atol=4e-5, rtol=5e-5)
    visits = []
    model.model._kai_align_chunks = lambda n: visits.append(n) or n + 2
    padded = gradients(model, train.loss_sum(model, batch, 0, device))
    assert visits == [7]
    torch.testing.assert_close(padded, expected, atol=4e-5, rtol=5e-5)


def test_lastkv_cache_adapters_release_without_cyclic_gc(hybrid, monkeypatch):
    import gc
    import weakref
    from kai_model.hf_compat import LEGACY
    from kai_model.lastkv import _LayerCache

    model = apply_architecture(load(hybrid), lastkv_chunk_size=3, s0=True)
    enable_checkpointing(model)
    refs = []
    original = _LayerCache.__init__

    def watch(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if LEGACY:
            assert self.layers is self
            assert self[0].record_past
            assert self[0].recurrent_states[0] is self.get_recurrent_state(0)
        else:
            assert not hasattr(self, 'layers')
        refs.append(weakref.ref(self))

    monkeypatch.setattr(_LayerCache, '__init__', watch)
    enabled = gc.isenabled()
    gc.disable()
    try:
        loss = model.model(torch.arange(1, 10).unsqueeze(0), use_cache=False).last_hidden_state.sum()
        loss.backward()
        # Keep the actual loss graph live as a training loop does. No
        # gc.collect(), GPU allocator workaround or detached seam is needed.
        assert refs and all(ref() is None for ref in refs)
    finally:
        if enabled:
            gc.enable()


def test_loop_logical_visits_and_checkpoint_replay(tmp_path):
    tiny_model(tmp_path, (('linear_attention',) * 3 + ('full_attention',)) * 6)
    model = apply_architecture(load(tmp_path), 'loop', loop_lora=True, block_attnres=True, s0=True,
                               gated_residual=True, esc=True, lastkv_chunk_size=4)
    ids = torch.arange(1, 14).unsqueeze(0)
    plain = gradients(model, model.model(ids).last_hidden_state[0, -1, 3])
    enable_checkpointing(model)
    replay = gradients(model, model.model(ids).last_hidden_state[0, -1, 3])
    torch.testing.assert_close(replay, plain, atol=1e-6, rtol=1e-5)
    assert sum('kai_lastkv_gate' in name for name in plain[1]) == 5


def test_settings_reject_invalid_or_ineffective_models(tmp_path):
    assert 'lastkv_chunk_size' not in architecture_settings()
    for size in (True, 0, 1, -2, 2.5):
        with pytest.raises(ValueError, match='lastkv-chunk-size'):
            architecture_settings(lastkv_chunk_size=size)
    tiny_model(tmp_path)
    with pytest.raises(ValueError, match='at least two'):
        apply_architecture(load(tmp_path), lastkv_chunk_size=4)


def test_real_cpt_checkpoint_resume_transfer_and_evaluation(hybrid, tmp_path):
    from types import SimpleNamespace
    from training import cli, evaluate, full, lineage, prepare_stage

    source = str(hybrid)
    data = tmp_path / 'cpt'
    prepare_stage.prepare('cpt', data, jobs=1)

    def run(name, steps, *extra, size=4):
        folder = tmp_path / name
        cli.main(['train', 'cpt', '--device', 'cpu', '--model', source, '--data', str(data),
                  '--output', str(folder), '--optimizer', 'mix', '--max-length', '16',
                  '--gradient-accumulation', '1', '--max-steps', str(steps), '--eval-every', '0',
                  '--validation-windows', '2', '--no-data-cache', '--no-hf-upload', '--no-wandb',
                  *(['--lastkv-chunk-size', str(size)] if size else []), *extra])
        return torch.load(folder / 'checkpoint.pt', weights_only=True, map_location='cpu')

    first = run('step1', 1)
    folder = tmp_path / 'step1'
    resume = ['--resume', str(folder / 'checkpoint.pt')]
    gate = 'model.layers.1.kai_lastkv_gate'
    assert first['full'][gate].abs().sum() > 0
    assert first['signature']['architecture']['lastkv_chunk_size'] == 4
    assert 'lastkv.py' in first['signature']['source_sha256']
    for size in (None, 2):
        with pytest.raises(ValueError, match='lastkv-chunk-size 4'):
            run('wrong', 2, *resume, size=size)
    resumed = run('resumed', 2, *resume)
    # Recreate the exact preceding source identity. The old cache view has
    # the same numerical behavior; its source hash must not block resumption.
    from training.data_cache_compat import LASTKV_CACHE_LIFETIME
    before = deepcopy(first)
    before['signature']['source_sha256']['lastkv.py'] = LASTKV_CACHE_LIFETIME['lastkv.py'][0]
    old_path = tmp_path / 'old-cache-lifetime.pt'
    torch.save(before, old_path)
    resumed_old = run('resumed-old-cache-lifetime', 2, '--resume', str(old_path))
    direct = run('direct', 2)
    torch.testing.assert_close(resumed_old['full'], resumed['full'], atol=0, rtol=0)
    assert resumed_old['optimizer']['param_groups'] == resumed['optimizer']['param_groups']
    torch.testing.assert_close(resumed_old['optimizer']['state'], resumed['optimizer']['state'], atol=0, rtol=0)
    torch.testing.assert_close(resumed['full'], direct['full'], atol=0, rtol=0)
    assert resumed['optimizer']['param_groups'] == direct['optimizer']['param_groups']
    # CPU depthwise Conv1d can change its FP32 reduction order after a
    # process restart. Only that moment buffer gets a rounding allowance.
    for index, saved in resumed['optimizer']['state'].items():
        other = direct['optimizer']['state'][index]
        moment = saved.get('exp_avg')
        conv = moment is not None and moment.ndim == 3 and moment.shape[1] == 1
        torch.testing.assert_close(saved, other, atol=1e-10 if conv else 0, rtol=0)

    model = evaluate.load_evaluation_model(first, torch.device('cpu'))
    assert model._kai_no_cache and model.model.kai_lastkv_chunk_size == 4
    assert torch.equal(model.model.layers[1].kai_lastkv_gate, first['full'][gate])
    tokenizer, files = qwen.load_tokenizer(source), lineage.snapshot(source)
    args = SimpleNamespace(stage='sft', init_full=folder, model=source, revision=None,
                           architecture_config=architecture_settings())
    with pytest.raises(ValueError, match='lastkv-chunk-size'):
        full.resolve(args, tokenizer, files)
    args.architecture_config = architecture_settings(lastkv_chunk_size=4)
    parent = full.resolve(args, tokenizer, files)
    target = apply_architecture(load(hybrid), lastkv_chunk_size=4)
    full.initialize(target, folder, parent)
    assert torch.equal(target.model.layers[1].kai_lastkv_gate, first['full'][gate])


def test_lastkv_resume_mapping_requires_all_known_hashes():
    from training.data_cache_compat import LASTKV_OFF, pre_cpt_tokens_match

    old = {name: pair[0] for name, pair in LASTKV_OFF.items()}
    new = {name: pair[1] for name, pair in LASTKV_OFF.items()}
    prev = dict(stage='cpt', architecture=architecture_settings(), source_sha256=old)
    current = dict(prev, source_sha256=new)
    assert pre_cpt_tokens_match(prev, current)
    active = architecture_settings(lastkv_chunk_size=4)
    assert not pre_cpt_tokens_match(dict(prev, architecture=active), dict(current, architecture=active))
    assert not pre_cpt_tokens_match(prev, dict(current, source_sha256={**new, 'lastkv.py': 'extra'}))
    for key in new:
        assert not pre_cpt_tokens_match(prev, dict(current, source_sha256={**new, key: 'unknown'}))
        assert not pre_cpt_tokens_match(prev, dict(current, source_sha256={n: v for n, v in new.items() if n != key}))


def test_fsdp2_keeps_fp32_recurrence_under_bf16(hybrid, monkeypatch):
    from types import SimpleNamespace
    from torch.distributed import device_mesh, fsdp
    from training import fsdp2

    policies = {}
    monkeypatch.setattr(device_mesh, 'init_device_mesh', lambda *args: None)
    monkeypatch.setattr(fsdp, 'fully_shard', lambda m, **kwargs: policies.update({m: kwargs['mp_policy']}))
    model = apply_architecture(load(hybrid), lastkv_chunk_size=4)
    fsdp2.wrap(model, torch.device('cpu'), SimpleNamespace(size=1), torch.bfloat16, False)
    assert policies[model].cast_forward_inputs
    for layer in model.model.layers:
        assert policies[layer].param_dtype == torch.bfloat16
        assert policies[layer].cast_forward_inputs == (layer.block_type == 'full_attention')


def test_plan_budgets_live_prefixes_separately_from_ce_and_recurrent_state():
    from dataclasses import replace
    from training.plan_memory import stage_estimator
    from .test_plan_training import PlanTests

    dense = replace(PlanTests.shape, kv_heads=2)
    chunked = replace(dense, lastkv_chunk_size=256)

    def peak(shape, length=8192, *, checkpoints='full', standard=False):
        ce = dict(backend='standard') if standard else dict(backend='chunked', chunk_size=256)
        stage = stage_estimator(shape, mode='single', batch_size=1, max_length=length,
                                mixed_precision='off', activation_checkpointing=checkpoints, linear_ce=ce)
        return stage(0, 0, len(shape.layer_types), (0, 0)).backward

    assert peak(chunked, 256) == peak(dense, 256)
    assert peak(chunked) < peak(dense)
    assert peak(chunked, checkpoints='off') > peak(chunked, checkpoints='alternate') > peak(chunked)
    assert peak(chunked, standard=True) > peak(chunked)
    # Decoding keeps one live GDN state per visit. Training keeps all seams.
    extra = peak(replace(chunked, conv_kernel=5)) - peak(chunked)
    channels = dense.delta_heads * (2 * dense.delta_key_dim + dense.delta_value_dim)
    # At the head-dominated peak only forward histories are resident.
    assert extra == 4 * channels * 31 * 2
    # A tiny head exposes decoder replay, where the pending history gradient
    # can coexist with the saved history.
    decoder = replace(chunked, vocab=32, head_elements=32 * chunked.hidden)
    extra = peak(replace(decoder, conv_kernel=5)) - peak(decoder)
    assert extra == 8 * channels * 31 * 2


def test_plan_sizes_all_shapes_and_runs_the_requested_architecture(monkeypatch, tmp_path):
    from training import cli, plan_training, plan_benchmark
    from .test_plan_training import card

    monkeypatch.setattr(plan_training, 'detect', lambda _: ([card(0, 64), card(1, 64)], 2, True, []))
    trials = []

    def worker(layout, visible, *, payload, **kwargs):
        assert payload['architecture_config']['lastkv_chunk_size'] == 256
        assert payload['max_length'] == 1024
        assert not payload.get('verify')
        trials.append(payload)
        return dict(status='passed', tokens_per_second=101, measured_peak_bytes=[100] * len(layout.cards))

    monkeypatch.setattr(plan_benchmark, 'worker_command', worker)
    args = ['plan', 'cpt', '--model', 'Qwen/Qwen3.5-0.8B', '--json', '--max-length', '1024',
            '--optimizer', 'mix', '--loss-backend', 'chunked', '--data', str(tmp_path)]
    regular = cli.main([*args, '--no-benchmark'])
    assert 'lastkv' not in regular and '--lastkv-chunk-size' not in regular['recommended_usage']
    result = cli.main([*args, '--lastkv-chunk-size', '256'])
    assert trials
    assert result['lastkv']['chunks'] == 4
    assert result['lastkv']['full_attention_layers'] == 6
    assert result['lastkv']['gate_parameters'] > 0
    assert '--lastkv-chunk-size 256' in result['recommended_usage']


def test_verify_compares_cost_without_claiming_gradient_parity(hybrid, monkeypatch, capsys):
    from training import plan_benchmark, verify
    from .test_execution_integration import timed

    calls = []

    def worker(layout, visible, *, payload, **kwargs):
        calls.append(payload)
        if 'lastkv_chunk_size' in payload:
            return timed([1.2] * 3, measured_peak_bytes=[750], first_loss=8., gradients=[.1] * 5,
                         gate_grad_norm=.01, history_grad_norms=dict(key=.01, value=.3), gated_layers=1)
        return timed([1.] * 3)

    monkeypatch.setattr(plan_benchmark, 'worker_command', worker)
    args = ['cpt', '--device', 'cpu', '--model', str(hybrid), '--focus', 'lastkv', '--repeats', '3',
            '--max-length', '17', '--lastkv-chunk-size', '4']
    result = verify.main(args)
    assert result['ok'] and len(calls) == 2
    assert calls[0]['workload'] == calls[1]['workload']
    assert calls[0]['linear_ce'] == calls[1]['linear_ce']
    assert calls[1]['verify_lastkv_gates'] and 'lastkv_chunk_size' not in calls[0]
    assert result['cost_comparison']['peak_saving'] == .25
    assert result['cost_comparison']['verdict'] == 'SLOWER'
    assert 'parity' not in result['cost_comparison']
    assert 'MISMATCH' not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        verify.main([*args, '--max-length', '9'])


@pytest.mark.parametrize('dense_status, reason', [
    ('oom', 'incomplete pair'), ('passed', 'different GDN backends'),
])
def test_lastkv_verification_requires_two_comparable_trials(hybrid, tmp_path, monkeypatch, dense_status, reason):
    import json
    from training import plan_benchmark, verify
    from .test_execution_integration import timed

    def worker(layout, visible, *, payload, **kwargs):
        if 'lastkv_chunk_size' in payload:
            return timed([.8] * 3, gdn_dispatch=['torch'], gate_grad_norm=.01, gated_layers=1,
                         history_grad_norms=dict(key=.01, value=.3))
        return timed([1.] * 3, gdn_dispatch=['fla+causal-conv1d'], status=dense_status)

    monkeypatch.setattr(plan_benchmark, 'worker_command', worker)
    output = tmp_path / 'result.json'
    with pytest.raises(SystemExit) as exit_info:
        verify.main(['cpt', '--device', 'cpu', '--model', str(hybrid), '--focus', 'lastkv', '--repeats', '3',
                     '--max-length', '17', '--lastkv-chunk-size', '4', '--json', str(output)])
    assert exit_info.value.code == 1
    report = json.loads(output.read_text())
    assert [(r['name'], r['status']) for r in report['runs']] == [('dense', dense_status), ('lastkv', 'passed')]
    assert report['inconclusive'] == reason and 'cost_comparison' not in report


def test_verify_checks_differentiable_history(hybrid):
    from training.benchmarking.lastkv import HistoryGradients, gate_gradients

    model = apply_architecture(load(hybrid), lastkv_chunk_size=3)
    enable_checkpointing(model)
    history = HistoryGradients(model)
    model.model(torch.arange(1, 11).unsqueeze(0)).last_hidden_state[0, -1, 1].backward()
    assert set(history.finish()) == {'key', 'value', 'conv_tail', 'recurrent_state'}
    assert gate_gradients(model)['gated_layers'] == 1
    model.model.layers[1].kai_lastkv_gate.grad = None
    with pytest.raises(ValueError, match='disconnected'):
        gate_gradients(model)


@pytest.mark.parametrize('backend', ['sdpa', 'eager'])
@torch.no_grad()
def test_eval_kv_storage_generation_beams_and_reset(hybrid, backend):
    from training.benchmarking.lastkv import cache_bytes

    base = load(hybrid, backend).eval()
    model = apply_architecture(deepcopy(base), lastkv_chunk_size=3, s0=True)
    # Learned S0 must not decay through fake prefix positions during batched inference.
    for layer in model.model.layers:
        if layer.block_type == 'linear_attention':
            layer.linear_attn.kai_s0.fill_(.125)
    ids = torch.tensor([[2, 7, 4, 8, 6, 3, 1, 12, 11, 5],
                        [0, 0, 9, 4, 7, 5, 9, 10, 15, 6]])
    mask = ids.ne(0).long()
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    expected = model(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
    # Actual logical tokens in each row, not physical left-padding positions,
    # determine both attention semantics and cache storage.
    for row in range(ids.size(0)):
        valid = mask[row].bool()
        isolated = model(ids[row:row + 1, valid], use_cache=False).logits
        torch.testing.assert_close(expected[row:row + 1, valid], isolated, rtol=1e-4, atol=2e-5)
    per_row_token = 2 * 16 * 4
    per_layer_token = ids.size(0) * per_row_token

    def retained(tokens):
        return tokens + min(tokens, 3) + (tokens % 3 if tokens >= 3 else 0)
    stock = output_cache(base(ids[:, :9], use_cache=True))
    assert cache_bytes(stock) == 2 * 9 * per_layer_token
    start, cache = 0, None
    for end in (1, 2, 3, 4, 8, 9):
        out = model(ids[:, start:end], attention_mask=mask[:, :end], position_ids=positions[:, start:end],
                    use_cache=True, **cache_kw(cache))
        cache = output_cache(out)
        torch.testing.assert_close(out.logits[:, -1], expected[:, end-1], rtol=1e-4, atol=2e-5)
        assert cache.get_seq_length() == end
        assert cache_bytes(cache) == sum(retained(int(n)) for n in mask[:, :end].sum(1)) * per_row_token
        start = end
    order = torch.tensor([1, 1, 0])
    cache.reorder_cache(order)
    assert cache_bytes(cache) == sum(retained(int(n)) for n in mask[order, :9].sum(1)) * per_row_token
    output = model(ids[order, 9:], attention_mask=mask[order], position_ids=positions[order, 9:],
                   use_cache=True, **cache_kw(cache))
    torch.testing.assert_close(output.logits[:, -1], expected[order, -1], rtol=1e-4, atol=2e-5)
    with pytest.raises(ValueError, match='rollback'):
        cache.crop(-1)
    other = apply_architecture(load(hybrid, backend), lastkv_chunk_size=3).eval()
    with pytest.raises(ValueError, match='request-local'):
        other(ids[:, -1:], use_cache=True, **cache_kw(cache))
    cache.reset()
    assert not cache.is_initialized and not list(cache.kv_tensors())
    prefill = model(ids, attention_mask=mask, position_ids=positions, use_cache=True, **cache_kw(cache))
    torch.testing.assert_close(prefill.logits, expected, rtol=1e-4, atol=2e-5)
    options = dict(max_new_tokens=3, do_sample=False, pad_token_id=0, attention_mask=mask)
    assert torch.equal(model.generate(ids, use_cache=True, **options),
                       model.generate(ids, use_cache=False, **options))


@torch.no_grad()
def test_lastkv_cached_padding_beam_divergence_and_implicit_positions(hybrid):
    model = apply_architecture(load(hybrid).eval(), lastkv_chunk_size=3, s0=True)
    for layer in model.model.layers:
        if layer.block_type == 'linear_attention':
            layer.linear_attn.kai_s0.fill_(.125)
    ids = torch.tensor([[0, 0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 0, 0]])
    mask = ids.ne(0).long()
    prefill = model(ids, attention_mask=mask, use_cache=True)
    order = torch.tensor([0, 0, 1])
    output_cache(prefill).reorder_cache(order)
    new_ids = torch.tensor([[11, 12], [13, 14], [15, 16]])
    # The caller may omit the new all-valid mask after masked prefill; the
    # physical generation length and each row's logical length both advance.
    output = model(new_ids, use_cache=True, **cache_kw(output_cache(prefill)))
    assert output_cache(output).get_seq_length() == 9
    for row, original in enumerate(order):
        valid = ids[original, mask[original].bool()]
        isolated = model(torch.cat((valid, new_ids[row]))[None], use_cache=False).logits
        torch.testing.assert_close(output.logits[row], isolated[0, -2:], rtol=1e-4, atol=2e-5)
    # Reject rewriting a past padding mask: it would change chunk history.
    with pytest.raises(ValueError, match='padding mask'):
        model(torch.ones((3, 1), dtype=torch.long), attention_mask=torch.ones((3, 10), dtype=torch.long),
              use_cache=True, **cache_kw(output_cache(output)))


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
def test_mixed_compute_backward_is_finite(hybrid, dtype):
    model = apply_architecture(load(hybrid), lastkv_chunk_size=4)
    enable_checkpointing(model)
    with torch.autocast('cpu', dtype=dtype):
        out = model.model(torch.arange(1, 14).unsqueeze(0)).last_hidden_state
        loss = out[0, -1, 2].float()
    _, grads = gradients(model, loss)
    assert all(torch.isfinite(g).all() for g in grads.values())
    assert grads['model.layers.1.kai_lastkv_gate'].abs().sum() > 0
