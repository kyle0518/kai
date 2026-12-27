"""Actual hybrid decoder replay, activation storage and mixed CPT update parity."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch

from kai_model import varlen
from kai_model.architecture import apply_architecture
from training import activations, execution, full, plan_memory, qwen


def tiny(groups=1, *, dropout=0.):
    config_cls, model_cls = qwen.text_classes('qwen3_5_text')
    config = config_cls(vocab_size=128, hidden_size=32, intermediate_size=112,
                        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                        linear_key_head_dim=8, linear_value_head_dim=8,
                        linear_num_key_heads=2, linear_num_value_heads=4,
                        num_hidden_layers=4 * groups, tie_word_embeddings=True, use_cache=False,
                        layer_types=(['linear_attention'] * 3 + ['full_attention']) * groups,
                        attn_implementation='sdpa', attention_dropout=dropout,
                        rope_parameters=dict(rope_type='default', rope_theta=10000,
                                             mrope_section=[1, 1, 0], partial_rotary_factor=.25))
    torch.manual_seed(21)
    return model_cls(config).train()


def configure(model, mode, *, compile_mode='off'):
    params = list(model.parameters())
    names = list(model.state_dict())
    varlen.attach(model)
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={'use_reentrant': False})
    hardware = {}
    execution.configure(model, NS(activation_checkpointing=mode, compile_mode=compile_mode),
                        torch.float32, torch.device('cpu'), hardware)
    assert hardware['activation_checkpointing'] == mode
    assert list(model.parameters()) == params
    assert list(model.state_dict()) == names
    assert model.model.embed_tokens.weight is model.lm_head.weight
    return hardware


def update(model, ids):
    """Count replayed first projections and unique forward saves excluding weight storage."""
    calls = Counter()
    for layer in model.model.layers:
        for key, projection in [('mlp', layer.mlp.gate_proj),
                                ('gdn', layer.linear_attn.in_proj_qkv) if hasattr(layer, 'linear_attn')
                                else ('attention', layer.self_attn.q_proj)]:
            projection.register_forward_pre_hook(lambda *_, name=key: calls.update([name]))
    weights = {p.untyped_storage().data_ptr() for p in model.parameters()}
    saved = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in weights:
            saved[storage.data_ptr()] = storage.nbytes()
        return tensor.detach()

    optimizer = full.optimizer(model, 2e-5, 'mix', stage='cpt')
    torch.manual_seed(46)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        hidden = model.model(ids[:, :-1], use_cache=False).last_hidden_state
    logits = model.lm_head(hidden)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())
    optimizer.step()
    state = {name: (p.grad, optimizer.state[p]) for name, p in model.named_parameters()}
    conv = {name: state.pop(name) for name in list(state) if name.endswith('.conv1d.weight')}
    exact = hidden.detach(), loss.detach(), state, model.state_dict(), torch.random.get_rng_state()
    return exact, conv, calls, sum(saved.values())


def test_dense_mixed_cpt_update_replay_and_saved_storage():
    base = tiny(dropout=.15)
    ids = torch.randint(1, 128, (2, 66))
    sizes = {}
    for mode, counts in [('off', (3, 1, 4)), ('full', (6, 2, 8)), ('alternate', (5, 1, 6)),
                         ('mixer', (6, 2, 4)), ('mlp', (3, 1, 8))]:
        model = deepcopy(base)
        configure(model, mode)
        result, conv, calls, sizes[mode] = update(model, ids)
        assert calls == dict(zip(('gdn', 'attention', 'mlp'), counts, strict=True))
        if mode == 'off':
            expected, expected_conv = result, conv
        else:
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            # CPU depthwise Conv1d reductions can differ by a few ULPs.
            # We still require bit-exact weights after the Lion/Muon step.
            torch.testing.assert_close(conv, expected_conv, rtol=1e-5, atol=1e-8)
    for mode in activations.SELECTIVE:
        assert sizes['full'] < sizes[mode] < sizes['off']


def test_packed_bf16_autocast_and_dropout():
    base = tiny(dropout=.15)
    ids = torch.arange(1, 14).unsqueeze(0)
    packed = dict(attention_mask={'full_attention': None, 'linear_attention': None},
                  position_ids=torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6]]),
                  cu_seqlens=torch.tensor([0, 6, 13]), max_seqlen=7,
                  kai_seq_ranges=((0, 6), (6, 13)), use_cache=False)
    for mode in ('off', *activations.SELECTIVE):
        model = deepcopy(base)
        configure(model, mode)
        torch.manual_seed(17)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            logits = model(ids, **packed).logits
            loss = logits.float().square().mean()
        loss.backward()
        observed = logits.detach(), [p.grad for p in model.parameters()]
        if mode == 'off':
            expected = observed
        else:
            torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('mode', activations.SELECTIVE)
def test_loop_lora_lastkv_s0_replay_and_inference(mode):
    base = apply_architecture(tiny(6), 'loop', loop_lora=True, s0=True, gated_residual=True, lastkv_chunk_size=4)
    with torch.no_grad():
        for gate in base.model.loop_gates:
            gate.bias.fill_(.7)
        for name, parameter in base.named_parameters():
            if 'kai_lora_b' in name or 'kai_s0' in name:
                parameter.normal_(std=.1)
    ids = torch.arange(1, 10).unsqueeze(0)  # two seams and a one-token tail

    def run(policy):
        model = deepcopy(base)
        configure(model, policy)
        hidden = model.model(ids, use_cache=False).last_hidden_state
        hidden[0, -1, 1].backward()
        grads = {name: p.grad for name, p in model.named_parameters()}
        assert all(g is not None for g in grads.values())
        for target in ('kai_s0', 'kai_lastkv_gate', 'self_attn.q_proj.kai_lora_a',
                       'linear_attn.in_proj_qkv.kai_lora_a', 'mlp.gate_proj.kai_lora_a'):
            assert any(grad.count_nonzero() for name, grad in grads.items() if target in name)
        with torch.no_grad():
            prefix = model.eval()(ids[:, :4], use_cache=True)
            tail = model(ids[:, 4:], cache=prefix.cache, use_cache=True)
        return hidden.detach(), grads, tail.logits

    torch.testing.assert_close(run(mode), run('off'), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('mode', activations.SELECTIVE)
@pytest.mark.parametrize('compile_mode', ['mlp', 'block'])
def test_compilation_keeps_replay_compatible(mode, compile_mode, monkeypatch):
    from torch._dynamo.backends import registry

    # Keep Dynamo capture active without requiring a C++ compiler in CPU CI.
    lookup = registry.lookup_backend
    monkeypatch.setattr(registry, 'lookup_backend', lambda name: (lambda graph, inputs: graph.forward)
                        if name == 'inductor' else lookup(name))
    base = tiny()
    ids = torch.arange(1, 10).unsqueeze(0)

    def run(scope):
        model = deepcopy(base)
        hardware = configure(model, mode, compile_mode=scope)
        out = model(ids, use_cache=False).logits
        out.square().mean().backward()
        if scope != 'off':
            assert hardware['compile']['graphs'] > 0
        return out.detach(), [p.grad for p in model.parameters()]

    torch.testing.assert_close(run(compile_mode), run('off'))


def test_selective_flags_and_unsupported_models():
    for planner in (False, True):
        parser = argparse.ArgumentParser()
        activations.add_options(parser, planner=planner)
        assert parser.parse_args([]).activation_checkpointing == ('auto' if planner else None)
        for mode in activations.SELECTIVE:
            flags = ['--activation-checkpointing', mode]
            args = parser.parse_args(flags)
            assert list(activations.flags(args)) == flags
            args.device = 'tpu'
            with pytest.raises(SystemExit):
                activations.check(parser, args)
            with pytest.raises(ValueError, match='--activation-checkpointing'):
                activations.configure(NS(model=NS(layers=[NS()])), args, {})


def test_selective_budget_retains_uncheckpointed_visits_and_lastkv_prefixes():
    model = tiny(2)
    shape = plan_memory.Shape.from_model(model, model.config)

    def peak(shape, mode):
        stage = plan_memory.stage_estimator(shape, mode='single', batch_size=1, max_length=512,
                                            mixed_precision='bf16', activation_checkpointing=mode)
        return stage(0, 0, len(shape.layer_types), (0, 0)).backward

    for current in (shape, replace(shape, lastkv_chunk_size=64)):
        for mode in activations.SELECTIVE:
            assert peak(current, 'full') < peak(current, mode) < peak(current, 'off')
            repeated = replace(current, checkpoint_groups=current.checkpoint_groups * 2)
            assert peak(repeated, mode) - peak(repeated, 'full') == 2 * (peak(current, mode) - peak(current, 'full'))
        assert peak(current, 'off') - peak(current, 'mlp') == 16 * 512 * current.intermediate * 8
