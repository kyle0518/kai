"""Real pinned Transformers profiles: native Qwen forwards and request-local state."""
import pytest
import torch

from kai_model import architecture
from kai_model.hf_compat import cache_kw, output_cache, enable_checkpointing
from training import qwen
from .fixtures.qwen import tiny_model


@pytest.fixture
def hybrid(tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        folder = tmp_path / 'tiny'
        tiny_model(folder, ('linear_attention',)*3 + ('full_attention',)
                   + ('linear_attention',)*3 + ('full_attention',)
                   + ('linear_attention',)*3 + ('full_attention',)
                   + ('linear_attention',)*3 + ('full_attention',)
                   + ('linear_attention',)*3 + ('full_attention',)
                   + ('linear_attention',)*3 + ('full_attention',))
        yield folder
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize('lastkv', [None, 3])
@pytest.mark.parametrize('backend', ['sdpa', 'eager'])
@torch.no_grad()
def test_fresh_and_continued_hybrid_cache(hybrid, lastkv, backend):
    model = qwen.load_model(str(hybrid), dtype=torch.float32, attention_backend=backend)
    architecture.apply_architecture(model, 'loop', s0=True, gated_residual=True, esc=True,
                                    block_attnres=True, loop_lora=True, loop_lora_rank=4,
                                    lastkv_chunk_size=lastkv)
    model.eval()
    model.model.loop_gates[0].bias.fill_(.2)
    model.model.loop_gates[1].gain.fill_(.3)
    for layer in model.model.layers:
        if layer.block_type == 'linear_attention':
            layer.linear_attn.kai_s0.fill_(.0625)
    ids = torch.tensor([[5, 7, 12, 8, 9, 14, 18, 21, 16]])
    reference = model(ids, use_cache=False).logits
    first = model(ids[:, :4], use_cache=True)
    cache = output_cache(first)
    assert cache.get_seq_length() == 4
    torch.testing.assert_close(first.logits, reference[:, :4], atol=3e-5, rtol=2e-4)
    # Verify continuing from the same history by a multi-token chunk and by
    # one token; the second logical Loop visit has independent GDN state.
    start = 4
    for end in (7, 8, 9):
        got = model(ids[:, start:end], use_cache=True, **cache_kw(cache))
        assert output_cache(got) is cache and cache.get_seq_length() == end
        torch.testing.assert_close(got.logits, reference[:, start:end], atol=4e-5, rtol=3e-4)
        start = end
    if lastkv is None:
        assert cache.layers[8] is not cache.layers[24]
        assert cache.layers[12] is not cache.layers[28]
    generation = dict(do_sample=False, max_new_tokens=3, eos_token_id=None, pad_token_id=0)
    torch.testing.assert_close(model.generate(ids, use_cache=True, **generation),
                               model.generate(ids, use_cache=False, **generation))


def test_lastkv_full_checkpoint_differentiable(hybrid):
    # The old GDN reads the recurrent state directly via .layers, unlike the
    # modern method protocol. Test gradients through an actual chunk boundary
    # and through checkpoint replay rather than merely observing finite logits.
    model = qwen.load_model(str(hybrid), dtype=torch.float32)
    architecture.apply_architecture(model, 'loop', s0=True, gated_residual=True, lastkv_chunk_size=3)
    enable_checkpointing(model)
    model.train()
    ids = torch.tensor([[2, 4, 7, 9, 11, 14, 16, 18]])
    logits = model(ids, use_cache=False).logits
    logits[:, -1].square().mean().backward()
    for layer in model.model.layers:
        if layer.block_type == 'linear_attention':
            grad = layer.linear_attn.kai_s0.grad
            assert grad is not None and torch.isfinite(grad).all()
        elif hasattr(layer, 'kai_lastkv_gate'):
            grad = layer.kai_lastkv_gate.grad
            assert grad is not None and torch.isfinite(grad).all()


def test_logits_selection_matches_primary_shape_contract():
    from kai_model.hf_compat import slice_logits
    value = torch.arange(30).reshape(2,5,3)
    positions = torch.tensor([[0,2],[4,1]])
    assert slice_logits(value, positions).shape == (2,2,3)
    torch.testing.assert_close(slice_logits(value, positions),
                               value[torch.arange(2)[:,None], positions])
    torch.testing.assert_close(slice_logits(value, 0), value)
    torch.testing.assert_close(slice_logits(value, 2), value[:,-2:])
    torch.testing.assert_close(slice_logits(value, positions[0]), value[:,positions[0]])
    mask = torch.tensor([[True,False,False,True,False],[False,False,True,False,False]])
    torch.testing.assert_close(slice_logits(value, mask), value[mask])


@pytest.mark.parametrize('moe', [False, True])
def test_batched_logits_project_only_selected_hidden_positions(moe):
    from training.plan_benchmark import random_model
    from transformers import Qwen3_5TextConfig, Qwen3_5MoeTextConfig

    options = dict(vocab_size=128, hidden_size=32, num_hidden_layers=2,
                   num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                   linear_key_head_dim=8, linear_value_head_dim=8,
                   linear_num_key_heads=2, linear_num_value_heads=2,
                   layer_types=['linear_attention', 'full_attention'],
                   rope_parameters=dict(rope_type='default', rope_theta=10000000,
                                        mrope_section=[1, 1, 0], partial_rotary_factor=.25))
    if moe:
        config = Qwen3_5MoeTextConfig(**options, moe_intermediate_size=16,
                                     shared_expert_intermediate_size=16,
                                     num_experts=4, num_experts_per_tok=2)
    else:
        config = Qwen3_5TextConfig(**options, intermediate_size=64)
    model = random_model(config, torch.float32, 'eager')
    ids = torch.tensor([[1,2,3,4,5], [5,4,3,2,1]])
    positions = torch.tensor([[0,2], [4,1]])
    mask = torch.tensor([[False,True,True,False,True], [False,False,True,False,False]])
    kwargs = dict(output_router_logits=True) if moe else {}
    model.eval()
    with torch.no_grad():
        full = model(ids, use_cache=False, **kwargs)
        shapes = []
        handle = model.lm_head.register_forward_pre_hook(lambda _, inp: shapes.append(inp[0].shape))
        try:
            selected = model(ids, use_cache=False, logits_to_keep=positions, **kwargs)
            tuple_output = model(ids, use_cache=False, logits_to_keep=positions, return_dict=False, **kwargs)
            selected_mask = model(ids, use_cache=False, logits_to_keep=mask, **kwargs)
        finally:
            handle.remove()
        torch.testing.assert_close(selected.logits, full.logits[torch.arange(2)[:,None], positions])
        torch.testing.assert_close(selected_mask.logits, full.logits[mask])
        assert shapes == [(2,2,32), (2,2,32), (4,32)]
        if moe:
            torch.testing.assert_close(selected.aux_loss, full.aux_loss)
            assert len(selected.router_logits) == len(full.router_logits)
            torch.testing.assert_close(tuple_output[1], selected.logits)
        else:
            torch.testing.assert_close(tuple_output[0], selected.logits)
        torch.testing.assert_close(model(ids, use_cache=False, logits_to_keep=2).logits, full.logits[:,-2:])
