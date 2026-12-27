"""Qwen3.5 token mixers with sequence-to-head all-to-all and its inverse."""
from types import MethodType, SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn import functional as F


class _Exchange(torch.autograd.Function):
    """Transpose (source rank, destination rank) with equally sized packets.

    This permutation is its own transpose, so backward exchanges the output
    gradients once. DDP or FSDP2 separately averages parameter gradients.
    """

    @staticmethod
    def forward(ctx, packets):
        packets = packets.contiguous()
        output = torch.empty_like(packets)
        dist.all_to_all_single(output, packets)
        return output

    @staticmethod
    def backward(ctx, gradient):
        return _Exchange.apply(gradient)


def _heads(world, *fields):
    """[B, local T, all channels] -> [B, all T, local channels] per field.

    Pack all projections of one mixer together for a single collective. The
    leading packet axis names the destination before exchange, the source
    after exchange. Merging it with the time axis restores causal order.
    """
    batch, width = fields[0].shape[:2]
    packets = torch.cat([x.unflatten(-1, (world, -1)).movedim(2, 0) for x in fields], dim=-1)
    return _Exchange.apply(packets).transpose(0, 1).reshape(batch, world * width, -1)


def _sequence(world, output):
    """[B, all T, local heads, D] -> [B, local T, all heads * D]."""
    packets = output.unflatten(1, (world, -1)).transpose(0, 1)
    return _Exchange.apply(packets).movedim(0, 2).flatten(2)


def _causal(module, q, k, v):
    """Use the effective local GQA ratio, including when KV heads span ranks."""
    backend = module.config._attn_implementation
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    if backend == 'sdpa':
        return F.scaled_dot_product_attention(
            q, k, v, scale=module.scaling, is_causal=True,
            enable_gqa=q.size(1) != k.size(1)).transpose(1, 2)
    if backend == 'eager':
        from transformers.models.qwen3_5 import modeling_qwen3_5 as ops

        # Only eager needs a materialized mask. The ordinary module's GQA
        # ratio may have changed after distributing a KV head to several ranks.
        view = SimpleNamespace(num_key_value_groups=q.size(1) // k.size(1), training=module.training)
        length = q.size(2)
        mask = q.new_full((length, length), torch.finfo(q.dtype).min).triu_(1)
        return ops.eager_attention_forward(view, q, k, v, mask, scaling=module.scaling)[0]
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    interface = ALL_ATTENTION_FUNCTIONS.get_interface(backend, None)
    if interface is None:
        raise ValueError(f'Context parallelism cannot use attention backend {backend!r}')
    return interface(module, q, k, v, None, dropout=0., scaling=module.scaling, is_causal=True)[0]


def _attention(module, hidden_states, position_embeddings, **kwargs):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as ops

    layout = module._kai_cp_layout
    world, copies = layout['world_size'], layout['kv_copies']
    dim = module.head_dim
    q, gate = module.q_proj(hidden_states).unflatten(-1, (-1, 2 * dim)).chunk(2, dim=-1)
    q = module.q_norm(q)
    k = module.k_norm(module.k_proj(hidden_states).unflatten(-1, (-1, dim)))
    v = module.v_proj(hidden_states).unflatten(-1, (-1, dim))
    q, k = ops.apply_rotary_pos_emb(q, k, *position_embeddings, unsqueeze_dim=2)
    # RoPE may promote to FP32 when AMP keeps embeddings in FP32. Communicate
    # the same dtype used by the attention kernel, keeping the gate local.
    q, k = q.to(v.dtype), k.to(v.dtype)
    if copies > 1:
        k, v = (x.repeat_interleave(copies, dim=2) for x in (k, v))
    packet = _heads(world, q.flatten(2), k.flatten(2), v.flatten(2))
    query, kv = layout['query_heads_per_rank'], layout['kv_heads_per_rank']
    q, k, v = packet.unflatten(-1, (-1, dim)).split((query, kv, kv), dim=2)
    output = _sequence(world, _causal(module, q, k, v))
    return module.o_proj(output * gate.flatten(2).sigmoid()), None


def _conv_channels(weight, rank, world, sizes):
    """Select matching Q, K and V channel blocks from a replicated parameter."""
    return torch.cat([part.chunk(world, dim=0)[rank] for part in weight.split(sizes, dim=0)])


def _linear(module, hidden_states, **kwargs):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as ops

    rank, world = module._kai_cp_rank, module._kai_cp_layout['world_size']
    batch, width = hidden_states.shape[:2]
    length = width * world
    sizes = (module.key_dim, module.key_dim, module.value_dim)
    qkv = module.in_proj_qkv(hidden_states).split(sizes, dim=-1)
    packet = _heads(world, *qkv, module.in_proj_b(hidden_states), module.in_proj_a(hidden_states))
    del qkv

    # Convolve *after* the exchange. Every local head now has both its full
    # convolution history and uninterrupted recurrent state across all ranks.
    heads = module.num_v_heads // world
    channels = tuple(size // world for size in sizes)
    mixed, b, a = packet.split((sum(channels), heads, heads), dim=-1)
    conv = module.conv1d
    weight = _conv_channels(conv.weight.squeeze(1), rank, world, sizes)
    bias = _conv_channels(conv.bias, rank, world, sizes) if conv.bias is not None else None
    # causal-conv1d requires an aligned stride in its channels-last path.
    x = mixed.transpose(1, 2)
    if x.stride(0) % 8 or x.stride(2) % 8 or x.size(1) % 8:
        x = x.contiguous()
    mixed = ops.causal_conv1d_fn(x, weight, bias, activation=module.activation).transpose(1, 2)
    q, k, v = mixed.split(channels, dim=-1)
    q = q.reshape(batch, length, -1, module.head_k_dim)
    k = k.reshape(batch, length, -1, module.head_k_dim)
    v = v.reshape(batch, length, -1, module.head_v_dim)
    block = slice(rank * heads, (rank + 1) * heads)
    g = -module.A_log[block].float().exp() * F.softplus(a.float() + module.dt_bias[block])
    initial = None
    if hasattr(module, 'kai_s0'):
        initial = module.kai_s0[block].float().expand(batch, -1, -1, -1).contiguous()
    out, _ = ops.torch_chunk_gated_delta_rule(
        q, k, v, g=g, beta=b.sigmoid(), initial_state=initial, output_final_state=False,
        use_qk_l2norm_in_kernel=True)
    out = _sequence(world, out)
    z = module.in_proj_z(hidden_states)
    out = module.norm(out.reshape(-1, module.head_v_dim), z.reshape(-1, module.head_v_dim))
    return module.out_proj(out.reshape(batch, width, -1))


def _forward(module, *args, kai_context_parallel=False, **kwargs):
    if not kai_context_parallel:
        return module._kai_cp_original_forward(*args, **kwargs)
    if (kwargs.get('attention_mask') is not None or kwargs.get('cache') is not None or kwargs.get('use_cache')
            or any(kwargs.get(k) is not None for k in ('cu_seqlens', 'cu_seq_lens_q', 'kai_cu_seqlens', 'seq_idx'))):
        raise ValueError('Context parallelism requires unpacked, cache-free causal rows')
    return module._kai_cp_mixer(module, *args, **kwargs)


def attach(layers, rank, layout):
    """Preserve ordinary evaluation and existing packed wrappers on each mixer."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as ops

    targets = []
    for layer in layers:
        if layer.block_type == 'full_attention' and isinstance(layer.self_attn, ops.Qwen3_5Attention):
            targets.append((layer.self_attn, _attention))
        elif layer.block_type == 'linear_attention' and isinstance(layer.linear_attn, ops.Qwen3_5GatedDeltaNet):
            targets.append((layer.linear_attn, _linear))
        else:
            raise ValueError('Context parallelism expects Qwen3.5 full attention or Gated DeltaNet')
    for module, mixer in targets:
        # Selective mixer checkpointing owns forward when it was installed
        # first. Wrap its replayable body so both passes enter the exchanges.
        slot = '_kai_plain_forward' if hasattr(module, '_kai_plain_forward') else 'forward'
        module._kai_cp_original_forward = getattr(module, slot)
        module._kai_cp_mixer = mixer
        module._kai_cp_layout = layout
        module._kai_cp_rank = rank
        setattr(module, slot, MethodType(_forward, module))
