"""Learnable initial Gated DeltaNet states for joint KAI training."""
import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5 as dense
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as moe
from .hf_compat import LEGACY, causal_conv_prefill, recurrent_state, take_cache


class _LearnedStart:
    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        # CacheOffset translates the logical Loop visit. Never replace a live
        # history, including during speculative verification and rollback.
        cache = take_cache(cache, kwargs, "cache_params")
        if recurrent_state(cache, self.layer_idx) is not None:
            key = 'cache_params' if LEGACY else 'cache'
            return super().forward(hidden_states, attention_mask=attention_mask, **{key: cache}, **kwargs)

        # A fresh prefill needs a differentiable initial_state even with no
        # generation cache. Keep the pinned Qwen convolutions and GDN dispatch.
        ops = self._ops
        x = ops.apply_mask_to_padding_states(hidden_states, attention_mask)
        batch, length, _ = x.shape
        qkv = self.in_proj_qkv(x).transpose(1, 2)
        z = self.in_proj_z(x).reshape(batch, length, -1, self.head_v_dim)
        b, a = self.in_proj_b(x), self.in_proj_a(x)
        qkv = causal_conv_prefill(ops, self, qkv, cache, **kwargs).transpose(1, 2)
        q, k, v = qkv.split((self.key_dim, self.key_dim, self.value_dim), dim=-1)
        q = q.reshape(batch, length, -1, self.head_k_dim)
        k = k.reshape(batch, length, -1, self.head_k_dim)
        v = v.reshape(batch, length, -1, self.head_v_dim)
        if LEGACY and self.num_v_heads > self.num_k_heads:
            group = self.num_v_heads // self.num_k_heads
            q, k = q.repeat_interleave(group, dim=2), k.repeat_interleave(group, dim=2)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if attention_mask is not None:
            # A zero input still decays a nonzero S0. Padding must neither
            # forget nor write before the first real token in each batch row.
            padding = ~attention_mask.bool().unsqueeze(-1)
            g = g.masked_fill(padding, 0)
            beta = beta.masked_fill(padding, 0)

        cu = kwargs.pop('cu_seq_lens_q', None)
        count = batch if cu is None else cu.numel() - 1
        initial = self.kai_s0.float().expand(count, -1, -1, -1).contiguous()
        out, final = ops.torch_chunk_gated_delta_rule(
            q, k, v, g=g, beta=beta, initial_state=initial, output_final_state=cache is not None,
            use_qk_l2norm_in_kernel=True, cu_seqlens=cu, **kwargs)
        if cache is not None:
            cache.update_recurrent_state(final, self.layer_idx)
        out = self.norm(out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(out.reshape(batch, length, -1))


class S0DeltaNet(_LearnedStart, dense.Qwen3_5GatedDeltaNet):
    _ops = dense


class S0MoeDeltaNet(_LearnedStart, moe.Qwen3_5MoeGatedDeltaNet):
    _ops = moe


_CLASSES = {dense.Qwen3_5GatedDeltaNet: S0DeltaNet, moe.Qwen3_5MoeGatedDeltaNet: S0MoeDeltaNet}


def parameter_names(decoder):
    return {f'model.layers.{i}.linear_attn.kai_s0' for i, layer in enumerate(decoder.layers)
            if layer.block_type == 'linear_attention'}


def enable(decoder):
    targets = [layer.linear_attn for layer in decoder.layers if layer.block_type == 'linear_attention']
    if not targets or any(type(module) not in _CLASSES for module in targets):
        raise ValueError('S0 requires stock Qwen3.5 Gated DeltaNet layers')
    for module in targets:
        module.__class__ = _CLASSES[type(module)]
        module.kai_s0 = nn.Parameter(module.A_log.new_zeros(
            module.num_v_heads, module.head_k_dim, module.head_v_dim))
