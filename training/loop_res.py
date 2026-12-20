"""LoopRes for the Qwen3.5 text decoder (the 2B configuration in Zhao et al., Table 7).

Reference: https://arxiv.org/abs/2611.31094, equations and Appendix A.6.
PyTorch implementation for Lai's full-weight training and cached inference.
It preserves the physical layers and uses separate token history per logical
visit. Only the recurrent core changes its residual reads.
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .architecture import CachelessBackbone, loop_schedule


def residual_read(pairs, loop_query, content_query, norm, eps):
    """Attention over depth sources, independently at each token (not over tokens)."""
    values = torch.stack(tuple(x for x, _ in pairs))
    depth_keys = torch.stack(tuple(k for _, k in pairs)).float()
    x = values.float()
    normalized = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    content_score = (normalized * (norm.float() * content_query.float())).sum(dim=-1)
    depth_score = (depth_keys * loop_query.float()).sum(dim=-1)
    scores = content_score + depth_score[:, None, None]
    return (scores.softmax(dim=0).unsqueeze(-1) * x).sum(dim=0).to(values.dtype)


class LoopResBackbone(CachelessBackbone):
    """Fixed 6/12/6 split; the two six-layer core blocks run three times, W=1."""

    def __init__(self, dense, core, steps):
        super().__init__(dense)
        self.schedule = loop_schedule(len(dense.layers), core, steps)
        if (len(self.layers) != 24 or tuple(core) != tuple(range(6, 18)) or steps != 3
                or list(self.config.layer_types) != (['linear_attention'] * 3 + ['full_attention']) * 6):
            raise ValueError('LoopRes requires the 24-layer Qwen3.5-2B hybrid layout')
        self.core = tuple(core)
        self.steps = steps
        self.size = len(core) // 2
        self.eps = self.config.rms_norm_eps
        self.checkpoint_blocks = False
        self._cache_owner = object()  # Reject a cache made by a different model instance.
        options = dict(device=dense.embed_tokens.weight.device, dtype=dense.embed_tokens.weight.dtype)
        h = self.config.hidden_size
        # Attention and MLP each have distinct loop/content queries at each logical visit.
        # Zero queries are initially uniform; random source keys break the symmetry.
        self.queries = nn.Parameter(torch.zeros(steps, len(core), 2, 2, h, **options))
        self.content_norm = nn.Parameter(torch.ones(len(core), 2, h, **options))
        self.prefix_key = nn.Parameter(torch.randn(h, **options))
        self.block_keys = nn.Parameter(torch.randn(steps, 2, h, **options))
        self.update_keys = nn.Parameter(torch.randn(steps, 2, h, **options))
        self.readout_queries = nn.Parameter(torch.zeros(2, h, **options))
        self.readout_norm = nn.Parameter(torch.ones(h, **options))

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                cache=None, inputs_embeds=None, use_cache=None, **kwargs):
        legacy = kwargs.pop('past_key_values', None)
        if legacy is not None:
            if cache is not None:
                raise ValueError('Specify only one LoopRes cache')
            cache = legacy
        if cache is None and not use_cache:
            return super().forward(input_ids, attention_mask, position_ids, cache, inputs_embeds, use_cache, **kwargs)
        if self.training or torch.is_grad_enabled() or use_cache is False:
            raise ValueError('LoopRes cache requires eval mode with gradients disabled and use_cache enabled')
        if kwargs.pop('output_attentions', False) or kwargs.pop('output_hidden_states', False):
            raise ValueError('LoopRes currently returns logits, not per-pass attention/hidden dumps')
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError('Specify exactly one of input_ids or inputs_embeds')
        from transformers.cache_utils import DynamicCache
        from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
        from transformers.modeling_outputs import BaseModelOutputWithPast
        from .loop_cache import LoopResCache

        # Transformers.generate constructs an empty 24-layer DynamicCache before
        # its first forward. Replace this placeholder; never reuse its states.
        if cache is None or (type(cache) is DynamicCache and not cache.offloading
                             and not getattr(cache, '_is_user_defined', False)
                             and not any(getattr(layer, 'is_initialized', False)
                                         or any(getattr(layer, 'has_previous_state', {}).values())
                                         for layer in cache.layers)):
            cache = LoopResCache(self)
        elif not isinstance(cache, LoopResCache) or cache.owner is not self._cache_owner:
            raise ValueError('LoopRes needs its own dynamic cache from a previous forward of this model')

        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if position_ids is None:
            start = cache.get_seq_length()
            position_ids = torch.arange(start, start + x.size(1), device=x.device)
            position_ids = position_ids.view(1, 1, -1).expand(4, x.size(0), -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(4, -1, -1)
        text_pos = None
        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_pos, position_ids = position_ids[0], position_ids[1:]
        if isinstance(attention_mask, dict):
            masks = attention_mask
        else:
            args = dict(config=self.config, inputs_embeds=x, attention_mask=attention_mask,
                        cache=cache, position_ids=text_pos)
            masks = {'full_attention': create_causal_mask(**args),
                     'linear_attention': create_recurrent_attention_mask(**args)}
        x = self._run(x, self.rotary_emb(x, position_ids), masks, text_pos, kwargs, cache)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x.to(self.norm.weight.device)), cache=cache)

    def _stock(self, x, first, end, context, kwargs, cache=None):
        for slot in range(first, end):
            layer = self.layers[slot]
            target = getattr(self, '_lai_fsdp_device', layer.input_layernorm.weight.device)
            rotary, masks, positions = context(target)
            x = layer(x.to(target), position_embeddings=rotary,
                      attention_mask=masks[self.config.layer_types[slot]],
                      position_ids=positions, cache=cache, use_cache=cache is not None, **kwargs)
        return x

    def _block(self, step, block, sources, rotary, masks, positions, kwargs,
               queries, content_norm, update_key, cache=None):
        total = None
        start = block * self.size
        for i in range(start, start + self.size):
            slot = self.core[i]
            layer = self.layers[slot]
            mask = masks[self.config.layer_types[slot]]
            active = sources if total is None else (*sources, (total, update_key))
            q_loop, q_content = queries[step, i, 0]
            h = residual_read(active, q_loop, q_content, content_norm[i, 0], self.eps)
            h = layer.input_layernorm(h)
            if layer.block_type == 'linear_attention':
                attention = layer.linear_attn(hidden_states=h, attention_mask=mask, cache=cache, **kwargs)
            else:
                attention, _ = layer.self_attn(hidden_states=h, attention_mask=mask, position_ids=positions,
                                               position_embeddings=rotary, cache=cache, **kwargs)
            total = attention if total is None else total + attention
            q_loop, q_content = queries[step, i, 1]
            h = residual_read((*sources, (total, update_key)), q_loop, q_content, content_norm[i, 1], self.eps)
            total = total + layer.mlp(layer.post_attention_layernorm(h))
        return total

    def _run(self, x, rotary, masks, positions, kwargs, cache=None):
        placements = {x.device: (rotary, masks, positions)}

        def context(device):
            if device not in placements:
                placements[device] = (
                    tuple(t.to(device) for t in rotary),
                    {key: t.to(device) if t is not None else None for key, t in masks.items()},
                    positions.to(device) if positions is not None else None,
                )
            return placements[device]

        if cache is not None:
            from .loop_cache import CacheOffset
        x = self._stock(x, 0, self.core[0], context, kwargs, cache)
        device = getattr(self, '_lai_fsdp_device', self.layers[self.core[0]].input_layernorm.weight.device)
        # The placement planner keeps all twelve core layers together. Keep the
        # input/output tie and optimizer ownership on GPU 0; these small copies
        # are differentiable, and only one copy per forward is needed.
        queries, content_norm, block_keys, update_keys = (
            param.to(device) for param in (self.queries, self.content_norm, self.block_keys, self.update_keys)
        )
        core_rotary, core_masks, core_positions = context(device)
        prefix = ((x.to(device), self.prefix_key.to(device)),)
        previous = ()
        for step in range(self.steps):
            current = ()
            history = CacheOffset(cache, step * len(self.core)) if cache is not None and step else cache
            for block in range(2):
                sources = prefix + previous + current
                args = (step, block, sources, core_rotary, core_masks, core_positions, kwargs,
                        queries, content_norm, update_keys[step, block], history)
                result = (checkpoint(self._block, *args, use_reentrant=False)
                          if self.training and self.checkpoint_blocks and torch.is_grad_enabled()
                          else self._block(*args))
                current += ((result, block_keys[step, block]),)
            if step + 1 < self.steps:
                previous = current
        q_loop, q_content = self.readout_queries.to(device)
        x = residual_read(prefix + previous + current, q_loop, q_content,
                          self.readout_norm.to(device), self.eps)
        tail_cache = CacheOffset(cache, (self.steps - 1) * len(self.core)) if cache is not None else None
        return self._stock(x, self.core[-1] + 1, len(self.layers), context, kwargs, tail_cache)
