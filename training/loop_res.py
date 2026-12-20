"""LoopRes for the Qwen3.5 text decoder (the 2B configuration in Zhao et al., Table 7).

Reference: https://arxiv.org/abs/2611.31094, equations and Appendix A.6.
This is a cache-free PyTorch implementation for Lai's full-weight training and
evaluation. It preserves the physical decoder layers. Only the recurrent core
changes its residual reads; the prelude and coda use the stock decoder.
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

    def _stock(self, x, first, end, context, kwargs):
        for slot in range(first, end):
            layer = self.layers[slot]
            target = getattr(self, '_lai_fsdp_device', layer.input_layernorm.weight.device)
            rotary, masks, positions = context(target)
            x = layer(x.to(target), position_embeddings=rotary,
                      attention_mask=masks[self.config.layer_types[slot]],
                      position_ids=positions, cache=None, use_cache=False, **kwargs)
        return x

    def _block(self, step, block, sources, rotary, masks, positions, kwargs,
               queries, content_norm, update_key):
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
                attention = layer.linear_attn(hidden_states=h, attention_mask=mask, cache=None, **kwargs)
            else:
                attention, _ = layer.self_attn(hidden_states=h, attention_mask=mask, position_ids=positions,
                                               position_embeddings=rotary, cache=None, **kwargs)
            total = attention if total is None else total + attention
            q_loop, q_content = queries[step, i, 1]
            h = residual_read((*sources, (total, update_key)), q_loop, q_content, content_norm[i, 1], self.eps)
            total = total + layer.mlp(layer.post_attention_layernorm(h))
        return total

    def _run(self, x, rotary, masks, positions, kwargs):
        placements = {x.device: (rotary, masks, positions)}

        def context(device):
            if device not in placements:
                placements[device] = (
                    tuple(t.to(device) for t in rotary),
                    {key: t.to(device) if t is not None else None for key, t in masks.items()},
                    positions.to(device) if positions is not None else None,
                )
            return placements[device]

        x = self._stock(x, 0, self.core[0], context, kwargs)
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
            for block in range(2):
                sources = prefix + previous + current
                args = (step, block, sources, core_rotary, core_masks, core_positions, kwargs,
                        queries, content_norm, update_keys[step, block])
                result = (checkpoint(self._block, *args, use_reentrant=False)
                          if self.training and self.checkpoint_blocks and torch.is_grad_enabled()
                          else self._block(*args))
                current += ((result, block_keys[step, block]),)
            if step + 1 < self.steps:
                previous = current
        q_loop, q_content = self.readout_queries.to(device)
        x = residual_read(prefix + previous + current, q_loop, q_content,
                          self.readout_norm.to(device), self.eps)
        return self._stock(x, self.core[-1] + 1, len(self.layers), context, kwargs)
