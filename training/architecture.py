"""Local research variants of the Qwen3.5 language backbone. No external model code."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .architecture_config import RECURRENT, architecture_settings

ROUTER = 'kai_router'
BALANCE_WEIGHT = 0.01
_ROUTES = ContextVar('Kai MoE routes', default=None)


def loop_schedule(layer_count, layers, repeats):
    """Map each logical execution to its physical decoder layer."""
    start, stop = layers[0], layers[-1] + 1
    return (*range(start), *tuple(layers) * repeats, *range(stop, layer_count))


class LoopBackbone(nn.Module):
    """Reuse the existing decoder modules; loop uses no KV or DeltaNet state cache."""

    def __init__(self, dense, schedule):
        super().__init__()
        self.config = dense.config
        self.embed_tokens = dense.embed_tokens
        self.layers = dense.layers
        self.norm = dense.norm
        self.rotary_emb = dense.rotary_emb
        self.schedule = schedule

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                cache=None, inputs_embeds=None, use_cache=None, **kwargs):
        from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
        from transformers.modeling_outputs import BaseModelOutputWithPast

        if cache is not None or kwargs.pop('past_key_values', None) is not None or use_cache:
            raise ValueError('Loop prototype requires use_cache=False; cached decoding is not implemented')
        if kwargs.pop('output_attentions', False) or kwargs.pop('output_hidden_states', False):
            raise ValueError('Loop prototype currently returns logits, not per-pass attention/hidden dumps')
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError('Specify exactly one of input_ids or inputs_embeds')
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        # See transformers v5.27.1 Qwen3_5TextModel.forward (Apache-2.0):
        # text position is separate from temporal/height/width channels of rotary positions.
        if position_ids is None:
            position_ids = torch.arange(x.size(1), device=x.device).view(1, 1, -1).expand(4, x.size(0), -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(4, -1, -1)
        text_pos = None
        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_pos, position_ids = position_ids[0], position_ids[1:]
        if isinstance(attention_mask, dict):
            masks = attention_mask
        else:
            args = dict(config=self.config, inputs_embeds=x, attention_mask=attention_mask,
                        cache=None, position_ids=text_pos)
            masks = {'full_attention': create_causal_mask(**args),
                     'linear_attention': create_recurrent_attention_mask(**args)}
        rotary = self.rotary_emb(x, position_ids)
        x = self._run(x, rotary, masks, text_pos, kwargs)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x.to(self.norm.weight.device)))

    def _run(self, x, rotary, masks, text_pos, kwargs):
        # Copy masks and RoPE tensors once per device, not once per logical visit.
        context = {x.device: (rotary, masks, text_pos)}
        for slot in self.schedule:
            layer = self.layers[slot]
            target = layer.input_layernorm.weight.device
            if target not in context:
                context[target] = (tuple(t.to(target) for t in rotary),
                                   {k: v.to(target) if v is not None else None for k, v in masks.items()},
                                   text_pos.to(target) if text_pos is not None else None)
            pos, attention, ids = context[target]
            x = layer(x.to(target), position_embeddings=pos,
                      attention_mask=attention[self.config.layer_types[slot]],
                      position_ids=ids, cache=None, use_cache=False, **kwargs)
        return x


@torch.no_grad()
def damp_loop(base):
    """Initialize each residual substep at 1/R. The scaled weights themselves train.

    Applied only to a fresh full run, never to an inherited or resumed checkpoint.
    Scaling the final projection (including bias) needs no extra inference operator.
    """
    settings = base._kai_architecture
    if settings['architecture'] != 'loop' or getattr(base, '_kai_damped', False):
        raise ValueError('Damping needs a fresh shared Loop block')
    for index in settings['layers']:
        layer = base.model.layers[index]
        output = (layer.linear_attn.out_proj if layer.block_type == 'linear_attention'
                  else layer.self_attn.o_proj)
        for linear in (output, layer.mlp.down_proj):
            linear.weight.div_(settings['repeats'])
            if linear.bias is not None:
                linear.bias.div_(settings['repeats'])
    base._kai_damped = True


class SparseFFN(nn.Module):
    """Top-1 FFN experts, no token dropping. Each starts as an exact dense weight copy."""

    def __init__(self, dense, expert_count):
        super().__init__()
        weight = dense.gate_proj.weight
        width = weight.shape[-1]
        self.experts = nn.ModuleList([dense, *(deepcopy(dense) for _ in range(expert_count - 1))])
        self.kai_router = nn.Linear(width, expert_count, bias=False,
                                    device=weight.device, dtype=torch.float32)
        # Break ties without scaling the selected expert in the forward pass.
        nn.init.normal_(self.kai_router.weight, std=0.02 / math.sqrt(width))

    def forward(self, hidden_states):
        flat = hidden_states.flatten(0, -2)
        probs = self.kai_router(flat.float()).float().softmax(-1)
        choice = probs.argmax(-1)
        if (routes := _ROUTES.get()) is not None:
            routes.append((probs, choice))
        gate = probs.gather(-1, choice[:, None])
        # Explicit straight-through surrogate: forward weight is exactly one;
        # backward uses selected probability. Hard argmax itself has no gradient.
        weight = 1 + (gate - gate.detach()) if self.training else None
        out = torch.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            tokens = (choice == index).nonzero(as_tuple=True)[0]
            if tokens.numel():
                part = expert(flat.index_select(0, tokens))
                if weight is not None:
                    part = part * weight.index_select(0, tokens).to(part.dtype)
                out.index_copy_(0, tokens, part)
        return out.reshape_as(hidden_states)


def apply_architecture(base, architecture='dense', layers=None, repeats=None, experts=None):
    """Apply a research architecture to a freshly loaded stock Qwen3.5 causal LM."""
    settings = architecture_settings(architecture, layers, repeats, experts)
    if hasattr(base, '_kai_architecture'):
        raise ValueError('Architecture already applied; load a fresh stock base')
    if architecture == 'dense':
        return base
    decoder = base.model
    layers = settings['layers']
    if layers[-1] >= len(decoder.layers):
        raise ValueError(f'architecture layer {layers[-1]} outside {len(decoder.layers)} decoder layers')
    if architecture in RECURRENT:
        if architecture == 'loopres':
            from .loop_res import LoopResBackbone
            base.model = LoopResBackbone(decoder, layers, settings['repeats'])
        else:
            base.model = LoopBackbone(decoder, loop_schedule(len(decoder.layers), layers, settings['repeats']))
        base.config.use_cache = False
        if base.generation_config is not None:
            base.generation_config.use_cache = False
    else:
        for i in layers:
            decoder.layers[i].mlp = SparseFFN(decoder.layers[i].mlp, settings['experts'])
    base._kai_architecture = settings
    return base


def expert_lora_targets(base):
    """Full names prevent accidentally adapting non-expert dense MLPs."""
    return [name for name, child in base.named_modules() if isinstance(child, nn.Linear)
            and '.mlp.experts.' in name and name.rsplit('.', 1)[-1] in ('gate_proj', 'up_proj', 'down_proj')]


@contextmanager
def capture_routes():
    routes = []
    token = _ROUTES.set(routes)
    try:
        yield routes
    finally:
        _ROUTES.reset(token)


def routing_balance(routes, attention_mask):
    """Switch-style soft/hard balancing objective for real tokens, plus per-layer counts."""
    if not routes:
        raise RuntimeError('MoE did not emit routing statistics')
    mask = attention_mask.flatten().float().unsqueeze(-1)
    denominator = mask.sum().clamp(min=1)
    terms, counts = [], []
    for probs, choice in routes:
        n = probs.shape[-1]
        # Padding is dispatched by the minimal eager prototype, but not counted in the objective.
        count = (F.one_hot(choice, n) * mask).sum(0)
        terms.append(n * torch.dot(count / denominator, (probs * mask).sum(0) / denominator))
        counts.append(count.detach())
    return torch.stack(terms).mean(), torch.stack(counts)
