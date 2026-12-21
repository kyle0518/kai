"""Two local two-pass cycles on the pretrained Qwen3.5-2B hybrid decoder.

Physical layers are never cloned. Training runs both visits even with gates
initialized to zero; inference likewise uses a fixed schedule and independent
token histories. There is no attention over depth or additional token mixer.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .architecture import CachelessBackbone
from .architecture_config import DUAL_LOOP_CORES


class PassGate(nn.Module):
    def __init__(self, hidden, eps, *, device, dtype):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(hidden, device=device, dtype=dtype))
        self.gain = nn.Parameter(torch.zeros_like(self.bias))
        self.eps = eps

    def forward(self, first, second):
        # FP32 subtraction and normalization, even under training autocast.
        # At initialization only the gates learn directly from the second pass;
        # both visits still use the same model parameters.
        base = first.float()
        delta = second.float() - base
        gate = (self.bias.float() + self.gain.float()
                * F.rms_norm(delta, (delta.shape[-1],), eps=self.eps)).tanh()
        return torch.addcmul(base, gate, delta).to(first.dtype)


class DualLoopBackbone(CachelessBackbone):
    cores = DUAL_LOOP_CORES

    def __init__(self, dense):
        super().__init__(dense)
        if (len(self.layers) != 24
                or list(self.config.layer_types) != (['linear_attention'] * 3 + ['full_attention']) * 6):
            raise ValueError('Loop requires a 24-layer Qwen3.5-2B hybrid layout')
        self.schedule = (*range(8), *self.cores[0], *self.cores[0],
                         *self.cores[1], *self.cores[1], *range(16, 24))
        # Cache uses a different order than execution. Existing physical indices
        # are preserved for first visits; A2 is 24..27 and B2 is 28..31.
        self.cache_schedule = (*range(24), *self.cores[0], *self.cores[1])
        self._cache_owner = object()
        w = self.embed_tokens.weight
        self.loop_gates = nn.ModuleList(PassGate(self.config.hidden_size, self.config.rms_norm_eps,
                                                device=w.device, dtype=w.dtype) for _ in self.cores)

    def prepare_decoder(self, input_ids=None, attention_mask=None, position_ids=None,
                        inputs_embeds=None, cache=None):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError('Specify exactly one of input_ids or inputs_embeds')
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if position_ids is None:
            start = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(start, start + x.size(1), device=x.device)
            position_ids = position_ids.view(1, 1, -1).expand(4, x.size(0), -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(4, -1, -1)
        text_pos = None
        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_pos, position_ids = position_ids[0], position_ids[1:]
        masks = self.decoder_masks(x, attention_mask, text_pos, cache)
        return x, self.rotary_emb(x, position_ids), masks, text_pos

    def decoder_masks(self, x, attention_mask, text_pos, cache=None):
        from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

        if isinstance(attention_mask, dict):
            return attention_mask
        args = dict(config=self.config, inputs_embeds=x, attention_mask=attention_mask,
                    cache=cache, position_ids=text_pos)
        return {'full_attention': create_causal_mask(**args),
                'linear_attention': create_recurrent_attention_mask(**args)}

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, use_cache=None, **kwargs):
        from transformers.modeling_outputs import BaseModelOutputWithPast

        legacy = kwargs.pop('past_key_values', None)
        if legacy is not None:
            if cache is not None:
                raise ValueError('Specify only one Loop cache')
            cache = legacy
        if kwargs.pop('output_attentions', False) or kwargs.pop('output_hidden_states', False):
            raise ValueError('Loop does not expose per-visit attention or hidden-state dumps')
        if cache is not None or use_cache:
            if hasattr(self, 'lai_ple'):
                raise ValueError('Loop with PLE requires use_cache=False')
            from transformers.cache_utils import DynamicCache
            from .loop_cache import DualLoopCache

            if self.training or torch.is_grad_enabled() or use_cache is False:
                raise ValueError('Loop cached decoding requires eval mode and gradients disabled')
            if cache is None or (type(cache) is DynamicCache and not cache.offloading
                                 and not getattr(cache, '_is_user_defined', False)
                                 and not any(getattr(layer, 'is_initialized', False)
                                             or any(getattr(layer, 'has_previous_state', {}).values())
                                             for layer in cache.layers)):
                cache = DualLoopCache(self)
            elif not isinstance(cache, DualLoopCache) or cache.owner is not self._cache_owner:
                raise ValueError('Loop requires a request-local cache from this model')
        x, rotary, masks, positions = self.prepare_decoder(
            input_ids, attention_mask, position_ids, inputs_embeds, cache)
        values = self._ple_values(input_ids, attention_mask, positions)
        x = self._run_range(x, 0, len(self.layers), (rotary, masks, positions), kwargs, cache,
                            ple_values=values)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x.to(self.norm.weight.device)), cache=cache)

    def pipeline_stage(self, x, start, end, state):
        # A split can be before, between or after the cores, never within one.
        if any(core[0] < cut <= core[-1] for core in self.cores for cut in (start, end)):
            raise ValueError('Loop MP cannot split a recurrent core')
        return self._run_range(x, start, end, state, {}, None)

    def _run_range(self, x, start, end, state, kwargs, cache, *, ple_values=None):
        from .loop_cache import CacheOffset

        rotary, masks, positions = state
        contexts = {}
        kinds = self.config.layer_types

        def stock(value, lo, hi, view, *, read_ple=True):
            for index in range(lo, hi):
                layer = self.layers[index]
                target = getattr(self, '_lai_fsdp_device', layer.input_layernorm.weight.device)
                if target not in contexts:
                    contexts[target] = (
                        tuple(t.to(target) for t in rotary),
                        {kind: mask.to(target) if mask is not None else None for kind, mask in masks.items()},
                        positions.to(target) if positions is not None else None,
                    )
                pos, attention, ids = contexts[target]
                value = layer(value.to(target), position_embeddings=pos, attention_mask=attention[kinds[index]],
                              position_ids=ids, cache=view, use_cache=view is not None, **kwargs)
                if read_ple:
                    value = self._ple_after(value, index, ple_values)
            return value

        cursor = start
        for group, core in enumerate(self.cores):
            lo, hi = core[0], core[-1] + 1
            if not start <= lo < end:
                continue
            x = stock(x, cursor, lo, cache)
            first = stock(x, lo, hi, cache, read_ple=False)
            offset = 24 + group * len(core) - lo
            second = stock(first, lo, hi, CacheOffset(cache, offset) if cache is not None else None,
                           read_ple=False)
            x = self._ple_after(self.loop_gates[group](first, second), hi - 1, ple_values)
            cursor = hi
        return stock(x, cursor, end, cache)
