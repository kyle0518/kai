"""Local research variants of the Qwen3.5 language backbone. No external model code."""
import torch
from torch import nn

from .architecture_config import architecture_settings


class CachelessBackbone(nn.Module):
    """Run stock layers across placement boundaries without decode caches."""

    def __init__(self, dense):
        super().__init__()
        self.config = dense.config
        self.embed_tokens = dense.embed_tokens
        self.layers = dense.layers
        self.norm = dense.norm
        self.rotary_emb = dense.rotary_emb

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                cache=None, inputs_embeds=None, use_cache=None, **kwargs):
        from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
        from transformers.modeling_outputs import BaseModelOutputWithPast

        if cache is not None or kwargs.pop('past_key_values', None) is not None or use_cache:
            raise ValueError('Cacheless backbone requires use_cache=False; cached decoding is not implemented')
        if kwargs.pop('output_attentions', False) or kwargs.pop('output_hidden_states', False):
            raise ValueError('Cacheless backbone currently returns logits, not per-pass attention/hidden dumps')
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
        values = self._ple_values(input_ids, attention_mask, text_pos)
        x = self._run(x, rotary, masks, text_pos, kwargs, values)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x.to(self.norm.weight.device)))

    def _ple_values(self, input_ids, attention_mask, text_pos):
        memory = getattr(self, 'lai_ple', None)
        return memory(input_ids, attention_mask, text_pos) if memory is not None else None

    def _ple_after(self, hidden, layer, values):
        if values is not None and str(layer) in self.lai_ple.readers:
            hidden = self.lai_ple.readers[str(layer)](hidden, values.to(hidden.device))
        return hidden

    def _run(self, x, rotary, masks, text_pos, kwargs, ple_values=None):
        # Copy masks and RoPE tensors once per device, not once per logical visit.
        context = {x.device: (rotary, masks, text_pos)}
        for slot in range(len(self.layers)):
            layer = self.layers[slot]
            target = getattr(self, '_lai_fsdp_device', layer.input_layernorm.weight.device)
            if target not in context:
                context[target] = (tuple(t.to(target) for t in rotary),
                                   {k: v.to(target) if v is not None else None for k, v in masks.items()},
                                   text_pos.to(target) if text_pos is not None else None)
            pos, attention, ids = context[target]
            x = layer(x.to(target), position_embeddings=pos,
                      attention_mask=attention[self.config.layer_types[slot]],
                      position_ids=ids, cache=None, use_cache=False, **kwargs)
            x = self._ple_after(x, slot, ple_values)
        return x


def apply_architecture(base, architecture='dense', layers=None, repeats=None, experts=None, *, gated_residual=False):
    """Apply a research architecture to a freshly loaded stock Qwen3.5 causal LM."""
    settings = architecture_settings(architecture, layers, repeats, experts, gated_residual=gated_residual)
    if hasattr(base, '_lai_architecture'):
        raise ValueError('Architecture already applied; load a fresh stock base')
    architecture = settings['architecture']
    decoder = base.model
    if gated_residual:
        from .gated_residual import enable

        enable(decoder)
    if architecture == 'dense':
        if gated_residual:
            base._lai_architecture = settings
        return base
    layers = settings['layers']
    if layers[-1] >= len(decoder.layers):
        raise ValueError(f'architecture layer {layers[-1]} outside {len(decoder.layers)} decoder layers')
    from .dual_loop import DualLoopBackbone

    base.model = DualLoopBackbone(decoder)
    base.config.use_cache = False
    if base.generation_config is not None:
        base.generation_config.use_cache = False
    base._lai_architecture = settings
    return base
