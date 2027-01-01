"""Transformer forward: embedding → decoder visits → norm → Qwen language head.

Stock Dense uses Transformers' native decoder (including its native cache).
KAI's Dense with PLE, ESC or Block AttnRes, split Dense, and Loop use the execution entry below:
  1. Embed tokens and prepare positions, RoPE, and attention masks.
  2. Look up N-gram features once when PLE is attached.
  3. Block AttnRes reads prior groups at physical group boundaries.
     ESC adds normalized input embeddings before each first layer visit.
     PLE writes once after selected layers on the first visit for new
     indices. Loop visits its two cores twice, then
     merges each core; legacy PLE readers continue to write after the merge.
     The optional Gated Residual is inside each physical decoder layer.
  4. Normalize the final hidden states; Qwen's tied head produces logits.
     An explicit MTP training batch also uses those states in mtp.training_forward.

Start here for the execution flow; architecture.compose_model installs the
optional parts, and training/ owns data loading, losses, placement and updates.
"""
import torch
from torch import nn

from .architecture_config import LOOP_GROUP_SIZE
from .hf_compat import cache_kw


class CachelessBackbone(nn.Module):
    """Run custom visits; single-device PLE, ESC and Block AttnRes support Dense caching."""

    def __init__(self, dense):
        super().__init__()
        self.config = dense.config
        self.training = dense.training
        self.embed_tokens = dense.embed_tokens
        self.layers = dense.layers
        self.norm = dense.norm
        self.rotary_emb = dense.rotary_emb
        self._cache_owner = object()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                cache=None, inputs_embeds=None, use_cache=None, **kwargs):
        from transformers.modeling_outputs import BaseModelOutputWithPast, MoeModelOutputWithPast

        legacy = kwargs.pop('past_key_values', None)
        if kwargs.pop('output_attentions', False) or kwargs.pop('output_hidden_states', False):
            raise ValueError(self.hidden_dump_error)
        if hasattr(self, 'kai_lastkv_chunk_size'):
            from .lastkv import run_chunks

            if cache is not None or legacy is not None or use_cache:
                from .lastkv_cache import LastKVCache

                cache = self._request_cache(cache, legacy, use_cache, LastKVCache)
            hidden = run_chunks(self, input_ids, inputs_embeds, attention_mask, position_ids, kwargs, cache)
        else:
            cache = self.decode_cache(cache, legacy, use_cache)
            hidden, rotary, masks, positions = self.prepare_decoder(
                input_ids, attention_mask, position_ids, inputs_embeds, cache)
            values = self._ple_values(input_ids, None if isinstance(attention_mask, dict) else attention_mask,
                                      positions, cache)
            hidden = self.run_decoder(hidden, (rotary, masks, positions), kwargs, cache, values)
        hidden = self.norm(hidden.to(self.norm.weight.device))
        output = MoeModelOutputWithPast if self.config.model_type == 'qwen3_5_moe_text' else BaseModelOutputWithPast
        return output(last_hidden_state=hidden, **cache_kw(cache))

    hidden_dump_error = 'Cacheless backbone currently returns logits, not per-pass attention/hidden dumps'

    def decode_cache(self, cache, legacy, use_cache):
        if cache is not None or legacy is not None or use_cache:
            if not any(hasattr(self, name) for name in ('kai_ple', 'kai_esc', 'kai_block_attnres')):
                raise ValueError('Layer-split backbone requires use_cache=False')
            from .loop_cache import KAICache

            return self._request_cache(cache, legacy, use_cache, KAICache)
        return None

    def _request_cache(self, cache, legacy, use_cache, cache_type):
        from transformers.cache_utils import DynamicCache

        if legacy is not None:
            if cache is not None:
                raise ValueError('Specify only one generation cache')
            cache = legacy
        if cache is None and not use_cache:
            return None
        if self.training or torch.is_grad_enabled() or use_cache is False:
            raise ValueError('Cached KAI decoding requires eval mode, use_cache=True, and gradients disabled')
        if cache is None or (type(cache) is DynamicCache and not cache.offloading
                             and not getattr(cache, '_is_user_defined', False)
                             and not any(getattr(layer, 'is_initialized', False)
                                         or any(getattr(layer, 'has_previous_state', {}).values())
                                         for layer in cache.layers)):
            return cache_type(self)
        if not isinstance(cache, cache_type) or cache.owner is not self._cache_owner:
            raise ValueError('KAI requires a request-local cache from this model')
        return cache

    def prepare_decoder(self, input_ids=None, attention_mask=None, position_ids=None,
                        inputs_embeds=None, cache=None):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError('Specify exactly one of input_ids or inputs_embeds')
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        # Qwen3.5 uses one text position and three RoPE position channels.
        if position_ids is None:
            start = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(start, start + hidden.size(1), device=hidden.device)
            position_ids = position_ids.view(1, 1, -1).expand(4, hidden.size(0), -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(4, -1, -1)
        positions = None
        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            positions, position_ids = position_ids[0], position_ids[1:]
        masks = self.decoder_masks(hidden, attention_mask, positions, cache)
        return hidden, self.rotary_emb(hidden, position_ids), masks, positions

    def decoder_masks(self, hidden, attention_mask, positions, cache=None):
        from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

        if isinstance(attention_mask, dict):
            return attention_mask
        args = dict(config=self.config, inputs_embeds=hidden, attention_mask=attention_mask,
                    position_ids=positions, **cache_kw(cache))
        return {'full_attention': create_causal_mask(**args),
                'linear_attention': create_recurrent_attention_mask(**args)}

    def run_decoder(self, hidden, state, kwargs, cache, ple_values):
        visit = LayerVisits(self, state, kwargs, ple_values, hidden)
        return visit(hidden, 0, len(self.layers), cache)

    def _ple_values(self, input_ids, attention_mask, positions, cache=None):
        memory = getattr(self, 'kai_ple', None)
        return memory(input_ids, attention_mask, positions, cache=cache) if memory is not None else None

    def _ple_after(self, hidden, layer, values):
        if values is not None and str(layer) in self.kai_ple.readers:
            hidden = self.kai_ple.readers[str(layer)](hidden, values.to(hidden.device))
        return hidden


def enable_esc(decoder):
    """One scalar per physical layer, owned by the backbone for FSDP and serial MP."""
    if hasattr(decoder, 'kai_esc'):
        raise ValueError('ESC has already been attached')
    if not isinstance(decoder, CachelessBackbone):
        decoder = CachelessBackbone(decoder)
    decoder.kai_esc = nn.Parameter(torch.zeros(len(decoder.layers), device=decoder.embed_tokens.weight.device,
                                               dtype=torch.float32))
    return decoder


class LayerVisits:
    """Run stock or Gated Residual layers; transfer decoder context once per device."""

    def __init__(self, backbone, state, kwargs, ple_values, embedding):
        self.backbone = backbone
        self.state = state
        self.kwargs = dict(kwargs)
        self.chunk = self.kwargs.pop('_kai_chunk', None)
        self.ple_values = ple_values
        self.contexts = {}
        self.history = None
        if hasattr(backbone, 'kai_block_attnres'):
            from .block_attnres import BlockHistory

            self.history = BlockHistory(backbone.kai_block_attnres, embedding)
        # Request-local, differentiable, and shared across both Loop cores. Cached
        # decoding only normalizes the new tokens. Keep the embedding table tied.
        self.esc = ()
        if hasattr(backbone, 'kai_esc'):
            normalized = nn.functional.rms_norm(embedding.float(), (embedding.size(-1),),
                                                eps=backbone.config.rms_norm_eps)
            self.esc = (normalized, backbone.kai_esc.float())

    def __call__(self, hidden, start, end, cache, *, read_ple=True, first_visit=True):
        rotary, masks, positions = self.state
        backbone = self.backbone
        for index in range(start, end):
            layer = backbone.layers[index]
            target = getattr(backbone, '_kai_fsdp_device', layer.input_layernorm.weight.device)
            if target not in self.contexts:
                self.contexts[target] = (
                    tuple(t.to(target) for t in rotary),
                    {kind: mask.to(target) if mask is not None else None for kind, mask in masks.items()},
                    positions.to(target) if positions is not None else None,
                    tuple(t.to(target) for t in self.esc),
                )
            pos, attention, ids, esc = self.contexts[target]
            hidden = hidden.to(target)
            if self.history is not None and first_visit and index and index % LOOP_GROUP_SIZE == 0:
                hidden = self.history.boundary(hidden, index)
            if esc and first_visit:
                embedding, alpha = esc
                hidden = torch.addcmul(hidden.float(), embedding, alpha[index]).to(hidden.dtype)
            kwargs = self.kwargs
            if not first_visit and index in getattr(backbone, 'loop_lora_layers', ()):
                kwargs = dict(kwargs, kai_loop_second=True)
            mask = attention[backbone.config.layer_types[index]]
            if self.chunk is not None:
                hidden = self.chunk.visit(layer, index, first_visit, hidden, pos, mask, ids, kwargs)
            else:
                hidden = layer(hidden, position_embeddings=pos, attention_mask=mask,
                               position_ids=ids, use_cache=cache is not None, **cache_kw(cache), **kwargs)
            if read_ple:
                hidden = backbone._ple_after(hidden, index, self.ple_values)
        return hidden
