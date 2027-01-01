"""Optional identity-initialized writeback on Qwen3.5's two decoder residuals."""
import torch
from torch import nn
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDecoderLayer
from .hf_compat import mixer_cache_kw, take_cache


class ResidualGate(nn.Module):
    def __init__(self, reference):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros_like(reference, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros_like(reference, dtype=torch.float32))

    def forward(self, residual, normalized, update):
        # Score and write back in FP32; preserve the stock addition's result dtype.
        # Avoid rounding scale to BF16/FP16 before applying small learned updates.
        score = torch.addcmul(self.bias.float(), normalized.float(), self.gain.float())
        scale = 2 * score.sigmoid()
        return torch.addcmul(residual.float(), update.float(), scale).to(torch.result_type(residual, update))


class _GatedForward:
    # Match the pinned Transformers decoder's mixer/cache and MLP calls; only
    # the two residual writebacks change. Keep GradientCheckpointingLayer's
    # __call__ and all pretrained child modules/parameter names intact.
    def forward(self, hidden_states, position_embeddings, attention_mask=None, position_ids=None,
                cache=None, **kwargs):
        cache = take_cache(cache, kwargs, "past_key_values")
        normed = self.input_layernorm(hidden_states)
        if self.block_type == 'linear_attention':
            update = self.linear_attn(hidden_states=normed, attention_mask=attention_mask,
                                      **mixer_cache_kw(self.linear_attn, "linear", cache), **kwargs)
        else:
            update, _ = self.self_attn(hidden_states=normed, attention_mask=attention_mask, position_ids=position_ids,
                                       position_embeddings=position_embeddings,
                                       **mixer_cache_kw(self.self_attn, "attention", cache), **kwargs)
        hidden_states = self.kai_attn_residual(hidden_states, normed, update)
        normed = self.post_attention_layernorm(hidden_states)
        update = self.mlp(normed)
        if isinstance(update, tuple):
            update = update[0]
        return self.kai_mlp_residual(hidden_states, normed, update)


class GatedQwen3_5DecoderLayer(_GatedForward, Qwen3_5DecoderLayer):
    pass


class GatedQwen3_5MoeDecoderLayer(_GatedForward, Qwen3_5MoeDecoderLayer):
    pass


def enable(decoder):
    layers = decoder.layers
    from .architecture_config import hybrid_depth

    hybrid_depth(decoder)
    classes = {Qwen3_5DecoderLayer: GatedQwen3_5DecoderLayer,
               Qwen3_5MoeDecoderLayer: GatedQwen3_5MoeDecoderLayer}
    if any(type(layer) not in classes for layer in layers):
        raise ValueError('--gated-residual requires stock Qwen3.5 decoder layers')
    for layer in layers:
        layer.__class__ = classes[type(layer)]
        layer.kai_attn_residual = ResidualGate(layer.input_layernorm.weight).train(layer.training)
        layer.kai_mlp_residual = ResidualGate(layer.post_attention_layernorm.weight).train(layer.training)


def parameter_names(params):
    suffixes = ('kai_attn_residual.gain', 'kai_attn_residual.bias',
                'kai_mlp_residual.gain', 'kai_mlp_residual.bias')
    return {name for name in params if name.startswith('model.layers.') and name.split('.', 3)[-1] in suffixes}
