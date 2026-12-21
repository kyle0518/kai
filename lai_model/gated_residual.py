"""Optional identity-initialized writeback on Qwen3.5's two decoder residuals."""
import torch
from torch import nn
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer
from transformers.utils.deprecation import deprecate_kwarg

from . import inference_ops


class ResidualGate(nn.Module):
    def __init__(self, reference):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros_like(reference, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros_like(reference, dtype=torch.float32))

    def forward(self, residual, normalized, update):
        if not self.training:
            fused = inference_ops.residual_gate(residual, normalized, update, self.gain, self.bias)
            if fused is not None:
                return fused
        # Score and write back in FP32; preserve the stock addition's result dtype.
        # Avoid rounding scale to BF16/FP16 before applying small learned updates.
        score = torch.addcmul(self.bias.float(), normalized.float(), self.gain.float())
        scale = 2 * score.sigmoid()
        return torch.addcmul(residual.float(), update.float(), scale).to(torch.result_type(residual, update))


class GatedQwen3_5DecoderLayer(Qwen3_5DecoderLayer):
    # Match the pinned Transformers decoder's mixer/cache and MLP calls; only
    # the two residual writebacks change. Keep GradientCheckpointingLayer's
    # __call__ and all pretrained child modules/parameter names intact.
    @deprecate_kwarg('past_key_values', '5.40.0', new_name='cache')
    def forward(self, hidden_states, position_embeddings, attention_mask=None, position_ids=None,
                cache=None, **kwargs):
        normed = self.input_layernorm(hidden_states)
        if self.block_type == 'linear_attention':
            update = self.linear_attn(hidden_states=normed, cache=cache, attention_mask=attention_mask, **kwargs)
        else:
            update, _ = self.self_attn(hidden_states=normed, attention_mask=attention_mask, position_ids=position_ids,
                                       cache=cache, position_embeddings=position_embeddings, **kwargs)
        hidden_states = self.lai_attn_residual(hidden_states, normed, update)
        normed = self.post_attention_layernorm(hidden_states)
        return self.lai_mlp_residual(hidden_states, normed, self.mlp(normed))


def enable(decoder):
    layers = decoder.layers
    if len(layers) != 24 or any(type(layer) is not Qwen3_5DecoderLayer for layer in layers):
        raise ValueError('--gated-residual requires 24 stock Qwen3.5 decoder layers')
    for layer in layers:
        layer.__class__ = GatedQwen3_5DecoderLayer
        layer.lai_attn_residual = ResidualGate(layer.input_layernorm.weight).train(layer.training)
        layer.lai_mlp_residual = ResidualGate(layer.post_attention_layernorm.weight).train(layer.training)


def parameter_names(params):
    suffixes = ('lai_attn_residual.gain', 'lai_attn_residual.bias',
                'lai_mlp_residual.gain', 'lai_mlp_residual.bias')
    return {name for name in params if name.startswith('model.layers.') and name.split('.', 3)[-1] in suffixes}
