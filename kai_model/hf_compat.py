"""Narrow interface bridge for the supported Transformers 5.20.2 runtime.

The installed Qwen decoder/kernel implementations still own native attention,
convolution, and recurrence. The legacy profile spells cache inputs/results
differently, exposes recurrent cache tensors directly, and lacks a per-row
language-head gather. Leave the primary runtime on its native interface.
"""
from importlib.metadata import version

LEGACY = version('transformers') == '5.20.2'
CACHE_NAME = 'past_key_values' if LEGACY else 'cache'


def cache_kw(cache):
    return {CACHE_NAME: cache}


def output_cache(output):
    return getattr(output, CACHE_NAME)


def take_cache(cache, kwargs, legacy_name):
    """Normalize the old stock decoder's explicit cache keyword."""
    if legacy_name in kwargs:
        other = kwargs.pop(legacy_name)
        if cache is not None and other is not None and cache is not other:
            raise ValueError('Specify only one generation cache')
        return other if cache is None else cache
    return cache


def mixer_cache_kw(module, kind, cache, *, unwrapped=False):
    # S0 and installed KAI mixer wrappers use our canonical cache argument.
    # Direct calls of either legacy native class require its stock argument.
    if (not LEGACY or (kind == 'linear' and hasattr(module, 'kai_s0'))
            or (not unwrapped and getattr(module, '_kai_varlen_attached', False))):
        return {'cache': cache}
    return {'cache_params' if kind == 'linear' else 'past_key_values': cache}


def recurrent_state(cache, layer_idx, state_idx=0):
    if cache is None:
        return None
    if not LEGACY or hasattr(cache, 'get_recurrent_state'):
        return cache.get_recurrent_state(layer_idx, state_idx=state_idx)
    if not cache.has_previous_state(layer_idx, state_idx=state_idx):
        return None
    return cache.layers[layer_idx].recurrent_states[state_idx]


def causal_conv_prefill(ops, module, qkv, cache, **kwargs):
    """S0's fresh prefill using the installed causal convolution kernel."""
    if not LEGACY:
        return ops.causal_conv1d_forward(module.conv1d, qkv, cache, module.layer_idx,
                                         activation=module.activation, **kwargs)
    length = qkv.size(-1)
    if cache is not None:
        qkv = cache.update_conv_state(qkv, module.layer_idx,
                                     conv_kernel_size=module.conv1d.kernel_size[0])
    out = ops.causal_conv1d_fn(qkv, module.conv1d.weight.squeeze(1),
                               module.conv1d.bias, activation=module.activation, **kwargs)
    return out[..., -length:] if cache is not None else out


def enable_checkpointing(model):
    if LEGACY:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    else:
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={'use_reentrant': False})



def slice_logits(value, positions):
    """Use the primary version's exact batch/position gather semantics on both profiles."""
    if not LEGACY:
        from transformers.modeling_utils import slice_logits_to_keep
        return slice_logits_to_keep(value, positions)
    import torch
    if isinstance(positions, torch.Tensor) and positions.ndim == 2:
        if positions.dtype == torch.bool:
            return value[positions]
        return torch.take_along_dim(value, positions[..., None], dim=1)
    if isinstance(positions, int):
        positions = slice(-positions, None)
    return value[:, positions, :]


def attach_batched_logits(model):
    """Bridge only 5.20.2's missing per-row selection at the language head."""
    if not LEGACY or hasattr(model, '_kai_legacy_logits_forward'):
        return
    from types import MethodType

    # Keep the actual native forward and decoder. Integer/1-D positions and
    # normal generation go through stock; only the missing BxK gather differs.
    model._kai_legacy_logits_forward = model.forward
    model.forward = MethodType(_legacy_batched_logits_forward, model)


def _legacy_batched_logits_forward(self, input_ids=None, attention_mask=None,
                                   position_ids=None, past_key_values=None,
                                   inputs_embeds=None, labels=None, use_cache=None,
                                   *tail, logits_to_keep=0, output_router_logits=None,
                                   return_dict=None, **kwargs):
    from transformers.modeling_outputs import CausalLMOutputWithPast, MoeCausalLMOutputWithPast

    moe = self.config.model_type == 'qwen3_5_moe_text'
    # Preserve the native Dense vs. MoE positional slots as well as keyword calls.
    if tail:
        if moe and len(tail) <= 2:
            output_router_logits = tail[0]
            if len(tail) == 2:
                logits_to_keep = tail[1]
        elif not moe and len(tail) == 1:
            logits_to_keep = tail[0]
        else:
            raise TypeError('Too many positional arguments to Qwen language head')
    decoder_kwargs = dict(input_ids=input_ids, attention_mask=attention_mask,
                          position_ids=position_ids, past_key_values=past_key_values,
                          inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
    if moe:
        decoder_kwargs['output_router_logits'] = output_router_logits
    if getattr(logits_to_keep, 'ndim', 0) != 2:
        return self._kai_legacy_logits_forward(labels=labels,
                                               logits_to_keep=logits_to_keep,
                                               return_dict=return_dict, **decoder_kwargs)
    if moe:
        output_router_logits = (self.config.output_router_logits if output_router_logits is None
                                else output_router_logits)
        decoder_kwargs['output_router_logits'] = output_router_logits
    if not self.config.return_dict:
        decoder_kwargs['return_dict'] = True
    outputs = self.model(**decoder_kwargs)
    logits = self.lm_head(slice_logits(outputs.last_hidden_state, logits_to_keep))
    loss = None if labels is None else self.loss_function(logits=logits, labels=labels,
                                                          vocab_size=self.vocab_size, **kwargs)
    result = dict(loss=loss, logits=logits, past_key_values=outputs.past_key_values,
                  hidden_states=outputs.hidden_states, attentions=outputs.attentions)
    if not moe:
        output = CausalLMOutputWithPast(**result)
        return output if (self.config.return_dict if return_dict is None else return_dict) else output.to_tuple()
    aux_loss = None
    if output_router_logits:
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import load_balancing_loss_func
        aux_loss = load_balancing_loss_func(outputs.router_logits, self.num_experts,
                                            self.num_experts_per_tok, attention_mask)
        if loss is not None:
            result['loss'] = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)
    output = MoeCausalLMOutputWithPast(aux_loss=aux_loss, router_logits=outputs.router_logits, **result)
    return output if (self.config.return_dict if return_dict is None else return_dict) else output.to_tuple()
