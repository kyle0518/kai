"""Second-visit low-rank updates and independent RMSNorms for the two Loop cores."""
from contextvars import ContextVar
from copy import deepcopy

from torch import nn
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDecoderLayer, Qwen3_5MoeRMSNorm

from .architecture_config import (DEFAULT_LOOP_LORA_RANK, LOOP_LORA_VERSION, stored_lora_version,
                                  validate_loop_lora_rank)
from .gated_residual import GatedQwen3_5DecoderLayer, GatedQwen3_5MoeDecoderLayer


# Pass the visit flag into the checkpointed layer, so backward recomputation
# enters the same context. Each projection belongs to just one physical layer.
_active_layer = ContextVar('kai_loop_layer', default=None)


NORM_PATHS = ('input_layernorm', 'post_attention_layernorm')


class _VisitNorm:
    def forward(self, x):
        # Exactly one stock Qwen RMSNorm kernel per call, including its 1 + weight convention.
        if _active_layer.get() is self.kai_layer_key:
            return self.kai_second_norm(x)
        return super().forward(x)


class LoopRMSNorm(_VisitNorm, Qwen3_5RMSNorm):
    pass


class LoopMoeRMSNorm(_VisitNorm, Qwen3_5MoeRMSNorm):
    pass


_NORMS = {Qwen3_5RMSNorm: LoopRMSNorm, Qwen3_5MoeRMSNorm: LoopMoeRMSNorm}


def norm_sources(settings):
    """Map each new second-visit weight to its original trunk weight."""
    if not settings.get('loop_lora') or stored_lora_version(settings) < 3:
        return {}
    return {f'model.layers.{i}.{name}.kai_second_norm.weight': f'model.layers.{i}.{name}.weight'
            for i in settings['layers'] for name in NORM_PATHS}


class LoopProjection(nn.Linear):
    def forward(self, x):
        output = super().forward(x)
        if _active_layer.get() is self.kai_layer_key:
            output = output + self.kai_lora_b(self.kai_lora_a(x))
        return output


class _Visit:
    def forward(self, *args, kai_loop_second=False, **kwargs):
        if not kai_loop_second:
            return super().forward(*args, **kwargs)
        token = _active_layer.set(self.kai_layer_key)
        try:
            return super().forward(*args, **kwargs)
        finally:
            _active_layer.reset(token)


class LoopLayer(_Visit, Qwen3_5DecoderLayer):
    pass


class GatedLoopLayer(_Visit, GatedQwen3_5DecoderLayer):
    pass


class LoopMoeLayer(_Visit, Qwen3_5MoeDecoderLayer):
    pass


class GatedLoopMoeLayer(_Visit, GatedQwen3_5MoeDecoderLayer):
    pass


_CLASSES = {Qwen3_5DecoderLayer: LoopLayer, GatedQwen3_5DecoderLayer: GatedLoopLayer,
            Qwen3_5MoeDecoderLayer: LoopMoeLayer, GatedQwen3_5MoeDecoderLayer: GatedLoopMoeLayer}


def projection_paths(index, version, moe):
    # hybrid_depth has verified complete DeltaNet/DeltaNet/DeltaNet/Attention groups.
    full = index % 4 == 3
    if version == 1:
        return ('self_attn.o_proj',) if full else ()
    if version not in (2, LOOP_LORA_VERSION):
        raise ValueError('Unknown Loop LoRA version')
    mixer = (('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj') if full
             else ('linear_attn.in_proj_qkv', 'linear_attn.out_proj'))
    mlp = 'mlp.shared_expert' if moe else 'mlp'
    return mixer + tuple(f'{mlp}.{name}_proj' for name in ('gate', 'up', 'down'))


def enable(decoder, rank=DEFAULT_LOOP_LORA_RANK, version=LOOP_LORA_VERSION):
    validate_loop_lora_rank(rank)
    moe = decoder.config.model_type == 'qwen3_5_moe_text'
    targets = {}
    for core in decoder.cores:
        for i in core:
            paths = projection_paths(i, version, moe)
            if not paths:
                continue
            layer = decoder.layers[i]
            if type(layer) not in _CLASSES:
                raise ValueError('Loop LoRA requires Qwen3.5 decoder layers')
            if version >= 3 and any(type(getattr(layer, name)) not in _NORMS for name in NORM_PATHS):
                raise ValueError(f'Expected stock Qwen3.5 RMSNorms in layer {i}')
            projections = [layer.get_submodule(path) for path in paths]
            for proj in projections:
                if type(proj) is not nn.Linear or rank > min(proj.in_features, proj.out_features):
                    raise ValueError(f'Invalid Loop LoRA projection or rank in layer {i}')
            targets[i] = projections

    for i, projections in targets.items():
        layer = decoder.layers[i]
        layer.__class__ = _CLASSES[type(layer)]
        layer.kai_layer_key = object()
        if version >= 3:
            for name in NORM_PATHS:
                norm = getattr(layer, name)
                # Clone before changing class so the second path is a plain, untied stock module.
                norm.kai_second_norm = deepcopy(norm)
                norm.__class__ = _NORMS[type(norm)]
                norm.kai_layer_key = layer.kai_layer_key
        for proj in projections:
            # Keep the original parameter objects and state-dict paths intact.
            proj.__class__ = LoopProjection
            proj.kai_layer_key = layer.kai_layer_key
            options = dict(device=proj.weight.device, dtype=proj.weight.dtype, bias=False)
            proj.kai_lora_a = nn.Linear(proj.in_features, rank, **options).train(proj.training)
            proj.kai_lora_b = nn.Linear(rank, proj.out_features, **options).train(proj.training)
            nn.init.zeros_(proj.kai_lora_b.weight)
    decoder.loop_lora_layers = tuple(targets)
    decoder.loop_lora_rank = rank


def parameter_names(settings, *, moe=False):
    if not settings.get('loop_lora'):
        return set()
    version = stored_lora_version(settings)
    return {f'model.layers.{i}.{path}.kai_lora_{factor}.weight'
            for i in settings['layers'] for path in projection_paths(i, version, moe) for factor in ('a', 'b')}
