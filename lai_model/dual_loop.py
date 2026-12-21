"""Two local two-pass cycles on the pretrained Qwen3.5-2B hybrid decoder.

Physical layers are never cloned. Training runs both visits even with gates
initialized to zero; inference likewise uses a fixed schedule and independent
token histories. There is no attention over depth or additional token mixer.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .forward import CachelessBackbone, LayerVisits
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
    hidden_dump_error = 'Loop does not expose per-visit attention or hidden-state dumps'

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

    def decode_cache(self, cache, legacy, use_cache):
        if legacy is not None:
            if cache is not None:
                raise ValueError('Specify only one Loop cache')
            cache = legacy
        if cache is None and not use_cache:
            return None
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
            return DualLoopCache(self)
        if not isinstance(cache, DualLoopCache) or cache.owner is not self._cache_owner:
            raise ValueError('Loop requires a request-local cache from this model')
        return cache

    def run_decoder(self, x, state, kwargs, cache, ple_values):
        return self._run_range(x, 0, len(self.layers), state, kwargs, cache, ple_values=ple_values)

    def pipeline_stage(self, x, start, end, state):
        # A split can be before, between or after the cores, never within one.
        if any(core[0] < cut <= core[-1] for core in self.cores for cut in (start, end)):
            raise ValueError('Loop MP cannot split a recurrent core')
        return self._run_range(x, start, end, state, {}, None)

    def _run_range(self, x, start, end, state, kwargs, cache, *, ple_values=None):
        from .loop_cache import CacheOffset

        stock = LayerVisits(self, state, kwargs, ple_values)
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
