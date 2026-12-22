"""Two local two-pass cycles on the pretrained Qwen3.5-2B hybrid decoder.

Physical layers are never cloned. Training runs both visits even with gates
initialized to zero; inference likewise uses a fixed schedule and independent
token histories. There is no attention over depth or additional token mixer.
"""
import torch
from torch import nn
from torch.nn import functional as F

from . import inference_ops
from .forward import CachelessBackbone, LayerVisits
from .architecture_config import DUAL_LOOP_CORES


class PassGate(nn.Module):
    def __init__(self, hidden, eps, *, device, dtype):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(hidden, device=device, dtype=dtype))
        self.gain = nn.Parameter(torch.zeros_like(self.bias))
        self.eps = eps

    def forward(self, first, second):
        if not self.training:
            fused = inference_ops.loop_gate(first, second, self.gain, self.bias, self.eps)
            if fused is not None:
                return fused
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
        w = self.embed_tokens.weight
        self.loop_gates = nn.ModuleList(PassGate(self.config.hidden_size, self.config.rms_norm_eps,
                                                device=w.device, dtype=w.dtype) for _ in self.cores).train(self.training)

    def decode_cache(self, cache, legacy, use_cache):
        from .loop_cache import DualLoopCache

        return self._request_cache(cache, legacy, use_cache, DualLoopCache)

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
            # New readers inject at the start of a group, on the first visit only.
            read_first = ple_values is not None and str(lo) in self.kai_ple.readers
            first = stock(x, lo, hi, cache, read_ple=read_first)
            offset = 24 + group * len(core) - lo
            second = stock(first, lo, hi, CacheOffset(cache, offset) if cache is not None else None,
                           read_ple=False)
            # v1 readers are at the end of a group and still see only the merged output.
            x = self._ple_after(self.loop_gates[group](first, second), hi - 1, ple_values)
            cursor = hi
        return stock(x, cursor, end, cache)
