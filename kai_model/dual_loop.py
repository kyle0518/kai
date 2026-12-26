"""Two local two-pass cycles on the pretrained Qwen3.5 hybrid decoder.

Physical layers are never cloned. Training runs both visits even with gates
initialized to zero; inference likewise uses the serialized schedule and
independent token histories. Optional Block AttnRes reads only at first-visit group
boundaries, after any preceding core merge.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .forward import CachelessBackbone, LayerVisits
from .architecture_config import cores_from_layers, hybrid_depth, loop_cores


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
    hidden_dump_error = 'Loop does not expose per-visit attention or hidden-state dumps'

    def __init__(self, dense, *, layers=None):
        super().__init__(dense)
        depth = hybrid_depth(self)
        # Serialized layers are authoritative on resume/evaluation. Fresh
        # callers may omit them and receive the current centered default.
        self.cores = (cores_from_layers(layers, depth) if layers is not None
                      else loop_cores(depth))
        self.schedule = (*range(self.cores[0][0]), *self.cores[0], *self.cores[0],
                         *self.cores[1], *self.cores[1], *range(self.cores[-1][-1] + 1, depth))
        # Cache uses a different order than execution. Existing physical indices
        # are preserved for first visits. Extra visits follow the physical layers.
        self.cache_schedule = (*range(depth), *self.cores[0], *self.cores[1])
        w = self.embed_tokens.weight
        self.loop_gates = nn.ModuleList(PassGate(self.config.hidden_size, self.config.rms_norm_eps,
                                                device=w.device, dtype=w.dtype) for _ in self.cores).train(self.training)

    def decode_cache(self, cache, legacy, use_cache):
        from .loop_cache import DualLoopCache

        return self._request_cache(cache, legacy, use_cache, DualLoopCache)

    def run_decoder(self, x, state, kwargs, cache, ple_values):
        return self._run_range(x, 0, len(self.layers), state, kwargs, cache, ple_values=ple_values)

    def pipeline_stage(self, x, start, end, state):
        if hasattr(self, 'kai_block_attnres'):
            raise ValueError('Block AttnRes needs the depth history on both stages; use serial MP')
        if hasattr(self, 'kai_esc'):
            raise ValueError('ESC needs the original embedding on both stages; use serial MP')
        # A split can be before, between or after the cores, never within one.
        if any(core[0] < cut <= core[-1] for core in self.cores for cut in (start, end)):
            raise ValueError('Loop MP cannot split a recurrent core')
        return self._run_range(x, start, end, state, {}, None)

    def _run_range(self, x, start, end, state, kwargs, cache, *, ple_values=None):
        from .loop_cache import CacheOffset

        stock = LayerVisits(self, state, kwargs, ple_values, x)
        memory = getattr(self, 'kai_ple', None)
        readers = memory.readers if memory is not None else {}
        version = memory.settings.get('version') if memory is not None else None
        cursor = start
        preceding = 0
        for group, core in enumerate(self.cores):
            lo, hi = core[0], core[-1] + 1
            if not start <= lo < end:
                preceding += len(core)
                continue
            x = stock(x, cursor, lo, cache)
            if version == 2:
                # v2 readers write after their physical layer on the first
                # visit, including readers in the interior of a wide core.
                read_first = ple_values is not None
            else:
                # Preserve the legacy v1/core-start behavior for old indexes.
                read_first = ple_values is not None and str(lo) in readers
            first = stock(x, lo, hi, cache, read_ple=read_first)
            # Second-visit slots follow all preceding cores, not an assumed
            # equal core width. For A=4/B=8, B starts at D+4, not D+8.
            offset = len(self.layers) + preceding - lo
            second = stock(first, lo, hi, CacheOffset(cache, offset) if cache is not None else None,
                           read_ple=False, first_visit=False)
            x = self.loop_gates[group](first, second)
            if version == 1:
                # v1 readers are post-merge. A legacy four-layer core keeps
                # the exact old single hi-1 injection (including its historical
                # treatment of any unusual interior index). Only a deliberately
                # widened core needs the generalized physical-order handling.
                indices = (hi - 1,) if len(core) == 4 else range(lo, hi)
                for index in indices:
                    x = self._ple_after(x, index, ple_values)
            elif version != 2:
                x = self._ple_after(x, hi - 1, ple_values)
            cursor = hi
            preceding += len(core)
        return stock(x, cursor, end, cache)
