"""Request-local Qwen KV and DeltaNet histories for each logical recurrent visit."""
from copy import copy

import torch

from transformers.cache_utils import DynamicCache
from .hf_compat import LEGACY, recurrent_state


class KAICache(DynamicCache):
    """Model-owned hybrid cache, including just enough token context for PLE."""

    def __init__(self, backbone, schedule=None):
        config = backbone.config
        if schedule is not None:
            config = copy(config)
            config.layer_types = [config.layer_types[index] for index in schedule]
            config.num_hidden_layers = len(config.layer_types)
        super().__init__(config=config)
        self.owner = backbone._cache_owner
        self.first_attention = config.layer_types.index('full_attention')
        self.ple_tail = None
        self._ple_record = False

    def get_seq_length(self, layer_idx=None):
        # Use the host-known KV tensor shape, not a DeltaNet scalar token counter.
        return super().get_seq_length(self.first_attention if layer_idx is None else layer_idx)

    def activate_past_recording(self, **kwargs):
        super().activate_past_recording(**kwargs)
        self._ple_record = True

    @staticmethod
    def _tail(values, end=None):
        return tuple(None if x is None else x[:, :end][:, -2:].clone() for x in values)

    def update_ple(self, symbols, valid, positions):
        values = (symbols, valid, positions)
        if self.ple_tail is not None:
            if (self.ple_tail[-1] is None) != (positions is None):
                raise ValueError('Cannot change PLE position layout while continuing a cached request')
            values = tuple(
                torch.cat((previous, current), dim=-1)
                if previous is not None and current is not None else current
                for previous, current in zip(self.ple_tail, values, strict=True)
            )
        self.ple_tail = values if self._ple_record else self._tail(values)
        return values

    def crop(self, tokens_to_remove):
        super().crop(tokens_to_remove)
        if self.ple_tail is not None:
            self.ple_tail = self._tail(self.ple_tail, tokens_to_remove or None)

    def reset(self):
        super().reset()
        self.ple_tail = None

    def reorder_cache(self, beam_idx):
        super().reorder_cache(beam_idx)
        if self.ple_tail is not None:
            self.ple_tail = tuple(None if x is None else x.index_select(0, beam_idx.to(x.device))
                                  for x in self.ple_tail)


class DualLoopCache(KAICache):
    def __init__(self, backbone):
        # Keep physical indices for first visits; each second visit uses its own slots.
        super().__init__(backbone, backbone.cache_schedule)


class CacheOffset:
    """Translate stock Qwen's physical index during one round; never mutate layers."""

    def __init__(self, cache, offset):
        self.cache = cache
        self.offset = offset

    if LEGACY:
        @property
        def layers(self):
            # Do not keep a self-reference: each completed decode request
            # should release its KV/recurrent cache without waiting for GC.
            return self

    def __getitem__(self, index):
        return self.cache.layers[self.offset + index]

    def has_previous_state(self, layer_idx, state_idx=0):
        return self.cache.has_previous_state(self.offset + layer_idx, state_idx=state_idx)

    def update(self, key, value, layer_idx, **kwargs):
        return self.cache.update(key, value, self.offset + layer_idx, **kwargs)

    def get_conv_state(self, layer_idx, **kwargs):
        return self.cache.get_conv_state(self.offset + layer_idx, **kwargs)

    def update_conv_state(self, state, layer_idx, **kwargs):
        return self.cache.update_conv_state(state, self.offset + layer_idx, **kwargs)

    def get_recurrent_state(self, layer_idx, **kwargs):
        return recurrent_state(self.cache, self.offset + layer_idx, **kwargs)

    def update_recurrent_state(self, state, layer_idx, **kwargs):
        return self.cache.update_recurrent_state(state, self.offset + layer_idx, **kwargs)

    def get_recurrent_states_to_keep(self, layer_idx):
        return self.cache.get_recurrent_states_to_keep(self.offset + layer_idx)

    def is_recording_past(self, layer_idx):
        return self.cache.is_recording_past(self.offset + layer_idx)

    def increase_count(self, layer_idx, state_idx):
        return self.cache.increase_count(self.offset + layer_idx, state_idx)
