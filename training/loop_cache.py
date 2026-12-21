"""Request-local Qwen KV and DeltaNet histories for each logical recurrent visit."""
from copy import copy

from transformers.cache_utils import DynamicCache


class DualLoopCache(DynamicCache):
    def __init__(self, backbone):
        # Do not change the model's physical config or layer indices. Only the
        # cache sees independent slots; execution and slot order can differ.
        config = copy(backbone.config)
        schedule = getattr(backbone, 'cache_schedule', backbone.schedule)
        config.layer_types = [config.layer_types[index] for index in schedule]
        config.num_hidden_layers = len(config.layer_types)
        super().__init__(config=config)
        self.owner = backbone._cache_owner
        self.first_attention = config.layer_types.index('full_attention')

    def get_seq_length(self, layer_idx=None):
        # Use a KV length from tensor shape when no layer is requested. This
        # avoids asking the first DeltaNet layer for its scalar token counter.
        return super().get_seq_length(self.first_attention if layer_idx is None else layer_idx)


class CacheOffset:
    """Translate stock Qwen's physical index during one round; never mutate layers."""

    def __init__(self, cache, offset):
        self.cache = cache
        self.offset = offset

    def update(self, key, value, layer_idx, **kwargs):
        return self.cache.update(key, value, self.offset + layer_idx, **kwargs)

    def get_conv_state(self, layer_idx, **kwargs):
        return self.cache.get_conv_state(self.offset + layer_idx, **kwargs)

    def update_conv_state(self, state, layer_idx, **kwargs):
        return self.cache.update_conv_state(state, self.offset + layer_idx, **kwargs)

    def get_recurrent_state(self, layer_idx, **kwargs):
        return self.cache.get_recurrent_state(self.offset + layer_idx, **kwargs)

    def update_recurrent_state(self, state, layer_idx, **kwargs):
        return self.cache.update_recurrent_state(state, self.offset + layer_idx, **kwargs)

    def get_recurrent_states_to_keep(self, layer_idx):
        return self.cache.get_recurrent_states_to_keep(self.offset + layer_idx)

    def is_recording_past(self, layer_idx):
        return self.cache.is_recording_past(self.offset + layer_idx)

    def increase_count(self, layer_idx, state_idx):
        return self.cache.increase_count(self.offset + layer_idx, state_idx)
