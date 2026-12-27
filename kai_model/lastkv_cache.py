"""Request-local LastKV history for unquantized PyTorch evaluation."""
import torch

from .loop_cache import KAICache


class LastKVCache(KAICache):
    """Retain past deep KV, one local chunk, the open chunk and live GDN state."""

    def __init__(self, backbone):
        super().__init__(backbone, getattr(backbone, 'cache_schedule', None))
        self.full = {i for i, layer in enumerate(backbone.layers) if layer.block_type == 'full_attention'}
        self.reset()

    def reset(self):
        self.length = 0
        self.batch = None
        self.previous = {}
        self.partial = {}
        self.history = {}
        self.ple_tail = None

    def get_seq_length(self, layer_idx=None):
        return self.length

    def get_mask_sizes(self, query_length, layer_idx=0):
        return self.length + query_length, 0

    @property
    def is_initialized(self):
        return bool(self.length)

    @property
    def is_croppable(self):
        return False

    def activate_past_recording(self, **kwargs):
        raise ValueError('LastKV does not support speculative cache rollback')

    def crop(self, tokens_to_remove):
        if tokens_to_remove:
            raise ValueError('LastKV does not support speculative cache rollback')

    def kv_tensors(self):
        """Include device replicas. The deepest local KV aliases the latest archive entry."""
        for blocks in self.history.values():
            for pair in blocks:
                yield from pair
        for table in (self.previous, self.partial):
            for (index, _), pair in table.items():
                if index in self.full:
                    yield from pair

    def reorder_cache(self, beam_idx):
        # Preserve aliasing even when beams are duplicated.
        copies = {}

        def select(values):
            for tensor in values:
                if id(tensor) not in copies:
                    copies[id(tensor)] = tensor.index_select(0, beam_idx.to(tensor.device))
                yield copies[id(tensor)]

        for table in (self.previous, self.partial):
            for key, pair in table.items():
                table[key] = tuple(select(pair))
        for device, blocks in self.history.items():
            self.history[device] = tuple(tuple(select(pair)) for pair in blocks)
        self.batch = beam_idx.numel()
        if self.ple_tail is not None:
            self.ple_tail = tuple(None if x is None else x.index_select(0, beam_idx.to(x.device))
                                  for x in self.ple_tail)

    def batch_select_indices(self, indices):
        self.reorder_cache(indices)

    def batch_repeat_interleave(self, repeats):
        if self.batch is not None:
            self.reorder_cache(torch.arange(self.batch).repeat_interleave(repeats))
