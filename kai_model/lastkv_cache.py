"""Request-local LastKV history for unquantized PyTorch evaluation."""
from copy import copy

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
        self.rows = None
        self.row_mask = None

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

    def _select_row(self, index):
        # Copy a logical request row, retaining aliases between the newest donor
        # and its archive entry. No views retain a whole pre-split batch.
        row = copy(self)
        row.rows = row.row_mask = None
        row.batch = 1 if self.length else None
        copies = {}

        def select(tensor):
            if tensor is None:
                return None
            if id(tensor) not in copies:
                copies[id(tensor)] = tensor[index:index + 1].clone()
            return copies[id(tensor)]

        row.previous = {key: tuple(map(select, pair)) for key, pair in self.previous.items()}
        row.partial = {key: tuple(map(select, pair)) for key, pair in self.partial.items()}
        row.history = {device: tuple(tuple(map(select, pair)) for pair in blocks)
                       for device, blocks in self.history.items()}
        row.ple_tail = None if self.ple_tail is None else tuple(map(select, self.ple_tail))
        return row

    def separate_rows(self, batch, device):
        """Promote a cache with an unpadded prefix to independent logical sequences."""
        if self.rows is None:
            self.rows = [self._select_row(i) for i in range(batch)]
            self.row_mask = torch.ones((batch, self.length), dtype=torch.bool, device=device)
            self.batch = batch
            self.previous, self.partial, self.history, self.ple_tail = {}, {}, {}, None
        return self.rows

    def kv_tensors(self):
        """Include device replicas. The deepest local KV aliases the latest archive entry."""
        if self.rows is not None:
            for row in self.rows:
                yield from row.kv_tensors()
            return
        for blocks in self.history.values():
            for pair in blocks:
                yield from pair
        for table in (self.previous, self.partial):
            for (index, _), pair in table.items():
                if index in self.full:
                    yield from pair

    def reorder_cache(self, beam_idx):
        # Each promoted row has a distinct length and history. Duplicated beams
        # get isolated state, never shared mutable dictionaries or kernel buffers.
        if self.rows is not None:
            ordered = beam_idx.tolist()
            self.rows = [self.rows[i]._select_row(0) for i in ordered]
            self.row_mask = self.row_mask.index_select(0, beam_idx.to(self.row_mask.device))
            self.batch = beam_idx.numel()
            return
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
