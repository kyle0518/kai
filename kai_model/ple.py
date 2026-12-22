"""KAI exact token tuple embeddings with a separate gated read-out at each PLE site."""
import torch
from torch import nn
from torch.nn import functional as F

from . import ple_config as settings


class ReadOut(nn.Module):
    def __init__(self, hidden, *, device, dtype):
        super().__init__()
        width = 2 * settings.WIDTH
        self.gate = nn.Linear(hidden, width, bias=False, device=device, dtype=dtype)
        self.writeback = nn.Linear(width, hidden, bias=False, device=device, dtype=dtype)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.writeback.weight)

    def forward(self, hidden, values):
        gate = 2 * torch.sigmoid(self.gate(hidden))
        return hidden + self.writeback(values.to(dtype=gate.dtype) * gate).to(hidden.dtype)


class Memory(nn.Module):
    def __init__(self, hidden, index, *, device=None, dtype=None):
        super().__init__()
        self.index = index
        self.settings = settings.metadata(index)
        rows, width = self.settings['rows_per_order'], self.settings['width_per_order']
        self.bigram = nn.Embedding(rows, width, device=device, dtype=dtype)
        self.trigram = nn.Embedding(rows, width, device=device, dtype=dtype)
        nn.init.normal_(self.bigram.weight, std=.02)
        nn.init.normal_(self.trigram.weight, std=.02)
        for name in ('excluded', 'bigram', 'trigram'):
            keys = torch.as_tensor(index[name], device=device, dtype=torch.long)
            self.register_buffer('keys_' + name, keys, persistent=False)
        self.readers = nn.ModuleDict({str(layer): ReadOut(hidden, device=device, dtype=dtype)
                                      for layer in self.settings['layers']})

    @staticmethod
    def _rows(table, keys, valid, embedding):
        if table.numel() == 0:
            # Keep embeddings in the forward graph even on a rank with no local hits.
            ids = torch.zeros_like(keys)
            valid = torch.zeros_like(valid)
        else:
            ids = torch.searchsorted(table, keys.contiguous()).clamp_max(table.numel() - 1)
            valid = valid & (table[ids] == keys)
        return embedding(ids).masked_fill(~valid.unsqueeze(-1), 0)

    def forward(self, input_ids, attention_mask=None, positions=None, *, cache=None):
        if input_ids is None:
            raise ValueError('PLE requires input_ids for exact N-gram lookup')
        symbols = input_ids.to(self.keys_bigram.device)
        length = symbols.size(1)
        valid = (~torch.isin(symbols, self.keys_excluded) if self.keys_excluded.numel()
                 else torch.ones_like(symbols, dtype=torch.bool))
        if attention_mask is not None:
            if (not torch.is_tensor(attention_mask) or attention_mask.ndim != 2
                    or attention_mask.size(0) != symbols.size(0)
                    or (attention_mask.size(1) < length if cache is not None else attention_mask.size(1) != length)):
                raise ValueError('PLE requires a 2D padding mask covering the current input')
            valid &= attention_mask[:, -length:].to(device=symbols.device, dtype=torch.bool)
        if positions is not None:
            positions = positions.to(symbols.device)
        if cache is not None:
            symbols, valid, positions = cache.update_ple(symbols, valid, positions)
        prior = F.pad(symbols, (2, 0))
        ahead = F.pad(valid, (2, 0), value=False)
        joined = valid & ahead[:, 1:-1]
        if positions is not None:
            increment = positions - F.pad(positions, (1, 0))[:, :-1]
            joined &= increment == 1
        third = joined & F.pad(joined, (1, 0), value=False)[:, :-1]
        key2 = (prior[:, 1:-1] << settings.TOKEN_BITS) | symbols
        key3 = (prior[:, :-2] << (2 * settings.TOKEN_BITS)) | key2
        keep = slice(-length, None)
        return torch.cat((self._rows(self.keys_bigram, key2[:, keep], joined[:, keep], self.bigram),
                          self._rows(self.keys_trigram, key3[:, keep], third[:, keep], self.trigram)), dim=-1)


def attach(model, index):
    from .forward import CachelessBackbone

    decoder = model.model
    if (len(decoder.layers) != 24
            or list(decoder.config.layer_types) != (['linear_attention'] * 3 + ['full_attention']) * 6):
        raise ValueError('PLE needs six stock Qwen3.5 hybrid groups of 3 DeltaNet + 1 full attention')
    if hasattr(decoder, 'kai_ple'):
        raise ValueError('PLE has already been attached')
    if not isinstance(decoder, CachelessBackbone):
        decoder = model.model = CachelessBackbone(decoder)
    weight = decoder.embed_tokens.weight
    decoder.kai_ple = Memory(decoder.config.hidden_size, index, device=weight.device,
                             dtype=weight.dtype).train(decoder.training)
    model.config.use_cache = False
    if model.generation_config is not None:
        model.generation_config.use_cache = False
    return model
