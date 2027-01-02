"""Differentiable LastKV (reusekv) for Qwen3.5's hybrid text decoder.

Only Full Attention shares history. DeltaNet's convolution and recurrent
state belong to a specific logical visit. No history lives on the model.
See https://zefancai.com/en/blog/lastkv/ for the previous-chunk blend.
"""
from functools import lru_cache
from types import SimpleNamespace
from .hf_compat import LEGACY, cache_kw

import torch
from torch import nn
from torch.nn.attention.bias import CausalBias, CausalVariant
from torch.nn import functional as F


class _LayerCache:
    """A private Qwen cache adapter for *one* layer call, including checkpoint replay."""

    def __init__(self, previous, history, gate, partial):
        self.previous = previous
        self.history = history
        self.gate = gate
        self.partial = partial
        self.present = None

    if LEGACY:
        @property
        def layers(self):
            # The old GDN reads cache.layers[index] and record_past. Expose the
            # same adapter without a self-reference: one cyclic cache per
            # forward/replay would keep seam tensors alive until Python GC.
            return self

    def __getitem__(self, layer_idx):
        return SimpleNamespace(record_past=True, recurrent_states={0: self.get_recurrent_state(layer_idx)})

    def has_previous_state(self, layer_idx, state_idx=0):
        return self.previous is not None

    def update(self, key, value, layer_idx, **kwargs):
        # Qwen has already applied the global RoPE positions. Save the current
        # block only, never the concatenation that this attention call reads.
        if self.partial is not None:
            key = torch.cat((self.partial[0], key), dim=2)
            value = torch.cat((self.partial[1], value), dim=2)
        self.present = key, value
        if not self.history:
            return self.present
        alpha = self.gate.sigmoid().view(1, -1, 1, 1) if self.gate is not None else None

        def read(i, current):
            prior = [kv[i] for kv in self.history]
            if alpha is not None:
                prior[-1] = torch.lerp(self.previous[i], prior[-1], alpha.to(current.dtype))
            return torch.cat((*prior, current), dim=2)

        return read(0, key), read(1, value)

    def get_conv_state(self, layer_idx, **kwargs):
        # Force the differentiable multi-token path, including a one-token tail.
        # The inference update would mutate its input.
        return None

    def update_conv_state(self, values, layer_idx, *, conv_kernel_size, **kwargs):
        if self.previous is not None:
            values = torch.cat((self.previous[0], values), dim=-1)
        first = max(0, values.size(-1) - conv_kernel_size + 1)
        # A view would retain the entire projected QKV through the next chunk.
        self.tail = values[..., first:].clone()
        return values

    def get_recurrent_state(self, layer_idx, **kwargs):
        return None if self.previous is None else self.previous[1]

    def get_recurrent_states_to_keep(self, layer_idx):
        return 0

    def update_recurrent_state(self, state, layer_idx, **kwargs):
        self.present = self.tail, state


class _LowerRight(CausalBias):
    """Cast after RoPE, at the same boundary as native autocast SDPA."""

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is F.scaled_dot_product_attention:
            # CausalBias validates before SDPA's automatic cast. Stock Qwen
            # rotates Q/K in FP32 while V can be BF16/FP16 under AMP.
            device = args[0].device.type
            if torch.is_autocast_enabled(device):
                dtype = torch.get_autocast_dtype(device)
                args = tuple(x.to(dtype) for x in args[:3]) + args[3:]
        return super().__torch_function__(func, types, args, kwargs)


def _attention_mask(x, valid, prefix, backend):
    """A lower-right causal rectangle. Never materialize the full T by T mask."""
    width = x.size(1)
    total = prefix + width
    if backend == 'sdpa' and valid is None:
        if not prefix or width == 1:
            return None
        return _LowerRight(CausalVariant.LOWER_RIGHT, width, total)
    if backend not in ('eager', 'sdpa'):
        raise ValueError('LastKV requires eager or SDPA attention')
    keys = torch.arange(total, device=x.device)
    allowed = (keys[None, :] <= keys[prefix:, None])[None, None]
    if valid is not None:
        valid = valid[:, None, None, :].bool()
        # A fully masked eager softmax is otherwise uniform over the *whole*
        # chunk, including future positions. Padded queries can read only self.
        diagonal = (keys[None, :] == keys[prefix:, None])[None, None]
        allowed = torch.where(valid[..., prefix:].transpose(-1, -2), allowed & valid, diagonal)
    if backend == 'sdpa':
        return allowed
    return torch.zeros(allowed.shape, device=x.device, dtype=x.dtype).masked_fill_(~allowed, torch.finfo(x.dtype).min)


class _ChunkMasks:
    """Share identical causal rectangles during this chunk's forward only.

    Checkpoint replay deliberately rebuilds the mask from its original input.
    A cache containing materialized masks must not keep them alive across
    chunks or the backward pass merely to save a few kernels.
    """
    def __init__(self):
        self.cache = {}
        self.active = True

    def get(self, hidden, valid, prefix, backend):
        if not self.active:
            return _attention_mask(hidden, valid, prefix, backend)
        key = hidden.device, hidden.dtype, hidden.size(1), prefix, backend
        if key not in self.cache:
            self.cache[key] = _attention_mask(hidden, valid, prefix, backend)
        return self.cache[key]

    def finish(self):
        self.active = False
        self.cache.clear()


class _LastKVLayer:
    def forward(self, hidden_states, *, kai_past, attention_mask=None, kai_mask_cache=None, **kwargs):
        previous, history, prefix, final, partial = kai_past
        gate = getattr(self, 'kai_lastkv_gate', None)
        # This adapter is created *inside* the checkpoint. Replaying the layer
        # always reads the same tensors and never mutates the next chunk.
        cache = _LayerCache(previous, history, gate, partial) if previous is not None or not final else None
        width = hidden_states.size(1)
        if self.block_type == 'full_attention':
            make_mask = kai_mask_cache.get if kai_mask_cache is not None else _attention_mask
            attention_mask = make_mask(hidden_states, attention_mask, prefix,
                                       self.self_attn.config._attn_implementation)
        elif final and previous is not None and width == 1:
            # Some FLA recurrent decode kernels have no backward. A disposable
            # second position keeps the last token on the chunked training path.
            hidden_states = F.pad(hidden_states, (0, 0, 0, 1))
            if attention_mask is not None:
                attention_mask = F.pad(attention_mask, (0, 1))
        # Training compilation may replace only the decoder tensor region's
        # caller. The native cache, padding, checkpoint and replay stay here.
        decoder_forward = getattr(self, '_kai_lastkv_decoder_forward', None)
        if decoder_forward is None:
            decoder_forward = super().forward
        result = decoder_forward(hidden_states, attention_mask=attention_mask, **cache_kw(cache), **kwargs)
        if cache is None and gate is not None and torch.is_grad_enabled():
            # Short rows must participate in the same DDP gradient reductions.
            result = result + gate.sum().to(result.dtype) * 0
        if result.size(1) != width:
            result = result[:, :width]
        if final:
            return result
        if cache.present is None:
            raise RuntimeError('LastKV layer did not return a differentiable state')
        return result, *cache.present


@lru_cache(maxsize=None)
def _adapter(cls):
    # Preserve parameter paths and call the existing decoder (including Loop
    # LoRA and gated residuals) inside Transformers' checkpoint wrapper.
    return type('LastKV' + cls.__name__, (_LastKVLayer, cls), {'__module__': __name__})


def enable(decoder, chunk_size):
    from .forward import CachelessBackbone

    if not isinstance(decoder, CachelessBackbone):
        decoder = CachelessBackbone(decoder)
    full = [layer for layer in decoder.layers if layer.block_type == 'full_attention']
    if len(full) < 2 or full[-1] is not decoder.layers[-1]:
        raise ValueError('LastKV needs at least two Full Attention layers and a Full Attention final layer')
    widths = {(layer.self_attn.head_dim, layer.self_attn.k_proj.out_features,
               layer.self_attn.v_proj.out_features) for layer in full}
    if len(widths) != 1:
        raise ValueError('LastKV requires matching K/V widths across Full Attention layers')
    for layer in full[:-1]:
        # The deepest layer would blend its own KV with itself.
        weight = layer.self_attn.k_proj.weight
        heads = layer.self_attn.k_proj.out_features // layer.self_attn.head_dim
        layer.kai_lastkv_gate = nn.Parameter(weight.new_zeros(heads))
    for layer in decoder.layers:
        layer.__class__ = _adapter(type(layer))
    decoder.kai_lastkv_chunk_size = chunk_size
    return decoder


class _Chunk:
    """Mutable collector outside checkpointed layers. Each visit receives only its own past."""
    def __init__(self, previous, history, prefix, final, partial):
        self.previous = previous
        self.history = history
        self.prefix = prefix
        self.final = final
        self.partial = partial
        self.current = {}
        self.masks = _ChunkMasks()

    def visit(self, layer, index, first, hidden, rotary, mask, positions, kwargs):
        key = index, first
        prior = self.previous.get(key)
        archive = self.history.setdefault(hidden.device, ()) if layer.block_type == 'full_attention' else ()
        result = layer(hidden, position_embeddings=rotary, position_ids=positions, attention_mask=mask,
                       kai_past=(prior, archive, self.prefix, self.final, self.partial.get(key)),
                       kai_mask_cache=self.masks, use_cache=False, **kwargs)
        if self.final:
            return result
        hidden, a, b = result
        self.current[key] = (a, b)
        return hidden


def _row_positions(position_ids, row, indices):
    if position_ids is None:
        return None
    if position_ids.ndim == 2:
        index = 0 if position_ids.size(0) == 1 else row
        selected = position_ids[index:index + 1]
    elif position_ids.ndim == 3:
        index = 0 if position_ids.size(1) == 1 else row
        selected = position_ids[:, index:index + 1]
    else:
        raise ValueError('LastKV position_ids must be 2D or 3D')
    return selected.index_select(-1, indices.to(position_ids.device))


def _masked_rows(decoder, input_ids, inputs_embeds, valid, position_ids, kwargs, cache):
    """Anchor chunk boundaries to real tokens in every padded inference row.

    Caching keeps a physical batch length for the generation API, but each
    independent request uses its own logical token count and KV history.
    Padded positions have no causal state and return zero hidden states.
    """
    inputs = input_ids if input_ids is not None else inputs_embeds
    batch, width = inputs.shape[:2]
    offset = cache.length if cache is not None else 0
    if cache is not None:
        rows = cache.separate_rows(batch, inputs.device)
        if valid is not None:
            if not torch.equal(cache.row_mask, valid[:, :offset].to(cache.row_mask.device)):
                raise ValueError('LastKV continuation cannot change the previously cached padding mask')
            current = valid[:, offset:]
        else:
            current = torch.ones((batch, width), dtype=torch.bool, device=inputs.device)
        cache_mask = torch.cat((cache.row_mask, current.to(cache.row_mask.device)), dim=1)
    else:
        rows = (None,) * batch
        current = valid
    pieces, template = [], None
    for row, child in enumerate(rows):
        indices = current[row].nonzero(as_tuple=False).flatten()
        out = None
        if indices.numel():
            def select(x):
                return None if x is None else x[row:row + 1].index_select(1, indices.to(x.device))

            out = run_chunks(decoder, select(input_ids), select(inputs_embeds), None,
                             _row_positions(position_ids, row, indices), dict(kwargs), child)
            template = out
        pieces.append((indices, out))
    if cache is not None:
        cache.row_mask = cache_mask
        cache.length, cache.batch = offset + width, batch
    if template is None:
        template = decoder.norm.weight.new_zeros(1, 0, decoder.config.hidden_size)
    result = []
    for indices, value in pieces:
        padded = template.new_zeros(1, width, decoder.config.hidden_size)
        if value is not None:
            padded = padded.index_copy(1, indices.to(padded.device), value.to(padded.device))
        result.append(padded)
    return torch.cat(result, dim=0)


def run_chunks(decoder, input_ids, inputs_embeds, mask, position_ids, kwargs, cache=None):
    from .varlen import _packed_arguments

    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError('Specify exactly one of input_ids or inputs_embeds')
    inputs = input_ids if input_ids is not None else inputs_embeds
    canonical = kwargs.pop('_kai_canonical_packed_rows', False)
    packed = _packed_arguments(kwargs, inputs)
    offset = cache.length if cache is not None else 0
    if not inputs.size(1):
        raise ValueError('LastKV requires at least one token')
    if cache is not None and (packed or cache.batch not in (None, inputs.size(0))):
        raise ValueError('LastKV cached decoding needs a consistent, unpacked batch')
    if isinstance(mask, dict):
        if any(value is not None for value in mask.values()):
            raise ValueError('LastKV requires a 2D padding mask or independent packed samples')
        mask = None
    if mask is not None and (packed or mask.shape != (inputs.size(0), inputs.size(1) + offset)):
        raise ValueError('LastKV requires one padding mask value per input token')
    if not packed and not decoder.training:
        # Only eval/generation needs arbitrary left padding. CPT/SFT use
        # canonical right padding and packed-document boundaries; leave their
        # hot path and FSDP-aligned chunk schedule untouched.
        if cache is not None and cache.rows is not None:
            return _masked_rows(decoder, input_ids, inputs_embeds, None if mask is None else mask.bool(),
                                position_ids, kwargs, cache)
        if mask is not None:
            valid = mask.bool()
            if cache is not None:
                if not bool(valid.all()):
                    if offset and not bool(valid[:, :offset].all()):
                        raise ValueError('LastKV continuation cannot change the previously cached padding mask')
                    return _masked_rows(decoder, input_ids, inputs_embeds, valid, position_ids, kwargs, cache)
                # In the ordinary unpadded cached path, the all-valid mask is
                # equivalent to None and keeps SDPA's lower-right fast path.
                mask = None
            elif bool((valid[:, 1:] & ~valid[:, :-1]).any()):
                if getattr(decoder, '_kai_align_chunks', None) is not None:
                    raise ValueError('LastKV sharded evaluation requires right-padded or packed rows')
                return _masked_rows(decoder, input_ids, inputs_embeds, valid, position_ids, kwargs, None)
    ranges = packed[1] if packed else ((0, inputs.size(1)),)
    if packed and position_ids is None:
        position_ids = torch.cat([torch.arange(b - a, device=inputs.device) for a, b in ranges])[None]
    if (packed and canonical is True and getattr(decoder, '_kai_equal_lastkv_rows', False)
            and getattr(decoder, '_kai_align_chunks', None) is None and cache is None
            and mask is None and input_ids is not None and len(ranges) > 1
            and position_ids is not None and position_ids.shape == input_ids.shape):
        lengths = [end - start for start, end in ranges]
        if len(set(lengths)) == 1:
            # Exact same lengths: every row has its own GDN state, LastKV
            # history, PLE lookups and position resets. No extra padding, no
            # sharing across documents. The loss/MTP still see packed offsets.
            batch, length = len(lengths), lengths[0]
            witness = getattr(decoder, '_kai_packing_witness', None)
            if witness is not None:
                witness['exact_equal_batches'] += 1
                witness['batched_documents'] += batch
            out = run_chunks(decoder, input_ids.reshape(batch, length), None, None,
                             position_ids.reshape(batch, length), kwargs)
            return out.reshape(1, batch * length, -1)
    if packed and (witness := getattr(decoder, '_kai_packing_witness', None)) is not None:
        witness['segmented_batches'] += 1
    # RoPE and PLE span chunk seams. Position resets still separate packed documents.
    hidden, rotary, _, positions = decoder.prepare_decoder(input_ids, {}, position_ids, inputs_embeds, cache)
    values = decoder._ple_values(input_ids, mask, positions, cache)
    size = decoder.kai_lastkv_chunk_size
    align = getattr(decoder, '_kai_align_chunks', None)
    if align is not None:
        visits = sum((end - start + size - 1) // size for start, end in ranges)
        # One-token, independent dummy chunks align FSDP2 collectives when
        # ranks have different lengths or different packed sample counts.
        # Slicing after cat gives them zero gradient, preserving backward hooks.
        ranges = tuple(ranges) + ((0, 1),) * (align(visits) - visits)
    outputs = []
    for begin, end in ranges:
        previous, history, partial = ({}, {}, {}) if cache is None else (cache.previous, cache.history, cache.partial)
        start = begin
        while start < end:
            prefix = offset + start - begin
            stop = min(start + size - prefix % size, end)
            chunk = _Chunk(previous, history, prefix, stop == end and cache is None, partial)
            masks = {'full_attention': None if mask is None else mask[:, begin:offset + stop],
                     'linear_attention': None if mask is None else mask[:, offset + start:offset + stop]}
            state = (tuple(v[:, start:stop] for v in rotary), masks,
                     positions[:, start:stop] if positions is not None else None)
            try:
                out = decoder.run_decoder(hidden[:, start:stop], state, dict(kwargs, _kai_chunk=chunk), None,
                                          values[:, start:stop] if values is not None else None)
            finally:
                chunk.masks.finish()
            outputs.append(out)
            if cache is not None and (offset + stop) % size:
                # The open chunk reads its own layer-specific prefix. Its deep
                # KV becomes shared only once the chunk is complete.
                for key, pair in chunk.current.items():
                    if key[0] in cache.full:
                        partial[key] = pair
                    else:
                        previous[key] = pair
            elif not chunk.final:
                previous = chunk.current
                partial = {}
                deepest = previous[len(decoder.layers) - 1, True]
                # MP transfers a new KV pair once per participating device.
                # Older tuples are immutable for activation checkpoint replay.
                for device in history:
                    history[device] += (tuple(t.to(device) for t in deepest),)
            start = stop
        if cache is not None:
            cache.previous, cache.partial = previous, partial
            cache.length, cache.batch = offset + end, inputs.size(0)
    if len(outputs) == 1:
        return outputs[0]
    result = torch.cat(outputs, dim=1)
    return result[:, :inputs.size(1)] if align is not None else result
