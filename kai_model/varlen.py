"""Padding-free, sample-isolated execution for Qwen3.5 text decoders.

The packed batch carries cumulative sequence boundaries.  Full attention uses
FlashAttention's variable-length interface when the active backend supports it;
otherwise it executes one causal SDPA call per sample.  Gated DeltaNet runs one
stock forward per sample, which resets both convolution history and recurrent
state (including a learned S0) without relying on kernel-specific varlen APIs.
No dense block-diagonal attention mask is constructed.
"""
from types import MethodType

import torch
from torch.nn import functional as F
from .hf_compat import LEGACY, mixer_cache_kw, take_cache


KEYS = ('kai_cu_seqlens', 'kai_max_seqlen', 'kai_seq_ranges')
ATTENTION_NAMES = {'Qwen3_5Attention', 'Qwen3_5MoeAttention'}
LINEAR_NAMES = {'Qwen3_5GatedDeltaNet', 'Qwen3_5MoeGatedDeltaNet'}


def _kind(module):
    """Recognize stock modules and S0 subclasses through their MRO."""
    names = {base.__name__ for base in type(module).__mro__}
    if names & ATTENTION_NAMES:
        return 'attention'
    if names & LINEAR_NAMES:
        return 'linear'
    return None


def _unwrapped_forward(module, kind):
    """Bind the current class implementation, including later S0 class swaps."""
    for cls in type(module).__mro__:
        implementation = cls.__dict__.get('forward')
        if implementation is None:
            continue
        if kind == 'attention' and implementation is _attention_forward:
            continue
        if kind == 'linear' and implementation is _linear_forward:
            continue
        bound = MethodType(implementation, module)
        if LEGACY:
            def invoke(*args, cache=None, **kwargs):
                return bound(*args, **mixer_cache_kw(module, kind, cache, unwrapped=True), **kwargs)
            return invoke
        return bound
    raise RuntimeError(f'No unwrapped {kind} forward for {type(module).__name__}')


def _take(kwargs, total):
    """Accept shared, internal and Hugging Face flattening boundary names.

    ``cu_seq_lens_q/k`` and ``max_length_q/k`` are the explicit FlashAttention
    varlen kwargs emitted by ``DataCollatorWithFlattening``.  ``seq_idx`` is
    also accepted on its own and converted to the same cumulative boundaries.
    All aliases are removed so segmented stock forwards cannot receive packed
    metadata by accident.
    """
    cu_values = [kwargs.pop(name, None) for name in
                 ('cu_seqlens', 'kai_cu_seqlens', 'cu_seq_lens_q', 'cu_seq_lens_k')]
    maximum_values = [kwargs.pop(name, None) for name in
                      ('max_seqlen', 'kai_max_seqlen', 'max_length_q', 'max_length_k')]
    ranges = kwargs.pop('kai_seq_ranges', None)
    seq_idx = kwargs.pop('seq_idx', None)
    # Batch bookkeeping is not a kernel argument.  Drop it before a segmented
    # stock GDN/Conv1D forward can accidentally receive Python metadata in
    # ``**kwargs``.
    for name in ('loss_mask', 'sample_ids', 'document_ids'):
        kwargs.pop(name, None)

    def unique(name, values):
        present = [value for value in values if value is not None]
        if not present:
            return None
        first = present[0]
        for value in present[1:]:
            if isinstance(first, torch.Tensor) or isinstance(value, torch.Tensor):
                left = torch.as_tensor(first)
                right = torch.as_tensor(value)
                if left.shape != right.shape or not torch.equal(left, right):
                    raise ValueError(f'Conflicting packed {name} values')
            elif first != value:
                raise ValueError(f'Conflicting packed {name} values')
        return first

    cu = unique('cu_seqlens', cu_values)
    maximum = unique('max_seqlen', maximum_values)
    if cu is not None:
        cu = torch.as_tensor(cu)
    seq_ranges = None
    if seq_idx is not None:
        index = torch.as_tensor(seq_idx)
        if index.ndim == 2 and index.size(0) == 1:
            index = index[0]
        if index.ndim != 1 or index.numel() != total or not index.numel():
            raise ValueError('seq_idx must contain one sample index per physical token')
        values = index.tolist()
        if values[0] != 0 or any(right not in (left, left + 1)
                                 for left, right in zip(values, values[1:])):
            raise ValueError('seq_idx must contain contiguous zero-based sample runs')
        seq_ranges = []
        start = 0
        for stop in range(1, len(values) + 1):
            if stop == len(values) or values[stop] != values[start]:
                seq_ranges.append((start, stop))
                start = stop
        seq_ranges = tuple(seq_ranges)
        if cu is not None:
            boundaries = tuple(end for _, end in seq_ranges)
            if cu.ndim != 1 or cu.tolist() != [0, *boundaries]:
                raise ValueError('seq_idx does not match cu_seqlens')
        else:
            cu = torch.tensor([0, *(end for _, end in seq_ranges)], dtype=torch.int32,
                              device=index.device)
        derived_maximum = max(end - start for start, end in seq_ranges)
        if maximum is not None and maximum != derived_maximum:
            raise ValueError('seq_idx does not match max_seqlen')
        maximum = derived_maximum
    if cu is None and maximum is None and ranges is None:
        return None
    if cu is None or maximum is None:
        raise ValueError('Packed execution requires cu_seqlens and max_seqlen together')
    if ranges is not None and seq_ranges is not None:
        ranges = tuple(tuple(item) for item in ranges)
        if ranges != seq_ranges:
            raise ValueError('Explicit sample ranges do not match seq_idx')
    return cu, maximum, ranges


def _ranges(cu_seqlens, max_seqlen, ranges, total):
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError('cu_seqlens must contain at least two boundaries')
    if ranges is not None:
        # KAI's collator supplies canonical Python ranges alongside the CUDA
        # boundary tensor.  Validate their structure without synchronizing the
        # device once per layer (and once per checkpoint recomputation).
        ranges = tuple(tuple(item) for item in ranges)
        if not ranges or ranges[0][0] != 0 or ranges[-1][1] != total:
            raise ValueError('Explicit sample ranges must cover the physical row exactly once')
        previous = 0
        for start, end in ranges:
            if type(start) is not int or type(end) is not int or start != previous or end <= start:
                raise ValueError('Explicit sample ranges must be contiguous and strictly increasing')
            previous = end
        if previous != total or cu_seqlens.numel() != len(ranges) + 1:
            raise ValueError('Explicit sample ranges do not match cu_seqlens shape')
        if max_seqlen < 1 or any(end - start > max_seqlen for start, end in ranges):
            raise ValueError('Invalid packed max_seqlen or empty sample')
        return ranges
    boundaries = cu_seqlens.tolist()
    if boundaries[0] != 0 or boundaries[-1] != total:
        raise ValueError('cu_seqlens must cover the physical row exactly once')
    if any(left >= right for left, right in zip(boundaries, boundaries[1:])):
        raise ValueError('cu_seqlens must be strictly increasing')
    derived = tuple(zip(boundaries[:-1], boundaries[1:]))
    if max_seqlen < 1 or any(end - start < 1 or end - start > max_seqlen
                            for start, end in derived):
        raise ValueError('Invalid packed max_seqlen or empty sample')
    return derived


def _packed_arguments(kwargs, hidden):
    packed = _take(kwargs, hidden.size(1))
    if packed is None:
        return None
    cu, maximum, ranges = packed
    if hidden.size(0) != 1:
        raise ValueError('KAI packing currently requires one physical row per packed batch')
    return cu, _ranges(cu, maximum, ranges, hidden.size(1))


def _flash_varlen(module, query, key, value, cu, maximum, dropout, **kwargs):
    """Use the pinned Transformers FlashAttention integration's varlen API."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        module.config._attn_implementation, None)
    if interface is None:
        raise ValueError(f'Unsupported packed attention backend: {module.config._attn_implementation}')
    output, _ = interface(
        module, query, key, value, None, dropout=dropout, scaling=module.scaling,
        is_causal=True, cu_seq_lens_q=cu, cu_seq_lens_k=cu,
        max_length_q=maximum, max_length_k=maximum, **kwargs)
    return output


def _segmented_attention(module, query, key, value, ranges, dropout, **kwargs):
    """Causal SDPA per sample: O(sum(L_i^2)) work and no packed square mask."""
    if kwargs.get('output_attentions', False):
        raise ValueError('Packed fallback attention does not return attention weights')
    groups = module.num_key_value_groups
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    outputs = []
    for start, end in ranges:
        output = F.scaled_dot_product_attention(
            query[:, :, start:end], key[:, :, start:end], value[:, :, start:end],
            is_causal=True, dropout_p=dropout if module.training else 0.0,
            scale=module.scaling)
        outputs.append(output.transpose(1, 2))
    return torch.cat(outputs, dim=1)


def _attention_forward(self, hidden_states, position_embeddings, attention_mask=None,
                       position_ids=None, cache=None, **kwargs):
    cache = take_cache(cache, kwargs, "past_key_values")
    packed = _packed_arguments(kwargs, hidden_states)
    if packed is None:
        return _unwrapped_forward(self, 'attention')(
            hidden_states, position_embeddings=position_embeddings,
            attention_mask=attention_mask, position_ids=position_ids, cache=cache, **kwargs)
    cu, ranges = packed
    if cache is not None or kwargs.get('use_cache'):
        raise ValueError('Packed attention requires cache-free training')
    if attention_mask is not None:
        raise ValueError('Packed attention uses cu_seqlens, not a padding or block-diagonal mask')

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    query_states, gate = torch.chunk(
        self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
    gate = gate.reshape(*input_shape, -1)
    query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    # Import lazily so CPU-only users do not pay for optional kernel imports.
    from transformers.models.qwen3_5 import modeling_qwen3_5 as dense
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as moe

    rotate = getattr(dense, 'apply_rotary_pos_emb', None)
    if rotate is None:
        rotate = moe.apply_rotary_pos_emb
    cos, sin = position_embeddings
    query_states, key_states = rotate(query_states, key_states, cos, sin)
    dropout = 0.0 if not self.training else self.attention_dropout
    backend = self.config._attn_implementation
    if getattr(self, 'kai_varlen_attention_backend', None) == 'native':
        from .varlen_attention import attention_packed

        output = attention_packed(
            self, query_states, key_states, value_states,
            cu_seqlens=cu.to(device=query_states.device, dtype=torch.int32),
            max_seqlen=max(end - start for start, end in ranges), dropout=dropout)
    elif (not hasattr(self, 'kai_varlen_attention_backend') and backend.startswith('flash_attention')
          and hidden_states.is_cuda):
        maximum = max(end - start for start, end in ranges)
        output = _flash_varlen(self, query_states, key_states, value_states,
                               cu.to(device=query_states.device, dtype=torch.int32),
                               maximum, dropout)
    else:
        output = _segmented_attention(self, query_states, key_states, value_states,
                                      ranges, dropout)
    output = output.reshape(*input_shape, -1).contiguous()
    output = output * torch.sigmoid(gate)
    return self.o_proj(output), None


def _linear_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
    cache = take_cache(cache, kwargs, "cache_params")
    packed = _packed_arguments(kwargs, hidden_states)
    if packed is None:
        return _unwrapped_forward(self, 'linear')(
            hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
    _, ranges = packed
    if cache is not None or kwargs.get('use_cache'):
        raise ValueError('Packed Gated DeltaNet requires cache-free training')
    if attention_mask is not None:
        raise ValueError('Packed Gated DeltaNet uses sample boundaries, not a padding mask')
    # Stock forward starts convolution and recurrent state at zero for each call.
    # This also gives S0 a fresh differentiable state for every independent sample.
    return torch.cat([
        _unwrapped_forward(self, 'linear')(
            hidden_states[:, start:end], cache=None, attention_mask=None, **kwargs)
        for start, end in ranges
    ], dim=1)


def attach(model):
    """Install inactive-until-packed wrappers without changing state_dict keys."""
    attached = 0
    for module in model.modules():
        if getattr(module, '_kai_varlen_attached', False):
            continue
        kind = _kind(module)
        if kind == 'attention':
            if not hasattr(module, 'q_proj') or not hasattr(module, 'q_norm'):
                continue
            module.forward = MethodType(_attention_forward, module)
        elif kind == 'linear':
            module.forward = MethodType(_linear_forward, module)
        else:
            continue
        module._kai_varlen_attached = True
        attached += 1
    model._kai_varlen_modules = getattr(model, '_kai_varlen_modules', 0) + attached
    return attached


def supports(model):
    """Whether every token mixer can execute isolated packed samples."""
    modules = [module for module in model.modules() if _kind(module) is not None]
    return bool(modules) and all(
        getattr(module, '_kai_varlen_attached', False)
        for module in modules)


def describe(model):
    """Stable capability record for doctor, plans and run signatures."""
    modules = [module for module in model.modules() if _kind(module) is not None]
    backend = getattr(model.config, '_attn_implementation', 'unknown')
    selected = getattr(model, '_kai_packed_backends', {})
    attention = selected.get('attention', {}).get('backend')
    flash = attention == 'native' if attention else backend.startswith('flash_attention')
    native_gdn = selected.get('gdn', {}).get('backend') == 'native'
    return dict(schema_version=1, supported=supports(model), attention_backend=backend,
                full_attention=('flash-attention-varlen' if flash
                                else 'segmented-sdpa'),
                gated_delta_net='native-varlen' if native_gdn else 'segmented-stock-forward',
                causal_conv1d='native-varlen' if native_gdn else 'isolated-per-sample',
                dense_block_diagonal_mask=False,
                modules=len(modules))
