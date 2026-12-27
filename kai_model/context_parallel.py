"""Sequence-sharded CPT on a single DDP or FSDP2 group of Qwen3.5 workers.

All ranks receive the same *ordered* rectangular microbatches. The trainer
calls local_token_count before transfer and scales the local loss sum by
world / global_supervised_tokens before DDP or FSDP2 gradient averaging.
Only explicit sharded forwards (training and built-in validation) exchange
activations. Wrapping the physical layers afterwards lets FSDP2 manage their
weights and optimizer state independently of the sequence-to-head exchange.
"""
from math import gcd
from types import SimpleNamespace


def validate_config(config, world):
    """Check the same layout at planning time and before installing wrappers."""
    if isinstance(config, dict):
        config = SimpleNamespace(**config)
    if type(world) is not int or world < 2:
        raise ValueError('Context parallelism requires at least two ranks')
    if getattr(config, 'model_type', None) != 'qwen3_5_text':
        raise ValueError('Context parallelism requires dense Qwen3.5 text')
    if getattr(config, 'attention_dropout', 0):
        raise ValueError('Context parallelism requires zero attention dropout')
    if (getattr(config, 'rope_parameters', None) or {}).get('rope_type', 'default') != 'default':
        raise ValueError('Context parallelism requires default RoPE')
    backend = getattr(config, '_attn_implementation', None)
    if backend not in (None, 'eager', 'sdpa', 'flash_attention_2', 'flash_attention_3', 'flash_attention_4'):
        raise ValueError('Context parallelism requires eager, SDPA or FlashAttention')
    query, kv, key, value = (getattr(config, name, None) for name in (
        'num_attention_heads', 'num_key_value_heads', 'linear_num_key_heads', 'linear_num_value_heads'))
    if any(type(n) is not int or n <= 0 for n in (query, kv, key, value)) or query % kv or value % key:
        raise ValueError('Context parallelism requires integral GQA and Gated DeltaNet head groups')
    if query % world or key % world or value % world:
        raise ValueError(f'Context parallelism requires Q ({query}), linear K ({key}) and linear V '
                         f'({value}) head counts divisible by the world size ({world})')
    # Each rank receives whole KV heads. If a group spans multiple ranks,
    # repeat just enough heads to divide evenly and let autograd sum their VJPs.
    copies = world // gcd(world, kv)
    return dict(version=1, world_size=world, algorithm='ulysses', query_heads_per_rank=query // world,
                kv_heads_per_rank=kv * copies // world, kv_copies=copies,
                linear_key_heads_per_rank=key // world, linear_value_heads_per_rank=value // world)


def attach(model):
    """Install the mixers after varlen and before DDP or FSDP2."""
    import torch.distributed as dist
    from . import cp_layers

    if not dist.is_initialized():
        raise ValueError('Context parallelism requires an initialized distributed group')
    report = validate_config(model.config, dist.get_world_size())
    decoder = model.model
    if (hasattr(model, '_kai_mtp_weight') or hasattr(decoder, 'kai_ple')
            or hasattr(decoder, 'kai_lastkv_chunk_size') or hasattr(decoder, 'schedule')):
        raise ValueError('Context parallelism does not support MTP, PLE, LastKV or Loop')
    if getattr(model, '_kai_fsdp2', False):
        raise ValueError('Attach context parallelism before wrapping the model in FSDP2')
    if getattr(model, '_kai_context_parallel', None):
        raise ValueError('Context parallelism has already been attached')
    cp_layers.attach(decoder.layers, dist.get_rank(), report)
    model._kai_context_parallel = report
    return report


def _layout(lengths, rank, world):
    """Split the padded *decoder* width, after the one-token label shift."""
    if not lengths or min(lengths) <= 0 or not 0 <= rank < world:
        raise ValueError('Context parallelism needs nonempty CPT targets and a valid rank')
    width = (max(lengths) + world - 1) // world
    start = rank * width
    return start, width, tuple(max(0, min(n - start, width)) for n in lengths)


def local_token_count(microbatches, rank, world):
    """Count the same local targets used by loss_sum, including a zero-token tail."""
    count = 0
    for rows in microbatches:
        if not isinstance(rows, (list, tuple)) or any(len(row.prompt) != 1 for row in rows):
            raise ValueError('Context parallelism needs unpacked CPT rows with a one-token prompt')
        lengths = tuple(len(row.target) for row in rows)
        count += sum(_layout(lengths, rank, world)[2])
    return count


def shard(prepared, pad, rank, world):
    """Convert the ordinary CPT collator output to local, cache-free model inputs.

    Each real position predicts its already shifted label. Right padding can
    safely enter both causal mixers since it follows every supervised token.
    Passing a mask mapping avoids constructing an incorrect local causal mask.
    """
    import torch
    from torch.nn import functional as F

    inputs, labels, lengths = prepared.inputs, prepared.labels, prepared.lengths
    positions = inputs.get('logits_to_keep')
    if prepared.packed or lengths is None or positions is None or inputs.get('use_cache') is not False:
        raise ValueError('Context parallelism requires cache-free, unpacked CPT with selected labels')
    ids = inputs['input_ids']
    mask = inputs.get('attention_mask')
    if mask is not None and (not isinstance(mask, torch.Tensor) or mask.shape != ids.shape):
        raise ValueError('Context parallelism expects a rectangular CPT padding mask')
    start, width, local_lengths = _layout(lengths, rank, world)
    if (ids.shape != (len(lengths), max(lengths)) or labels.shape != ids.shape
            or positions.shape != ids.shape):
        raise ValueError('Context parallelism requires one target per CPT input token')
    # KAI's host collator guarantees contiguous targets and right padding.
    # Validate direct CPU callers without introducing a CUDA sync per batch.
    if ids.device.type == 'cpu':
        index = torch.arange(ids.size(1))[None, :]
        valid = index < torch.tensor(lengths)[:, None]
        if ((mask is not None and not torch.equal(mask.bool(), valid)) or not torch.equal(labels.ne(-100), valid)
                or not torch.equal(positions[valid], index.expand_as(ids)[valid])):
            raise ValueError('Context parallelism requires contiguous, right-padded CPT targets')

    def part(tensor, fill):
        result = tensor[:, start:start + width]
        return F.pad(result, (0, width - result.size(1)), value=fill) if result.size(1) < width else result

    local_ids = part(ids, pad)
    local_labels = part(labels, -100)
    # The collator uses index zero for ignored positions, including right padding.
    selected = (part(positions, 0) - start).clamp_min_(0)
    global_positions = torch.arange(start, start + width, device=ids.device).expand_as(local_ids)
    local = dict(input_ids=local_ids, position_ids=global_positions, logits_to_keep=selected,
                 attention_mask=dict(full_attention=None, linear_attention=None),
                 use_cache=False, kai_context_parallel=True)
    return local, local_labels, local_lengths


def loss_sum(model, prepared, pad):
    """Return local CE through the distributed root and configured head."""
    import torch.distributed as dist
    from torch.nn import functional as F

    base = getattr(model, 'module', model)
    if not getattr(base, '_kai_context_parallel', None):
        raise ValueError('Attach context parallelism before computing a sharded loss')
    inputs, labels, lengths = shard(prepared, pad, dist.get_rank(), dist.get_world_size())
    if getattr(base, '_kai_linear_ce', None) is not None:
        return model(**inputs, kai_labels=labels, kai_lengths=lengths)
    logits = model(**inputs).logits
    return F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), reduction='sum')
