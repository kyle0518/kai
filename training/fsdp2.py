"""Native PyTorch FSDP2 for full-weight single-node CPT/SFT."""
from contextlib import contextmanager

from .engine.devices import optimizer_backend


POLICIES = ('full', 'keep', 'accumulate', 'keep-accumulate')


def keep_weights(policy):
    return policy in ('keep', 'keep-accumulate')


def delay_sync(policy):
    return policy in ('accumulate', 'keep-accumulate')


def _depth(value):
    if value is None:
        return 0
    if type(value) is not int or value not in (0, 1, 2):
        raise ValueError('--fsdp-prefetch-depth must be 0, 1 or 2')
    return value


def workspace_bytes(shape, depth, mixed_precision):
    """Extra allowance beyond the ordinary FSDP2 layer and root buffers."""
    depth = _depth(depth)
    if not depth:
        return 0
    # Budget both the flat all-gather output and per-parameter copy-out for
    # every lookahead slot. Forward and backward use the same allowance.
    precision = 2 if mixed_precision == 'bf16' else 4
    return 2 * precision * depth * max(shape.layer_elements)


def configure(model, args, hardware, saved):
    prior = (saved or {}).get('fsdp_policy', 'full')
    policy = getattr(args, 'fsdp_policy', None) or prior
    if policy not in POLICIES or (saved and policy != prior):
        raise ValueError('FSDP2 communication policy must match the checkpoint')
    if policy != 'full' and getattr(args, 'fsdp_cpu_offload', False):
        raise ValueError('FSDP2 CPU offload requires --fsdp-policy full')
    # Lookahead changes only the order of identical all-gather requests.
    # Like H2D prefetch it can be tuned again when resuming on a different GPU.
    depth = _depth(getattr(args, 'fsdp_prefetch_depth', None))
    if depth and (getattr(args, 'fsdp_cpu_offload', False) or getattr(args, 'context_parallel', False)):
        raise ValueError('FSDP2 explicit prefetch is unavailable with CPU offload or context parallelism')
    if depth:
        decoder = model.model
        # The public FSDP2 prefetch API binds targets to physical modules.
        # Repeated visits can have different successors and predecessors.
        if hasattr(decoder, 'schedule') or hasattr(decoder, 'kai_lastkv_chunk_size'):
            raise ValueError('--fsdp-prefetch-depth requires a single pass through the decoder without Loop or LastKV')
        model._kai_fsdp_prefetch_depth = hardware['fsdp_prefetch_depth'] = depth
    model._kai_fsdp_policy = hardware['fsdp_policy'] = policy


def _prefetch(layers, depth, policy):
    """Issue all-gathers from decoder hooks, nearest target first in each direction."""
    layers = list(layers)
    if not all(hasattr(layer, 'set_modules_to_forward_prefetch')
               and hasattr(layer, 'set_modules_to_backward_prefetch') for layer in layers):
        raise RuntimeError('--fsdp-prefetch-depth requires PyTorch FSDP2 with explicit module prefetch APIs')
    for index, layer in enumerate(layers):
        if following := layers[index + 1:index + 1 + depth]:
            layer.set_modules_to_forward_prefetch(following)
        # With reshard_after_forward=False these weights are still resident.
        if index and not keep_weights(policy):
            layer.set_modules_to_backward_prefetch(layers[max(0, index - depth):index][::-1])


@contextmanager
def defer_sync(model):
    """Hold full gradients locally until the final (possibly dummy) backward."""
    model.set_requires_gradient_sync(False)
    try:
        model.set_is_last_backward(False)
        yield
    finally:
        model.set_requires_gradient_sync(True)
        model.set_is_last_backward(True)


def wrap(model, device, group, dtype, offload):
    import torch
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

    mesh = init_device_mesh(device.type, (group.size,))
    precision = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32) \
        if dtype == torch.bfloat16 else MixedPrecisionPolicy()
    policy = getattr(model, '_kai_fsdp_policy', 'full')
    options = dict(mesh=mesh, mp_policy=precision, reshard_after_forward=not keep_weights(policy))
    if offload:
        options['offload_policy'] = CPUOffloadPolicy()
    decoder = model.model
    decoder._kai_fsdp_device = device
    lastkv = hasattr(decoder, 'kai_lastkv_chunk_size')
    if lastkv and group.size > 1:
        def align(visits):
            # All ranks already agree on the outer microbatch schedule. A
            # sharded decoder additionally needs one gather per layer visit.
            count = torch.tensor(visits, device=device, dtype=torch.long)
            torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MAX)
            return int(count.item())

        decoder._kai_align_chunks = align
    gdn_options = options
    if lastkv and dtype == torch.bfloat16:
        from dataclasses import replace

        # The embedding and other decoder layers already output BF16.
        # Recursively casting kai_past here would round the FP32 recurrent
        # state at every boundary, including on the native FLA path.
        gdn_options = dict(options, mp_policy=replace(precision, cast_forward_inputs=False))
    for layer in decoder.layers:
        recurrent = lastkv and layer.block_type == 'linear_attention'
        fully_shard(layer, **(gdn_options if recurrent else options))
    # The root owns the tied token embedding and LM head. Never shard
    # the two aliases in separate groups.
    fully_shard(model, **options)
    if depth := getattr(model, '_kai_fsdp_prefetch_depth', 0):
        _prefetch(decoder.layers, depth, policy)
    if model.config.tie_word_embeddings and model.lm_head.weight is not decoder.embed_tokens.weight:
        raise RuntimeError('FSDP2 lost Qwen input/output weight tying')
    model._kai_fsdp2 = True
    model._kai_fsdp_delay = delay_sync(policy)
    # The FSDP2 mixed precision policy already casts gathered parameters.
    model._kai_amp = None
    return model


def local_elements(model):
    return sum(p.to_local().numel() for p in model.parameters())


def portable_state(model, optimizer, lead):
    """All ranks call; only rank 0 gets ordinary CPU tensors for the one-file checkpoint."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict

    # DCP may run a zero-LR optimizer step when state is still empty.
    with optimizer_backend(optimizer, next(model.parameters()).device):
        weights, optim = get_state_dict(model, optimizer,
                                       options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    return ({name: weights[name] for name, _ in model.named_parameters()}, optim) if lead else (None, None)


def verify_optimizer_state(model, optimizer, saved):
    """Every trainable parameter must end up with optimizer state, or AdamW silently restarts."""
    if not isinstance(saved, dict) or not saved.get('state'):
        return
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    missing = [names.get(id(parameter), '<unused parameter>')
               for group in optimizer.param_groups for parameter in group['params']
               if not optimizer.state.get(parameter)]
    if missing:
        raise RuntimeError('FSDP2 failed to restore optimizer state for: '
                           + ', '.join(sorted(missing)[:10]))


def restore_state(model, optimizer, state, lead):
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions, set_model_state_dict, set_optimizer_state_dict,
    )

    parameters = dict(model.named_parameters())
    saved = state['full']
    if parameters.keys() != saved.keys() or any(
            t.dtype != saved[name].dtype or t.shape != saved[name].shape
            for name, t in parameters.items()):
        raise ValueError('FSDP2 resume parameters do not match')
    # Portable KAI weights store tied parameters once. DCP's model state dict
    # includes each alias; restore all of them without requiring model buffers.
    keys = {id(param): name for name, param in parameters.items()}
    aliases = {name: saved[keys[id(param)]] for name, param in model.named_parameters(remove_duplicate=False)}
    options = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=False)
    incompat = set_model_state_dict(model, aliases if lead else {}, options=options)
    if incompat.unexpected_keys or set(incompat.missing_keys) & set(aliases):
        raise RuntimeError('FSDP2 failed to restore all parameter aliases')
    # DCP unflattens sequence-valued group hyperparameters as lists. Rebuild
    # the optimizer's tuple fields (e.g. AdamW betas), never touch tensor state.
    tuples = [tuple(k for k, value in group.items() if k != 'params' and isinstance(value, tuple))
              for group in optimizer.param_groups]
    with optimizer_backend(optimizer, next(model.parameters()).device):
        set_optimizer_state_dict(model, optimizer, state['optimizer'] if lead else {}, options=options)
    for fields, group in zip(tuples, optimizer.param_groups, strict=True):
        for key in fields:
            if isinstance(group.get(key), list):
                group[key] = tuple(group[key])
    verify_optimizer_state(model, optimizer, state['optimizer'])
