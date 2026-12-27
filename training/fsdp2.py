"""Native PyTorch FSDP2 for full-weight single-node CPT/SFT."""
from contextlib import contextmanager


POLICIES = ('full', 'keep', 'accumulate', 'keep-accumulate')


def keep_weights(policy):
    return policy in ('keep', 'keep-accumulate')


def delay_sync(policy):
    return policy in ('accumulate', 'keep-accumulate')


def configure(model, args, hardware, saved):
    prior = (saved or {}).get('fsdp_policy', 'full')
    policy = getattr(args, 'fsdp_policy', None) or prior
    if policy not in POLICIES or (saved and policy != prior):
        raise ValueError('FSDP2 communication policy must match the checkpoint')
    if policy != 'full' and getattr(args, 'fsdp_cpu_offload', False):
        raise ValueError('FSDP2 CPU offload requires --fsdp-policy full')
    model._kai_fsdp_policy = hardware['fsdp_policy'] = policy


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
    set_optimizer_state_dict(model, optimizer, state['optimizer'] if lead else {}, options=options)
    verify_optimizer_state(model, optimizer, state['optimizer'])
