"""Native PyTorch FSDP2 for full-weight single-node CPT/SFT."""
def wrap(model, device, group, dtype, offload):
    import torch
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

    mesh = init_device_mesh(device.type, (group.size,))
    precision = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32) \
        if dtype == torch.bfloat16 else MixedPrecisionPolicy()
    options = dict(mesh=mesh, mp_policy=precision, reshard_after_forward=True)
    if offload:
        options['offload_policy'] = CPUOffloadPolicy()
    decoder = model.model
    decoder._lai_fsdp_device = device
    core = set(getattr(decoder, 'core', ()))
    for index, layer in enumerate(decoder.layers):
        if index not in core:
            fully_shard(layer, **options)
        else:
            # LoopRes bypasses the decoder layer's forward. These are the two
            # real module calls per visit, so collectives follow the actual graph.
            fully_shard(layer.mlp, **options)
            attention = layer.linear_attn if layer.block_type == 'linear_attention' else layer.self_attn
            fully_shard(attention, **options)
    # The root owns the tied token embedding and LM head, the residual queries,
    # and the core norms. Never shard the two aliases in separate groups.
    fully_shard(model, **options)
    if model.config.tie_word_embeddings and model.lm_head.weight is not decoder.embed_tokens.weight:
        raise RuntimeError('FSDP2 lost Qwen input/output weight tying')
    model._lai_fsdp2 = True
    # The FSDP2 mixed precision policy already casts gathered parameters.
    model._lai_amp = None
    return model


def local_elements(model):
    return sum(p.to_local().numel() for p in model.parameters())


def portable_state(model, optimizer, lead):
    """All ranks call; only rank 0 gets ordinary CPU tensors for the one-file checkpoint."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict

    weights, optim = get_state_dict(model, optimizer,
                                   options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    return ({name: weights[name] for name, _ in model.named_parameters()}, optim) if lead else (None, None)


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
    # Portable Lai weights store tied parameters once. DCP's model state dict
    # includes each alias; restore all of them without requiring model buffers.
    keys = {id(param): name for name, param in parameters.items()}
    aliases = {name: saved[keys[id(param)]] for name, param in model.named_parameters(remove_duplicate=False)}
    options = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=False)
    incompat = set_model_state_dict(model, aliases if lead else {}, options=options)
    if incompat.unexpected_keys or set(incompat.missing_keys) & set(aliases):
        raise RuntimeError('FSDP2 failed to restore all parameter aliases')
    set_optimizer_state_dict(model, optimizer, state['optimizer'] if lead else {}, options=options)
