"""Define the fixed model and the execution options changed by each ablation."""
from .. import fsdp2, kernels
from ..arguments import CONTEXT_MODES

SINGLE_SEQUENCE = ('long-ce', 'lastkv', 'kernels', 'float8', 'cp')
GROUP_FOCUS = ('fsdp2', 'ddp', *CONTEXT_MODES)

MP = ('mp', 'mp-pipeline')
CHECKS = ('ce', 'checkpoint', 'transfer', 'kernels', 'parallel', 'packing', 'compile')
# Plan chooses mature distributed layouts; Verify's default scope is the
# execution optimizations. Keep the multi-card strategy group explicitly opt-in.
DEFAULT_CHECKS = tuple(group for group in CHECKS if group != 'parallel')
FEATURES = ('compile', 'checkpoint', 'activation-offload', 'ce', 'pipeline', 'packing', 'h2d', 'attention', 'fused-ops',
            'grad-copy', 'fsdp-keep', 'fsdp-accumulate', 'fsdp-prefetch')


def fixed_layout(args):
    return getattr(args, 'focus', None) == 'combo' or getattr(args, 'sweep', False)


def layout(args):
    """Select the same GPU inventory and worker layout for every arm."""
    if fixed_layout(args):
        return 'mp' if args.parallelism in MP else args.parallelism
    return getattr(args, 'focus', 'all')


def recipes(args, devices, config, precision):
    from kai_model import loss_config

    policy = loss_config.resolve(args)
    if policy['backend'] == 'cut' and precision != 'bf16':
        raise ValueError('Cut CE needs a BF16 GPU. Choose --loss-backend streamed or chunked.')
    if args.fused_ops == 'liger' and not kernels.installed('liger-kernel'):
        raise ValueError('Install compatible liger-kernel for --fused-ops liger')
    if args.attention_backend in kernels.FLASH and args.attention_backend not in kernels.for_model(
            config, precision, devices):
        raise ValueError(f'{args.attention_backend} is unavailable for this model, precision or device')
    packed = args.packing == 'bfd'
    from ..activations import split_policy, policy_key
    checkpoint, offload = split_policy(args.activation_checkpointing, getattr(args, 'activation_offload', None))
    recipe = dict(policy=policy, compile_mode=args.compile_mode,
                  checkpointing=policy_key(checkpoint, 'on' if offload else 'off'),
                  pipeline=args.parallelism == 'mp-pipeline', packed=packed, grouped=False,
                  h2d=args.h2d_prefetch, dense_attention=args.attention_backend, fused_ops=args.fused_ops,
                  world=len(devices) if args.parallelism in ('ddp', 'fsdp2') else 1,
                  batched_copy=bool(args.ddp_batched_grad_copy), fsdp_policy=args.fsdp_policy or 'full',
                  fsdp_depth=args.fsdp_prefetch_depth or 0)
    # The off state for "checkpoint" restores the trainer's full recomputation.
    # Hold the sample set and physical budget fixed when switching back to
    # padded BFD. Membership can change because a padded row costs its width.
    defaults = {'compile': ('compile_mode', 'off'),
                 'checkpoint': ('checkpointing', policy_key('full', 'on' if offload else 'off')),
                'ce': ('policy', dict(backend='standard')), 'pipeline': ('pipeline', False),
                'packing': ('packed', False), 'h2d': ('h2d', 'off'), 'attention': ('dense_attention', 'sdpa'),
                'fused-ops': ('fused_ops', 'torch'), 'grad-copy': ('batched_copy', False),
                'fsdp-prefetch': ('fsdp_depth', 0)}
    disabled = {feature: {key: value} for feature, (key, value) in defaults.items() if recipe[key] != value}
    if packed:
        disabled['packing']['grouped'] = True
    if offload:
        disabled['activation-offload'] = dict(checkpointing=checkpoint)
        if args.activation_checkpointing == 'offload' and 'checkpoint' in (args.ablate or ()):
            disabled['checkpoint'] = dict(checkpointing='full')
    keep, delay = fsdp2.keep_weights(recipe['fsdp_policy']), fsdp2.delay_sync(recipe['fsdp_policy'])
    if keep:
        disabled['fsdp-keep'] = dict(fsdp_policy='accumulate' if delay else 'full')
    if delay:
        disabled['fsdp-accumulate'] = dict(fsdp_policy='keep' if keep else 'full')
    if not disabled:
        raise ValueError('No active optimization to ablate. Choose e.g. --activation-checkpointing alternate.')
    selected = args.ablate or [key for key in FEATURES if key in disabled]
    controls = {}
    for feature in selected:
        if feature not in disabled:
            raise ValueError(f'--ablate {feature} requires that feature in the combined recipe')
        controls[feature] = {**recipe, **disabled[feature]}
    if not args.ablate and len(controls) > 1:
        plain = recipe.copy()
        for change in disabled.values():
            plain.update(change)
        if checkpoint != 'full' or offload:
            plain['checkpointing'] = 'full'
        plain['fsdp_policy'] = 'full'
        controls['overall'] = plain
    return recipe, controls


def validate_batches(recipe, spec):
    ranks = spec['ranks']
    if not all(ranks):
        raise ValueError('Increase --examples to give each rank a microbatch')
    if (recipe['pipeline'] or recipe['h2d'] == 'on' or fsdp2.delay_sync(recipe['fsdp_policy'])
            or recipe['batched_copy']) and min(map(len, ranks)) < 2:
        raise ValueError('This combination needs at least two microbatches per rank. Increase --examples.')


def modified_backbone(args):
    return (args.architecture != 'dense' or args.block_attnres or args.gated_residual or args.esc
            or args.s0 or args.ple or args.mtp)


def model_options(args, config):
    from ..planning import hardware, recipes

    settings = hardware.architecture_for(args, config.get('num_hidden_layers'))
    return recipes.model_options(args, dict(architecture=settings, config=config))
