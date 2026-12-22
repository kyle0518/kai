"""Serializable KAI architecture settings. The Kaggle builder uses only the stdlib."""
# Keep the stored identity distinct from retired checkpoints labeled 'loop'.
ARCHITECTURES = ('dense', 'dualloop')
PUBLIC_ARCHITECTURES = ('dense', 'loop')
PUBLIC_RECURRENT = ('loop',)


def public_architecture(value):
    # Hidden spelling compatibility for existing commands; help only shows Loop.
    return 'loop' if value == 'dualloop' else value

DUAL_LOOP_CORES = (tuple(range(8, 12)), tuple(range(12, 16)))
DUAL_LOOP_LAYERS = (*DUAL_LOOP_CORES[0], *DUAL_LOOP_CORES[1])
DUAL_LOOP_STEPS = 2
RECURRENT = ('dualloop',)


def architecture_settings(architecture='dense', layers=None, repeats=None, experts=None, *, gated_residual=False):
    if type(gated_residual) is not bool:
        raise ValueError('Invalid gated residual setting')
    if architecture == 'loop':
        architecture = 'dualloop'
    if architecture not in ARCHITECTURES:
        raise ValueError(f'architecture must be one of {PUBLIC_ARCHITECTURES}')
    if layers is None:
        layers = DUAL_LOOP_LAYERS if architecture == 'dualloop' else ()
    elif isinstance(layers, str):
        fields = layers.split(',')
        if not all(field.strip().isdigit() and field.strip().isascii() for field in fields):
            raise ValueError('architecture layers must be comma-separated nonnegative indices')
        layers = [int(field) for field in fields]
    if not isinstance(layers, (tuple, list)) or any(type(x) is not int or x < 0 for x in layers):
        raise ValueError('architecture layers must be nonnegative integers')
    layers = list(layers)
    if layers != sorted(set(layers)):
        raise ValueError('architecture layers must be distinct and ascending')
    if architecture == 'dense' and layers:
        raise ValueError('dense does not take architecture layers')
    if architecture != 'dense' and not layers:
        raise ValueError(f'{architecture} needs at least one selected layer')
    if repeats is None:
        repeats = DUAL_LOOP_STEPS if architecture == 'dualloop' else 1
    if experts is None:
        experts = 1
    if type(repeats) is not int or (architecture not in RECURRENT and repeats != 1):
        raise ValueError('Only recurrent architectures repeat layers; other architectures use one pass')
    if architecture == 'dualloop' and (tuple(layers), repeats) != (DUAL_LOOP_LAYERS, DUAL_LOOP_STEPS):
        raise ValueError('Loop fixes two independent cores 8–11 and 12–15, with two passes each')
    if type(experts) is not int or experts != 1:
        raise ValueError('Dense and Loop do not use multiple experts')
    settings = dict(version=1, architecture=architecture, layers=layers, repeats=repeats, experts=experts)
    # Preserve exact metadata/signatures when disabled.
    if gated_residual:
        settings['gated_residual'] = True
    return settings


def add_gated_residual_option(parser):
    parser.add_argument('--gated-residual', action='store_true',
                        help='gate the Attention/GDN and MLP residual writebacks in all 24 Qwen3.5 layers')
