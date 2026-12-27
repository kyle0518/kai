"""Serializable KAI architecture settings."""
# Keep the stored identity distinct from retired checkpoints labeled 'loop'.
ARCHITECTURES = ('dense', 'dualloop')
PUBLIC_ARCHITECTURES = ('dense', 'loop')
PUBLIC_RECURRENT = ('loop',)
DEFAULT_LOOP_LAYERS = 8
LOOP_GROUP_SIZE = 4
DEFAULT_LOOP_LORA_RANK = 8
LOOP_LORA_VERSION = 3


def stored_lora_version(settings):
    """Unversioned LoRA checkpoints target only Full Attention o_proj."""
    return settings.get('loop_lora_version', 1 if settings.get('loop_lora') else None)


def validate_loop_lora_rank(rank):
    if type(rank) is not int or rank < 1:
        raise ValueError('Loop LoRA rank must be a positive integer')
    return rank


def public_architecture(value):
    # Hidden spelling compatibility for existing commands; help only shows Loop.
    return 'loop' if value == 'dualloop' else value


def validate_loop_layers(value):
    """Validate the public central Loop width before a model depth is known."""
    if type(value) is not int or value < 8 or value % LOOP_GROUP_SIZE:
        raise ValueError('Loop layers must be an integer multiple of 4 and at least 8')
    return value


def _split_width(width):
    """Split a width into complete groups; B gets an odd extra group.

    There are always exactly two cores (and therefore two gates).  Keeping
    this rule in one place is important because the historical flat
    ``layers`` serialization does not store a separate A/B boundary.
    """
    groups = width // LOOP_GROUP_SIZE
    a_groups = max(1, groups // 2)
    return a_groups * LOOP_GROUP_SIZE, width - a_groups * LOOP_GROUP_SIZE


def loop_cores(depth, width=DEFAULT_LOOP_LAYERS):
    """Return two contiguous central cores made of complete 3+1 groups.

    The pre/post segments differ by at most one group; ties place the core
    towards the input. A and B are both variable-length cores. If the width
    has an odd number of groups, B receives the extra group. The default
    width reproduces the original 8-layer (4+4) layout.
    """
    if type(depth) is not int or depth < 24 or depth % LOOP_GROUP_SIZE:
        raise ValueError('Loop requires at least 24 layers in complete 3+1 groups')
    width = validate_loop_layers(width)
    if width > depth - 2 * LOOP_GROUP_SIZE:
        raise ValueError('Loop core must leave at least one 3+1 group before and after it')
    start = ((depth - width) // (2 * LOOP_GROUP_SIZE)) * LOOP_GROUP_SIZE
    a_width, _ = _split_width(width)
    a_end = start + a_width
    return tuple(range(start, a_end)), tuple(range(a_end, start + width))


def _flatten(cores):
    return sum(cores, ())


# Compatibility aliases for callers of the original fixed-depth API.
DUAL_LOOP_CORES = loop_cores(24)
DUAL_LOOP_LAYERS = _flatten(DUAL_LOOP_CORES)


def _coerce_layers(layers):
    if isinstance(layers, str):
        fields = layers.split(',')
        if not all(field.strip().isdigit() and field.strip().isascii() for field in fields):
            raise ValueError('architecture layers must be comma-separated nonnegative indices')
        layers = [int(field) for field in fields]
    if not isinstance(layers, (tuple, list)) or any(type(x) is not int or x < 0 for x in layers):
        raise ValueError('architecture layers must be nonnegative integers')
    layers = list(layers)
    if layers != sorted(set(layers)):
        raise ValueError('architecture layers must be distinct and ascending')
    return layers


def cores_from_layers(layers, depth=None):
    """Deserialize saved layers structurally, without applying new defaults.

    A checkpoint's selected interval is authoritative. In particular, resume
    must not silently move an old interval just because fresh defaults have
    changed. Only the deterministic A/B split is reconstructed from its width.
    """
    layers = _coerce_layers(layers)
    width = len(layers)
    valid = (width >= 8 and width % LOOP_GROUP_SIZE == 0
             and bool(layers) and layers[0] >= LOOP_GROUP_SIZE
             and layers[0] % LOOP_GROUP_SIZE == 0
             and layers == list(range(layers[0], layers[0] + width)))
    if valid and depth is not None:
        if type(depth) is not int or depth < 24 or depth % LOOP_GROUP_SIZE:
            valid = False
        else:
            # Keep non-empty, complete-group prefix and suffix segments. Do
            # not require the saved interval to equal a newly generated one.
            valid = layers[-1] < depth - LOOP_GROUP_SIZE
    if not valid:
        raise ValueError('Loop needs two central 3+1 groups, with two passes each')
    a_width, _ = _split_width(width)
    return tuple(layers[:a_width]), tuple(layers[a_width:])


def loop_boundaries(depth, width=DEFAULT_LOOP_LAYERS):
    """Return zero-based PLE boundaries: input, core start, and core end+1."""
    cores = loop_cores(depth, width)
    return 0, cores[0][0], cores[-1][-1] + 1


DUAL_LOOP_STEPS = 2
RECURRENT = ('dualloop',)


def hybrid_depth(decoder):
    depth = len(decoder.layers)
    group = ['linear_attention'] * 3 + ['full_attention']
    if depth < 24 or depth % 4 or list(decoder.config.layer_types) != group * (depth // 4):
        raise ValueError('Expected at least 24 stock Qwen3.5 layers in complete 3+1 hybrid groups')
    return depth


def architecture_settings(architecture='dense', layers=None, repeats=None, experts=None, *,
                          gated_residual=False, esc=False, block_attnres=False, s0=False, depth=None, loop_layers=None,
                          loop_lora=False, loop_lora_rank=None, loop_lora_version=None, lastkv_chunk_size=None):
    if type(s0) is not bool:
        raise ValueError('Invalid S0 setting')
    if type(block_attnres) is not bool:
        raise ValueError('Invalid Block AttnRes setting')
    if type(esc) is not bool:
        raise ValueError('Invalid embedding skip setting')
    if type(gated_residual) is not bool:
        raise ValueError('Invalid gated residual setting')
    if architecture == 'loop':
        architecture = 'dualloop'
    if architecture not in ARCHITECTURES:
        raise ValueError(f'architecture must be one of {PUBLIC_ARCHITECTURES}')
    if type(loop_lora) is not bool:
        raise ValueError('Invalid Loop LoRA setting')
    if loop_lora_rank is not None and not loop_lora:
        raise ValueError('--loop-lora-rank requires --loop-lora')
    if loop_lora_version is not None and (not loop_lora or type(loop_lora_version) is not int
                                          or loop_lora_version not in (1, 2, LOOP_LORA_VERSION)):
        raise ValueError('Invalid Loop LoRA version')
    if loop_lora and architecture != 'dualloop':
        raise ValueError('--loop-lora requires --loop')
    if loop_layers is not None:
        loop_layers = validate_loop_layers(loop_layers)
        if architecture != 'dualloop':
            raise ValueError('--loop-layers requires Loop')
    if layers is None:
        if architecture == 'dualloop':
            width = DEFAULT_LOOP_LAYERS if loop_layers is None else loop_layers
            # A provisional depth lets CLI parsing precede model config loading.
            # The trainer re-resolves this layout with the actual depth later.
            layout_depth = depth if depth is not None else max(24, width + 2 * LOOP_GROUP_SIZE)
            layers = list(_flatten(loop_cores(layout_depth, width)))
        else:
            layers = []
    else:
        layers = _coerce_layers(layers)
        if loop_layers is not None and len(layers) != loop_layers:
            raise ValueError('Loop layers and --loop-layers width disagree')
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
    if architecture == 'dualloop':
        if repeats != DUAL_LOOP_STEPS:
            raise ValueError('Loop needs two central 3+1 groups, with two passes each')
        cores_from_layers(layers, depth)
    if type(experts) is not int or experts != 1:
        raise ValueError('Dense and Loop do not use multiple experts')
    settings = dict(version=1, architecture=architecture, layers=layers, repeats=repeats, experts=experts)
    # Preserve exact metadata/signatures when disabled.
    if gated_residual:
        settings['gated_residual'] = True
    if loop_lora:
        settings['loop_lora'] = True
        if loop_lora_version != 1:
            settings['loop_lora_version'] = loop_lora_version or LOOP_LORA_VERSION
        settings['loop_lora_rank'] = (DEFAULT_LOOP_LORA_RANK if loop_lora_rank is None
                                      else validate_loop_lora_rank(loop_lora_rank))
    if s0:
        settings['s0'] = True
    if block_attnres:
        settings['block_attnres'] = True
    if esc:
        settings['esc'] = True
    if lastkv_chunk_size is not None:
        if type(lastkv_chunk_size) is not int or lastkv_chunk_size < 2:
            raise ValueError('--lastkv-chunk-size must be an integer of at least 2')
        settings['lastkv_chunk_size'] = lastkv_chunk_size
    return settings


def add_residual_options(parser):
    parser.add_argument('--s0', action='store_true',
                        help='jointly train a zero-initialized recurrent state per Gated DeltaNet layer')
    parser.add_argument('--block-attnres', action='store_true',
                        help='add zero-gated attention over completed four-layer groups at block boundaries')
    parser.add_argument('--esc', action='store_true',
                        help='add a zero-initialized embedding skip before each physical layer on its first visit')
    parser.add_argument('--gated-residual', action='store_true',
                        help='gate the Attention/GDN and MLP residual writebacks in all Qwen3.5 layers')
