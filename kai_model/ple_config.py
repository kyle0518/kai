"""Portable training-only index for KAI's shared exact bigram and trigram tables."""
from collections import Counter
from hashlib import sha256
from heapq import nsmallest
import json

DEFAULT_GROUPS = (1, 3, 5)
ROWS = 262_144
WIDTH = 64
TOKEN_BITS = 18
TOKEN_LIMIT = 1 << TOKEN_BITS
VERSION = 2
# The trained index version fixes the embedding shape, even if only a few rows
# were populated. The v1 vocabulary/digest stay unchanged on resume or transfer.
ROWS_BY_VERSION = {1: 65_536, VERSION: ROWS}


def default_groups(depth, width=None):
    """Return one-based PLE groups.

    With no ``width`` this retains the historical nearest-thirds placement
    used by old callers and MoE checkpoints. Fresh Dense callers pass the
    resolved Loop width (or use :func:`default_dense_groups`) to place readers
    at the input, thinking-core start, and thinking-core end boundaries.
    """
    if depth < 24 or depth % 4:
        raise ValueError('PLE requires at least 24 layers in complete 3+1 groups')
    if width is None:
        count = depth // 4
        return tuple(1 + (i * count + 1) // 3 for i in range(3))
    from .architecture_config import loop_boundaries

    return tuple(1 + layer // 4 for layer in loop_boundaries(depth, width))


def default_dense_groups(depth, width=8, layers=None):
    """Fresh Dense three-stage placement; saved indexes never use this helper.

    If an explicit serialized interval is supplied, its actual boundaries are
    used rather than recentering a noncanonical but valid saved layout.
    """
    if layers is not None:
        from .architecture_config import cores_from_layers

        cores = cores_from_layers(layers, depth)
        selected = [layer for core in cores for layer in core]
        boundaries = (0, selected[0], selected[-1] + 1)
        return tuple(1 + layer // 4 for layer in boundaries)
    return default_groups(depth, width)


def default_for_model(depth, model_type=None, width=8, layers=None):
    """Keep MoE's legacy default while giving Dense the three-stage rule."""
    if model_type == 'qwen3_5_moe_text':
        return default_groups(depth)
    return default_dense_groups(depth, width, layers=layers)


def groups(value):
    if isinstance(value, str):
        try:
            value = tuple(int(part) for part in value.split(','))
        except ValueError as error:
            raise ValueError('PLE groups must be comma-separated integers from 1 to 16') from error
    if (not isinstance(value, (list, tuple)) or not value
            or any(type(i) is not int or not 1 <= i <= 16 for i in value)
            or tuple(value) != tuple(sorted(set(value)))):
        raise ValueError('PLE groups must be distinct ascending integers from 1 to 16')
    return tuple(value)


def layers(selected, version=VERSION):
    # v1 readers follow full attention; fresh layouts follow the first DeltaNet.
    offset = 3 if version == 1 else 0
    return tuple(4 * (group - 1) + offset for group in groups(selected))


def add_options(parser):
    parser.add_argument('--ple', action='store_true',
                        help='add KAI exact bigram/trigram embeddings and gated PLE for full CPT/SFT')
    parser.add_argument('--ple-groups', default=None,
                        help='one-based groups receiving PLE after the first DeltaNet (default: automatic three-stage Dense boundaries)')


def build(rows, tokenizer, selected):
    """Use only the training Examples, excluding boundaries and unseen target tokens."""
    excluded = sorted({x for x in (*getattr(tokenizer, 'all_special_ids', ()),
                                    tokenizer.eos_token_id, tokenizer.pad_token_id)
                       if x is not None})
    if any(type(x) is not int or not 0 <= x < TOKEN_LIMIT for x in excluded):
        raise ValueError('PLE expects Qwen token and special IDs below 2**18')
    stop = set(excluded)
    bigrams, trigrams = Counter(), Counter()
    for i in range(len(rows)):
        row = rows[i]
        last = previous = None
        for current in (*row.prompt, *row.target[:-1]):
            if not 0 <= current < TOKEN_LIMIT:
                raise ValueError('PLE expects Qwen token IDs below 2**18')
            if current in stop:
                last = previous = None
                continue
            if last is not None:
                bigrams[(last << TOKEN_BITS) | current] += 1
                if previous is not None:
                    trigrams[(previous << (2 * TOKEN_BITS)) | (last << TOKEN_BITS) | current] += 1
            previous, last = last, current
    # Frequency descending, token tuple ascending for deterministic ties.
    top = lambda counts: sorted(nsmallest(ROWS, counts, key=lambda k: (-counts[k], k)))
    index = dict(version=VERSION, groups=list(groups(selected)), excluded=excluded,
                 bigram=top(bigrams), trigram=top(trigrams))
    if not index['bigram']:
        raise ValueError('PLE needs at least one valid bigram in the training windows')
    return index


def metadata(index):
    if (not isinstance(index, dict) or set(index) != {'version', 'groups', 'excluded', 'bigram', 'trigram'}
            or type(index['version']) is not int or index['version'] not in ROWS_BY_VERSION):
        raise ValueError('Invalid KAI PLE checkpoint index')
    selected = groups(index['groups'])
    rows = ROWS_BY_VERSION[index['version']]
    for name, bits, limit in (('excluded', TOKEN_BITS, TOKEN_LIMIT),
                              ('bigram', 2 * TOKEN_BITS, rows), ('trigram', 3 * TOKEN_BITS, rows)):
        seq = index[name]
        if (not isinstance(seq, list) or len(seq) > limit
                or any(type(x) is not int or not 0 <= x < (1 << bits) for x in seq)
                or seq != sorted(set(seq))):
            raise ValueError(f'Invalid KAI PLE checkpoint {name} keys')
    digest = sha256(json.dumps(index, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(version=index['version'], groups=list(selected), layers=list(layers(selected, index['version'])), rows_per_order=rows,
                width_per_order=WIDTH, bigram_keys=len(index['bigram']), trigram_keys=len(index['trigram']),
                index_sha256=digest)


def from_checkpoint(state):
    index = state.get('ple_index')
    configured = state['signature'].get('ple')
    if (index is None) != (configured is None) or (index is not None and metadata(index) != configured):
        raise ValueError('KAI PLE checkpoint index and signature disagree')
    return index


def supports(args):
    return args.stage in ('cpt', 'sft') and args.method == 'full' and args.device in ('cpu', 'cuda')


def resolve(args, rows, tokenizer, parent, group=None, *, best_index=None):
    """Reuse a verified best index or the saved resume/transfer index before counting fresh keys."""
    import torch

    requested = getattr(args, 'ple', False)
    selected = getattr(args, 'ple_groups', None)
    if not requested:
        if selected is not None:
            raise ValueError('--ple-groups requires --ple')
        return None
    path = args.resume if args.resume else (
        args.init_full / 'checkpoint.pt' if parent and parent.get('ple') else None)
    source = torch.load(path, map_location='cpu', mmap=True, weights_only=True) if path else None
    saved = from_checkpoint(source) if source is not None else best_index
    if saved is not None and selected is not None and groups(selected) != tuple(saved['groups']):
        raise ValueError('Cannot change the trained PLE groups on resume, stage transfer or --restore-best')
    if args.resume and saved is None:
        raise ValueError('Checkpoint was trained without --ple; omit it to resume')
    if (not supports(args) or args.architecture_config['architecture'] not in ('dense', 'dualloop')):
        raise ValueError('PLE supports full Dense/Loop CPT and SFT on CPU or CUDA')
    if getattr(args, 'mp_pipeline', None) is True:
        raise ValueError('PLE uses serial MP; choose --parallelism mp instead of mp-pipeline')
    args.mp_pipeline = False
    if saved is not None:
        return saved
    depth = args._kai_depth
    architecture = args.architecture_config
    width = (len(architecture.get('layers', ()))
             if architecture.get('architecture') == 'dualloop' else 8)
    default = default_for_model(depth, getattr(args, '_kai_model_type', None), width,
                                architecture.get('layers') if architecture.get('architecture') == 'dualloop' else None)
    selected = groups(selected if selected is not None else default)
    if max(selected) > depth // 4:
        raise ValueError(f'PLE group exceeds the {depth // 4} groups of this backbone')
    if group is None:
        return build(rows, tokenizer, selected)
    import torch.distributed as dist

    info = [None]
    if group.rank == 0:
        try:
            info[0] = build(rows, tokenizer, selected)
        except (ValueError, OSError) as error:
            info[0] = str(error)
    dist.broadcast_object_list(info, src=0)
    if isinstance(info[0], str):
        raise ValueError(info[0])
    return info[0]
