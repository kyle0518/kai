"""Portable training-only index for Lai's shared exact bigram and trigram tables."""
from collections import Counter
from hashlib import sha256
from heapq import nsmallest
import json

DEFAULT_GROUPS = (1, 3, 5)
ROWS = 65536
WIDTH = 64
TOKEN_BITS = 18
TOKEN_LIMIT = 1 << TOKEN_BITS
VERSION = 1


def groups(value):
    if isinstance(value, str):
        try:
            value = tuple(int(part) for part in value.split(','))
        except ValueError as error:
            raise ValueError('PLE groups must be comma-separated integers from 1 to 6') from error
    if (not isinstance(value, (list, tuple)) or not value
            or any(type(i) is not int or not 1 <= i <= 6 for i in value)
            or tuple(value) != tuple(sorted(set(value)))):
        raise ValueError('PLE groups must be distinct ascending integers from 1 to 6')
    return tuple(value)


def layers(selected):
    return tuple(4 * group - 1 for group in groups(selected))


def add_options(parser, argparse):
    parser.add_argument('--ple', action=argparse.BooleanOptionalAction, default=None,
                        help='add Lai exact bigram/trigram embeddings and gated PLE for full CPT/SFT')
    parser.add_argument('--ple-groups', default=None,
                        help='one-based hybrid groups receiving PLE after attention (default: 1,3,5)')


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
            or type(index['version']) is not int or index['version'] != VERSION):
        raise ValueError('Invalid Lai PLE checkpoint index')
    selected = groups(index['groups'])
    for name, bits, limit in (('excluded', TOKEN_BITS, TOKEN_LIMIT),
                              ('bigram', 2 * TOKEN_BITS, ROWS), ('trigram', 3 * TOKEN_BITS, ROWS)):
        seq = index[name]
        if (not isinstance(seq, list) or len(seq) > limit
                or any(type(x) is not int or not 0 <= x < (1 << bits) for x in seq)
                or seq != sorted(set(seq))):
            raise ValueError(f'Invalid Lai PLE checkpoint {name} keys')
    digest = sha256(json.dumps(index, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(version=VERSION, groups=list(selected), layers=list(layers(selected)), rows_per_order=ROWS,
                width_per_order=WIDTH, bigram_keys=len(index['bigram']), trigram_keys=len(index['trigram']),
                index_sha256=digest)


def from_checkpoint(state):
    index = state.get('ple_index')
    configured = state['signature'].get('ple')
    if (index is None) != (configured is None) or (index is not None and metadata(index) != configured):
        raise ValueError('Lai PLE checkpoint index and signature disagree')
    return index


def supports(args):
    return args.stage in ('cpt', 'sft') and args.method == 'full' and args.device in ('cpu', 'cuda')


def resolve(args, rows, tokenizer, parent, group=None):
    """Reuse the saved index on resume/transfer; DDP counts it just once."""
    import torch

    requested = getattr(args, 'ple', None)
    selected = getattr(args, 'ple_groups', None)
    path = args.resume if args.resume else (
        args.init_full / 'checkpoint.pt' if parent and parent.get('ple') else None)
    source = torch.load(path, map_location='cpu', mmap=True, weights_only=True) if path else None
    saved = from_checkpoint(source) if source is not None else None
    if saved is not None and (requested is False or
                              selected is not None and groups(selected) != tuple(saved['groups'])):
        raise ValueError('Cannot change or disable PLE groups on resume or stage transfer')
    enabled = saved is not None or requested is True
    if args.resume and requested and saved is None:
        raise ValueError('Cannot change architecture on resume; use a fresh run or SFT --init-full to add PLE')
    if not enabled:
        if selected is not None:
            raise ValueError('--ple-groups requires --ple or a PLE parent')
        return None
    if (not supports(args) or args.architecture_config['architecture'] not in ('dense', 'dualloop')):
        raise ValueError('PLE supports full Dense/Loop CPT and SFT on CPU or CUDA')
    if getattr(args, 'mp_pipeline', None) is True:
        raise ValueError('PLE uses serial MP; choose --parallelism mp instead of mp-pipeline')
    args.mp_pipeline = False
    if saved is not None:
        return saved
    selected = groups(selected if selected is not None else DEFAULT_GROUPS)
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
