"""Bounded prepared-data sampling and reproducible synthetic batch shapes."""
from itertools import islice
import json
from pathlib import Path
import random


def prepared_shapes(args, revision):
    """Sample a bounded prefix for timing. No full-corpus scan, cache build or data audit."""
    from .. import cpt, cpt_tokens, prepare_sft, qwen
    from ..engine.examples import encode

    tokenizer = qwen.load_tokenizer(args.model, revision)
    limit = args.max_length
    with (Path(args.data) / 'train.jsonl').open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            if args.stage == 'sft':
                example = encode(tokenizer, prepare_sft.messages(row))
                if example.length > limit:
                    raise ValueError('Sampled SFT row exceeds --max-length. Increase the limit.')
                yield example.length, len(example.target)
            else:
                eod = cpt_tokens._eod(tokenizer)
                tokens = tokenizer.encode(row['text'], add_special_tokens=False, truncation=False, verbose=False)
                if not tokens or eod in tokens:
                    raise ValueError('Empty document or unexpected document separator')
                for block in cpt.windows([eod, *tokens, eod], limit):
                    yield len(block), len(block) - 1


def configure_combo_workload(args, *, world, layout, varied, selected):
    """Resolve default examples and quick shapes before fitting a candidate."""
    if args.examples is not None:
        return
    if getattr(args, 'sweep', False):
        pair = 'transfer' in selected or 'parallel' in selected or layout in ('ddp', 'fsdp2')
        args.examples = (4 if varied or args.data else 2 if pair else 1) * world
        if (getattr(args, 'quick_verify', False) and varied and not args.data
                and getattr(args, 'synthetic_shapes', None) != 'fixed' and args.batch_size == 1):
            args._quick_shape_ranks = world
    elif args.kai and args._combo_auto and not args.data and args.packing != 'bfd':
        args.examples = args.batch_size * world * (2 if args.h2d_prefetch == 'on' else 1)
    else:
        args.examples = max(4, 2 * args.batch_size * world)


def fixed_workload(args, *, combo, varied):
    requested = getattr(args, 'synthetic_shapes', None)
    return (requested == 'fixed' or requested is None and combo and not varied
            and not args.data and args.packing != 'bfd')


def shapes(args, revision, *, fixed=False):
    if args.data:
        pool = list(islice(prepared_shapes(args, revision), max(64, args.examples)))
        picked = random.Random(42).sample(pool, min(len(pool), args.examples))
        return [[i, n, t] for i, (n, t) in enumerate(picked)]
    result = []
    for i in range(args.examples):
        if ranks := getattr(args, '_quick_shape_ranks', None):
            num, den = ((1, 1), (3, 8), (1, 3), (1, 8))[(i // ranks) % 4]
            length = max(4, args.max_length * num // den)
        else:
            length = max(4, args.max_length * (4, 3, 1, 2)[i % 4] // 4)
        if fixed:
            length = args.max_length
        result.append([i, length, length - 1 if args.stage == 'cpt' else length // 2])
    return result


def spec_for(rows, world, packed, budget, prepared, *, grouped=False, bucket=False, batch_size=2):
    from ..token_batching import assign_ranks, length_buckets, padded_bfd_indices
    from ..variable import pack_indices

    if packed or grouped or bucket:
        group = (length_buckets if bucket else padded_bfd_indices if grouped else pack_indices)
        groups = group([n - 1 for _, n, _ in rows], budget)
    else:
        groups = [list(range(i, min(i+batch_size, len(rows)))) for i in range(0, len(rows), batch_size)]
    batches = [[rows[i] for i in batch] for batch in groups]
    if packed or grouped or bucket:
        assignment = assign_ranks(groups, [n - 1 for _, n, _ in rows],
                                  [t for _, _, t in rows], world, padded=grouped or bucket)
        ranks = [[] for _ in range(world)]
        for batch, rank in zip(batches, assignment, strict=True):
            ranks[rank].append(batch)
    else:
        ranks = [batches[i::world] for i in range(world)]
    return dict(kind='prepared-lengths' if prepared else 'ragged-synthetic',
                grouping=('length-v1' if bucket else 'physical-bfd-v1' if grouped else 'bfd' if packed else 'fixed'),
                packing='bfd' if packed else 'off', token_budget=budget if packed or grouped or bucket else None,
                ranks=ranks, examples=len(rows),
                effective_tokens=sum(n - 1 for _, n, _ in rows), supervised_tokens=sum(t for _, _, t in rows))


def padded_positions(spec):
    return sum(len(batch) * max(n - 1 for _, n, _ in batch)
               for rank in spec['ranks'] for batch in rank)

def batch_shapes(spec):
    """Actual decoder input rectangle of each microbatch, per rank."""
    packed = spec['packing'] == 'bfd'
    return [[(1, sum(n - 1 for _, n, _ in batch)) if packed
             else (len(batch), max(n - 1 for _, n, _ in batch))
             for batch in rank] for rank in spec['ranks']]


def same_groups(left, right):
    """Identical per-rank memberships, even if singleton order changed."""
    def groups(spec):
        return [sorted(tuple(sorted(row[0] for row in batch)) for batch in rank)
                for rank in spec['ranks']]
    return groups(left) == groups(right)
