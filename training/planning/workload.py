"""Reproduce decoder and supervision shapes without sending text or token IDs to workers."""
from dataclasses import replace
from types import SimpleNamespace
import random

from .. import token_batching


def synthetic_lengths(args, count):
    length = args.max_length
    targets = length - (max(1, length // 2) if args.stage == 'sft' else 1)
    return (length,) * count, (targets,) * count


def workload(args, *, world, accumulation, microbatches, prepared=None, matched=False):
    policy = token_batching.policy_from_args(
        SimpleNamespace(**{**vars(args), 'gradient_accumulation': accumulation}), world)
    length = args.max_length
    cap = world * microbatches
    if prepared is None:
        count = (max(1, policy.token_budget // (length - 1)) if policy else args.batch_size) * cap
        lengths, supervised = synthetic_lengths(args, count)
    else:
        lengths, supervised = prepared
    if not lengths:
        raise ValueError('No training examples available for layout trials')
    if matched:
        # Measure every sampled row once, regardless of how many bins it takes.
        cap = len(lengths)
        microbatches = (cap + world - 1) // world
    if policy:
        dataset = SimpleNamespace(example_lengths=lambda: lengths, supervised_lengths=lambda: supervised)
        # Resolve the local budget with the real accumulation first. Only
        # shorten the group size so trials use the trainer's rank balancing.
        plan = token_batching.build_epoch_plan(
            dataset, replace(policy, accumulation=microbatches), world=world, epoch=0)
        bins = list(plan.bins[:cap])
        ranks = [list(plan.rank_bins(0, r)) for r in range(world)]
    else:
        order = list(range(len(lengths)))
        random.Random(getattr(args, 'seed', 42)).shuffle(order)
        size = args.batch_size
        bins = [order[i:i+size] for i in range(0, min(len(order), cap * size), size)]
        ranks = [bins[r::world] for r in range(world)]
    # Matched indices refer only to positions in the private sample. Give
    # each row identical token IDs even when its batch and rank change.
    ids = {i: i for i in range(len(lengths))} if matched else {
        index: pos for pos, index in enumerate(i for b in bins for i in b)}
    shapes = [[[[ids[i], lengths[i], supervised[i]] for i in b] for b in rank] for rank in ranks]
    physical = sum(len(b) * max(lengths[i] - 1 for i in b) for b in bins)
    valid = sum(lengths[i] - 1 for i in ids)
    return dict(kind='prepared-lengths' if prepared else 'fixed-synthetic',
                microbatches=len(bins), sequences_per_batch=len(ids) / len(bins),
                padding_ratio=0.0 if policy and policy.packing else 1 - valid / physical,
                packing='bfd' if policy and policy.packing else 'off',
                token_budget=policy.token_budget if policy else None, ranks=shapes,
                examples=len(ids), effective_tokens=valid,
                supervised_tokens=sum(supervised[i] for i in ids))


def synthetic_targets(index, length, vocab_size):
    """The same global row has identical tokens regardless of the number of replicas."""
    rng = random.Random(371 + index)
    return [rng.randrange(1, vocab_size) for _ in range(length - 1)]


def materialize(spec, rank, vocab_size, *, ple=False, reader=None):
    from ..engine.examples import Example

    def generate(record):
        index, length, targets = record
        if not 1 <= targets < length:
            raise ValueError('Invalid supervision shape in training trial')
        tokens = reader(index) if reader is not None else [1] + synthetic_targets(index, length, vocab_size)
        return Example(tokens[:-targets], tokens[-targets:])

    shards = spec['ranks']
    packing = spec['packing'] == 'bfd'
    def convert(batch):
        rows = [generate(item) for item in batch]
        if packing:
            return token_batching.materialize(rows, (range(len(rows)),), packing=True)[0]
        return rows

    rows = [convert(batch) for batch in shards[rank]]
    missing = max(map(len, shards)) - len(rows)
    fallback = convert(next(batch for shard in shards for batch in shard)) if missing else None
    rows.extend([None] * missing)
    lookup = None
    if ple:
        lookup = [generate(item) for item in sorted(item for shard in shards for b in shard for item in b)]
    return rows, fallback, lookup


def cached_reader(spec, vocab_size):
    """Read the same synthetic sample from compact cached token bytes.

    Mirrors cached CPT's array-to-list decode; no user data or artificial RNG
    generation is included in the timed update. This represents a warm token
    cache, not a measurement of the user's storage device.
    """
    from array import array

    data = {}
    for shard in spec['ranks']:
        for batch in shard:
            for index, length, _ in batch:
                data[index] = array('I', [1] + synthetic_targets(index, length, vocab_size)).tobytes()

    def read(index):
        tokens = array('I')
        tokens.frombytes(data[index])
        return tokens.tolist()

    return read


def update_queue(spec, rank, vocab_size, depth, mib, updates):
    """Use the actual trainer's ordered bounded CPU prefetch implementation."""
    from ..prefetch import Prefetcher, PrefetchRequest

    reader = cached_reader(spec, vocab_size)
    bins = tuple(tuple(item[0] for item in b) for b in spec['ranks'][rank])
    indices = tuple(i for b in bins for i in b)
    reserve = 8192 + 256 * sum(item[1] for b in spec['ranks'][rank] for item in b)
    requests = [PrefetchRequest(0, step, rank, indices, bins, reserve_bytes=reserve)
                for step in range(updates)]
    return Prefetcher(requests, lambda _: materialize(spec, rank, vocab_size, reader=reader)[:2],
                      depth=depth, max_bytes=mib << 20)
