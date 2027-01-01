"""Capacity witnesses are separate from representative throughput samples."""
from collections import Counter
from copy import copy

from .. import token_batching

MEMORY_KEYS = ('measured_peak_bytes', 'startup_peak_bytes', 'reserved_peak_bytes',
               'startup_reserved_peak_bytes', 'available_bytes', 'startup_available_bytes')


def envelope(args, layout, prepared, accumulation):
    """Build one full conservative microbatch shape, or decline an unsafe rescue.

    A fixed rectangle must cover max decoder length, batch width and target
    length simultaneously. Token batching also varies segment count. Only a
    legal synthetic shape dominating those independent bounds may replace a
    failed analytic estimate; if they cannot coexist, retain that estimate.
    """
    options = copy(args)
    options.gradient_accumulation = accumulation
    policy = token_batching.policy_from_args(options, layout.replicas)
    width = max(prepared[0]) - 1 if prepared else args.max_length - 1
    targets = max(prepared[1]) if prepared else width
    if policy is None:
        return args.batch_size * [(width + 1, targets)], 'off', None
    limit = policy.token_budget
    physical = max(width, limit)
    if prepared:
        lengths = Counter(n - 1 for n in prepared[0])
        if policy.packing:
            remaining, rows = limit, 0
            for n, count in sorted(lengths.items()):
                take = min(count, remaining // n)
                rows += take
                remaining -= take * n
        else:
            available, rows = 0, 1
            for n, count in sorted(lengths.items()):
                available += count
                rows = max(rows, min(available, limit // n))
    else:
        rows = limit
    rows = max(1, rows)
    if not policy.packing:
        if rows * width > physical:
            return None, 'off', limit
        return rows * [(width + 1, targets)], 'off', limit
    # Largest segment, maximum segment count and the physical budget are
    # independent bounds. Never use a smaller arbitrary sample to stand in
    # for a bound that no single legal packed microbatch can demonstrate.
    if width + rows - 1 > physical or rows * width < physical:
        return None, 'bfd', limit
    sizes = [width] + [1] * (rows - 1)
    remaining = physical - sum(sizes)
    for i in range(1, rows):
        add = min(width - 1, remaining)
        sizes[i] += add
        remaining -= add
    assert remaining == 0
    # The maximal packed token count could also be maximally supervised in
    # a different target distribution. Full supervision safely bounds CE.
    return [(n + 1, n) for n in sizes], 'bfd', limit


def workload(args, layout, prepared, accumulation):
    prototype, packing, budget = envelope(args, layout, prepared, accumulation)
    if prototype is None:
        return None
    # Exercise the actual accumulation (including pipeline fill/sharding), not
    # merely the short update used to rank throughput candidates.
    rank_rows, index = [], 0
    for _ in range(layout.replicas):
        batches = []
        for _ in range(accumulation):
            batches.append([[index + i, n, t] for i, (n, t) in enumerate(prototype)])
            index += len(prototype)
        rank_rows.append(batches)
    batches = accumulation * layout.replicas
    valid = batches * sum(n - 1 for n, _ in prototype)
    physical = batches * len(prototype) * max(n - 1 for n, _ in prototype)
    return dict(kind='capacity-envelope', ranks=rank_rows, packing=packing, token_budget=budget,
                microbatches=batches, examples=index, sequences_per_batch=len(prototype),
                effective_tokens=valid, supervised_tokens=batches * sum(t for _, t in prototype),
                padding_ratio=0. if packing == 'bfd' else 1 - valid / physical)


def covers(sample, witness, payload):
    """Can the already measured update serve as the conservative witness?"""
    if payload.get('mtp_depth') != payload.get('mtp_min_depth', payload.get('mtp_depth')):
        return False
    if sample['packing'] != witness['packing']:
        return False
    def dimensions(batch):
        lengths = [n - 1 for _, n, _ in batch]
        supervised = [t for _, _, t in batch]
        physical = sum(lengths) if sample['packing'] == 'bfd' else len(lengths) * max(lengths)
        targets = sum(supervised) if sample['packing'] == 'bfd' else len(lengths) * max(supervised)
        return physical, len(batch), max(lengths), targets, max(supervised)
    need = dimensions(witness['ranks'][0][0])
    return all(len(actual) >= len(required) and all(
        all(a >= b for a, b in zip(dimensions(batch), need, strict=True)) for batch in actual)
        for actual, required in zip(sample['ranks'], witness['ranks'], strict=True))


def merge_memory(row, witness):
    """Preserve the conservative witness peaks without pooling its timing."""
    for key in MEMORY_KEYS:
        if key in witness:
            if key in row:
                reducer = min if 'available' in key else max
                row[key] = [reducer(a, b) for a, b in zip(row[key], witness[key], strict=True)]
            else:
                row[key] = witness[key]
