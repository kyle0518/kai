"""Bounded throughput search over matched, length-stratified training shapes."""
from collections import Counter
from copy import copy
from dataclasses import dataclass
import random

from .. import plan_eta
from .batching import batching_lengths


@dataclass(frozen=True)
class Batches:
    size: int
    packing: str | None = None
    budget: int | None = None

    def options(self, args):
        options = copy(args)
        options.batch_size, options.packing, options.token_budget = self.size, self.packing, self.budget
        if self.budget is None and args._global_units:
            options._global_units = args._global_units * args.batch_size // self.size
        return options

    @property
    def label(self):
        return self.packing if self.budget else f'fixed/{self.size}'


def strategies(args, length, revision):
    """Only vary unspecified settings, and only when real lengths are available."""
    if (args.goal != 'throughput' or args.no_benchmark or args.packing is not None
            or args.global_batch_size or args.mp_pipeline or args.parallelism == 'mp-pipeline'
            or (args.token_budget is None and (args.gradient_accumulation or args._fixed_batch
                or args.token_budget_scope or args.packing_shuffle is not None))
            or not plan_eta.has_training_file(args)):
        return ()
    try:
        lengths, _ = batching_lengths(args, revision, max_length=length)
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        return ()
    if not lengths:
        return ()
    result = []
    if args.token_budget is None:
        result.append(Batches(1))
        if args._global_units % 2 == 0 and len(lengths) >= 2:
            result.append(Batches(2))
    # Keep automatic packing within the original single-row token envelope.
    budget = args.token_budget or length - 1
    if args.token_budget is not None or (len(lengths) > 1 and min(lengths) != max(lengths)):
        result.append(Batches(args.batch_size, 'bucket', budget))
        result.append(Batches(args.batch_size, 'bfd', budget))
    return tuple(result) if len(result) > 1 else ()


def sample(prepared, count, seed):
    """Take one actual (length, supervision) pair per quantile, with bounded storage."""
    lengths, targets = prepared
    count = min(len(lengths), count)
    frequencies = Counter(lengths)
    # Map quantile positions to occurrences in the original data. No sorted
    # list of millions of row indices or token IDs is needed.
    rng = random.Random(seed)
    positions = {}
    offset = 0
    for n in sorted(frequencies):
        positions[n] = offset
        offset += frequencies[n]
    wanted = {rng.randrange(i * offset // count, (i + 1) * offset // count) for i in range(count)}
    rows = []
    for n, t in zip(lengths, targets, strict=True):
        if positions[n] in wanted:
            rows.append((n, t))
        positions[n] += 1
    rng.shuffle(rows)
    return tuple(zip(*rows))


def matched_rows(args, profiles, prepared, trial_units, minimum):
    if prepared is None or args.goal != 'throughput' or not prepared[0]:
        return None
    if not any(p.batches for p in profiles) and not getattr(args, 'token_budget', None):
        return None
    units = trial_units or (getattr(args, 'gradient_accumulation', None) or minimum) * max(
        layout.replicas for layout in profiles)
    if args.token_budget:
        budget = args.token_budget
        if getattr(args, 'token_budget_scope', None) == 'global':
            budget = max(1, budget / (getattr(args, '_global_units', None) or units))
        lengths = prepared[0]
        rows = round(units * budget * len(lengths) / (sum(lengths) - len(lengths)))
        count = max(units, rows)
    else:
        # Include at least two fixed/2 microbatches for the normal short trial.
        lengths = prepared[0]
        mean = (sum(lengths) - len(lengths)) / len(lengths)
        count = min(args._global_units, units * max(2, round((args.max_length - 1) / mean)))
    return sample(prepared, count, getattr(args, 'seed', 42))


def placement(layout):
    return layout.mode, layout.mp_pipeline, len(layout.cards) if layout.mode == 'split' else layout.replicas


def screen(profiles):
    """One fitting size per CE family and placement for the baseline."""
    if not any(p.batches for p in profiles):
        if len(profiles) <= 24:
            return profiles, []
        # Keep every viable device count. For a large search, time only
        # the largest fitting chunk at each placement alongside other CE families.
        families = {}
        for layout in profiles:
            key = placement(layout), (layout.linear_ce or {}).get('backend')
            families.setdefault(key, layout)
        return list(families.values()), []
    first, later, seen = [], [], set()
    baseline = 'fixed/1' if any(p.batches.label == 'fixed/1' for p in profiles) else 'bucket'
    for layout in profiles:
        policy = (layout.linear_ce or {}).get('backend')
        key = placement(layout), policy
        if layout.batches.label == baseline:
            # CE candidates arrive from largest to smallest chunk size.
            if key not in seen:
                first.append(layout)
                seen.add(key)
        else:
            later.append(layout)
    return (first, later) if first else (later, [])


def finalists(later, profiles, reports, prepared):
    """Challenge up to two leading placements using each one's measured CE."""
    winners = {}
    for layout, row in sorted(zip(profiles, reports), key=lambda x: -x[1].get('tokens_per_second', 0)):
        if row['status'] == 'passed' and not layout.mp_pipeline:
            winners.setdefault(placement(layout), layout.linear_ce)
    available = dict.fromkeys(placement(layout) for layout in later)
    leaders = list(dict.fromkeys([*winners, *available]))[:2]
    choices = {}
    # Avoid compiling packed kernels for a sample that cannot contain
    # even one multi-sequence microbatch. Keep a rescue trial if the
    # baseline failed or only the packed layout fits.
    lengths = sorted(n - 1 for n in prepared[0])
    for layout in later:
        key = placement(layout)
        if key not in leaders:
            continue
        batches = layout.batches
        if key in winners and batches.budget:
            if len(lengths) < 2 or lengths[0] + lengths[1] > batches.budget:
                continue
            if batches.packing == 'bucket' and not any(
                    2 * high <= batches.budget and 2 * low >= high
                    for low, high in zip(lengths, lengths[1:])):
                continue
        group = key, batches
        current = choices.get(group)
        if current is None or layout.linear_ce == winners.get(key):
            choices[group] = layout
    return list(choices.values())
