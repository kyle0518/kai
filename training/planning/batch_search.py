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


def batch_sizes(total, available):
    """Legal divisors, including non-power-of-two boundaries."""
    from math import isqrt

    limit = min(total, available)
    divisors = set()
    for n in range(1, min(isqrt(total), limit) + 1):
        if total % n == 0:
            divisors.add(n)
            if total // n <= limit:
                divisors.add(total // n)
    return sorted(divisors)


def strategies(args, length, revision):
    """Only vary settings the user left open. Packing needs real lengths."""
    if (args.goal != 'throughput' or args.no_benchmark or args.packing is not None
            or (args.token_budget is None and (args.gradient_accumulation or args._fixed_batch
                or args.token_budget_scope or args.packing_shuffle is not None))):
        return ()
    lengths = None
    if plan_eta.has_training_file(args):
        try:
            lengths, _ = batching_lengths(args, revision, max_length=length)
        except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            pass
    result = []
    if args.token_budget is None:
        limit = len(lengths) if lengths else args._global_units
        result.extend(Batches(n) for n in batch_sizes(args._global_units, limit))
    # A fixed example count cannot be reproduced by variable-size token bins.
    variable = not (args.global_batch_size or args.mp_pipeline or args.parallelism == 'mp-pipeline')
    if variable and lengths and (args.token_budget is not None or min(lengths) != max(lengths)):
        budget = args.token_budget or length - 1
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
    if args.goal != 'throughput':
        return None
    searching = any(p.batches for p in profiles)
    if not prepared or not prepared[0]:
        if not searching:
            return None
        from .workload import synthetic_lengths
        return synthetic_lengths(args, args._global_units)
    if not searching and not getattr(args, 'token_budget', None):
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
        # Never time a large microbatch using a smaller partial batch. One
        # common sample also fixes the number of supervised tokens per trial.
        lengths = prepared[0]
        mean = (sum(lengths) - len(lengths)) / len(lengths)
        largest = max(p.batches.size * p.replicas * (2 if p.mp_pipeline else 1) for p in profiles)
        count = min(args._global_units, max(largest, units * max(2, round((args.max_length - 1) / mean))))
    return sample(prepared, count, getattr(args, 'seed', 42))


class TrialSample:
    """Calibrate the common sample once, before comparing any two recipes."""
    def __init__(self, args, rows, units):
        self.full = self.rows = rows
        self.seed = getattr(args, 'seed', 42)
        self.pending = False
        if not rows or not units or getattr(args, 'global_batch_size', None) or getattr(args, 'token_budget', None):
            return
        # Begin with at least two microbatches per rank. A short sequence
        # can already fill the entire update at this point.
        mean = sum(rows[0]) / len(rows[0]) - 1
        start = units * max(1, int(2048 / (units * mean)))
        if start < len(rows[0]):
            self.rows = sample(rows, start, self.seed)
            self.pending = True

    def expand(self, row, remaining, placements):
        if not self.pending:
            return False
        self.pending = False
        if not row.get('step_seconds') or row['status'] != 'passed':
            return False
        from statistics import median

        steps = median(row['step_seconds']) * (len(row['step_seconds']) + 1)
        setup = max(0., row['worker_seconds'] - steps - row.get('initialization_seconds', 0.))
        # Aim to fit the distinct placements, two challengers per leader
        # and a reverse pair. Keep the pilot if a larger workload is too slow.
        allowance = remaining / (placements + 6)
        maximum = len(self.full[0])
        start = count = len(self.rows[0])
        while count < maximum:
            larger = min(maximum, count * 2)
            if setup + steps * larger / start > allowance:
                break
            count = larger
        if count == start:
            return False
        self.rows = self.full if count == maximum else sample(self.full, count, self.seed)
        return True


def placement(layout):
    mode = 'fsdp2-cpu-offload' if getattr(layout, 'fsdp_cpu_offload', False) else layout.mode
    # An equal replica count does not make a different GPU, topology, cut
    # or precision interchangeable. Every phase of screening/refinement and
    # the final tournament uses this exact placement identity.
    return (mode, layout.mp_pipeline, len(layout.cards) if layout.mode in ('split', 'cp', 'cp-fsdp2') else layout.replicas,
            tuple(g.index for g in layout.cards), layout.mixed_precision, layout.tf32,
            layout.muon_compute_dtype, layout.cuts, layout.fsdp_policy, layout.fsdp_prefetch_depth)


def interleave(profiles, group):
    """Give each strategy a first trial before expanding the expensive ones."""
    from itertools import zip_longest

    queues = {}
    for layout in profiles:
        queues.setdefault(group(layout), []).append(layout)
    return [layout for wave in zip_longest(*queues.values()) for layout in wave if layout is not None]


def _ce_arm(policy):
    return tuple(sorted((k, v) for k, v in (policy or {}).items() if k != 'chunk_size'))


def screen(profiles):
    """Screen one fitting size per CE family. Leave room for larger batches."""
    if not any(p.batches for p in profiles):
        return interleave(profiles, placement), []
    from .dominance import storage_key

    first, later, seen = [], [], set()
    baseline = 'fixed/1' if any(p.batches.label == 'fixed/1' for p in profiles) else 'bucket'
    for layout in profiles:
        key = (placement(layout), _ce_arm(layout.linear_ce),
               getattr(layout, 'memory_kernel', ()), storage_key(layout))
        if layout.batches.label == baseline and key not in seen:
            first.append(layout)
            seen.add(key)
        else:
            later.append(layout)
    if not first:
        return interleave(later, placement), []
    return interleave(first, lambda p: (p.mode, p.mp_pipeline)), later


def finalists(later, profiles, reports, prepared):
    """Explore each placement's capacity, then refine the two leaders."""
    from .dominance import storage_key

    winners = {}
    for layout, row in sorted(zip(profiles, reports, strict=True), key=lambda x: -x[1].get('tokens_per_second', 0)):
        if row['status'] == 'passed':
            winners.setdefault(placement(layout), layout.linear_ce)

    available = dict.fromkeys(placement(layout) for layout in later)
    leaders = [key for key in dict.fromkeys([*winners, *available]) if key in available][:2]
    lengths = sorted(n - 1 for n in prepared[0])
    groups = {}
    for layout in later:
        key = placement(layout)
        batches = layout.batches
        if batches.budget and key in winners and not any(layout.memory_kernel) and not layout.probe_only:
            # Skip grouping which combines no rows only if it has no
            # distinct kernel or empirical memory path to exercise.
            if len(lengths) < 2 or lengths[0] + lengths[1] > batches.budget:
                continue
            if batches.packing == 'bucket' and not any(
                    2 * high <= batches.budget and 2 * low >= high
                    for low, high in zip(lengths, lengths[1:])):
                continue
        if not batches.budget and len(lengths) < batches.size * layout.replicas * (2 if layout.mp_pipeline else 1):
            continue
        groups.setdefault(key, {}).setdefault(batches, []).append(layout)

    def preferred(options, key):
        winner = winners.get(key)
        # Chunk sizes arrive largest first. Prefer the measured CE, then
        # its largest fitting chunk, then a different fitting backend.
        return min(options, key=lambda p: (p.linear_ce != winner,
                    (p.linear_ce or {}).get('backend') != (winner or {}).get('backend')))

    result = []
    for key in dict.fromkeys([*leaders, *groups]):
        options = groups.get(key, {})
        if not options:
            continue
        fixed = sorted((b for b in options if not b.budget), key=lambda b: -b.size)
        packed = [b for b in options if b.budget]
        # Probe a high-capacity configuration even if batch 1 lost. E.g.
        # sharding can leave room for a larger batch than replication.
        order = fixed[:1] + packed + fixed[1:]
        # A slow batch-one screen cannot dismiss a larger feasible batch,
        # distinct packing or a new memory/kernel path. On nonleaders keep
        # the largest fixed size *per arm* and every distinct packing arm.
        # Smaller intermediate sizes remain a bounded search heuristic.
        retained = set()
        for b in order:
            arms = {}
            for item in options[b]:
                arm = (_ce_arm(item.linear_ce), getattr(item, 'memory_kernel', ()),
                       storage_key(item))
                arms.setdefault(arm, []).append(item)
            for arm, candidates in arms.items():
                if key not in leaders and not b.budget and arm in retained:
                    continue
                if not b.budget:
                    retained.add(arm)
                # Shortlist already removed only CE tiles whose larger
                # control safely covers them. Retain other actual policies.
                chosen = preferred(candidates, key)
                result.append(chosen)
                result.extend(p for p in candidates if p is not chosen)
    return interleave(result, placement)
