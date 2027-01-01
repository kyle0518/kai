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


def sample_with_longest(prepared, count, seed):
    """Representative rows with the longest available shape kept as evidence."""
    rows = sample(prepared,count,seed)
    longest = max(zip(*prepared))
    if longest not in zip(*rows):
        pairs = list(zip(*rows))
        pairs[max(range(len(pairs)), key=pairs.__getitem__)] = longest
        rows = tuple(zip(*pairs))
    return rows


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


# Candidate-count bounds, independent of the optional elapsed time limit.
INITIAL_PER_STRATEGY = 2
CAPACITY_PER_STRATEGY = 4
REFINEMENT_LEADERS = 2
REFINEMENT_PER_LEADER = 4
REFINEMENT_PER_RUNNER = 2
RESCUE_PER_STRATEGY = 3


def strategy(p):
    """Group execution knobs, not distinct hardware or parallel strategies.

    Keep exact placement identities for timing and dominance. Cuts, CE tiles,
    storage menus and FSDP communication knobs are refinement axes.
    """
    # Coalesce truly symmetrical device assignments only. Retain unequal
    # current free capacity, actual GPU type/capability and the complete
    # within-group peer pattern and external peer identities. Exact card
    # identities remain in placement(), outcomes and the runnable command.
    ids = {g.index for g in p.cards}
    hardware = tuple((g.name, g.free, g.total, g.sms, g.bf16, g.fp16, g.tf32, g.float8,
                      tuple(other.index in g.peers for other in p.cards),
                      tuple(sorted(set(g.peers) - ids))) for g in p.cards)
    return (p.mode, p.mp_pipeline, hardware, p.mixed_precision, p.tf32,
            p.muon_compute_dtype, p.fsdp_cpu_offload)


def _storage_rank(p):
    from ..activations import split_policy
    order = ('off', 'mixer', 'alternate', 'mlp', 'full')
    return min(order.index(split_policy(n)[0]) for n in
               [p.activation_checkpointing, *(n for n, _ in p.activation_options)])


def _rank(p):
    """Order *experiments*, never substitute an estimate for timing."""
    from ..activations import offload_enabled, split_policy
    from .dominance import clear
    policy = p.linear_ce or {}
    base = ('off','mixer','alternate','mlp','full').index(split_policy(p.activation_checkpointing)[0])
    # Order the work actually exercised by the initial worker. A smaller
    # tile's unused optional storage menu must not outrank a larger fitting
    # tile with the same active recompute path. Preserve that menu separately.
    return (p.probe_only, offload_enabled(p.activation_checkpointing), base,
            not clear(p,p.peaks), policy.get('backend') in ('chunked','streamed'),
            -policy.get('chunk_size',0), _storage_rank(p), -p.spare)


def _size(p):
    return p.batches.size if p.batches else 1


def _fixed(p):
    return p.batches is None or not p.batches.budget


def _arm(p):
    return _ce_arm(p.linear_ce), p.memory_kernel


def _capacity_path(p):
    from .dominance import storage_key
    # Ordinary segmented packing is a grouping, not an independent native
    # kernel or empirical memory rescue. Keep those distinctions in exact
    # placement/dominance, but don't multiply the capacity round by them.
    kernel = (p.required_attention, p.required_varlen_attention == 'native', p.memory_probe)
    return kernel, storage_key(p)[-1]


def _special_path(p):
    kernel, fp8 = _capacity_path(p)
    return any(kernel) or bool(fp8)



def _families(profiles):
    groups = {}
    for p in profiles:
        groups.setdefault(strategy(p), []).append(p)
    return groups


def sample_fits(p, prepared):
    return (not prepared or not p.batches or p.batches.budget
            or len(prepared[0]) >= p.batches.size * p.replicas * (2 if p.mp_pipeline else 1))


def _grouping_useful(p, prepared, successful):
    if not p.batches or not p.batches.budget or not prepared or not successful:
        return True
    if _special_path(p) or p.probe_only:
        return True
    lengths = sorted(n - 1 for n in prepared[0])
    budget = p.batches.budget
    if len(lengths) < 2 or lengths[0] + lengths[1] > budget:
        return False
    return p.batches.packing != 'bucket' or any(
        2 * high <= budget and 2 * low >= high for low, high in zip(lengths, lengths[1:]))


def screen(profiles):
    """At most two base-workload controls per physical hardware strategy."""
    from .dominance import clear

    selected = []
    for group in _families(profiles).values():
        fixed = [p for p in group if _fixed(p)]
        if fixed:
            base = [p for p in fixed if _size(p) == min(map(_size, fixed))]
        else:
            baseline = 'bucket' if any(p.batches.packing == 'bucket' for p in group) else 'bfd'
            base = [p for p in group if p.batches.packing == baseline]
        # Use an ordinary forecast-fitting control if it exists. A required
        # Flash/native/probe path should not become the default merely by
        # winning a VRAM estimate; its actual gain belongs in the race.
        lead = min(base, key=lambda p: (
            p.probe_only, bool(p.required_attention or p.required_varlen_attention == 'native' or p.memory_probe),
            (p.linear_ce or {}).get('backend','standard') not in ('standard','chunked'),
            not clear(p,p.peaks), _rank(p)))
        selected.append(lead)
        distinct = [p for p in base if p is not lead and
                    (_arm(p) != _arm(lead) or _storage_rank(p) != _storage_rank(lead))]
        if distinct and (lead.probe_only or not clear(lead, lead.peaks)):
            selected.append(min(distinct, key=lambda p: (p.probe_only, _arm(p) == _arm(lead), _rank(p))))
    ids = {id(p) for p in selected}
    return interleave(selected, strategy), [p for p in profiles if id(p) not in ids]


def _evidence(profiles, reports):
    measured = {}
    for p, row in zip(profiles, reports, strict=True):
        measured.setdefault(strategy(p), []).append((p, row))
    return measured


def _passing(items):
    return [(p, r) for p, r in items if r['status'] == 'passed' and not r.get('screening_only')]


def _winner(items):
    return max(_passing(items), key=lambda x: x[1]['tokens_per_second'], default=(None, None))[0]


def _prefer(p, control):
    return (_rank(p) if control is None else
            (p.probe_only, _arm(p) != _arm(control), p.cards != control.cards, _rank(p)))


def safe_candidate(group):
    """Choose one independent memory rescue rather than queue every tile."""
    return min(group, key=lambda p: (p.probe_only, _size(p), -p.spare, _rank(p)))


def finalists(later, profiles, reports, prepared):
    """Capacity round: largest fixed batch, useful packing and memory paths.

    A poor batch-one screen cannot dismiss a larger feasible batch, packed
    update or independent memory/kernel path. Failed families get a rescue.
    """
    evidence = _evidence(profiles, reports)
    result = []
    for family, group in _families(later).items():
        items = evidence.get(family, ())
        control = _winner(items)
        options = [p for p in group if sample_fits(p, prepared)
                   and _grouping_useful(p, prepared, control is not None)]
        if not options:
            continue
        chosen = []

        def add(p):
            if p not in chosen and len(chosen) < CAPACITY_PER_STRATEGY:
                chosen.append(p)

        if control is None:
            # Do not launch bigger batches on a strategy which cannot yet
            # execute the base workload. First try a memory-safe recipe and
            # one genuinely different grouping/kernel rescue. If it passes,
            # the caller reopens capacity once, on that measured evidence.
            rescue = safe_candidate(options)
            add(rescue)
            alternatives = [p for p in options if p is not rescue and
                            (_capacity_path(p) != _capacity_path(rescue)
                             or not _fixed(p) and p.batches != rescue.batches)]
            if alternatives:
                add(safe_candidate(alternatives))
            result.extend(chosen)
            continue
        fixed = [p for p in options if _fixed(p)]
        seen_sizes = [_size(p) for p, _ in items if _fixed(p)]
        if fixed:
            largest = max(map(_size, fixed))
            if largest > max(seen_sizes, default=0):
                add(min((p for p in fixed if _size(p) == largest), key=lambda p: _prefer(p, control)))
        seen_grouping = {p.batches.packing for p, _ in items if p.batches and p.batches.budget}
        packed = []
        for packing in ('bucket', 'bfd'):
            choices = [p for p in options if not _fixed(p) and p.batches.packing == packing]
            if choices and packing not in seen_grouping:
                packed.append(min(choices, key=lambda p: _prefer(p, control)))
        if len(packed) > 1:
            # First compare one predicted useful packing envelope. The
            # leader's measured refinement can still try the other grouping.
            from .shortlist import _batch_work
            packed = [min(packed, key=lambda p: (_batch_work(prepared, p.batches, 42), _rank(p)))]
        for p in packed:
            add(p)
        exercised = {_capacity_path(p) for p, _ in items} | {_capacity_path(p) for p in chosen}
        special = [p for p in options if _special_path(p) and _capacity_path(p) not in exercised]
        if special:
            add(min(special, key=lambda p: (_prefer(p, control), -_size(p))))
        # A high-capacity boundary may force extra recompute. Preserve a
        # smaller expanded batch with a strictly cheaper storage menu.
        if fixed and control is not None:
            largest = max(map(_size, fixed))
            boundary = [p for p in chosen if _fixed(p) and _size(p) == largest]
            if boundary:
                cheaper = [p for p in fixed if max(seen_sizes, default=0) < _size(p) < largest
                           and _storage_rank(p) < _storage_rank(boundary[0])]
                if cheaper:
                    add(min(cheaper, key=lambda p: (-_size(p), _rank(p))))
        result.extend(chosen)
    return interleave(result, strategy)


def refinements(later, profiles, reports, prepared, *, requested=()):
    """Refine the two best measured strategies after capacity challenges."""
    evidence = _evidence(profiles, reports)
    leaders = sorted(
        (k for k, items in evidence.items() if _passing(items)),
        key=lambda k: -max(r['tokens_per_second'] for _, r in _passing(evidence[k])),
    )[:REFINEMENT_LEADERS]
    groups = _families(later)
    result = []
    observed_backends = {(p.linear_ce or {}).get('backend','standard') for p,r in zip(profiles,reports,strict=True)}
    for rank, family in enumerate(leaders):
        items = evidence[family]
        control = _winner(items)
        options = [p for p in groups.get(family, ()) if sample_fits(p, prepared)
                   and _grouping_useful(p, prepared, True)]
        chosen = []

        maximum = REFINEMENT_PER_LEADER if rank == 0 else REFINEMENT_PER_RUNNER

        def add(p):
            if p not in chosen and len(chosen) < maximum:
                chosen.append(p)

        # A flag explicitly asking for a CE comparison must not be consumed
        # by optional intermediate/other backend refinements. Test one
        # representative when that backend has not already been attempted.
        for backend in sorted(set(requested) - observed_backends):
            arm = [p for p in options if (p.linear_ce or {}).get('backend') == backend]
            if arm:
                add(min(arm,key=lambda p: (p.batches != control.batches, _rank(p))))
                if chosen and chosen[-1] in arm:
                    observed_backends.add(backend)
        sizes = [_size(p) for p, _ in items if _fixed(p)]
        middle = [p for p in options if _fixed(p) and _size(p) not in sizes]
        if middle:
            low = min(sizes, default=1)
            high = max([*sizes, *map(_size, middle)])
            add(min(middle, key=lambda p: (abs(_size(p)**2-low*high), _prefer(p, control))))
        cheaper = [p for p in options if p.batches == control.batches
                   and _storage_rank(p) < _storage_rank(control)]
        if cheaper:
            add(min(cheaper, key=_rank))
        tried = {_ce_arm(p.linear_ce) for p, _ in items if p.batches == control.batches}
        tried.update(_ce_arm(p.linear_ce) for p in chosen if p.batches == control.batches)
        arms = {}
        for p in options:
            arm = _ce_arm(p.linear_ce)
            if arm not in tried:
                arms.setdefault(arm, []).append(p)
        # Cover distinct CE algorithms before additional tile modes of an
        # algorithm already exercised at some measured workload.
        ranked_arms = sorted(arms.values(), key=lambda group: (
            (group[0].linear_ce or {}).get('backend','standard') in observed_backends,
            (group[0].linear_ce or {}).get('liger_mode') == 'deferred'))
        for candidates in ranked_arms:
            add(min(candidates, key=lambda p: (p.batches != control.batches,
                                               p.memory_kernel != control.memory_kernel, _rank(p))))
        seen_grouping = {p.batches.packing for p,_ in items if not _fixed(p)}
        packing = [p for p in options if not _fixed(p) and p.batches.packing not in seen_grouping]
        if packing:
            add(min(packing, key=lambda p: _prefer(p, control)))
        # A kernel-dependent capacity path is a separate last challenger,
        # not a cross-product with every loss backend.
        known = {_capacity_path(p) for p, _ in items} | {_capacity_path(p) for p in chosen}
        special = [p for p in options if _special_path(p) and _capacity_path(p) not in known]
        if special:
            add(min(special, key=lambda p: (p.batches != control.batches, _rank(p))))
        result.extend(chosen)
    # Explicit --compare-* is a requested comparison, not an auto tuning
    # guess. If only a non-leading family can execute it, retain one trial.
    tested = {(p.linear_ce or {}).get('backend','standard') for p in result} | observed_backends
    for backend in sorted(set(requested)-tested):
        choices = [p for p in later if (p.linear_ce or {}).get('backend') == backend
                   and sample_fits(p, prepared) and _grouping_useful(p, prepared, False)]
        if choices:
            result.append(safe_candidate(choices))
    return interleave(result, strategy)



def memory_retry_dominated(failed, candidate):
    """Same worker path with no smaller memory requirement after actual OOM.

    This is a bounded-search preference, not proof that another backend or
    untested storage strategy cannot fit. Keep exact topology and storage
    constraints, and only infer monotonicity for fixed-batch/CE tile growth.
    """
    from .dominance import storage_key
    if (failed.probe_only or candidate.probe_only or placement(failed) != placement(candidate)
            or failed.memory_kernel != candidate.memory_kernel
            or storage_key(failed) != storage_key(candidate) or not _fixed(failed) or not _fixed(candidate)
            or _size(candidate) < _size(failed)):
        return False
    a, b = dict(failed.linear_ce or {}), dict(candidate.linear_ce or {})
    first, later = a.pop('chunk_size',0), b.pop('chunk_size',0)
    if a != b or later < first:
        return False
    return all(q.required >= p.required for p,q in zip(failed.peaks,candidate.peaks,strict=True))
