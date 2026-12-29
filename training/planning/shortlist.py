"""CPU-only pruning. Estimates order experiments and never serve as timings."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import random

from kai_model import ce
from .batch_search import placement


@dataclass(frozen=True)
class Estimate:
    # Relative decoder work and capacity, not a prediction in seconds.
    work: float
    links: int
    padding: float
    launches: int


def _stage_work(shape, layout, supervision, batches):
    """Weight stages by decoder visits and the shared vocabulary projection."""
    cards = layout.cards
    speed = [max(1, g.sms) for g in cards]
    if layout.mode in ('cp', 'cp-fsdp2'):
        return 1 / (min(speed) * len(cards))
    if layout.mode != 'split':
        return 1 / (min(speed) * layout.replicas)
    if not shape or len(layout.cuts) + 1 != len(cards):
        return 1 / min(speed)
    visits = Counter(i for block in shape.checkpoint_groups for i in block)
    boundaries = (0, *layout.cuts, len(shape.layer_elements))
    stages = [sum(shape.layer_elements[i] * visits[i] for i in range(a, b))
              for a, b in zip(boundaries, boundaries[1:])]
    stages[0] += shape.head_elements * supervision
    times = [n / s for n, s in zip(stages, speed, strict=True)]
    # Fill and drain the pipeline once. DP/MP communication can change this
    # optimistic ordering, so keep independent communication strategies.
    work = sum(times)
    if layout.mp_pipeline:
        work = (work + (batches - 1) * max(times)) / batches
    return work / max(1, sum(stages))


def _batch_work(rows, batches, seed):
    if not rows or not batches:
        return 0., 1
    lengths = [n - 1 for n in rows[0]]
    if batches.budget:
        from ..token_batching import length_buckets, padded_bfd_indices
        from ..variable import pack_indices
        group = (pack_indices if batches.packing == 'bfd' else padded_bfd_indices
                 if batches.packing == 'off' else length_buckets)
        bins = group(lengths, batches.budget)
        if batches.packing == 'bfd':
            return 0., len(bins)
    else:
        order = list(range(len(lengths)))
        random.Random(seed).shuffle(order)
        bins = [order[i:i + batches.size] for i in range(0, len(order), batches.size)]
    slots = sum(len(b) * max(lengths[i] for i in b) for b in bins)
    return 1 - sum(lengths) / slots, len(bins)


_RECOMPUTATION = ('off', 'mixer', 'alternate', 'mlp', 'full')


from ..activations import split_policy, offload_enabled


def _storage(layout):
    options = {layout.activation_checkpointing, *(name for name, _ in layout.activation_options)}
    return min(_RECOMPUTATION.index(split_policy(name)[0]) for name in options)


def _ce(layout):
    return (layout.linear_ce or {}).get('backend', 'standard')


def _preference(layout):
    # A chunk is useful if it frees enough VRAM to change another decision.
    # Keep smaller chunks in reserve for a real allocation failure.
    return (offload_enabled(layout.activation_checkpointing), _ce(layout) in ('chunked', 'streamed'),
            _storage(layout), -(layout.linear_ce or {}).get('chunk_size', 0))


class Shortlist:
    """Filter redundant backends, excess padding and dominated GPU placements."""
    def __init__(self, profiles, model, rows, args):
        self.all = profiles
        self.reasons = {}
        self.estimates = {}
        self.reserves = {}
        self.lower_recompute = {}
        self.promoted = {}
        self.used = set()
        self.deferred = {}
        self.intermediate = []
        self.shortlisted = []
        self.fallbacks = []
        self.primary = []
        self.attempted = set()
        batch_work, stage_work = {}, {}
        groups = defaultdict(list)
        supervision = sum(rows[1]) / (sum(rows[0]) - len(rows[0])) if rows else 1.
        shape = model.get('shape')
        for p in profiles:
            if p.batches not in batch_work:
                batch_work[p.batches] = _batch_work(rows, p.batches, getattr(args, 'seed', 42))
            padding, bins = batch_work[p.batches]
            if (rows and p.batches and p.batches.budget and bins == len(rows[0])
                    and not getattr(args, 'token_budget', None)):
                self.reasons[id(p)] = 'no rows can share a token batch'
                continue
            if not rows:
                bins = (getattr(args, '_global_units', None)
                        or (getattr(args, 'gradient_accumulation', None) or 2) * p.replicas)
            devices = p.mode, p.mp_pipeline, tuple(g.index for g in p.cards), p.cuts, bins
            if devices not in stage_work:
                stage_work[devices] = _stage_work(shape, p, supervision, bins)
            links = sum(b.index in a.peers for a, b in zip(p.cards, (*p.cards[1:], p.cards[0])))
            work = stage_work[devices] / (1 - padding)
            self.estimates[id(p)] = Estimate(work, links, padding, (bins + p.replicas - 1) // p.replicas)
            family = ce.family(p.linear_ce)
            if getattr(args, 'stage', None) == 'cpt' and _ce(p) == 'chunked':
                family = 'chunked'
            groups[placement(p), p.batches, family, getattr(p, 'memory_kernel', ()), p.cuts].append(p)

        by_placement = defaultdict(list)
        if getattr(args, 'compare_streamed', None) is False or getattr(args, 'stage', None) != 'cpt':
            for place, batches, backend, kernel, cuts in tuple(groups):
                if backend != 'streamed':
                    continue
                regular = groups.get((place, batches, 'standard', kernel, cuts), ())
                if any(_ce(p) == 'standard' and not offload_enabled(p.activation_checkpointing) for p in regular):
                    # A full projection fits. Keep streamed CE in reserve for
                    # OOM or fewer recomputed layers, without an extra launch.
                    regular.extend(groups.pop((place, batches, backend, kernel, cuts)))
        # With an explicit request to disable streamed CE, it cannot become a
        # separate family. Other unpinned CE kernels retain independent arms.
        for group in groups.values():
            best, *others = sorted(group, key=lambda p: (
                max(m.required for m in p.peaks) if p.probe_only else 0, _preference(p)))
            by_placement[placement(best)].append(best)
            if others:
                self.reserves[id(best)] = min(others, key=lambda p: max(m.required for m in p.peaks))
                cheaper = [p for p in others if _storage(p) < _storage(best)]
                if cheaper:
                    self.lower_recompute[id(best)] = min(cheaper, key=_preference)
            for p in others:
                self.reasons[id(p)] = 'extra CE split for the same batch and placement'

        def rank(p):
            est = self.estimates[id(p)]
            if not shape:
                return (0,)
            # Prefer direct links and fewer collective phases when compute
            # capacity ties. These preferences never select a training command.
            return (est.work, -est.links / len(p.cards), p.mode in ('fsdp2', 'cp-fsdp2'),
                    _storage(p), _ce(p) == 'chunked', est.launches, -p.spare)

        leaders = {key: min(group, key=rank) for key, group in by_placement.items()}
        single = by_placement.get(('single', False, 1), [])
        widest_ddp = max((k[2] for k in leaders if k[0] == 'ddp'), default=0)
        replicated = by_placement.get(('ddp', False, widest_ddp), [])
        widths = defaultdict(list)
        for key, leader in sorted(leaders.items(), key=lambda item: rank(item[1])):
            family = key[:2]
            group = by_placement[key]
            reason = None
            # A full replica serves as a communication-free control. Keep
            # serial MP if it unlocks a cheaper loss or less recomputation
            # at the baseline size. Extra capacity matters most on the
            # parallel strategies, where throughput can scale with it.
            baseline = [p for p in group if not p.batches or p.batches.size == 1] or group
            if family == ('split', False) and single and all(
                    any(s.batches == p.batches and _preference(s)[:3] <= _preference(p)[:3]
                        and self.estimates[id(s)].work <= self.estimates[id(p)].work
                        for s in single) for p in baseline):
                reason = 'serial MP adds transfers without improving baseline CE or checkpointing'
            elif family == ('split', True) and single and replicated and all(
                    any(d.batches == p.batches and _preference(d)[:3] <= _preference(p)[:3]
                        and self.estimates[id(d)].work * 1.25 < self.estimates[id(p)].work
                        for d in replicated) for p in baseline):
                reason = 'pipeline fill and stage imbalance reduce estimated capacity'
            elif widths[family]:
                previous = self.estimates[id(widths[family][0])]
                current = self.estimates[id(leader)]
                if current.work > previous.work * 1.25 and current.links < len(leader.cards):
                    reason = 'lower estimated capacity without a direct peer path'
                elif len(widths[family]) >= 2:
                    reason = 'lower estimated capacity for the same parallelism'
            elif (replicated and family == ('single', False)
                  and any(p.mode == 'split' and not p.mp_pipeline and _ce(p) == 'standard'
                          for p in self.primary)
                  and all(_ce(p) == 'chunked' for p in group)):
                reason = 'MP can avoid the CE split required on one GPU'
            if reason and any((any(getattr(p, 'memory_kernel', ())) or
                               offload_enabled(p.activation_checkpointing) or
                               getattr(p, 'fsdp_cpu_offload', False)) for p in group):
                # A saving-dependent placement is a real candidate, not
                # comparable to a slower or infeasible unoptimized baseline.
                reason = None
            if reason:
                # Defer a conservative size, never an unfillable large batch.
                self.fallbacks.append(min(group, key=lambda p: p.batches.size if p.batches else 1))
                for p in group:
                    self.reasons[id(p)] = reason
                continue
            widths[family].append(leader)
            self.primary.append(leader)
            self.shortlisted.extend(self._batches(group))
        if not self.shortlisted:
            # Even a degenerate sample must leave one feasible way to train.
            self.shortlisted.append(profiles[0])
            self.reasons.pop(id(profiles[0]), None)

    def _batches(self, group):
        """Keep capacity limits, efficient intermediate sizes and variable-length options."""
        fixed_by_arm = defaultdict(list)
        for p in group:
            if p.batches and not p.batches.budget and ce.family(p.linear_ce) == 'standard':
                fixed_by_arm[getattr(p, 'memory_kernel', ()), p.cuts, _ce(p)].append(p)
        for fixed in fixed_by_arm.values():
            self._prune_intermediate(fixed)
        return [p for p in group if id(p) not in self.reasons]

    def _prune_intermediate(self, fixed):
        if len(fixed) <= 3:
            return
        fixed.sort(key=lambda p: p.batches.size)
        smallest, largest = fixed[0], fixed[-1]
        # A middle point on the geometric scale can win if a larger batch
        # forces chunking or additional recompute.
        middle = min(fixed[1:-1], key=lambda p: (
            self.estimates[id(p)].padding, _preference(p),
            abs(p.batches.size ** 2 - largest.batches.size * smallest.batches.size)))
        keep = {id(smallest), id(middle), id(largest)}
        for p in fixed:
            if id(p) not in keep:
                self.intermediate.append(p)
                self.reasons[id(p)] = 'intermediate batch with similar memory tradeoff'
    def narrow(self, later, profiles, reports, sample):
        """Budget refinements against the calibrated workload, not the full update."""
        from .batch_search import finalists

        count = len(sample[0])
        # If a short pilot cannot fill the planned intermediate size,
        # recover the largest smaller divisor that can actually be run.
        smaller = {}
        for p in self.intermediate:
            key = placement(p), getattr(p, 'memory_kernel', ()), p.cuts, _ce(p)
            required = p.batches.size * p.replicas * (2 if p.mp_pipeline else 1)
            if count >= required and (key not in smaller or smaller[key].batches.size < p.batches.size):
                smaller[key] = p
        for p in smaller.values():
            if any((placement(q), getattr(q, 'memory_kernel', ()), q.cuts, _ce(q)) ==
                   (placement(p), getattr(p, 'memory_kernel', ()), p.cuts, _ce(p)) and not q.batches.budget
                   and q.batches.size >= p.batches.size
                   and q.batches.size * q.replicas * (2 if q.mp_pipeline else 1) <= count for q in later):
                continue
            self.reasons.pop(id(p))
            self.used.add(id(p))
            later.append(p)
        keep = finalists(later, profiles, reports, sample)
        ids = {id(p) for p in keep}
        for p in later:
            if id(p) not in ids:
                self.deferred[id(p)] = ('sample too small to fill this batch'
                    if not p.batches.budget and count < p.batches.size * p.replicas * (2 if p.mp_pipeline else 1)
                    else 'limited gain after the initial trials')
        return keep

    def challenge_recompute(self, profiles, reports):
        """Try one smaller CE projection if it actually removes recomputation."""
        challengers = []
        seen = set()
        passing = [(p, row) for p, row in zip(profiles, reports, strict=True) if row['status'] == 'passed']
        for p, row in sorted(passing, key=lambda item: -item[1]['tokens_per_second']):
            key = placement(p)
            if key in seen:
                continue
            seen.add(key)
            if len(seen) > 2:
                break
            other = self.lower_recompute.get(id(p))
            if other is None or not other.activation_options or id(other) in self.attempted:
                continue
            choices = dict(other.activation_options)
            mode = min(choices, key=_RECOMPUTATION.index)
            trial = replace(other, activation_checkpointing=mode, peaks=choices[mode], activation_options=())
            challengers.append(trial)
            self.promoted[id(other)] = trial
        return challengers

    def rescue(self, layout, status):
        if status not in ('oom', 'insufficient_vram', 'failed'):
            return None
        candidate = self.reserves.pop(id(layout), None)
        if candidate is None:
            return None
        self.reasons.pop(id(candidate), None)
        self.used.add(id(candidate))
        return candidate

    def fallback(self):
        if self.fallbacks:
            layout = self.fallbacks.pop(0)
            self.reasons.pop(id(layout), None)
            self.used.add(id(layout))
            return layout

    def explain(self, p):
        if p.spare < 0 and not getattr(p, 'probe_only', False):
            return dict(screening='excluded', reason='insufficient VRAM')
        promotion = self.promoted.get(id(p))
        if promotion and id(promotion) in self.attempted:
            return dict(screening='measured', reason='smaller projection reduces activation recomputation',
                        trial_activation_checkpointing=promotion.activation_checkpointing,
                        trial_required_bytes=[peak.required for peak in promotion.peaks])
        if id(p) in self.attempted:
            status = 'rescue' if id(p) in self.used else 'measured'
        elif id(p) in self.reasons or id(p) in self.deferred:
            status = 'deferred'
        else:
            status = 'shortlisted'
        result = dict(screening=status)
        if status == 'deferred':
            result['reason'] = self.reasons.get(id(p)) or self.deferred[id(p)]
        if id(p) in self.estimates:
            result['estimate'] = asdict(self.estimates[id(p)])
        return result

    def report(self):
        reasons = defaultdict(Counter)
        promoted = {key for key, trial in self.promoted.items() if id(trial) in self.attempted}
        pruned = {key: reason for key, reason in self.reasons.items() if key not in promoted}
        for p in self.all:
            if id(p) in pruned:
                reasons[p.mode, p.mp_pipeline][pruned[id(p)]] += 1
        return dict(eligible=len(self.all), shortlisted=len(self.shortlisted),
                    rescued=len(self.used & self.attempted), lower_recompute=len(promoted),
                    pruned=dict(Counter(pruned.values())),
                    after_initial=dict(Counter(self.deferred.values())),
                    excluded=[dict(mode=k[0], mp_pipeline=k[1], reasons=dict(v))
                              for k, v in reasons.items()])
