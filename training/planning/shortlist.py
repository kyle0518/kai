"""CPU-only pruning. Estimates order experiments and never serve as timings."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import random

from kai_model import ce
from .batch_search import placement
from . import dominance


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
        self.dominated = {}
        self.backups = defaultdict(list)
        self.restored = {}
        self.checked_controls = {}
        self.attempted = set()
        batch_work, stage_work = {}, {}
        groups = defaultdict(list)
        supervision = sum(rows[1]) / (sum(rows[0]) - len(rows[0])) if rows else 1.
        shape = model.get('shape')
        strict_ce = getattr(args, 'stage', None) in ('cpt', 'sft')
        for p in profiles:
            if p.batches not in batch_work:
                batch_work[p.batches] = _batch_work(rows, p.batches, getattr(args, 'seed', 42))
            padding, bins = batch_work[p.batches]
            if (rows and p.batches and p.batches.budget and bins == len(rows[0])
                    and not getattr(args, 'token_budget', None)
                    and p.batches.packing != 'bfd' and not any(p.memory_kernel)
                    and not p.probe_only):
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
            if strict_ce and _ce(p) == 'chunked':
                family = 'chunked'
            groups[placement(p), p.batches, family, getattr(p, 'memory_kernel', ()), p.cuts].append(p)

        by_placement = defaultdict(list)
        if not strict_ce:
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
            ranked = sorted(group, key=lambda p: (
                max(m.required for m in p.peaks) if p.probe_only else 0, _preference(p)))
            if strict_ce:
                # Remove only tiles covered by a strictly larger same-backend
                # tile, at the same exact placement and all storage options.
                # Near-fit and recompute-saving choices remain distinct.
                controls = []
                for p in ranked:
                    match = next((q for q in controls if dominance.ce_reason(q, p)), None)
                    if match is not None:
                        self._defer(match, p, dominance.CE_SPLIT)
                    else:
                        controls.append(p)
                        by_placement[placement(p)].append(p)
                continue
            best, *others = ranked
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
        # Relative estimated compute/SMS and peer paths rank experiments;
        # they cannot prove a different width, cut or pipeline is slower.
        ordered = []
        for key, leader in sorted(leaders.items(), key=lambda item: rank(item[1])):
            ordered.extend(by_placement[key])

        # Match before intermediate-size thinning. Otherwise a redundant
        # sharded intermediate might re-enter in narrow() simply because
        # the same DDP size was also thinned. Both can return if the matched
        # replica control is later attempted and fails. A larger sharded
        # batch, novel activation option or different kernel stays in the race.
        preference = {'single': 0, 'ddp': 1, 'cp': 1, 'fsdp2': 2, 'cp-fsdp2': 2, 'split': 3}
        controls = []
        for p in sorted(ordered, key=lambda x: (preference[x.mode], -x.spare)):
            preferred = sorted(controls, key=lambda q: q.mode != 'ddp') if p.mode == 'split' else controls
            match = next(((q, reason) for q in preferred if
                          (reason := dominance.layout_reason(q, p, args))), None)
            if match is None:
                controls.append(p)
            else:
                self._defer(match[0], p, match[1])
        kept = {id(p) for p in controls}
        full_groups = defaultdict(list)
        for p in ordered:
            if id(p) in kept:
                full_groups[placement(p)].append(p)
        self.shortlisted = [p for group in full_groups.values() for p in self._batches(group)]
        if not self.shortlisted:
            # Even a degenerate sample must leave one feasible way to train.
            self.shortlisted.append(profiles[0])
            self.reasons.pop(id(profiles[0]), None)

    def _batches(self, group):
        """Keep capacity limits, efficient intermediate sizes and variable-length options."""
        fixed_by_arm = defaultdict(list)
        for p in group:
            if p.batches and not p.batches.budget and ce.family(p.linear_ce) == 'standard':
                fixed_by_arm[self._batch_arm(p)].append(p)
        for fixed in fixed_by_arm.values():
            self._prune_intermediate(fixed)
        return [p for p in group if id(p) not in self.reasons]

    @staticmethod
    def _batch_arm(p):
        return (placement(p), p.memory_kernel, tuple(sorted((p.linear_ce or {}).items())),
                dominance.storage_key(p))

    def _defer(self, control, candidate, reason):
        key = id(candidate)
        self.reasons[key] = reason
        self.dominated[key] = (control, reason)
        self.backups[id(control)].append(candidate)
        self.fallbacks.append(candidate)

    def _prune_intermediate(self, fixed):
        if len(fixed) <= 3 or any(p.probe_only for p in fixed):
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
                self.reasons[id(p)] = 'intermediate batch with the same CE and storage options'
    def narrow(self, later, profiles, reports, sample):
        """Budget refinements against the calibrated workload, not the full update."""
        from .batch_search import finalists

        count = len(sample[0])
        # If a short pilot cannot fill the planned intermediate size,
        # recover the largest smaller divisor that can actually be run.
        smaller = {}
        for p in self.intermediate:
            key = self._batch_arm(p)
            required = p.batches.size * p.replicas * (2 if p.mp_pipeline else 1)
            if count >= required and (key not in smaller or smaller[key].batches.size < p.batches.size):
                smaller[key] = p
        for p in smaller.values():
            if any(self._batch_arm(q) == self._batch_arm(p) and not q.batches.budget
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
            mode = min(choices, key=lambda name: _RECOMPUTATION.index(split_policy(name)[0]))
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

    def restore(self, layout, row, *, phase='screen', rules=None):
        # Promote matched deferrals even when an unrelated recipe passed.
        candidates = [p for p in self.backups.get(id(layout), ())
                      if rules is None or self.dominated[id(p)][1] in rules]
        if not candidates:
            return []
        status = row['status']
        if status == 'passed' and dominance.measured_clear(layout, row):
            self.checked_controls[id(layout)] = 'passed with extra measured headroom'
            return []
        from .timing import enough_memory
        normal_clearance = status == 'passed' and enough_memory(layout, row)
        why = status if status != 'passed' else 'extra headroom not confirmed by measurement'
        if self.checked_controls.get(id(layout)) == why:
            return []
        self.checked_controls[id(layout)] = why
        # A very narrow CE tile is the most useful rescue after allocation
        # failure. Do not flood the queue; cross-layout backups are independent.
        selected, tiles = [], []
        for candidate in candidates:
            if id(candidate) in self.used:
                continue
            if self.dominated[id(candidate)][1] == dominance.CE_SPLIT:
                # Same-layout CE tile controls already include the normal
                # planner margin. No additional cross-layout uncertainty.
                if not normal_clearance:
                    tiles.append(candidate)
            else:
                selected.append(candidate)
        if normal_clearance and not selected:
            self.checked_controls[id(layout)] = 'passed with verified VRAM safety margin'
        if tiles:
            selected.append(min(tiles, key=lambda p: max(m.required for m in p.peaks)))
        for candidate in selected:
            self._restore(candidate, phase + ': ' + why)
        return selected

    def restore_slow_replica(self, profiles, reports):
        # If a matched single-GPU control approaches/exceeds DDP, real
        # communication overhead contradicts the replica preference. Reopen
        # serial MP/sharding; don't assume a theoretical ranking is proof.
        fields = ('trial_effective_tokens', 'trial_supervised_tokens', 'trial_global_batch_size',
                  'linear_ce', 'activation_checkpointing', 'mixed_precision', 'tf32', 'batch_size',
                  'token_budget', 'batching', 'gdn_dispatch', 'varlen', 'fused_ops',
                  'attention_backend', 'compile_mode')
        passing = [(p, r) for p, r in zip(profiles, reports, strict=True)
                   if r['status'] == 'passed' and not r.get('screening_only')]
        single = [(p, r) for p, r in passing if p.mode == 'single']
        result = []
        for p, row in passing:
            if p.mode != 'ddp' or not self.backups.get(id(p)):
                continue
            if any(s.cards[0] in p.cards and all(row.get(k) == ref.get(k) for k in fields)
                   and row['tokens_per_second'] <= 1.05 * ref['tokens_per_second']
                   for s, ref in single):
                result.extend(self.restore(p, dict(status='replication gain not confirmed against matched single GPU'),
                                           phase='speed evidence', rules={dominance.REPLICA, dominance.DDP_SERIAL}))
        return result

    def _restore(self, layout, why):
        key = id(layout)
        self.reasons.pop(key, None)
        self.used.add(key)
        self.restored[key] = why

    def fallback(self, sample=None):
        for layout in self.fallbacks:
            if (sample and layout.batches and not layout.batches.budget
                    and len(sample[0]) < layout.batches.size * layout.replicas * (2 if layout.mp_pipeline else 1)):
                continue
            if id(layout) not in self.used and id(layout) not in self.attempted:
                self._restore(layout, 'no measured layout passed')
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
        elif id(p) in self.reasons or id(p) in self.deferred or id(p) in self.restored:
            status = 'deferred'
        else:
            status = 'shortlisted'
        result = dict(screening=status)
        if status == 'deferred':
            result['reason'] = (self.reasons.get(id(p)) or self.deferred.get(id(p))
                                or 'backup restored but not measured')
        if id(p) in self.estimates:
            result['estimate'] = asdict(self.estimates[id(p)])
        if id(p) in self.dominated:
            control, why = self.dominated[id(p)]
            result['dominance'] = dict(reason=why, preferred_control=dominance.describe(control),
                                       control_evidence=self.checked_controls.get(id(control), 'not measured'))
            if id(p) in self.restored:
                result['dominance']['restored_because'] = self.restored[id(p)]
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
                    dominance=dict(deferred=len(self.dominated), restored=len(self.restored),
                                   restored_trials=len(self.restored.keys() & self.attempted),
                                   remaining=sum(k not in self.restored for k in self.dominated),
                                   reasons=dict(Counter(why for _, why in self.dominated.values())),
                                   restored_because=dict(Counter(self.restored.values()))),
                    excluded=[dict(mode=k[0], mp_pipeline=k[1], reasons=dict(v))
                              for k, v in reasons.items()])
