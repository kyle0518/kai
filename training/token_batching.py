"""Deterministic token-budget batching over lazy CPT/SFT datasets.

The legacy trainer shuffles example indices and slices fixed-size batches.  The
optional token planner keeps that path untouched, but plans complete optimizer
steps from lengths before reading any tokens. Packed plans use BFD. Padded
length buckets and padded BFD bound the physical rectangle. Legacy padded
BFD (sum-budget) remains available only to reproduce recorded checkpoints.
"""
from __future__ import annotations

from array import array
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
import math
import random

from .plan_storage import CompactBins, RankedGroups, UIntVector, unsigned_typecode
from .variable import VariableLengthBatch, VariableLengthExample, pack_indices_compact


@dataclass(frozen=True)
class TokenBatching:
    packing: bool
    token_budget: int
    requested_token_budget: int
    scope: str
    shuffle: bool
    seed: int
    accumulation: int
    bucket: bool = False
    padded_bfd: bool = False

    @property
    def enabled(self):
        return True

    def record(self):
        result = dict(mode='packed' if self.packing else 'padded-tokens',
                    token_budget=self.token_budget, requested_token_budget=self.requested_token_budget,
                    token_budget_scope=self.scope,
                    shuffle=self.shuffle, seed=self.seed,
                    gradient_accumulation=self.accumulation,
                    automatic_microbatch_size=True)
        if self.bucket:
            result['grouping'] = 'length-v1'
        elif self.padded_bfd:
            result['grouping'] = 'physical-bfd-v1'
        return result


@dataclass(frozen=True)
class EpochPlan:
    """A token-only epoch plan; no dataset row has been read yet."""

    bins: CompactBins
    groups: RankedGroups
    lengths: UIntVector
    supervised: UIntVector
    token_budget: int
    packing: bool
    world: int
    accumulation: int

    def __len__(self):
        return len(self.groups)

    def rank_bins(self, group_index, rank):
        if isinstance(self.groups, RankedGroups):
            return self.groups.rank_bins(group_index, rank)
        return self.groups[group_index][rank]

    def group_bins(self, group_index):
        if isinstance(self.groups, RankedGroups):
            return self.groups.group_bins(group_index)
        return tuple(bin_ for rank in self.groups[group_index] for bin_ in rank)

    def group_indices(self, group_index):
        return tuple(index for bin_ in self.group_bins(group_index) for index in bin_)

    def bin_tokens(self, bin_):
        return sum(self.lengths[index] for index in bin_)

    def bin_supervised(self, bin_):
        return sum(self.supervised[index] for index in bin_)

    def bin_workload(self, bin_):
        """Proxy for attention plus supervised-token projection work."""
        return self.bin_tokens(bin_) + self.bin_supervised(bin_)

    def metrics(self, group_index):
        ranks = self.groups[group_index]
        bins = tuple(bin_ for rank in ranks for bin_ in rank)
        tokens = sum(self.bin_tokens(bin_) for bin_ in bins)
        supervised = sum(self.bin_supervised(bin_) for bin_ in bins)
        allocated = sum(max(self.token_budget, self.bin_tokens(bin_)) for bin_ in bins)
        padding = 0.0
        if not self.packing:
            padded = sum(len(bin_) * max(self.lengths[index] for index in bin_) for bin_ in bins)
            padding = 1.0 - tokens / padded if padded else 0.0
        rank_valid_tokens = [sum(self.bin_tokens(bin_) for bin_ in rank)
                             for rank in ranks]
        rank_supervised_tokens = [sum(self.bin_supervised(bin_) for bin_ in rank)
                                  for rank in ranks]
        rank_workload = [valid + supervised
                         for valid, supervised in zip(rank_valid_tokens, rank_supervised_tokens, strict=True)]

        def spread(values):
            return max(values) - min(values)

        def ratio(values):
            return max(values) / min(values) if min(values) else None

        return dict(valid_tokens=tokens, supervised_tokens=supervised,
                    padding_ratio=padding,
                    packing_utilization=tokens / allocated if allocated else 0.0,
                    # ``rank_tokens`` remains an alias for older metrics readers.
                    rank_tokens=rank_valid_tokens,
                    rank_valid_tokens=rank_valid_tokens,
                    rank_supervised_tokens=rank_supervised_tokens,
                    rank_workload=rank_workload,
                    rank_valid_token_difference=spread(rank_valid_tokens),
                    rank_supervised_token_difference=spread(rank_supervised_tokens),
                    rank_workload_difference=spread(rank_workload),
                    rank_workload_ratio=ratio(rank_workload))


def policy_from_args(args, world):
    """Resolve the optional token policy; ``None`` selects the legacy path."""
    budget = getattr(args, 'token_budget', None)
    packing = getattr(args, 'packing', None) or ('bucket' if budget is not None else 'off')
    if packing not in ('off', 'bucket', 'bfd'):
        raise ValueError('--packing must be off, bucket or bfd')
    if packing == 'off' and budget is None:
        return None
    if budget is None:
        raise ValueError(f'--packing {packing} requires --token-budget')
    if type(budget) is not int or budget < 1:
        raise ValueError('--token-budget must be a positive integer')
    scope = getattr(args, 'token_budget_scope', 'rank') or 'rank'
    accumulation = getattr(args, 'gradient_accumulation', 16)
    if scope not in ('rank', 'global'):
        raise ValueError('--token-budget-scope must be rank or global')
    if type(world) is not int or world < 1:
        raise ValueError('token batching world must be a positive integer')
    if type(accumulation) is not int or accumulation < 1:
        raise ValueError('gradient accumulation must be a positive integer')
    if scope == 'global':
        local = max(1, math.ceil(budget / (world * accumulation)))
    else:
        local = budget
    shuffle = getattr(args, 'packing_shuffle', True)
    return TokenBatching(packing=packing == 'bfd', bucket=packing == 'bucket',
                         padded_bfd=(packing == 'off' and not getattr(args, '_kai_legacy_padded_bfd', False)),
                         token_budget=local, requested_token_budget=budget,
                         scope=scope, shuffle=True if shuffle is None else bool(shuffle),
                         seed=getattr(args, 'seed', 42), accumulation=accumulation)


class _DecoderLengths(Sequence):
    """Length-minus-one view that does not allocate a tuple of Python ints."""

    def __init__(self, values):
        self._values = values

    def __len__(self):
        return len(self._values)

    def __getitem__(self, index):
        return self._values[index] - 1


def decoder_lengths(dataset, *, compact=False):
    """Return decoder-input lengths without reading mmap-backed token payloads."""
    if hasattr(dataset, 'example_lengths'):
        raw = dataset.example_lengths()
        if compact and hasattr(raw, '__len__') and hasattr(raw, '__getitem__'):
            values = _DecoderLengths(raw)
        else:
            values = (length - 1 for length in raw)
    else:
        values = (len(example.prompt) + len(example.target) - 1 for example in dataset)
    if compact:
        # Validate before array conversion: array('B') would otherwise coerce
        # bools to ints and silently accept metadata the tuple path rejected.
        if not isinstance(values, Sequence):
            values = tuple(values)
        if any(type(length) is not int or length < 1 for length in values):
            raise ValueError('Decoder lengths must be positive integers')
        return UIntVector(values)
    return tuple(values)


def supervised_lengths(dataset, *, compact=False):
    """Return effective supervision lengths without reading token payloads."""
    if hasattr(dataset, 'supervised_lengths'):
        values = dataset.supervised_lengths()
    elif hasattr(dataset, 'example_lengths'):
        values = (length - 1 for length in dataset.example_lengths())
    else:
        values = (len(example.target) for example in dataset)
    if compact:
        if not isinstance(values, Sequence):
            values = tuple(values)
        if any(type(count) is not int or count < 0 for count in values):
            raise ValueError('Supervised lengths must be between zero and decoder length')
        return UIntVector(values)
    return tuple(values)


def length_buckets(lengths, budget, *, seed=0, shuffle=False, similar=True):
    """Sort once, then fill physical rectangles without splitting rows.

    Descending lengths fix a bin's maximum at its first row. Each shorter
    row costs that maximum, not its own length. Thus physical best-fit
    decreasing fills the current bin until its rectangle is full. The
    bucket policy additionally declines tails shorter than half its width.
    A single over-budget row is kept intact.
    """
    if budget < 1:
        raise ValueError('Token budget must be positive')
    order = list(range(len(lengths)))
    if shuffle:
        random.Random(seed).shuffle(order)
    order.sort(key=lengths.__getitem__, reverse=True)
    offsets = array(unsigned_typecode(len(order)), [0])
    start = 0
    for pos, index in enumerate(order):
        width = lengths[order[start]]
        # Avoid filling a long row with extremely short tails even if space remains.
        if pos > start and ((pos - start + 1) * width > budget or (similar and 2 * lengths[index] < width)):
            offsets.append(pos)
            start = pos
    if order:
        offsets.append(len(order))
    return CompactBins(UIntVector(order), UIntVector._from_array(offsets))


def padded_bfd_indices(lengths, budget, *, seed=0, shuffle=False):
    """Best-fit decreasing using physical padded positions, not token sums."""
    return length_buckets(lengths, budget, seed=seed, shuffle=shuffle, similar=False)


def assign_ranks(chunk, lengths, supervised, world, *, padded=False):
    """Stable trainer rank assignment for one optimizer update of sorted bins.

    Use the same physical/target cost and count constraint for Train and
    Verify. Padded controls charge the actual rectangle; packed rows charge
    valid tokens. A matched packed arm reuses its padded control's assignment.
    """
    totals = [0] * world
    valid_totals = [0] * world
    supervised_totals = [0] * world
    assignment_counts = [0] * world
    costs = []
    for bin_ in chunk:
        valid = sum(lengths[index] for index in bin_)
        targets = sum(supervised[index] for index in bin_)
        physical = len(bin_) * lengths[bin_[0]] if padded else valid
        costs.append((physical + targets, valid, targets))

    # Largest attention/supervision workload first, then stable chunk position.
    order = sorted(range(len(chunk)), key=lambda pos: (-costs[pos][0], -costs[pos][1],
                                                       -costs[pos][2], pos))
    assignment = [0] * len(chunk)
    for pos in order:
        # Keep microbatch counts balanced so DDP/FSDP execute the same
        # number of backwards; balance combined valid/supervised work and
        # then each component within that count constraint.
        fewest = min(assignment_counts)
        rank = min((r for r in range(world) if assignment_counts[r] == fewest),
                   key=lambda r: (totals[r], valid_totals[r], supervised_totals[r], r))
        assignment[pos] = rank
        assignment_counts[rank] += 1
        workload, valid, targets = costs[pos]
        totals[rank] += workload
        valid_totals[rank] += valid
        supervised_totals[rank] += targets
    return assignment


def build_epoch_plan(dataset, policy, *, world, epoch):
    """Plan one epoch from lengths only, with deterministic per-epoch repacking."""
    if type(world) is not int or world < 1:
        raise ValueError('token batching world must be a positive integer')
    if type(policy.accumulation) is not int or policy.accumulation < 1:
        raise ValueError('gradient accumulation must be a positive integer')
    if type(epoch) is not int or epoch < 0:
        raise ValueError('epoch must be a non-negative integer')
    lengths = decoder_lengths(dataset, compact=True)
    supervised = supervised_lengths(dataset, compact=True)
    if len(lengths) != len(supervised):
        raise ValueError('Token batching received inconsistent length metadata')
    if not lengths:
        raise ValueError('Token batching needs a non-empty training split')
    if any(count > length for count, length in zip(supervised, lengths, strict=True)):
        raise ValueError('Supervised lengths must be between zero and decoder length')
    seed = policy.seed + epoch
    group_rows = (length_buckets if policy.bucket else padded_bfd_indices
                  if policy.padded_bfd else pack_indices_compact)
    bins = group_rows(lengths, policy.token_budget, seed=seed, shuffle=policy.shuffle)
    if policy.shuffle and len(bins) > 1:
        # Shuffling bin positions is identical to shuffling the bin objects,
        # while letting CompactBins rebuild its CSR arrays without retaining a
        # Python tuple for every bin.
        order = list(range(len(bins)))
        random.Random(seed ^ 0x5A17).shuffle(order)
        bins = bins.take(order)

    microbatches = world * policy.accumulation
    rank_values = array(unsigned_typecode(world - 1))
    for start in range(0, len(bins), microbatches):
        chunk = tuple(bins[position] for position in range(start, min(start + microbatches, len(bins))))
        rank_values.extend(assign_ranks(chunk, lengths, supervised, world,
                                        padded=policy.bucket or policy.padded_bfd))
    groups = RankedGroups(bins, UIntVector._from_array(rank_values), world, microbatches)
    return EpochPlan(bins=bins, groups=groups, lengths=lengths, supervised=supervised,
                     token_budget=policy.token_budget, packing=policy.packing,
                     world=world, accumulation=policy.accumulation)


def materialize(dataset, bins, *, packing):
    """Read only the rows in the requested bins and build execution microbatches."""
    result = []
    for bin_ in bins:
        examples = [dataset[index] for index in bin_]
        if not packing:
            result.append(examples)
            continue
        samples = [VariableLengthExample.from_example(
            example, sample_id=f'sample-{index}', document_id=f'document-{index}',
            sample_index=index, document_index=index)
            for index, example in zip(bin_, examples, strict=True)]
        result.append(VariableLengthBatch.from_examples(samples))
    return result


def materialize_group(plan, dataset, group_index, rank):
    return materialize(dataset, plan.rank_bins(group_index, rank), packing=plan.packing)


def fallback_batch(plan, dataset):
    """A real, deterministic microbatch for ranks with an empty tail."""
    return materialize(dataset, (plan.bins[0],), packing=plan.packing)[0]


def epoch_metrics(plan):
    """Whole-epoch padding and packing utilization from the token-only plan."""
    tokens = sum(sum(plan.lengths[index] for index in bin_) for bin_ in plan.bins)
    supervised = sum(sum(plan.supervised[index] for index in bin_) for bin_ in plan.bins)
    allocated = sum(max(plan.token_budget,
                        sum(plan.lengths[index] for index in bin_)) for bin_ in plan.bins)
    padding = 0.0
    if not plan.packing:
        padded = sum(len(bin_) * max(plan.lengths[index] for index in bin_) for bin_ in plan.bins)
        padding = 1.0 - tokens / padded if padded else 0.0
    return dict(packed_batches=len(plan.bins), valid_tokens=tokens,
                supervised_tokens=supervised,
                padding_ratio=padding,
                packing_utilization=tokens / allocated if allocated else 0.0)


class EpochPlanCache:
    """Build deterministic epoch plans while retaining at most ``max_plans``.

    The default keeps one complete epoch.  Epoch-0 aggregate metrics are kept
    separately as a small dictionary, so dry-run/reporting callers do not need
    to pin the epoch-0 plan after it has been evicted.  A requested new plan is
    built before the oldest cached plan is released; callers that also keep a
    local reference can therefore transiently hold two plans across an epoch
    boundary, but the cache itself never exceeds ``max_plans``.
    """

    def __init__(self, dataset, policy, *, world, max_plans=1, builder=None):
        if type(max_plans) is not int or max_plans < 0:
            raise ValueError('max_plans must be a non-negative integer')
        if type(world) is not int or world < 1:
            raise ValueError('token batching world must be a positive integer')
        self.dataset = dataset
        self.policy = policy
        self.world = world
        self.max_plans = max_plans
        self.epoch_zero_metrics = None
        self._plans = OrderedDict()
        self._builder = build_epoch_plan if builder is None else builder

    def __len__(self):
        return len(self._plans)

    @property
    def cached_epochs(self):
        return tuple(self._plans)

    def get(self, epoch):
        if self.policy is None:
            # Match the legacy plan_for_epoch contract when token batching is off.
            return None
        if type(epoch) is not int or epoch < 0:
            raise ValueError('epoch must be a non-negative integer')
        plan = self._plans.get(epoch)
        if plan is not None:
            self._plans.move_to_end(epoch)
            return plan
        plan = self._builder(self.dataset, self.policy, world=self.world, epoch=epoch)
        if epoch == 0:
            self.epoch_zero_metrics = epoch_metrics(plan)
        self._plans[epoch] = plan
        while len(self._plans) > self.max_plans:
            self._plans.popitem(last=False)
        return plan

    __call__ = get

    def clear(self):
        self._plans.clear()


__all__ = [
    'TokenBatching', 'EpochPlan', 'EpochPlanCache', 'policy_from_args',
    'decoder_lengths', 'supervised_lengths', 'build_epoch_plan', 'materialize',
    'materialize_group', 'fallback_batch', 'epoch_metrics',
]
