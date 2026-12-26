"""Deterministic token-budget batching over lazy CPT/SFT datasets.

The legacy trainer shuffles example indices and slices fixed-size batches.  The
optional token planner keeps that path untouched, but plans complete optimizer
steps from token lengths before reading any tokens.  Packed plans use BFD bins;
unpacked token plans use the same bins as length-bucketed padded microbatches.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random

from .variable import VariableLengthBatch, VariableLengthExample, pack_indices


@dataclass(frozen=True)
class TokenBatching:
    packing: bool
    token_budget: int
    requested_token_budget: int
    scope: str
    shuffle: bool
    seed: int
    accumulation: int

    @property
    def enabled(self):
        return True

    def record(self):
        return dict(mode='packed' if self.packing else 'padded-tokens',
                    token_budget=self.token_budget, requested_token_budget=self.requested_token_budget,
                    token_budget_scope=self.scope,
                    shuffle=self.shuffle, seed=self.seed,
                    gradient_accumulation=self.accumulation,
                    automatic_microbatch_size=True)


@dataclass(frozen=True)
class EpochPlan:
    """A token-only epoch plan; no dataset row has been read yet."""

    bins: tuple[tuple[int, ...], ...]
    groups: tuple[tuple[tuple[tuple[int, ...], ...], ...], ...]
    lengths: tuple[int, ...]
    supervised: tuple[int, ...]
    token_budget: int
    packing: bool
    world: int
    accumulation: int

    def __len__(self):
        return len(self.groups)

    def rank_bins(self, group_index, rank):
        return self.groups[group_index][rank]

    def group_bins(self, group_index):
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
        bins = self.group_bins(group_index)
        tokens = sum(self.bin_tokens(bin_) for bin_ in bins)
        supervised = sum(self.bin_supervised(bin_) for bin_ in bins)
        allocated = sum(max(self.token_budget, self.bin_tokens(bin_)) for bin_ in bins)
        padding = 0.0
        if not self.packing:
            padded = sum(len(bin_) * max(self.lengths[index] for index in bin_) for bin_ in bins)
            padding = 1.0 - tokens / padded if padded else 0.0
        rank_valid_tokens = [sum(self.bin_tokens(bin_) for bin_ in rank)
                             for rank in self.groups[group_index]]
        rank_supervised_tokens = [sum(self.bin_supervised(bin_) for bin_ in rank)
                                  for rank in self.groups[group_index]]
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
    packing = getattr(args, 'packing', 'off') or 'off'
    budget = getattr(args, 'token_budget', None)
    if packing not in ('off', 'bfd'):
        raise ValueError('--packing must be off or bfd')
    if packing != 'bfd' and budget is None:
        return None
    if budget is None:
        raise ValueError('--packing bfd requires --token-budget')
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
    return TokenBatching(packing=packing == 'bfd', token_budget=local, requested_token_budget=budget,
                         scope=scope, shuffle=True if shuffle is None else bool(shuffle),
                         seed=getattr(args, 'seed', 42), accumulation=accumulation)


def decoder_lengths(dataset):
    """Return decoder-input lengths without reading mmap-backed token payloads."""
    if hasattr(dataset, 'example_lengths'):
        return tuple(length - 1 for length in dataset.example_lengths())
    return tuple(len(example.prompt) + len(example.target) - 1 for example in dataset)


def supervised_lengths(dataset):
    """Return effective supervision lengths without reading token payloads."""
    if hasattr(dataset, 'supervised_lengths'):
        return tuple(dataset.supervised_lengths())
    if hasattr(dataset, 'example_lengths'):
        return tuple(length - 1 for length in dataset.example_lengths())
    return tuple(len(example.target) for example in dataset)


def build_epoch_plan(dataset, policy, *, world, epoch):
    """Plan one epoch from lengths only, with deterministic per-epoch repacking."""
    if type(world) is not int or world < 1:
        raise ValueError('token batching world must be a positive integer')
    if type(policy.accumulation) is not int or policy.accumulation < 1:
        raise ValueError('gradient accumulation must be a positive integer')
    if type(epoch) is not int or epoch < 0:
        raise ValueError('epoch must be a non-negative integer')
    lengths = decoder_lengths(dataset)
    supervised = supervised_lengths(dataset)
    if len(lengths) != len(supervised):
        raise ValueError('Token batching received inconsistent length metadata')
    if not lengths:
        raise ValueError('Token batching needs a non-empty training split')
    if any(type(length) is not int or length < 1 for length in lengths):
        raise ValueError('Decoder lengths must be positive integers')
    if any(type(count) is not int or not 0 <= count <= length
           for count, length in zip(supervised, lengths, strict=True)):
        raise ValueError('Supervised lengths must be between zero and decoder length')
    seed = policy.seed + epoch
    bins = list(pack_indices(lengths, policy.token_budget, seed=seed,
                             shuffle=policy.shuffle))
    if policy.shuffle and len(bins) > 1:
        random.Random(seed ^ 0x5A17).shuffle(bins)
    bins = tuple(bins)

    microbatches = world * policy.accumulation
    groups = []
    for start in range(0, len(bins), microbatches):
        chunk = bins[start:start + microbatches]
        totals = [0] * world
        valid_totals = [0] * world
        supervised_totals = [0] * world
        assignment = {}
        assignment_counts = [0] * world

        def cost(pos):
            bin_ = chunk[pos]
            valid = sum(lengths[index] for index in bin_)
            targets = sum(supervised[index] for index in bin_)
            return valid + targets, valid, targets

        # Largest attention/supervision workload first, then stable chunk position.
        order = sorted(range(len(chunk)), key=lambda pos: (-cost(pos)[0], -cost(pos)[1],
                                                           -cost(pos)[2], pos))
        for pos in order:
            # Keep microbatch counts balanced so DDP/FSDP execute the same
            # number of backwards; balance combined valid/supervised work and
            # then each component within that count constraint.
            fewest = min(assignment_counts)
            rank = min((r for r in range(world) if assignment_counts[r] == fewest),
                       key=lambda r: (totals[r], valid_totals[r], supervised_totals[r], r))
            assignment[pos] = rank
            assignment_counts[rank] += 1
            workload, valid, targets = cost(pos)
            totals[rank] += workload
            valid_totals[rank] += valid
            supervised_totals[rank] += targets
        ranks = tuple(tuple(chunk[pos] for pos in range(len(chunk)) if assignment[pos] == rank)
                      for rank in range(world))
        groups.append(ranks)
    return EpochPlan(bins=bins, groups=tuple(groups), lengths=lengths, supervised=supervised,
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


__all__ = [
    'TokenBatching', 'EpochPlan', 'policy_from_args', 'decoder_lengths', 'supervised_lengths',
    'build_epoch_plan', 'materialize', 'materialize_group', 'fallback_batch',
    'epoch_metrics',
]
