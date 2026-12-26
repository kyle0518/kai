"""Differential, metadata-only, cache-lifetime, and scale regressions for packing."""
from bisect import bisect_left, insort
from hashlib import sha256
import gc
import json
import random
import struct
from types import SimpleNamespace
import unittest
import weakref

from training.plan_storage import CompactBins, RankedGroups, UIntVector, unsigned_typecode
from training.token_batching import (
    EpochPlan,
    EpochPlanCache,
    build_epoch_plan,
    epoch_metrics,
    policy_from_args,
)
from training.variable import (
    VariableLengthExample,
    _derived_seed,
    _sample_sort_key,
    pack,
    pack_indices,
    pack_indices_compact,
)


def legacy_pack_indices(lengths, token_budget, *, seed=None, shuffle=False, keys=None):
    """Frozen pre-scale BFD implementation used as the differential oracle."""
    values = tuple(lengths)
    items = list(range(len(values)))
    if shuffle:
        random.Random(_derived_seed(seed, 0, 'examples')).shuffle(items)
        items.sort(key=lambda index: -values[index])
    else:
        items.sort(key=lambda index: (-values[index], keys(index) if keys is not None else index))
    bins = []
    available = []
    for index in items:
        cost = values[index]
        if cost > token_budget:
            bins.append([index])
            continue
        position = bisect_left(available, (cost, -1))
        if position < len(available):
            remaining, bin_index = available.pop(position)
            bins[bin_index].append(index)
            insort(available, (remaining - cost, bin_index))
        else:
            bin_index = len(bins)
            bins.append([index])
            insort(available, (token_budget - cost, bin_index))
    return tuple(tuple(bin_) for bin_ in bins)


def legacy_build_epoch_plan(dataset, policy, *, world, epoch):
    """Frozen pre-scale planner, including its original rank assignment."""
    lengths = tuple(length - 1 for length in dataset.example_lengths())
    supervised = tuple(dataset.supervised_lengths())
    seed = policy.seed + epoch
    bins = list(legacy_pack_indices(lengths, policy.token_budget, seed=seed,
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

        order = sorted(range(len(chunk)), key=lambda pos: (-cost(pos)[0], -cost(pos)[1],
                                                           -cost(pos)[2], pos))
        for pos in order:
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


def dataset(lengths, supervised=None):
    if supervised is None:
        supervised = tuple(max(0, length - 1) for length in lengths)
    return SimpleNamespace(example_lengths=lambda: tuple(length + 1 for length in lengths),
                           supervised_lengths=lambda: tuple(supervised))


def options(*, budget, shuffle, seed, accumulation=1, packing='bfd', scope='rank'):
    return SimpleNamespace(packing=packing, token_budget=budget, token_budget_scope=scope,
                           packing_shuffle=shuffle, seed=seed,
                           gradient_accumulation=accumulation)


def fixed_cases():
    yield 'empty', [], 8
    yield 'equal', [8] * 17, 8
    yield 'long-tail', [1] * 80 + [2, 3, 5, 8, 13, 21, 34, 55, 89, 144], 32
    yield 'zero-remaining', [4, 6, 2, 8, 1, 7, 3, 5, 8, 8], 8
    yield 'overlong', [9, 10, 1, 8, 17, 2, 3], 8
    yield 'many-short', [1] * 5000, 64
    yield 'tail', [9, 8, 7, 6, 5, 4, 3, 2, 1], 7
    for case in range(100):
        rng = random.Random(0xBFD000 + case)
        n = rng.randint(1, 120)
        budget = rng.randint(1, 40)
        kind = case % 5
        if kind == 0:
            lengths = [rng.randint(1, max(1, budget)) for _ in range(n)]
        elif kind == 1:
            value = rng.randint(1, max(1, budget))
            lengths = [value] * n
        elif kind == 2:
            lengths = [rng.randint(1, min(8, max(1, budget))) for _ in range(n)]
            for _ in range(rng.randint(1, min(5, n))):
                lengths[rng.randrange(n)] = rng.randint(max(1, budget // 2), budget * 3)
        elif kind == 3:
            lengths = [rng.choice((1, 2, 3, budget, budget + 1)) for _ in range(n)]
        else:
            lengths = [rng.randint(1, budget * 2) for _ in range(n)]
        yield f'random-{case:03d}', lengths, budget


def pack_into(digest, bins):
    for bin_ in bins:
        digest.update(struct.pack('<Q', len(bin_)))
        for index in bin_:
            digest.update(struct.pack('<Q', index))


def plan_into(digest, plan):
    pack_into(digest, plan.bins)
    digest.update(struct.pack('<Q', len(plan.groups)))
    for group in plan.groups:
        digest.update(struct.pack('<Q', len(group)))
        for rank in group:
            pack_into(digest, rank)
    digest.update(json.dumps(epoch_metrics(plan), sort_keys=True).encode())
    for group_index in range(len(plan)):
        digest.update(json.dumps(plan.metrics(group_index), sort_keys=True).encode())


def golden_suite(cases):
    digest = sha256()
    for _name, lengths, budget in cases:
        if not lengths:
            continue
        rows = dataset(lengths)
        for shuffle in (False, True):
            for seed in (0, 42):
                for epoch in (0, 1):
                    for world in (1, 2, 4):
                        for accumulation in (1, 3):
                            policy = policy_from_args(
                                options(budget=budget, shuffle=shuffle, seed=seed,
                                        accumulation=accumulation), world)
                            plan_into(digest, build_epoch_plan(rows, policy, world=world, epoch=epoch))
    return digest.hexdigest()


class PackingDifferentialTests(unittest.TestCase):
    def test_fixed_pre_scale_golden_outputs(self):
        cases = list(fixed_cases())
        edges = [case for case in cases if not case[0].startswith('random-')]
        randoms = [case for case in cases if case[0].startswith('random-')]
        self.assertEqual(len(randoms), 100)
        # Captured from main SHA 82cd35b19176cd1f757389f1a16916199d057ec1
        # before any planner changes in this branch.
        self.assertEqual(golden_suite(edges),
                         '5fe76dd2b84f028e0a45701fe3044923cf613c7234f73bc6bb407dcd73a21f4e')
        self.assertEqual(golden_suite(randoms),
                         'd24a8fd90785c806d36586290df6285108d5ffc13899d7f2b65d677eded4133c')

    def test_pack_indices_matches_frozen_legacy_for_every_case(self):
        for name, lengths, budget in fixed_cases():
            for shuffle in (False, True):
                for seed in (0, 7, 42):
                    for keys in (None, lambda index: f'key-{index % 7}'):
                        with self.subTest(case=name, shuffle=shuffle, seed=seed, keys=keys is not None):
                            expected = legacy_pack_indices(lengths, budget, seed=seed,
                                                           shuffle=shuffle, keys=keys)
                            actual = pack_indices(lengths, budget, seed=seed,
                                                  shuffle=shuffle, keys=keys)
                            compact = pack_indices_compact(lengths, budget, seed=seed,
                                                           shuffle=shuffle, keys=keys)
                            self.assertEqual(actual, expected)
                            self.assertEqual(compact, expected)
                            flattened = [index for bin_ in actual for index in bin_]
                            self.assertEqual(sorted(flattened), list(range(len(lengths))))

    def test_epoch_plans_match_legacy_bins_groups_ranks_and_metrics(self):
        for name, lengths, budget in fixed_cases():
            if not lengths:
                continue
            rows = dataset(lengths)
            for shuffle in (False, True):
                for seed in (0, 42):
                    for epoch in (0, 1):
                        for world in (1, 2, 4):
                            for accumulation in (1, 3):
                                with self.subTest(case=name, shuffle=shuffle, seed=seed,
                                                  epoch=epoch, world=world, accumulation=accumulation):
                                    policy = policy_from_args(
                                        options(budget=budget, shuffle=shuffle, seed=seed,
                                                accumulation=accumulation), world)
                                    expected = legacy_build_epoch_plan(rows, policy, world=world,
                                                                       epoch=epoch)
                                    actual = build_epoch_plan(rows, policy, world=world, epoch=epoch)
                                    self.assertIsInstance(actual.bins, CompactBins)
                                    self.assertIsInstance(actual.groups, RankedGroups)
                                    self.assertIsInstance(actual.lengths, UIntVector)
                                    self.assertIsInstance(actual.supervised, UIntVector)
                                    self.assertEqual(actual.bins, expected.bins)
                                    self.assertEqual(actual.groups, expected.groups)
                                    self.assertEqual(actual.lengths, expected.lengths)
                                    self.assertEqual(actual.supervised, expected.supervised)
                                    self.assertEqual(epoch_metrics(actual), epoch_metrics(expected))
                                    self.assertEqual(len(actual), len(expected))
                                    flattened = [index for bin_ in actual.bins for index in bin_]
                                    self.assertEqual(sorted(flattened), list(range(len(lengths))))
                                    for group_index in range(len(actual)):
                                        self.assertEqual(actual.group_bins(group_index),
                                                         expected.group_bins(group_index))
                                        self.assertEqual(actual.group_indices(group_index),
                                                         expected.group_indices(group_index))
                                        self.assertEqual(actual.metrics(group_index),
                                                         expected.metrics(group_index))
                                        for rank in range(world):
                                            self.assertEqual(actual.rank_bins(group_index, rank),
                                                             expected.rank_bins(group_index, rank))

    def test_compact_plan_preserves_hash_and_padded_metrics(self):
        rows = dataset([9, 1, 8, 2, 7, 3, 6, 4, 5], [5, 0, 4, 1, 3, 2, 1, 4, 5])
        for packing in ('bfd', 'off'):
            policy = policy_from_args(
                options(budget=10, shuffle=True, seed=13, accumulation=2, packing=packing),
                world=3)
            expected = legacy_build_epoch_plan(rows, policy, world=3, epoch=1)
            actual = build_epoch_plan(rows, policy, world=3, epoch=1)
            self.assertEqual(actual, expected)
            self.assertEqual(hash(actual), hash(expected))
            self.assertEqual(epoch_metrics(actual), epoch_metrics(expected))
            for group_index in range(len(actual)):
                self.assertEqual(actual.metrics(group_index), expected.metrics(group_index))

    def test_token_pack_matches_frozen_legacy_algorithm(self):
        def samples(lengths):
            return [VariableLengthExample.from_example(
                SimpleNamespace(prompt=[9000 + index], target=[1] * length),
                sample_id=f'sample-{index}', sample_index=index, document_index=index)
                for index, length in enumerate(lengths)]

        def legacy_pack(items, token_budget, seed=None, shuffle=False, shuffle_bins=False):
            values = tuple(sample.num_tokens for sample in items)
            if shuffle:
                order = list(range(len(items)))
                random.Random(_derived_seed(seed, 0, 'examples')).shuffle(order)
                order.sort(key=lambda index: -values[index])
            else:
                order = sorted(range(len(items)), key=lambda index: _sample_sort_key(items[index]))
            bins = []
            available = []
            for index in order:
                cost = values[index]
                if cost > token_budget:
                    bins.append([items[index]])
                    continue
                position = bisect_left(available, (cost, -1))
                if position < len(available):
                    remaining, bin_index = available.pop(position)
                    bins[bin_index].append(items[index])
                    insort(available, (remaining - cost, bin_index))
                else:
                    bin_index = len(bins)
                    bins.append([items[index]])
                    insort(available, (token_budget - cost, bin_index))
            result = tuple(tuple(bin_) for bin_ in bins)
            if shuffle_bins and len(result) > 1:
                result = list(result)
                random.Random(_derived_seed(seed, 0, 'bins')).shuffle(result)
                result = tuple(result)
            return result

        for name, lengths, budget in fixed_cases():
            if len(lengths) > 200:
                continue
            items = samples(lengths)
            for shuffle in (False, True):
                for shuffle_bins in (False, True):
                    with self.subTest(case=name, shuffle=shuffle, shuffle_bins=shuffle_bins):
                        expected = legacy_pack(items, budget, seed=13, shuffle=shuffle,
                                               shuffle_bins=shuffle_bins)
                        actual = pack(items, budget, seed=13, shuffle=shuffle,
                                      shuffle_bins=shuffle_bins)
                        self.assertEqual(tuple(batch.samples for batch in actual), expected)

    def test_many_short_samples_and_non_divisible_tail(self):
        lengths = [1] * 100_000
        expected = legacy_pack_indices(lengths, 64)
        actual = pack_indices_compact(lengths, 64)
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual), 1563)
        self.assertEqual(sorted(index for bin_ in actual for index in bin_), list(range(len(lengths))))

        rows = dataset([7, 6, 5, 4, 3, 2, 1])
        policy = policy_from_args(options(budget=8, shuffle=False, seed=3, accumulation=3), world=2)
        expected_plan = legacy_build_epoch_plan(rows, policy, world=2, epoch=4)
        actual_plan = build_epoch_plan(rows, policy, world=2, epoch=4)
        self.assertEqual(actual_plan.bins, expected_plan.bins)
        self.assertEqual(actual_plan.groups, expected_plan.groups)
        self.assertLess(len(actual_plan.bins), len(actual_plan) * 2 * 3)
        self.assertEqual(sorted(index for bin_ in actual_plan.bins for index in bin_),
                         list(range(7)))


class MetadataAndCacheTests(unittest.TestCase):
    def test_planning_never_reads_token_payloads(self):
        class MetadataOnly:
            def __init__(self):
                self.length_reads = 0
                self.supervised_reads = 0

            def example_lengths(self):
                self.length_reads += 1
                return (10, 6, 6, 3, 2)

            def supervised_lengths(self):
                self.supervised_reads += 1
                return (9, 1, 4, 0, 1)

            def __getitem__(self, _index):
                raise AssertionError('planning attempted to read token payloads')

            def __iter__(self):
                raise AssertionError('planning attempted to iterate token payloads')

        rows = MetadataOnly()
        policy = policy_from_args(options(budget=8, shuffle=True, seed=11), world=2)
        plan = build_epoch_plan(rows, policy, world=2, epoch=3)
        self.assertEqual((rows.length_reads, rows.supervised_reads), (1, 1))
        self.assertEqual(sorted(index for bin_ in plan.bins for index in bin_), list(range(5)))

    def test_interrupted_attempt_rebuilds_identical_following_indices(self):
        rows = dataset([9, 8, 8, 7, 6, 5, 4, 4, 3, 2, 2, 1] * 3)
        policy = policy_from_args(options(budget=10, shuffle=True, seed=29, accumulation=2), world=2)
        plans = [build_epoch_plan(rows, policy, world=2, epoch=epoch) for epoch in range(3)]
        expected = [plan.group_indices(group) for plan in plans for group in range(len(plan))]
        steps_per_epoch = len(plans[0])
        interrupted_attempt = 5
        cache = EpochPlanCache(rows, policy, world=2)
        for attempt in range(interrupted_attempt):
            epoch, group = divmod(attempt, steps_per_epoch)
            self.assertEqual(cache(epoch).group_indices(group), expected[attempt])
        # A fresh process/cache reconstructs the same cursor after interruption.
        rebuilt = EpochPlanCache(rows, policy, world=2)
        for attempt in range(interrupted_attempt, len(expected)):
            epoch, group = divmod(attempt, steps_per_epoch)
            self.assertEqual(rebuilt(epoch).group_indices(group), expected[attempt])

    def test_default_cache_releases_evicted_plans_and_keeps_only_epoch_zero_metrics(self):
        rows = dataset([8, 7, 6, 5, 4])
        policy = policy_from_args(options(budget=10, shuffle=True, seed=5), world=1)
        cache = EpochPlanCache(rows, policy, world=1)
        references = []
        zero_metrics = None
        for epoch in range(10):
            plan = cache(epoch)
            if epoch == 0:
                zero_metrics = epoch_metrics(plan)
            references.append(weakref.ref(plan))
            self.assertEqual(len(cache), 1)
            self.assertEqual(cache.cached_epochs, (epoch,))
            del plan
            gc.collect()
            if epoch:
                self.assertIsNone(references[-2]())
        self.assertEqual(cache.epoch_zero_metrics, zero_metrics)
        self.assertEqual(cache.cached_epochs, (9,))
        self.assertEqual(len(cache), 1)

    def test_cache_is_a_drop_in_plan_for_epoch_callable(self):
        rows = dataset([9, 8, 7, 6, 5, 4])
        policy = policy_from_args(options(budget=10, shuffle=True, seed=17, accumulation=2), world=2)
        cache = EpochPlanCache(rows, policy, world=2)
        plan_for_epoch = cache.get
        self.assertIs(plan_for_epoch.__self__, cache)
        for epoch in range(4):
            self.assertEqual(plan_for_epoch(epoch),
                             build_epoch_plan(rows, policy, world=2, epoch=epoch))
        self.assertEqual(cache.cached_epochs, (3,))

        disabled = EpochPlanCache(rows, None, world=2)
        self.assertIsNone(disabled(0))
        self.assertIsNone(disabled(-1))
        self.assertEqual(len(disabled), 0)
        self.assertIsNone(disabled.epoch_zero_metrics)

    def test_cache_zero_capacity_and_lru_capacity(self):
        rows = dataset([3, 2, 1])
        policy = policy_from_args(options(budget=4, shuffle=False, seed=0), world=1)
        uncached = EpochPlanCache(rows, policy, world=1, max_plans=0)
        plan = uncached(0)
        self.assertEqual(len(uncached), 0)
        self.assertEqual(uncached.epoch_zero_metrics, epoch_metrics(plan))
        del plan

        lru = EpochPlanCache(rows, policy, world=1, max_plans=2)
        first = lru(0)
        lru(1)
        self.assertIs(lru(0), first)
        lru(2)
        self.assertEqual(lru.cached_epochs, (0, 2))

    def test_cache_validation_clear_and_builder_calls(self):
        rows = dataset([3, 2, 1])
        policy = policy_from_args(options(budget=4, shuffle=False, seed=0), world=1)
        for invalid in (-1, True, 1.5):
            with self.subTest(max_plans=invalid), self.assertRaises(ValueError):
                EpochPlanCache(rows, policy, world=1, max_plans=invalid)
        for invalid in (0, True):
            with self.subTest(world=invalid), self.assertRaises(ValueError):
                EpochPlanCache(rows, policy, world=invalid)

        calls = []

        def builder(dataset_, policy_, *, world, epoch):
            calls.append((dataset_, policy_, world, epoch))
            return build_epoch_plan(dataset_, policy_, world=world, epoch=epoch)

        cache = EpochPlanCache(rows, policy, world=1, builder=builder)
        for invalid in (-1, True, 1.5):
            with self.subTest(epoch=invalid), self.assertRaises(ValueError):
                cache.get(invalid)
        first = cache(0)
        self.assertIs(cache(0), first)
        self.assertEqual(len(calls), 1)
        metrics = cache.epoch_zero_metrics
        cache.clear()
        self.assertEqual(cache.cached_epochs, ())
        self.assertEqual(len(cache), 0)
        self.assertIs(cache.epoch_zero_metrics, metrics)

    def test_compact_sequence_access_and_views(self):
        vector = UIntVector([0, 255, 256, 65535])
        self.assertEqual(vector[-1], 65535)
        self.assertEqual(vector[1:3], (255, 256))
        self.assertIsInstance(vector[1:3], UIntVector)
        bins = CompactBins(UIntVector([2, 0, 1]), UIntVector([0, 2, 3]))
        self.assertEqual(len(bins), 2)
        self.assertEqual(bins[-1], (1,))
        self.assertEqual(bins[True], (1,))
        self.assertEqual(bins[:], ((2, 0), (1,)))
        self.assertEqual(bins.bin_view(0), (2, 0))
        self.assertIsInstance(bins.bin_view(0), UIntVector)
        with self.assertRaises(TypeError):
            bins[1.0]
        with self.assertRaises(IndexError):
            bins[2]

    def test_high_world_group_access_and_metrics_materialize_each_bin_once(self):
        class CountingBins(CompactBins):
            def __init__(self, indices, offsets):
                super().__init__(indices, offsets)
                self.reads = 0

            def __getitem__(self, index):
                self.reads += 1
                return super().__getitem__(index)

        count = 128
        bins = CountingBins(UIntVector(range(count)), UIntVector(range(count + 1)))
        groups = RankedGroups(bins, UIntVector(range(count)), world=count, microbatches=count)
        plan = EpochPlan(bins=bins, groups=groups, lengths=UIntVector([1] * count),
                         supervised=UIntVector([1] * count), token_budget=1,
                         packing=True, world=count, accumulation=1)
        bins.reads = 0
        metrics = plan.metrics(0)
        self.assertEqual(bins.reads, count)
        self.assertEqual(metrics['valid_tokens'], count)
        self.assertEqual(metrics['rank_valid_tokens'], [1] * count)
        bins.reads = 0
        self.assertEqual(groups.group_bins(0), tuple((index,) for index in range(count)))
        self.assertEqual(bins.reads, count)

    def test_compact_integer_widths_and_unbounded_cumulative_metrics(self):
        self.assertEqual(unsigned_typecode(0xFF), 'B')
        self.assertEqual(unsigned_typecode(0x100), 'H')
        self.assertEqual(unsigned_typecode(0xFFFFFFFF), 'I')
        self.assertEqual(unsigned_typecode(0x100000000), 'Q')
        with self.assertRaises(OverflowError):
            unsigned_typecode(1 << 64)

        bad_lengths = SimpleNamespace(example_lengths=lambda: (True,),
                                      supervised_lengths=lambda: (0,))
        policy = policy_from_args(options(budget=4, shuffle=False, seed=0), world=1)
        with self.assertRaisesRegex(ValueError, 'Decoder lengths must be positive integers'):
            build_epoch_plan(bad_lengths, policy, world=1, epoch=0)
        bad_supervised = SimpleNamespace(example_lengths=lambda: (2,),
                                         supervised_lengths=lambda: (True,))
        with self.assertRaisesRegex(ValueError, 'Supervised lengths must be between zero'):
            build_epoch_plan(bad_supervised, policy, world=1, epoch=0)

        huge = (1 << 64) - 1
        rows = dataset([huge, huge], [huge, huge])
        policy = policy_from_args(options(budget=huge, shuffle=False, seed=0), world=1)
        plan = build_epoch_plan(rows, policy, world=1, epoch=0)
        self.assertEqual(plan.lengths[0], huge)
        metrics = epoch_metrics(plan)
        self.assertEqual(metrics['valid_tokens'], 2 * huge)
        self.assertEqual(metrics['supervised_tokens'], 2 * huge)
        self.assertGreater(metrics['valid_tokens'], 1 << 64)

        # A huge budget must not create a dense remaining-capacity index.
        bins = pack_indices_compact([1, 2, 3, 4], 1 << 63, shuffle=False)
        self.assertEqual(bins, ((3, 2, 1, 0),))


if __name__ == '__main__':
    unittest.main()
