"""Single-threaded CPU benchmark for legacy and scalable token packing.

Examples (run from the repository root)::

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python3 evaluation/bench_packing.py --implementation new \
      --samples 100000 --distribution long-tail --max-length 4096 \
      --token-budget 2048 --seed 42 --world 2 --accumulation 4

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python3 evaluation/bench_packing.py --implementation both --check-equivalence \
      --samples 2000 --distribution uniform --max-length 512 \
      --token-budget 256 --seed 42 --world 2 --accumulation 2

``both`` runs the old and new implementations in separate, sequential child
processes.  Large runs should be executed in an isolated environment rather
than on a shared development host.
"""
from __future__ import annotations

import argparse
from array import array
from bisect import bisect_left, insort
from hashlib import sha256
import gc
import json
import os
from pathlib import Path
import platform
import random
import resource
import struct
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Set these before importing anything that might initialise a numeric runtime.
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return number


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError('expected a non-negative integer')
    return number


def parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--samples', type=positive, default=100_000)
    p.add_argument('--distribution', choices=('uniform', 'equal', 'short', 'long-tail',
                                              'overlong', 'zero-remainder'), default='uniform')
    p.add_argument('--max-length', type=positive, default=4096,
                   help='maximum decoder length (the exact length for equal)')
    p.add_argument('--token-budget', type=positive, required=True)
    p.add_argument('--seed', type=nonnegative, default=42)
    p.add_argument('--world', type=positive, default=1)
    p.add_argument('--accumulation', type=positive, default=1)
    p.add_argument('--epoch', type=nonnegative, default=0)
    p.add_argument('--no-shuffle', action='store_true')
    p.add_argument('--implementation', choices=('old', 'new', 'both'), default='both')
    p.add_argument('--check-equivalence', action='store_true',
                   help='fail when old/new result digests differ')
    p.add_argument('--json', type=Path, metavar='FILE', help='write machine-readable results')
    return p


class MetadataDataset:
    """Array-backed lengths; token access deliberately fails."""

    def __init__(self, example_lengths, supervised_lengths):
        self._example_lengths = example_lengths
        self._supervised_lengths = supervised_lengths

    def example_lengths(self):
        return self._example_lengths

    def supervised_lengths(self):
        # CPT-style all-supervised metadata.
        return self._supervised_lengths

    def __getitem__(self, _index):
        raise AssertionError('benchmark planning attempted to read token payloads')

    def __iter__(self):
        raise AssertionError('benchmark planning attempted to iterate token payloads')


def make_dataset(args):
    rng = random.Random(args.seed)
    maximum = args.max_length
    budget = args.token_budget
    short_max = min(8, maximum)
    tail_max = min(64, maximum)
    largest = (budget + max(1, maximum // 8)
               if args.distribution == 'overlong' else max(maximum, budget))
    typecode = 'I' if max(largest + 1, budget + 2) <= 0xFFFFFFFF else 'Q'
    example_lengths = array(typecode)
    supervised_lengths = array(typecode)
    for index in range(args.samples):
        distribution = args.distribution
        if distribution == 'uniform':
            value = rng.randint(1, maximum)
        elif distribution == 'equal':
            value = maximum
        elif distribution == 'short':
            value = rng.randint(1, short_max)
        elif distribution == 'long-tail':
            value = (rng.randint(1, tail_max) if rng.random() < .95
                     else rng.randint(max(1, tail_max // 2), maximum))
        elif distribution == 'overlong':
            value = budget + rng.randint(1, max(1, maximum // 8)) if index % 97 == 0 else rng.randint(1, maximum)
        elif distribution == 'zero-remainder':
            value = rng.choice((budget, max(1, budget // 2), 1))
        else:  # pragma: no cover - argparse constrains this
            raise ValueError(distribution)
        example_lengths.append(value + 1)
        supervised_lengths.append(value)
    return MetadataDataset(example_lengths, supervised_lengths)


def legacy_seed_number(seed):
    if seed is None:
        return 0
    if type(seed) is int:
        return seed
    return int.from_bytes(sha256(repr(seed).encode('utf-8')).digest()[:8], 'big')


def legacy_derived_seed(seed, epoch, namespace):
    payload = f'{legacy_seed_number(seed)}:{epoch}:{namespace}'.encode('utf-8')
    return int.from_bytes(sha256(payload).digest()[:16], 'big')


def legacy_pack_indices(lengths, token_budget, *, seed=None, shuffle=False):
    """Frozen main@82cd35b BFD implementation."""
    values = tuple(lengths)
    items = list(range(len(values)))
    if shuffle:
        random.Random(seed).shuffle(items)
        items.sort(key=lambda index: -values[index])
    else:
        items.sort(key=lambda index: (-values[index], index))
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
    """Frozen main@82cd35b epoch planner, including rank assignment."""
    from training.token_batching import EpochPlan

    lengths = tuple(length - 1 for length in dataset.example_lengths())
    supervised = tuple(dataset.supervised_lengths())
    # Freeze the baseline seed derivation here too, so future planner changes
    # cannot silently alter what the benchmark calls "old".
    seed = policy.seed + epoch
    example_seed = legacy_derived_seed(seed, 0, 'examples')
    bins = list(legacy_pack_indices(lengths, policy.token_budget, seed=example_seed,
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
            valid = sum(lengths[index] for index in chunk[pos])
            targets = sum(supervised[index] for index in chunk[pos])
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


def current_rss_mib():
    with open('/proc/self/status', encoding='ascii') as stream:
        for line in stream:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) / 1024
    return 0.0


def peak_rss_mib():
    # Linux reports KiB; the benchmark explicitly targets the Linux CPU path.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def release_unused_allocator_pages():
    """Drop cyclic garbage and ask glibc to return free arenas before RSS reads."""
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError):
        # The benchmark still works on libc implementations without malloc_trim.
        pass


def result_digest(plan, metrics):
    digest = sha256()
    for bin_ in plan.bins:
        digest.update(struct.pack('<Q', len(bin_)))
        for index in bin_:
            digest.update(struct.pack('<Q', index))
    digest.update(struct.pack('<Q', len(plan.groups)))
    for group in plan.groups:
        digest.update(struct.pack('<Q', len(group)))
        for rank in group:
            digest.update(struct.pack('<Q', len(rank)))
            for bin_ in rank:
                digest.update(struct.pack('<Q', len(bin_)))
                for index in bin_:
                    digest.update(struct.pack('<Q', index))
    digest.update(json.dumps(metrics, sort_keys=True).encode())
    return digest.hexdigest()


def measure(args):
    from training.token_batching import build_epoch_plan, epoch_metrics, policy_from_args

    rows = make_dataset(args)
    policy = policy_from_args(
        SimpleNamespace(packing='bfd', token_budget=args.token_budget,
                        token_budget_scope='rank', packing_shuffle=not args.no_shuffle,
                        seed=args.seed, gradient_accumulation=args.accumulation),
        args.world)
    release_unused_allocator_pages()
    rss_before = current_rss_mib()
    started = perf_counter()
    if args.implementation == 'old':
        plan = legacy_build_epoch_plan(rows, policy, world=args.world, epoch=args.epoch)
    else:
        plan = build_epoch_plan(rows, policy, world=args.world, epoch=args.epoch)
    elapsed = perf_counter() - started
    # Do not count freed BFD heaps/lists as retained plan memory.  Peak RSS above
    # still captures those transient allocations during planning.
    release_unused_allocator_pages()
    rss_after = current_rss_mib()
    peak = max(peak_rss_mib(), rss_after)

    started = perf_counter()
    first_group = plan.group_indices(0)
    first_group_seconds = perf_counter() - started
    metrics = epoch_metrics(plan)
    digest = result_digest(plan, metrics)
    rss_delta = max(0.0, rss_after - rss_before)
    peak_delta = max(0.0, peak - rss_before)
    return dict(
        implementation=args.implementation,
        samples=args.samples,
        distribution=args.distribution,
        max_length=args.max_length,
        token_budget=args.token_budget,
        seed=args.seed,
        world=args.world,
        accumulation=args.accumulation,
        epoch=args.epoch,
        shuffle=not args.no_shuffle,
        planning_seconds=elapsed,
        first_group_ms=first_group_seconds * 1000,
        first_group_samples=len(first_group),
        peak_rss_mib=peak,
        rss_before_plan_mib=rss_before,
        rss_after_plan_mib=rss_after,
        rss_cleanup='gc+malloc_trim',
        retained_rss_delta_mib=rss_delta,
        retained_mib_per_million=rss_delta * 1_000_000 / args.samples,
        peak_rss_delta_mib=peak_delta,
        peak_mib_per_million=peak_delta * 1_000_000 / args.samples,
        packed_batches=metrics['packed_batches'],
        optimizer_groups=len(plan),
        valid_tokens=metrics['valid_tokens'],
        supervised_tokens=metrics['supervised_tokens'],
        padding_ratio=metrics['padding_ratio'],
        packing_utilization=metrics['packing_utilization'],
        result_digest=digest,
        python=platform.python_version(),
        platform=platform.platform(),
    )


def child_command(args, implementation):
    command = [sys.executable, str(Path(__file__).resolve()), '--implementation', implementation,
               '--samples', str(args.samples), '--distribution', args.distribution,
               '--max-length', str(args.max_length), '--token-budget', str(args.token_budget),
               '--seed', str(args.seed), '--world', str(args.world),
               '--accumulation', str(args.accumulation), '--epoch', str(args.epoch)]
    if args.no_shuffle:
        command.append('--no-shuffle')
    return command


def run_both(args):
    reports = []
    for implementation in ('old', 'new'):
        completed = subprocess.run(child_command(args, implementation), check=False,
                                   capture_output=True, text=True,
                                   env={**os.environ, 'OMP_NUM_THREADS': '1',
                                        'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
        if completed.returncode:
            sys.stderr.write(completed.stderr)
            raise SystemExit(completed.returncode)
        reports.append(json.loads(completed.stdout))
    equivalent = reports[0]['result_digest'] == reports[1]['result_digest']
    if args.check_equivalence and not equivalent:
        raise SystemExit('old/new result digests differ')
    return dict(equivalent=equivalent, reports=reports)


def print_table(reports):
    headers = ('impl', 'samples', 'bins', 'groups', 'plan_s', 'peak_MiB',
               'dMiB/M', 'group_ms', 'fill', 'digest')
    rows = []
    for report in reports:
        rows.append((report['implementation'], str(report['samples']),
                     str(report['packed_batches']), str(report['optimizer_groups']),
                     f"{report['planning_seconds']:.6f}", f"{report['peak_rss_mib']:.1f}",
                     f"{report['retained_mib_per_million']:.2f}",
                     f"{report['first_group_ms']:.3f}",
                     f"{report['packing_utilization']:.4f}", report['result_digest'][:12]))
    widths = [max(len(header), *(len(row[index]) for row in rows))
              for index, header in enumerate(headers)]
    print('  '.join(header.ljust(widths[index]) for index, header in enumerate(headers)))
    print('  '.join('-' * width for width in widths))
    for row in rows:
        print('  '.join(value.ljust(widths[index]) for index, value in enumerate(row)))


def main(argv=None):
    args = parser().parse_args(argv)
    if args.implementation == 'both':
        result = run_both(args)
        reports = result['reports']
        print_table(reports)
        print(f"equivalent={result['equivalent']}")
    else:
        report = measure(args)
        result = report
        reports = [report]
        print(json.dumps(report, indent=2, sort_keys=True))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
