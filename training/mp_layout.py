"""Contiguous physical decoder placement. Never split a recurrent core or the tied head."""
from dataclasses import dataclass
from functools import cache
from itertools import accumulate


LEGACY = 'cuda-two-gpu-layer-split-v1'
VERSION = 'cuda-layer-split-v2'


def parse_cuts(value):
    cuts = tuple(map(int, value.split(',')))
    if cuts[0] < 1 or any(a >= b for a, b in zip(cuts, cuts[1:])):
        raise ValueError('MP cuts must be increasing positive decoder indices')
    return cuts


def check(parser, args):
    size = getattr(args, 'mp_size', None)
    cuts = getattr(args, 'mp_cuts', None)
    if size is None and not cuts:
        return
    if args.parallelism not in ('mp', 'mp-pipeline'):
        parser.error('--mp-size and --mp-cuts require --parallelism mp or mp-pipeline')
    if size is not None and size < 2:
        parser.error('--mp-size must be at least two')
    if cuts:
        if size is not None and len(cuts) != size - 1:
            parser.error('--mp-cuts must give one boundary between each pair of stages')
        args.mp_size = len(cuts) + 1


def restore(args, saved):
    placement = saved.get('placement')
    if placement not in (LEGACY, VERSION):
        return
    if args.device != 'cuda' or getattr(args, 'ddp', False) or getattr(args, 'fsdp2', False):
        raise ValueError('MP resume requires single-process CUDA')
    size = 2 if placement == LEGACY else saved.get('mp_size')
    cuts = tuple(saved.get('mp_cuts', ()))
    if (type(size) is not int or size < 2 or (placement == VERSION and len(cuts) != size - 1)
            or (placement == LEGACY and cuts) or any(type(c) is not int or c < 1 for c in cuts)
            or tuple(sorted(set(cuts))) != cuts):
        raise ValueError('Invalid checkpoint MP layout')
    if getattr(args, 'mp_size', None) not in (None, size) or getattr(args, 'mp_cuts', None) not in (None, cuts):
        raise ValueError('Cannot change MP device count or cuts on resume')
    pipeline = bool(saved.get('mp_pipeline'))
    if getattr(args, 'mp_pipeline', None) not in (None, pipeline):
        raise ValueError('Cannot change MP pipeline on resume')
    args.split_model, args.mp_pipeline = True, pipeline
    args.mp_size, args.mp_cuts = size, cuts or None


def signature(args):
    if not getattr(args, 'split_model', False):
        return {}
    if cuts := getattr(args, 'mp_cuts', None):
        return dict(placement=VERSION, mp_size=len(cuts) + 1, mp_cuts=list(cuts))
    return dict(placement=LEGACY)


def intervals(depth, cuts):
    bounds = (0, *cuts, depth)
    return tuple(zip(bounds, bounds[1:]))


@dataclass(frozen=True)
class Costs:
    """Bytes of persistent state and largest update, plus work per decoder visit."""
    shared: tuple
    layers: tuple
    work: tuple
    head: int
    cores: tuple

    @property
    def boundaries(self):
        blocked = {i for core in self.cores for i in core[1:]}
        return tuple(i for i in range(len(self.layers) + 1) if i not in blocked)

    def memory(self, start, end):
        static, temporary = self.shared if start == 0 else (0, 0)
        for size, scratch in self.layers[start:end]:
            static += size
            temporary = max(temporary, scratch)
        return static, temporary

    def layout(self, cuts):
        legal = self.boundaries[1:-1]
        if any(type(c) is not int or c not in legal for c in cuts) or tuple(sorted(set(cuts))) != cuts:
            raise ValueError('MP cuts must leave nonempty stages and keep each Loop core together')
        return tuple(self.memory(a, b) for a, b in intervals(len(self.layers), cuts))

    def legacy_cut(self):
        # Reproduce the v1 two-card placement exactly for checkpoint replay.
        def peak(i):
            return max(sum(self.memory(0, i)), sum(self.memory(i, len(self.layers))))
        candidates = self.boundaries[1:-1]
        split = min(candidates, key=peak)
        if not self.cores:
            return split
        ceiling = peak(split) * 1.08

        def balance(i):
            return max(self.head + sum(self.work[:i]), sum(self.work[i:])), peak(i), i
        return min((i for i in candidates if peak(i) <= ceiling), key=balance)

    def partition(self, count, *, fits=None, speeds=None):
        """Minimize the heaviest stage's work proxy subject to per-card capacity.

        Try long legal prefixes first. Backtrack when a small intermediate
        GPU would inherit a large layer. Memoize intervals across ceilings.
        """
        ends = self.boundaries
        if not 1 <= count < len(ends):
            raise ValueError(f'MP requested {count} stages but only {len(ends)-1} independent layer groups exist')
        if count == 1:
            return ()
        if count == 2 and fits is None and speeds is None:
            return (self.legacy_cut(),)
        speeds = speeds or (1,) * count
        work = (0, *accumulate(self.work))

        @cache
        def capacity(index, left):
            lo, hi = left, len(ends) - count + index
            if fits is None:
                return hi
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if fits(index, ends[left], ends[mid]):
                    lo = mid
                else:
                    hi = mid - 1
            return lo

        def attempt(limit):
            @cache
            def search(index, left):
                start, last = ends[left], capacity(index, left)
                available = limit * speeds[index] - (0 if index else self.head)
                if index == count - 1:
                    if last == len(ends) - 1 and work[-1] - work[start] <= available:
                        return ()
                    return None
                for right in range(last, left, -1):
                    if work[ends[right]] - work[start] <= available:
                        suffix = search(index + 1, right)
                        if suffix is not None:
                            return (ends[right], *suffix)
                return None

            return search(0, 0)

        low, high = 0, (work[-1] + self.head) / min(speeds) + 1
        best = attempt(high)
        if best is None:
            return None
        for _ in range(16):
            mid = (low + high) / 2
            proposed = attempt(mid)
            if proposed is None:
                low = mid
            else:
                high, best = mid, proposed
        return best
