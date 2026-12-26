"""Compact, immutable-by-interface integer storage for token-only epoch plans.

The planner never needs token payloads, but a tuple of Python integers costs far
more than the values it stores.  These sequences keep the public random-access
and iteration behaviour while backing the data with :mod:`array` integers.
Cumulative metrics deliberately remain Python integers so token totals cannot
overflow a fixed-width container.
"""
from __future__ import annotations

from array import array
from collections.abc import Sequence
import operator


def unsigned_typecode(maximum):
    """Return the smallest portable unsigned array type that holds ``maximum``."""
    if maximum < 0:
        raise ValueError('unsigned array values cannot be negative')
    for limit, typecode in ((0xFF, 'B'), (0xFFFF, 'H'), (0xFFFFFFFF, 'I'),
                            (0xFFFFFFFFFFFFFFFF, 'Q')):
        if maximum <= limit:
            return typecode
    raise OverflowError('packing indices and lengths must fit in an unsigned 64-bit integer')


class UIntVector(Sequence):
    """A compact unsigned-integer sequence with normal Python integer access."""

    __slots__ = ('_values',)

    def __init__(self, values=()):
        if isinstance(values, UIntVector):
            self._values = array(values._values.typecode, values._values)
        else:
            if not isinstance(values, Sequence):
                values = tuple(values)
            maximum = max(values, default=0)
            self._values = array(unsigned_typecode(maximum), values)

    @classmethod
    def _from_array(cls, values):
        result = cls.__new__(cls)
        result._values = values
        return result

    def __len__(self):
        return len(self._values)

    def __iter__(self):
        return iter(self._values)

    def __getitem__(self, index):
        value = self._values[index]
        if isinstance(index, slice):
            return type(self)._from_array(value)
        return value

    def __eq__(self, other):
        if isinstance(other, UIntVector):
            return self._values == other._values
        if isinstance(other, Sequence):
            return len(self) == len(other) and all(
                left == right for left, right in zip(self, other, strict=True))
        return NotImplemented

    def __hash__(self):
        # Match the tuple values this sequence compares equal to.
        return hash(tuple(self._values))

    def __repr__(self):
        if len(self) <= 16:
            return f'UIntVector({self._values.tolist()!r})'
        return f'UIntVector(len={len(self)}, typecode={self._values.typecode!r})'


class CompactBins(Sequence):
    """CSR-style bins: flat sample indices plus one offset per bin.

    Indexing materialises only the requested tuple of sample indices.  This
    avoids one Python list and one Python integer object per bin for workloads
    such as millions of one-sample microbatches.
    """

    __slots__ = ('_indices', '_offsets')

    def __init__(self, indices, offsets):
        self._indices = indices
        self._offsets = offsets
        if not isinstance(indices, UIntVector) or not isinstance(offsets, UIntVector):
            raise TypeError('CompactBins requires UIntVector indices and offsets')
        if len(offsets) < 1 or offsets[0] != 0 or offsets[-1] != len(indices):
            raise ValueError('CompactBins offsets must span the flat index vector')
        if any(left > right for left, right in zip(offsets, offsets[1:])):
            raise ValueError('CompactBins offsets must be non-decreasing')

    def __len__(self):
        return len(self._offsets) - 1

    def bin_view(self, index):
        """Return a compact copy of one bin without creating a Python tuple."""
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self._indices[self._offsets[index]:self._offsets[index + 1]]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[item] for item in range(*index.indices(len(self))))
        return tuple(self.bin_view(index))

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

    def take(self, order):
        """Return bins in ``order`` without materialising every bin as a tuple."""
        indices = array(self._indices._values.typecode)
        offsets = array(self._offsets._values.typecode, [0])
        for old_index in order:
            start, stop = self._offsets[old_index], self._offsets[old_index + 1]
            indices.extend(self._indices._values[start:stop])
            offsets.append(len(indices))
        return type(self)(UIntVector._from_array(indices), UIntVector._from_array(offsets))

    def __eq__(self, other):
        if isinstance(other, CompactBins):
            return self._indices == other._indices and self._offsets == other._offsets
        if isinstance(other, Sequence):
            return len(self) == len(other) and all(
                left == right for left, right in zip(self, other, strict=True))
        return NotImplemented

    def __hash__(self):
        # Match the tuple-of-tuples value compared by __eq__.
        return hash(tuple(self))

    def __repr__(self):
        return f'CompactBins(bins={len(self)}, indices={len(self._indices)})'


class RankedGroups(Sequence):
    """Lazy rank assignment over consecutive chunks of :class:`CompactBins`.

    ``groups[group_index][rank]`` keeps the old nested-tuple result, but the
    stored assignment is one compact integer per bin.  Bin tuples are created
    only for the group being consumed and are never retained by the plan.
    """

    __slots__ = ('_bins', '_ranks', '_world', '_microbatches')

    def __init__(self, bins, ranks, world, microbatches):
        if not isinstance(bins, CompactBins) or not isinstance(ranks, UIntVector):
            raise TypeError('RankedGroups requires compact bins and rank assignments')
        if len(ranks) != len(bins):
            raise ValueError('RankedGroups needs one rank assignment per bin')
        if type(world) is not int or world < 1:
            raise ValueError('RankedGroups world must be a positive integer')
        if type(microbatches) is not int or microbatches < 1:
            raise ValueError('RankedGroups microbatches must be a positive integer')
        if any(rank >= world for rank in ranks):
            raise ValueError('RankedGroups contains an out-of-range rank')
        self._bins = bins
        self._ranks = ranks
        self._world = world
        self._microbatches = microbatches

    def __len__(self):
        return (len(self._bins) + self._microbatches - 1) // self._microbatches

    def _range(self, group_index):
        group_index = operator.index(group_index)
        if group_index < 0:
            group_index += len(self)
        if not 0 <= group_index < len(self):
            raise IndexError(group_index)
        start = group_index * self._microbatches
        return start, min(start + self._microbatches, len(self._bins))

    def rank_bins(self, group_index, rank):
        rank = operator.index(rank)
        if rank < 0:
            rank += self._world
        if not 0 <= rank < self._world:
            raise IndexError(rank)
        start, stop = self._range(group_index)
        return tuple(self._bins[index] for index in range(start, stop)
                     if self._ranks[index] == rank)

    def group_bins(self, group_index):
        return tuple(bin_ for rank in self[group_index] for bin_ in rank)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[item] for item in range(*index.indices(len(self))))
        start, stop = self._range(index)
        # Materialise each bin once, then bucket by rank.  Scanning the chunk
        # separately for every rank would make per-step metrics O(world * bins).
        ranked = [[] for _ in range(self._world)]
        for bin_index in range(start, stop):
            ranked[self._ranks[bin_index]].append(self._bins[bin_index])
        return tuple(tuple(rank) for rank in ranked)

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

    def __eq__(self, other):
        if isinstance(other, RankedGroups):
            return (self._bins == other._bins and self._ranks == other._ranks
                    and self._world == other._world
                    and self._microbatches == other._microbatches)
        if isinstance(other, Sequence):
            return len(self) == len(other) and all(
                left == right for left, right in zip(self, other, strict=True))
        return NotImplemented

    def __hash__(self):
        # Match the nested-tuple value compared by __eq__.
        return hash(tuple(self))

    def __repr__(self):
        return (f'RankedGroups(groups={len(self)}, bins={len(self._bins)}, '
                f'world={self._world})')


__all__ = ['UIntVector', 'CompactBins', 'RankedGroups', 'unsigned_typecode']
