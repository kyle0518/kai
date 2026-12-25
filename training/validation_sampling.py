"""Deterministic, length-stratified runtime views over complete validation splits."""
from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
import operator


ALGORITHM = 'supervised-length-quartiles'
PREFIX_ALGORITHM = 'prefix'
VERSION = 1
STRATA = 4
METHODS = ('stratified', 'prefix')


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':')).encode('utf-8')


def _order_digest(seed, kind, *parts):
    """A process-stable ordering key; deliberately independent of Python hash()."""
    return sha256(_canonical([ALGORITHM, VERSION, seed, kind, *parts])).digest()


def _lengths(values, count, name):
    try:
        result = tuple(operator.index(value) for value in values)
    except TypeError as error:
        raise TypeError(f'{name} must contain integers') from error
    if len(result) != count or any(value < 0 for value in result):
        raise ValueError(f'{name} must contain one non-negative length per row')
    return result


def _target_length(row):
    if hasattr(row, 'target'):
        target = row.target
    elif isinstance(row, Mapping):
        target = row['target']
    elif isinstance(row, (list, tuple)) and len(row) >= 2:
        target = row[1]
    else:
        raise TypeError('Validation rows must expose a supervised target')
    return len(target)


def _example_length(row):
    if hasattr(row, 'length'):
        return operator.index(row.length)
    if isinstance(row, Mapping):
        prompt, target = row['prompt'], row['target']
    elif isinstance(row, (list, tuple)) and len(row) >= 2:
        prompt, target = row[:2]
    else:
        raise TypeError('Validation rows must expose prompt and target lengths')
    return len(prompt) + len(target)


def _length_metadata(rows):
    """Prefer reader offset/SQL accessors so CPT selection never decodes all tokens."""
    count = len(rows)
    accessor = getattr(rows, 'supervised_lengths', None)
    if accessor is not None:
        targets = accessor() if callable(accessor) else accessor
        return _lengths(targets, count, 'supervised_lengths'), None
    targets, totals = [], []
    for row in rows:
        targets.append(_target_length(row))
        totals.append(_example_length(row))
    return tuple(targets), tuple(totals)


def _total_lengths(rows, indices, fallback):
    if fallback is not None:
        return fallback
    accessor = getattr(rows, 'example_lengths', None)
    if accessor is not None:
        values = accessor() if callable(accessor) else accessor
        return _lengths(values, len(rows), 'example_lengths')
    return tuple(_example_length(rows[index]) for index in indices)


def _quartiles(lengths):
    """Rank quartiles, with original index breaking equal-length ties deterministically."""
    ordered = sorted(range(len(lengths)), key=lambda index: (lengths[index], index))
    base, remainder = divmod(len(ordered), STRATA)
    groups, start = [], 0
    for stratum in range(STRATA):
        stop = start + base + (stratum < remainder)
        groups.append(tuple(ordered[start:stop]))
        start = stop
    return groups


def _allocate(groups, cap, seed, kind):
    """Exact proportional allocation by largest remainder, with SHA-256 tie breaks."""
    count = sum(map(len, groups))
    if not count:
        return [0] * STRATA
    quotas = [cap * len(group) for group in groups]
    allocation = [quota // count for quota in quotas]
    remainders = [quota % count for quota in quotas]
    ranked = sorted((stratum for stratum in range(STRATA) if remainders[stratum]),
                    key=lambda value: (-remainders[value],
                                       _order_digest(seed, kind, 'stratum', value), value))
    for stratum in ranked[:cap - sum(allocation)]:
        allocation[stratum] += 1
    return allocation


class ValidationSelection(Sequence):
    """A lazy sequence view plus reproducible selection metadata.

    ``digest`` identifies the selected original row indices, not token payloads.
    Slices return ordinary lists, matching the CPT and cached reader APIs.
    """

    def __init__(self, rows, indices, targets, totals, spec):
        self._rows = rows
        self._indices = tuple(indices)
        self._spec = spec
        self.supervised = sum(targets[index] for index in self._indices)
        self.longest = max((totals[index] for index in self._indices), default=0)

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self._rows[self._indices[i]] for i in range(*index.indices(len(self)))]
        try:
            index = operator.index(index)
        except TypeError:
            raise TypeError('Validation selection indices must be integers or slices') from None
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self._rows[self._indices[index]]

    @property
    def indices(self):
        return self._indices

    @property
    def digest(self):
        return self._spec['selected_digest']

    @property
    def spec(self):
        return {**self._spec,
                'strata_counts': list(self._spec['strata_counts']),
                'strata_allocations': list(self._spec['strata_allocations'])}


def select_validation(rows, *, cap, seed, kind, method='stratified'):
    """Select at most ``cap`` validation rows without truncating the source reader.

    Selection is stratified by supervised-target-length rank quartiles. Each
    stratum is ordered by SHA-256, receives its exact proportional quota by
    largest remainder, and the final view is restored to original row order.
    ``method='prefix'`` preserves the legacy first-N view for exact resume.
    """
    if isinstance(cap, bool):
        raise TypeError('cap must be a non-negative integer')
    try:
        cap = operator.index(cap)
    except TypeError:
        raise TypeError('cap must be a non-negative integer') from None
    if cap < 0:
        raise ValueError('cap must be a non-negative integer')
    if isinstance(seed, bool) or not isinstance(seed, (int, str)):
        raise TypeError('seed must be an integer or string')
    if not isinstance(kind, str) or not kind:
        raise ValueError('kind must be a non-empty string')
    if method not in METHODS:
        raise ValueError(f'method must be one of {", ".join(METHODS)}')

    targets, fallback_totals = _length_metadata(rows)
    groups = _quartiles(targets)
    if method == 'prefix' or cap >= len(rows):
        indices = tuple(range(min(cap, len(rows))))
        if method == 'stratified':
            allocation = [len(group) for group in groups]
        else:
            stratum_of = [0] * len(rows)
            for stratum, group in enumerate(groups):
                for index in group:
                    stratum_of[index] = stratum
            allocation = [0] * STRATA
            for index in indices:
                allocation[stratum_of[index]] += 1
    else:
        allocation = _allocate(groups, cap, seed, kind)
        chosen = []
        for stratum, group in enumerate(groups):
            ranked = sorted(group, key=lambda index: (
                _order_digest(seed, kind, 'row', stratum, index, targets[index]), index))
            chosen.extend(ranked[:allocation[stratum]])
        indices = tuple(sorted(chosen))
    totals = _total_lengths(rows, indices, fallback_totals) if indices else ()
    digest = sha256(_canonical(list(indices))).hexdigest()
    spec = dict(algorithm=ALGORITHM if method == 'stratified' else PREFIX_ALGORITHM,
                version=VERSION, method=method, cap=cap, seed=seed, kind=kind,
                strata=STRATA, row_count=len(rows), selected_count=len(indices),
                strata_counts=[len(group) for group in groups],
                strata_allocations=allocation, selected_digest=digest,
                selected_supervised_tokens=sum(targets[index] for index in indices))
    return ValidationSelection(rows, indices, targets, totals, spec)
