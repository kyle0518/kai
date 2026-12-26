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


def _token_allocations(groups, targets, budget, seed, kind):
    """Proportional supervised-token quotas with deterministic largest remainders."""
    masses = [sum(targets[index] for index in group) for group in groups]
    count = sum(masses)
    if not count or budget >= count:
        return list(masses)
    quotas = [divmod(budget * mass, count) for mass in masses]
    allocation = [quota for quota, _ in quotas]
    remainders = [remainder for _, remainder in quotas]
    ranked = sorted((stratum for stratum in range(STRATA) if remainders[stratum]),
                    key=lambda value: (-remainders[value],
                                       _order_digest(seed, kind, 'token-stratum', value), value))
    for stratum in ranked[:budget - sum(allocation)]:
        allocation[stratum] += 1
    return allocation


def select_validation_tokens(rows, *, max_tokens, seed, kind, method='stratified', cap=None):
    """Select a deterministic stratified view capped by supervised target tokens.

    ``max_tokens`` is a hard ceiling: an over-budget row is skipped rather than
    truncated.  Initial quotas preserve each length quartile's token mass; a
    second deterministic pass uses otherwise unused budget without changing the
    selected row order.  ``cap`` optionally applies the legacy row limit too.
    """
    if isinstance(max_tokens, bool):
        raise TypeError('max_tokens must be a non-negative integer')
    try:
        max_tokens = operator.index(max_tokens)
    except TypeError:
        raise TypeError('max_tokens must be a non-negative integer') from None
    if max_tokens < 0:
        raise ValueError('max_tokens must be a non-negative integer')
    if cap is not None:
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
    row_cap = len(rows) if cap is None else min(cap, len(rows))
    ranked_groups = []
    for stratum, group in enumerate(groups):
        ranked = sorted(group, key=lambda index: (
            _order_digest(seed, kind, 'row', stratum, index, targets[index]), index))
        ranked_groups.append(ranked)

    if method == 'prefix':
        candidates = list(range(row_cap))
        allocations = [0] * STRATA
        stratum_of = [0] * len(rows)
        for stratum, group in enumerate(groups):
            for index in group:
                stratum_of[index] = stratum
        for index in candidates:
            allocations[stratum_of[index]] += 1
        token_allocations = [max_tokens] * STRATA
    else:
        row_allocations = (_allocate(groups, row_cap, seed, kind) if row_cap < len(rows)
                           else [len(group) for group in groups])
        allocations = row_allocations
        candidates = []
        for ranked, allocation in zip(ranked_groups, row_allocations, strict=True):
            candidates.extend(ranked[:allocation])
        candidate_set = set(candidates)
        token_allocations = _token_allocations(
            [tuple(index for index in group if index in candidate_set) for group in groups],
            targets, max_tokens, seed, kind)

    chosen = set()
    remaining = max_tokens
    if method == 'prefix':
        for index in candidates:
            if targets[index] <= remaining:
                chosen.add(index)
                remaining -= targets[index]
    else:
        # When the budget can afford one row from every represented quartile,
        # reserve the cheapest row in each first. Proportional token quotas alone
        # can otherwise assign the longest stratum less than its shortest row and
        # silently drop that entire length range.
        reserved = {}
        for stratum, (ranked, allocation) in enumerate(zip(ranked_groups, row_allocations, strict=True)):
            eligible = ranked[:allocation]
            if eligible:
                index = min(eligible, key=lambda value: (
                    targets[value], _order_digest(seed, kind, 'token-reserve', value, targets[value]), value))
                reserved[stratum] = index
        if sum(targets[index] for index in reserved.values()) <= max_tokens:
            chosen.update(reserved.values())
            remaining -= sum(targets[index] for index in reserved.values())
        for stratum, (ranked, row_allocation, token_allocation) in enumerate(zip(
                ranked_groups, row_allocations, token_allocations, strict=True)):
            local_remaining = (max(0, token_allocation - targets[reserved[stratum]])
                               if stratum in reserved and reserved[stratum] in chosen else token_allocation)
            for index in ranked[:row_allocation]:
                if index in chosen or targets[index] > local_remaining or targets[index] > remaining:
                    continue
                chosen.add(index)
                local_remaining -= targets[index]
                remaining -= targets[index]
        # Fill unused quota without violating the original row allocations.
        allowed = set(candidates)
        for index in sorted(allowed - chosen, key=lambda value: (
                _order_digest(seed, kind, 'token-fill', value, targets[value]), value)):
            if targets[index] <= remaining:
                chosen.add(index)
                remaining -= targets[index]
    indices = tuple(sorted(chosen))
    totals = _total_lengths(rows, indices, fallback_totals) if indices else ()
    digest = sha256(_canonical(list(indices))).hexdigest()
    spec = dict(algorithm=ALGORITHM if method == 'stratified' else PREFIX_ALGORITHM,
                version=VERSION, method=method, cap=cap, max_tokens=max_tokens, seed=seed, kind=kind,
                strata=STRATA, row_count=len(rows), selected_count=len(indices),
                strata_counts=[len(group) for group in groups],
                strata_allocations=allocations, selected_digest=digest,
                selected_supervised_tokens=sum(targets[index] for index in indices))
    return ValidationSelection(rows, indices, targets, totals, spec)


def select_validation(rows, *, cap=None, seed, kind, method='stratified', max_tokens=None):
    """Select at most ``cap`` validation rows without truncating the source reader.

    Selection is stratified by supervised-target-length rank quartiles. Each
    stratum is ordered by SHA-256, receives its exact proportional quota by
    largest remainder, and the final view is restored to original row order.
    ``method='prefix'`` preserves the legacy first-N view for exact resume.
    ``max_tokens`` adds a hard supervised-token ceiling using the same strata.
    """
    if max_tokens is not None:
        return select_validation_tokens(rows, max_tokens=max_tokens, cap=cap, seed=seed,
                                        kind=kind, method=method)
    if cap is None:
        raise TypeError('cap must be a non-negative integer')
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
