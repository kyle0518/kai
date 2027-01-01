"""One failure ledger for all quick Plan rescue sources.

A candidate limit bounds redundant cold-launch work, not elapsed time. Every
independent physical strategy still gets a turn; passing controls and final
verification have their own scheduling rules.
"""
from collections import Counter

from . import batch_search as batches


def _backend(layout):
    return (layout.linear_ce or {}).get('backend', 'standard')


def _path(layout, override):
    """Actual execution controls, rather than identity or unused option menus."""
    return (batches.placement(layout), layout.batches,
            tuple(sorted((layout.linear_ce or {}).items())),
            layout.activation_checkpointing, layout.memory_kernel, layout.probe_only,
            tuple(sorted((override or {}).items())))


def _common_failure(row):
    """Only recognize failures independent of the chosen CE/batch/storage path.

    A timeout (even a startup timeout) can involve model loading, warmup or
    transient contention; a generic failure, CUDA OOM or missing optional
    kernel does not establish a shared prerequisite failure.
    """
    if row.get('status') == 'host_oom' and row.get('error') == (
            'The operating system reported insufficient RAM when starting the trial.'):
        return 'worker process cannot allocate host RAM'
    if row.get('status') != 'failed':
        return None
    detail = str(row.get('detail', ''))
    for package in ('torch', 'transformers', 'safetensors'):
        if f"ModuleNotFoundError: No module named '{package}'" in detail:
            return f'missing required training package: {package}'
    return None


class FailureSearch:
    def __init__(self, requested_ce=()):
        self.requested_ce = set(requested_ce)
        self.backends_seen = set()
        self.failures = Counter()
        self.shared = Counter()
        self.failed_paths = set()
        self.closed = set()
        self.deferred = {}

    @property
    def limit(self):
        # One normal representative plus the existing per-strategy rescue
        # allowance, shared by QuickSearch, Shortlist and kernel challengers.
        return 1 + batches.RESCUE_PER_STRATEGY

    def observe(self, layout, row, *, override=None):
        family = batches.strategy(layout)
        self.backends_seen.add(_backend(layout))
        path = _path(layout, override)
        if row['status'] == 'passed':
            self.failed_paths.discard(path)
            return
        self.failed_paths.add(path)
        self.failures[family] += 1
        common = _common_failure(row)
        if common:
            key = family, common
            self.shared[key] += 1
            if self.shared[key] >= 2:
                self.closed.add(family)

    def reason(self, layout, *, override=None):
        family = batches.strategy(layout)
        if _path(layout, override) in self.failed_paths:
            return 'identical execution path already failed'
        # Explicit additional CE comparisons remain eligible once even when
        # auto rescue for their strategy has exhausted its evidence allowance.
        if _backend(layout) in self.requested_ce - self.backends_seen:
            return None
        if family in self.closed:
            return 'repeated shared startup prerequisite failure in this strategy'
        if self.failures[family] >= self.limit:
            return 'shared per-strategy quick failure rescue allowance exhausted'
        return None

    def allow(self, layout, *, override=None):
        if reason := self.reason(layout, override=override):
            self.deferred[id(layout)] = reason
            return False
        self.deferred.pop(id(layout), None)
        return True

    def report(self):
        return dict(allowance_per_strategy=self.limit,
                    failures=sum(self.failures.values()),
                    failed_strategies=len(self.failures),
                    shared_prerequisite_strategies=len(self.closed),
                    deferred=dict(Counter(self.deferred.values())))
