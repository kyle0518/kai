"""Optional total planning deadline; every worker retains its own watchdog."""
from collections import Counter
from math import inf, isfinite
from statistics import median
from time import perf_counter


# Preserve the former default automatic GDN probe allowance independently
# of the optional *whole-plan* limit. A cold kernel probe must still finish
# or fall back; removing the total deadline does not remove safeguards.
GDN_PROBE_SECONDS = 200


class TrialBudget:
    def __init__(self, seconds=None):
        self.started = perf_counter()
        self.seconds = seconds
        self.deadline = inf if seconds is None else self.started + seconds
        self.success_times = []
        self.skipped = 0
        self.launched = 0
        self.worker_phases = Counter()

    def record(self, start, row, *, phase='other'):
        row['worker_seconds'] = max(0., perf_counter() - start)
        self.launched += 1
        self.worker_phases[phase] += 1
        if row['status'] == 'passed':
            once = row.get('initialization_seconds', 0.) if row.get('snapshot_status') == 'saved' else 0.
            self.success_times.append(max(0., row['worker_seconds'] - once))

    @property
    def limited(self):
        return self.seconds is not None

    @property
    def remaining(self):
        return max(0., self.deadline - perf_counter())

    @property
    def remaining_seconds(self):
        # JSON null, never the nonstandard Infinity literal.
        return self.remaining if self.limited else None

    def remaining_label(self):
        return f'{self.remaining:.0f}s left' if self.limited else 'no total time limit'

    def worker_deadline(self, deadline=None):
        # Infinity is useful for internal scheduling arithmetic only.
        # Worker requests must not serialize it or mistake it for a real cap.
        bound = min(self.deadline, self.deadline if deadline is None else deadline)
        return bound if isfinite(bound) else None

    def probe_seconds(self, startup_timeout):
        return min(startup_timeout, self.seconds / 3 if self.limited else GDN_PROBE_SECONDS)

    @property
    def typical(self):
        return median(self.success_times) if self.success_times else 0.

    def screen_deadline(self):
        # Never reserve time at the expense of the first comparison. Once
        # two runs pass, save room for a reverse pair and execution trials.
        if not self.limited or len(self.success_times) < 2:
            return self.deadline
        reserve = min(self.seconds * .4, self.typical * 4)
        return self.deadline - reserve

    def can_start(self, deadline, *, estimate=None):
        # A measured worker is a better lower-cost estimate than assuming
        # the next candidate will be substantially faster.
        estimate = self.typical if estimate is None else estimate
        bound = min(deadline, self.deadline)
        return not isfinite(bound) or (perf_counter() + estimate <= bound and self.remaining > 0)

    def summary(self):
        return dict(budget_seconds=self.seconds, elapsed_seconds=perf_counter() - self.started,
                    workers_launched=self.launched, workers_by_phase=dict(self.worker_phases),
                    skipped_for_budget=self.skipped, budget_limited=self.limited and bool(self.skipped or not self.remaining))
