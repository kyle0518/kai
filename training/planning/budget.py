"""One monotonic deadline for all planning workers, including retries."""
from statistics import median
from time import perf_counter


DEFAULT_SECONDS = 600


class TrialBudget:
    def __init__(self, seconds):
        self.started = perf_counter()
        self.seconds = seconds
        self.deadline = self.started + seconds
        self.success_times = []
        self.skipped = 0
        self.launched = 0

    def record(self, start, row):
        row['worker_seconds'] = max(0., perf_counter() - start)
        self.launched += 1
        if row['status'] == 'passed':
            once = row.get('initialization_seconds', 0.) if row.get('snapshot_status') == 'saved' else 0.
            self.success_times.append(max(0., row['worker_seconds'] - once))

    @property
    def remaining(self):
        return max(0., self.deadline - perf_counter())

    @property
    def typical(self):
        return median(self.success_times) if self.success_times else 0.

    def screen_deadline(self):
        # Never reserve time at the expense of the first comparison. Once
        # two runs pass, save room for a reverse pair and execution trials.
        if len(self.success_times) < 2:
            return self.deadline
        reserve = min(self.seconds * .4, self.typical * 4)
        return self.deadline - reserve

    def can_start(self, deadline, *, estimate=None):
        # A measured worker is a better lower-cost estimate than assuming
        # the next candidate will be substantially faster.
        estimate = self.typical if estimate is None else estimate
        return perf_counter() + estimate <= min(deadline, self.deadline) and self.remaining > 0

    def summary(self):
        return dict(budget_seconds=self.seconds, elapsed_seconds=perf_counter() - self.started,
                    workers_launched=self.launched,
                    skipped_for_budget=self.skipped, budget_limited=bool(self.skipped or not self.remaining))
