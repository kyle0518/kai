"""Live search dashboard. The queue is adaptive, not a fixed trial total."""
from math import isfinite
from time import perf_counter

from .layouts import option_name
from .. import plan_search


class TrialDisplay:
    def __init__(self, clock, progress, reports=()):
        self.clock, self.progress, self.reports = clock, progress, reports

    def worker(self, candidate, phase, *, queued=None, started=None, payload=None):
        return TrialView(self, candidate, phase, queued, started, payload)


class TrialView:
    def __init__(self, display, candidate, phase, queued, started, payload):
        self.display, self.candidate, self.phase, self.queued = display, candidate, phase, queued
        self.started = perf_counter() if started is None else started
        self.number = display.clock.launched + 1
        self.payload = payload or {}

    def _best(self):
        rows = [r for r in self.display.reports if r.get('status') == 'passed'
                and not r.get('screening_only')
                and isinstance(r.get('tokens_per_second'), (int, float))
                and isfinite(r['tokens_per_second'])]
        if not rows:
            return 'Best observed: no completed comparable trial'
        # Prefer current selection after rechecks. Before selection, prefer
        # maximum measured speed, not a prediction from memory estimates.
        best = next((r for r in rows if r.get('selected')), None)
        if best is None:
            best = max(rows, key=lambda r: r['tokens_per_second'])
        mode = option_name(best['mode'], best.get('mp_pipeline', False))
        grouping = best.get('batching', '')
        ce = (' ' + plan_search.label(best['linear_ce'])) if best.get('linear_ce') else ''
        examples = f" | {best['trial_global_batch_size']} sampled rows" if best.get('trial_global_batch_size') else ''
        return (f'Provisional leader: {mode}{ce} {grouping} | {best["tokens_per_second"]:,.0f} supervised tok/s'
                + examples)

    def detail(self, message, count=None, *, finished=False):
        clock = self.display.clock
        queued = self.queued() if callable(self.queued) else self.queued
        queue = ('Next candidates chosen from evidence' if queued is None else
                 f'{queued} additional queued now (adaptive; future total unknown)')
        phases = clock.worker_phases
        initial = phases['initial']
        rescued = phases['rescue']
        capacity = phases['capacity']
        refinement = phases['refinement'] + phases['additional challenger']
        rechecks = phases['matched rechecks']
        tuning = phases['runtime tuning']
        checkpoint = phases['checkpoint pair']
        other = clock.launched - sum((initial, rescued, capacity, refinement, rechecks, tuning, checkpoint))
        phase_counts = (f'Completed by phase: initial {initial} | capacity {capacity} | refinement {refinement}'
                        f' | rescue {rescued} | recheck {rechecks} | tuning {tuning}')
        if checkpoint:
            phase_counts += f' | checkpoint {checkpoint}'
        if other:
            phase_counts += f' | other {other}'
        elapsed = max(0., perf_counter() - clock.started)
        worker_elapsed = max(0., perf_counter() - self.started)
        step = f'Step: {message} | worker elapsed {worker_elapsed:.0f}s'
        if (message.startswith(('Probing Gated DeltaNet', 'GDN +')) and self.payload.get('probe_seconds')):
            step += f' | probe cap {self.payload["probe_seconds"]:.0f}s'
        if count is not None:
            done, total, units = count
            if total > 0:
                progress = self.display.progress
                style = getattr(progress, 'style', None)
                bar = style.bar(done / total)[0] + ' ' if style is not None else ''
                step += f' | {bar}{done}/{total} {units}'
        return '\n'.join((
            f'{clock.launched} workers completed | {queue} | search elapsed {elapsed:.0f}s | {clock.remaining_label()}',
            phase_counts,
            self._best(),
            f'{"Last" if finished else "Current"}: worker #{self.number} | {self.phase} | {self.candidate}',
            step,
        ))

    def show(self, message, *, count=None):
        self.display.progress.update(self.detail(message, count))

    def finish(self, message, *, status='OK'):
        self.display.progress.finish(self.detail(message, finished=True), status=status)


def worker_view(clock, progress, candidate, phase, *, queued=None, started=None, payload=None):
    if progress is None or not progress.enabled:
        return None
    display = getattr(clock, 'display', None) or TrialDisplay(clock, progress)
    return display.worker(candidate, phase, queued=queued, started=started, payload=payload)
