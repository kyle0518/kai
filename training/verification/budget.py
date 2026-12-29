"""Keep configuration, launches and reverse-order comparisons within one deadline."""
from contextlib import contextmanager
import math
import signal
from time import perf_counter


def end_time(args):
    return math.inf if args.budget_seconds is None else args.started + args.budget_seconds


def budget_label(seconds):
    return 'no total time limit' if seconds is None else f'budget {seconds:g}s including setup'


@contextmanager
def setup_budget(deadline, *, clock=perf_counter):
    """Limit configuration and tokenizer work on the Linux CLI before any GPU worker starts."""
    def expired(*_):
        raise TimeoutError('Verification time budget exhausted during setup')
    if deadline is None or math.isinf(deadline):
        yield
        return
    remaining = deadline - clock()
    if remaining <= 0:
        expired()
    if not hasattr(signal, 'setitimer') or signal.getitimer(signal.ITIMER_REAL)[0]:
        yield
        return
    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def cost(row):
    # Only the first successful publisher pays for random initialization and saving.
    saved = row.get('initialization_seconds', 0) if row.get('snapshot_status') == 'saved' else 0
    # Only remove observed autotuning misses. Keep per-layer checks in the estimate.
    return max(0, row['elapsed_seconds'] - saved - row.get('packed_tuning_seconds', 0))


def launch_window(experiment, arm, remaining_costs, pair, *, repeat, now, optional=False):
    """A reverse pair has priority over speculative packing or extra trials."""
    deadline = experiment.deadline
    reserve = (optional or arm.packed or arm.grouped) and not repeat and experiment.focus not in ('combo', 'packing')
    # Default whole-scope coverage takes priority over a reverse-order speed
    # confirmation. Focused checks retain their existing confirmation reserve.
    if getattr(experiment.args, 'sweep', False) and (not getattr(experiment.args, 'checks', None)
                                                      or getattr(experiment.args, '_whole_sweep', False)):
        reserve = False
    if reserve and pair:
        deadline -= 1.05 * sum(map(cost, pair))
    remaining = deadline - now
    minimum = min(remaining_costs) * .85 if remaining_costs else 0
    probe = arm.gdn == 'auto' and experiment.focus == 'all'
    if probe:
        minimum += experiment.probe_seconds or 0
    if remaining < max(1, minimum):
        reason = ('insufficient budget after reserving recheck' if deadline < experiment.deadline
                  else 'insufficient remaining budget')
        return deadline, remaining, reason + (' | try --focus packed-gdn' if probe else '')
    return deadline, remaining, None


def padded_estimate(control, prior, spec):
    """Scale compute for extra padding, leaving one-time setup untouched."""
    from .workload import padded_positions

    work = sum(control['step_seconds']) + control.get('warmup_seconds', 0)
    ratio = padded_positions(spec) / padded_positions(prior)
    return (cost(control) + work * max(0, ratio - 1)) * 1.05
