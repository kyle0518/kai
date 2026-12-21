"""Linear, optimizer-update-based learning-rate warmup."""
import argparse
from hashlib import sha256
from pathlib import Path


def _steps(value):
    try:
        count = int(value)
    except ValueError:
        count = -1
    if count < 0:
        raise argparse.ArgumentTypeError('must be a nonnegative number of optimizer updates')
    return count


def add_option(parser):
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--warmup', action='store_true',
                         help='automatically choose LR warmup from the planned optimizer updates '
                              '(default: off; resume: keep the original schedule)')
    options.add_argument('--warmup-steps', type=_steps, metavar='N',
                         help='set the number of LR warmup updates explicitly instead')


def resolve(requested, saved=None):
    if saved is None:
        return requested or 0
    steps = saved.get('warmup_steps', 0)
    if type(steps) is not int or steps < 0:
        raise ValueError('Invalid learning-rate warmup in checkpoint')
    if requested is not None and requested != steps:
        raise ValueError(f'--warmup-steps {requested} does not match the checkpoint ({steps}); '
                         'omit it to continue the saved schedule')
    return steps


def automatic_steps(updates):
    """A bounded heuristic, not a fit to the model or a quality guarantee."""
    if updates < 2:
        return 0
    # Taper across update budgets without a discontinuity at a band boundary:
    # 10% of the first 100, 5% of the next 900, then 2%, capped at 1,000.
    short = min(updates, 100)
    medium = min(max(updates - 100, 0), 900)
    long = max(updates - 1_000, 0)
    proposed = (10 * short + 5 * medium + 2 * long + 99) // 100
    return min(updates, 1_000, max(2, proposed))


def select(args, planned_updates, saved=None):
    automatic = getattr(args, 'warmup', False)
    requested = getattr(args, 'warmup_steps', None)
    if saved is not None:
        steps = resolve(requested, saved)
        budget = saved.get('warmup_plan_updates')
        if budget is not None and (type(budget) is not int or budget < 0 or steps > budget):
            raise ValueError('Invalid automatic LR warmup in checkpoint')
        if automatic and budget is None:
            raise ValueError('--warmup cannot change an existing run to automatic warmup; '
                             'omit it to resume the saved schedule')
        return steps, budget
    if automatic:
        if requested is not None:
            raise ValueError('--warmup and --warmup-steps are mutually exclusive')
        return automatic_steps(planned_updates), planned_updates
    return resolve(requested), None


def describe(steps, budget):
    return dict(steps=steps, planned_updates=budget, ratio=steps / budget if budget else 0.0)


def record(signature, steps, budget=None):
    # Keep the signature shape unchanged for runs with no warmup.
    if budget is not None:
        signature['warmup_plan_updates'] = budget
    if steps or budget is not None:
        signature['warmup_steps'] = steps
        signature['source_sha256']['lr_schedule.py'] = sha256(Path(__file__).read_bytes()).hexdigest()


def apply(optimizer, target, steps, completed):
    """Set the LR for the next update; retries keep the same already-set value."""
    if not steps:
        return None
    rate = target * ((completed + 1) / steps) if completed + 1 < steps else target
    for group in optimizer.param_groups:
        group['lr'] = rate
    return rate
