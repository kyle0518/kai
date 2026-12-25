"""Automatically budget Warmup-Stable-Decay by successful optimizer updates."""
from hashlib import sha256
import math
from pathlib import Path

from . import lr_schedule


def add_options(parser):
    lr_schedule.add_option(parser)
    parser.add_argument('--wsd', action='store_true',
                        help='automatically warm up, hold, then decay LR (resume keeps the saved schedule)')


def check_args(parser, args):
    if getattr(args, 'wsd', False) and getattr(args, 'warmup_steps', None) is not None:
        parser.error('--wsd chooses warmup automatically; do not combine it with --warmup-steps')


def plan(updates):
    if type(updates) is not int or updates < 1:
        raise ValueError('WSD requires at least one planned optimizer update')
    decay = min(updates - 1, (updates + 9) // 10)
    warm = min(lr_schedule.automatic_steps(updates), updates - decay - 1)
    return dict(kind='wsd-v1', planned_updates=updates, warmup_steps=warm,
                stable_steps=updates - warm - decay, decay_steps=decay, min_lr_ratio=0.1)


def valid(schedule):
    """Structural check: a re-planned horizon keeps the original warmup, so plan() equality is wrong."""
    try:
        planned = schedule['planned_updates']
        warm, stable, decay = (schedule[key] for key in ('warmup_steps', 'stable_steps', 'decay_steps'))
        ratio = schedule['min_lr_ratio']
    except (KeyError, TypeError):
        return False
    return (schedule.get('kind') == 'wsd-v1'
            and all(type(value) is int and value >= 0 for value in (planned, warm, stable, decay))
            and planned >= 1 and stable >= 1 and warm + stable + decay == planned
            and isinstance(ratio, (int, float)) and 0 < ratio <= 1)


def replan(existing, planned, completed):
    """Move a saved WSD horizon without restarting warmup or re-running finished steps."""
    if type(planned) is not int or planned < 1:
        raise ValueError('WSD requires at least one planned optimizer update')
    warm = existing['warmup_steps']
    if planned <= warm:
        raise ValueError(f'This checkpoint already warmed up for {warm} updates; '
                         f'a {planned}-update budget is shorter than that')
    if completed >= warm + existing['stable_steps']:
        raise ValueError(
            f'This checkpoint started the WSD decay for its {existing["planned_updates"]}-update '
            f'budget at step {completed}. Start a new run with the longer budget instead of '
            f'extending a run that is already decaying')
    decay = min(planned - warm - 1, (planned + 9) // 10)
    return dict(existing, planned_updates=planned, decay_steps=decay,
                stable_steps=planned - warm - decay)


def select(args, planned, saved=None):
    explicit = getattr(args, 'wsd', False)
    existing = (saved or {}).get('lr_schedule')
    if existing is not None:
        if not isinstance(existing, dict) or not valid(existing):
            raise ValueError('Invalid WSD learning-rate schedule in checkpoint')
        if getattr(args, 'warmup_steps', None) is not None:
            raise ValueError('This checkpoint uses automatic WSD; omit --warmup-steps to resume')
        if planned == existing['planned_updates']:
            return existing
        return replan(existing, planned, int((saved or {}).get('step') or 0))
    if explicit:
        if saved is not None:
            raise ValueError('--wsd cannot change the learning-rate schedule of an existing run')
        if getattr(args, 'warmup_steps', None) is not None:
            raise ValueError('--wsd chooses warmup automatically; do not combine it with --warmup-steps')
        return plan(planned)
    return lr_schedule.select(args, planned, saved)


def compatible_signature(previous, current, completed):
    """Accept a resume whose only signature change is the re-planned WSD horizon.

    Returns the previous signature with the new schedule so the ordinary resume comparison
    still checks every other field, or None when this is not a schedule-only change.
    """
    old = (previous or {}).get('lr_schedule')
    new = (current or {}).get('lr_schedule')
    if not isinstance(old, dict) or not isinstance(new, dict) or old == new:
        return None
    if not valid(old) or not valid(new):
        return None
    try:
        expected = replan(old, new['planned_updates'], completed)
    except (KeyError, TypeError, ValueError):
        return None
    if expected != new:
        return None
    normalized = dict(previous, lr_schedule=new)
    if {k: v for k, v in normalized.items() if k != 'source_sha256'} != \
            {k: v for k, v in current.items() if k != 'source_sha256'}:
        return None
    return normalized


def preview(schedule):
    if isinstance(schedule, dict):
        return {'lr_schedule': schedule}
    steps, budget = schedule
    return {'warmup': lr_schedule.describe(steps, budget)} if budget is not None else {}


def record(signature, schedule):
    if isinstance(schedule, dict):
        signature['lr_schedule'] = schedule
        signature['source_sha256']['wsd.py'] = sha256(Path(__file__).read_bytes()).hexdigest()
        signature['source_sha256']['lr_schedule.py'] = sha256(Path(lr_schedule.__file__).read_bytes()).hexdigest()
    else:
        lr_schedule.record(signature, *schedule)


def factor(schedule, completed):
    step = completed + 1
    warm = schedule['warmup_steps']
    decay = schedule['decay_steps']
    plateau_end = warm + schedule['stable_steps']
    if step <= warm:
        return step / warm, 'warmup'
    if step <= plateau_end or not decay:
        return 1.0, 'stable'
    floor = schedule['min_lr_ratio']
    if step >= schedule['planned_updates']:
        return floor, 'decay'
    return floor + (1 - floor) * (1 + math.cos(math.pi * (step - plateau_end) / decay)) / 2, 'decay'


def apply(optimizer, target, schedule, completed):
    if isinstance(schedule, dict):
        multiplier, phase = factor(schedule, completed)
        rate = target * multiplier
        for group in optimizer.param_groups:
            group['lr'] = rate
        return dict(learning_rate=rate, lr_phase=phase)
    rate = lr_schedule.apply(optimizer, target, schedule[0], completed)
    return dict(learning_rate=rate) if rate is not None else {}
