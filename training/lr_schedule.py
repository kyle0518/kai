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
    parser.add_argument('--warmup-steps', type=_steps, metavar='N',
                        help='linearly reach the configured learning rate at optimizer update N '
                             '(fresh run default: 0/off; resume: inherit the checkpoint)')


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


def record(signature, steps):
    # Keep the signature shape unchanged for runs with no warmup.
    if steps:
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
