"""Compare the same update across execution settings."""
import math


def compare(reference, candidate, precision):
    a, b = reference['gradients'], candidate['gradients']
    if len(a) != len(b) or not a:
        raise ValueError('Gradient samples have different shapes or are empty')
    denominator = math.sqrt(sum(x*x for x in a))
    if not denominator or not reference['first_grad_norm']:
        raise ValueError('Reference gradients are empty or zero')
    grad_error = math.sqrt(sum((x-y)**2 for x, y in zip(a, b))) / denominator
    norm_error = abs(candidate['first_grad_norm'] / reference['first_grad_norm'] - 1)
    loss_error = abs(candidate['first_loss'] - reference['first_loss'])
    loss_tol, grad_tol = ((1e-4, 1e-3) if precision == 'off' else (0.03, 0.08))
    from ..planning.timing import compare_speed
    if reference.get('quick_verify') and candidate.get('quick_verify'):
        from .screen import compare as quick_compare
        timing = quick_compare(reference, candidate)
    else:
        timing = compare_speed(reference, candidate)
    same = all(candidate[k] == reference[k] for k in ('effective_tokens', 'supervised_tokens'))
    ok = same and loss_error <= loss_tol and max(grad_error, norm_error) <= grad_tol
    if not ok:
        timing['verdict'] = 'MISMATCH'
    return dict(**timing, parity=ok, loss_abs=loss_error, gradient_rel_l2=grad_error,
                norm_relative_error=norm_error, loss_limit=loss_tol, gradient_limit=grad_tol)


def validate(row, report):
    """Require complete finite evidence before attributing any difference."""
    from math import isfinite

    for key in ('first_loss', 'first_grad_norm', 'tokens_per_second'):
        if not isfinite(row[key]) or key != 'first_loss' and row[key] <= 0:
            raise ValueError(f'invalid {key}')
    for key in ('effective_tokens', 'supervised_tokens'):
        if row[key] != report['workload'][key]:
            raise ValueError(f'unmatched {key}')
    count = len(row['step_seconds'])
    early = (report.get('quick_verify') and row.get('quick_verify') and count == 2
             and row.get('screen_stop') in ('SCREEN_SIMILAR', 'SCREEN_SLOWER'))
    if (count != report['samples'] and not early) or not all(
            isfinite(x) and x > 0 for x in row['step_seconds']):
        raise ValueError('invalid step timings')
    if not row['gradients'] or not all(map(isfinite, row['gradients'])) or not any(row['gradients']):
        raise ValueError('invalid gradient samples')
    peaks = row['measured_peak_bytes']
    if len(peaks) != len(report['cuda_indices']) or not all(isfinite(x) and x > 0 for x in peaks):
        raise ValueError('invalid per-device VRAM peaks')


def pair(off, on, precision, *, regrouped=False):
    # Only a packing-policy change may use a different number of microbatches.
    # It still measures the exact same examples, tokens and physical budget.
    if regrouped and (off.get('token_budget') != on.get('token_budget') or off.get('token_budget') is None):
        raise ValueError('unmatched physical token budget')
    if (off['cuda_indices'] != on['cuda_indices'] or off['world'] != on['world']
            or not regrouped and off['microbatches'] != on['microbatches'] or off.get('stage_ends') != on.get('stage_ends')):
        raise ValueError('unmatched device layout or microbatches')
    if off.get('gdn_dispatch') != on.get('gdn_dispatch'):
        raise ValueError('GDN backend changed between trials')
    result = compare(off, on, precision)
    if not result['parity']:
        raise ValueError(f"loss Δ {result['loss_abs']:.3g}, gradient rel-L2 {result['gradient_rel_l2']:.3g}, "
                         f"norm Δ {result['norm_relative_error']:.3g}")
    return result
