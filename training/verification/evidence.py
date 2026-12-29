"""Compare the same update across execution settings."""
import math


def _numbers(reference, candidate, precision):
    a, b = reference['gradients'], candidate['gradients']
    if len(a) != len(b) or not a or not all(math.isfinite(x) for x in (*a, *b)):
        raise ValueError('Gradient samples have different shapes, are empty or non-finite')
    denominator = math.sqrt(sum(x*x for x in a))
    if not denominator or not reference['first_grad_norm']:
        raise ValueError('Reference gradients are empty or zero')
    grad_error = math.sqrt(sum((x-y)**2 for x, y in zip(a, b))) / denominator
    norm_error = abs(candidate['first_grad_norm'] / reference['first_grad_norm'] - 1)
    loss_error = abs(candidate['first_loss'] - reference['first_loss'])
    loss_tol, grad_tol = ((1e-4, 1e-3) if precision == 'off' else (0.03, 0.08))
    return dict(loss_abs=loss_error, gradient_rel_l2=grad_error, norm_relative_error=norm_error,
                loss_limit=loss_tol, gradient_limit=grad_tol,
                parity=(loss_error <= loss_tol and max(grad_error, norm_error) <= grad_tol))


def valid_mtp_witness(payload, row):
    """A real Verify worker must attest every MTP depth it actually executed."""
    high = payload.get('mtp_depth')
    if not payload.get('verify') or not high:
        return True
    from kai_model import mtp_config
    from . import screen

    warmup = payload.get('warmup_steps', 1)
    steps = warmup + len(row.get('step_seconds', ()))
    low = payload.get('mtp_min_depth', high)
    expected = (screen.depths(payload, warmup, len(row.get('step_seconds', ())))
                if payload.get('quick_verify') else
                [mtp_config.depth_at(payload.get('seed', 42), step, low, high) for step in range(steps)])
    if row.get('mtp_depths') != expected or row.get('mtp_depth_range') != [low, high]:
        return False
    witnesses = row.get('mtp_depth_evidence')
    if not isinstance(witnesses, dict) or set(witnesses) != set(map(str, expected)):
        return False
    for depth in set(expected):
        witness = witnesses[str(depth)]
        try:
            if (witness['step'] != expected.index(depth)
                    or not math.isfinite(witness['first_loss'])
                    or not math.isfinite(witness['first_grad_norm']) or witness['first_grad_norm'] <= 0
                    or not witness['gradients'] or not any(witness['gradients'])
                    or not all(math.isfinite(x) for x in witness['gradients'])):
                return False
        except (KeyError, TypeError, ValueError):
            return False
    return True


def _depth_parity(reference, candidate, precision):
    a, b = reference.get('mtp_depth_evidence'), candidate.get('mtp_depth_evidence')
    if a is None and b is None:
        return None  # Legacy fixtures/reports have no additional witness.
    if not a or not b or reference.get('mtp_depth_range') != candidate.get('mtp_depth_range'):
        raise ValueError('missing or unmatched MTP depth witnesses')
    n = min(len(reference['mtp_depths']), len(candidate['mtp_depths']))
    sequence = reference['mtp_depths'][:n]
    if not sequence or candidate['mtp_depths'][:n] != sequence:
        raise ValueError('unmatched MTP depth sequence')
    results = {}
    for depth in sorted(set(sequence)):
        left, right = a[str(depth)], b[str(depth)]
        if left['step'] != right['step'] or left['step'] != sequence.index(depth):
            raise ValueError('unmatched MTP depth witness step')
        results[str(depth)] = dict(step=left['step'], **_numbers(left, right, precision))
    low, high = reference['mtp_depth_range']
    unmeasured = sorted(set(range(low, high + 1)) - set(sequence))
    return dict(checked=sorted(set(sequence)), unmeasured=unmeasured, complete=not unmeasured,
                comparisons=results, parity=all(row['parity'] for row in results.values()))


def strip_samples(row):
    row.pop('gradients', None)
    for witness in (row.get('mtp_depth_evidence') or {}).values():
        witness.pop('gradients', None)


def compare(reference, candidate, precision):
    numerical = _numbers(reference, candidate, precision)
    depth = _depth_parity(reference, candidate, precision)
    from ..planning.timing import compare_speed
    if reference.get('quick_verify') and candidate.get('quick_verify'):
        from .screen import compare as quick_compare
        timing = quick_compare(reference, candidate)
    else:
        timing = compare_speed(reference, candidate)
    same = all(candidate[k] == reference[k] for k in ('effective_tokens', 'supervised_tokens'))
    ok = same and numerical['parity'] and (depth is None or depth['parity'])
    if not ok:
        timing['verdict'] = 'MISMATCH'
    numerical['parity'] = ok
    if depth is not None:
        numerical['mtp_depth_parity'] = depth
    return dict(**timing, **numerical)


def compile_payback(reference, candidate, comparison):
    # A tiny positive mean is not a demonstrated saving. A SCREEN, a noisy
    # pair, or a below-threshold result cannot justify extrapolation.
    if not comparison.get('parity') or comparison.get('verdict') not in ('FASTER', 'CONFIRMED'):
        return None
    from ..compilation import break_even
    return break_even(reference, candidate)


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
        depth = result.get('mtp_depth_parity') or {}
        if not depth.get('parity', True):
            failed = [d for d, row in depth['comparisons'].items() if not row['parity']]
            raise ValueError('MTP gradient parity failed at depths ' + ', '.join(failed))
        raise ValueError(f"loss Δ {result['loss_abs']:.3g}, gradient rel-L2 {result['gradient_rel_l2']:.3g}, "
                         f"norm Δ {result['norm_relative_error']:.3g}")
    return result
