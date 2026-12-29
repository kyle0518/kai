"""Compare measured FP8 and BF16 training costs and first-update numerical drift."""
import math

from ..float8_training import RECIPES
from ..planning.timing import compare_speed


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _validate(row):
    if not row or row.get('status', 'passed') != 'passed':
        raise ValueError('incomplete pair')
    for key in ('effective_tokens', 'supervised_tokens'):
        if type(row.get(key)) is not int or row[key] <= 0:
            raise ValueError(f'invalid {key}')
    if not _finite(row.get('first_loss')):
        raise ValueError('missing or non-finite loss')
    for key in ('tokens_per_second', 'first_grad_norm'):
        if not _finite(row.get(key)) or row[key] <= 0:
            raise ValueError(f'invalid {key}')
    for key in ('step_seconds', 'measured_peak_bytes', 'gradients'):
        values = row.get(key)
        if (not isinstance(values, (list, tuple)) or not values or not all(map(_finite, values))
                or (not any(values) if key == 'gradients' else min(values) <= 0)):
            raise ValueError(f'missing, zero or non-finite {key}')
    if 'cuda_indices' in row and len(row['cuda_indices']) != len(row['measured_peak_bytes']):
        raise ValueError('missing GPU peak')


def compare_cost(report, control, candidate):
    for row in (control, candidate):
        _validate(row)
    if report.get('precision', 'bf16') != 'bf16' or control.get('float8') not in (None, 'off'):
        raise ValueError('expected a BF16 control')
    requested = report.get('float8')
    info = candidate.get('float8')
    if isinstance(requested, dict):
        requested = requested.get('recipe')
    if (not isinstance(info, dict) or info.get('recipe') not in RECIPES
            or (requested is not None and info['recipe'] != requested)
            or type(info.get('modules')) is not int or info['modules'] <= 0):
        raise ValueError('missing or mismatched FP8 conversion')
    for key in ('effective_tokens', 'supervised_tokens', 'policy', 'cuda_indices', 'gdn_dispatch',
                'world', 'microbatches', 'physical_positions', 'decoder_kernels'):
        if control.get(key) != candidate.get(key):
            raise ValueError(f'different {key}')
    for key in ('gradients', 'measured_peak_bytes', 'step_seconds'):
        if len(control[key]) != len(candidate[key]):
            raise ValueError(f'unmatched {key}')
    if report.get('samples', len(control['step_seconds'])) != len(control['step_seconds']):
        raise ValueError('incomplete timing samples')

    timing = compare_speed(control, candidate)
    loss = candidate['first_loss'] - control['first_loss']
    a, b = control['gradients'], candidate['gradients']
    timing.update(loss_delta=loss, loss_abs=abs(loss),
                  norm_relative_error=abs(candidate['first_grad_norm'] / control['first_grad_norm'] - 1),
                  gradient_rel_l2=math.dist(a, b) / math.hypot(*a), gradient_samples=len(a),
                  bf16_tokens_per_second=control['tokens_per_second'],
                  float8_tokens_per_second=candidate['tokens_per_second'],
                  bf16_peak_bytes=max(control['measured_peak_bytes']),
                  float8_peak_bytes=max(candidate['measured_peak_bytes']))
    if not all(_finite(v) for k, v in timing.items() if k != 'verdict'):
        raise ValueError('non-finite comparison')
    return timing


_compare = compare_cost  # Existing focused callers use the same evidence contract.


def _public(value):
    """Exclude raw gradient vectors and keep failed measurements valid for strict JSON."""
    if isinstance(value, dict):
        return {k: _public(v) for k, v in value.items() if k != 'gradients'}
    if isinstance(value, (tuple, list)):
        return [_public(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def finish(report, control, candidate):
    """A complete measurement can succeed even when speed regresses or gradients drift."""
    result = _public(report)
    result.setdefault('failed', [])
    result['quality_warning'] = ('First-update drift only. Check training stability and held-out loss '
                                 'on matched checkpoints before adopting FP8.')
    try:
        stats = compare_cost(report, control, candidate)
    except (ValueError, ArithmeticError) as error:
        result.update(ok=False, inconclusive=str(error))
        print(f'No FP8 comparison | {error}')
    else:
        result.update(ok=not result['failed'], cost_comparison=stats)
        print(f"BF16 → FP8 | {stats['bf16_tokens_per_second']:,.1f} → {stats['float8_tokens_per_second']:,.1f} "
              f"supervised tok/s | speed {stats['speed_delta']:+.1%} ({stats['verdict']}) | "
              f"training peak {stats['bf16_peak_bytes']/2**30:.2f} → {stats['float8_peak_bytes']/2**30:.2f} "
              f"GiB | saved {stats['peak_saving']:+.1%}")
        print(f"Loss Δ {stats['loss_delta']:+.4g} | full gradient norm relative error "
              f"{stats['norm_relative_error']:.3g} | sampled gradient relative L2 {stats['gradient_rel_l2']:.3g}")
    print(result['quality_warning'], flush=True)
    return result
