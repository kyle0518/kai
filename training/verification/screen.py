"""Bounded, paired quick screening, shared by workers and the Verify reporter.

The control measures a complete series once. A candidate may stop after two
matched updates only for a clear lack of speed benefit; promising or variable
pairs continue in the *same* worker. No timed observation is invented.
"""
import math
from statistics import mean, median

MIN_SAMPLES = 2


def stop_reason(reference, candidate):
    """Two disagreeing or borderline observations require the third update."""
    if len(reference) < MIN_SAMPLES or len(candidate) != MIN_SAMPLES:
        return None
    if not all(math.isfinite(t) and t > 0 for t in (*reference[:MIN_SAMPLES], *candidate)):
        return None
    ratios = [a / b - 1 for a, b in zip(reference[:MIN_SAMPLES], candidate, strict=True)]
    if max(abs(r) for r in ratios) <= .03:
        return 'SCREEN_SIMILAR'
    if max(ratios) < -.05 and max(ratios) - min(ratios) <= .10:
        return 'SCREEN_SLOWER'
    return None


def depths(options, warmup, samples):
    """Every quick screen measures both ends of the requested MTP range."""
    high = options.get('mtp_depth')
    if not high:
        return []
    low = options.get('mtp_min_depth', high)
    # Warm the most expensive configured horizon first. All matched arms
    # then see the same min/max sequence, even if one stops early.
    return [high] * warmup + [low if i % 2 == 0 else high for i in range(samples)]


def allowed_result(payload, result, samples):
    """The worker may return short evidence only under the explicit rule."""
    times = result.get('step_seconds', ())
    if not times or not all(math.isfinite(t) and t > 0 for t in times):
        return False
    if not payload.get('quick_verify'):
        return len(times) == samples
    if result.get('quick_verify') is not True:
        return False
    peak = result.get('screen_peak_bytes')
    measured = result.get('measured_peak_bytes')
    if not isinstance(peak, list) or not isinstance(measured, list) or len(peak) != len(measured):
        return False
    if not all(type(n) is int and 0 < n <= m for n, m in zip(peak, measured, strict=True)):
        return False
    if result.get('mtp_depths', []) != depths(
            payload, payload.get('warmup_steps', 1), samples)[:payload.get('warmup_steps', 1) + len(times)]:
        return False
    if len(times) == samples:
        return not result.get('screen_stop')
    reason = stop_reason(payload.get('screen_reference') or (), times)
    return len(times) == MIN_SAMPLES and reason is not None and result.get('screen_stop') == reason


def compare(reference, candidate):
    """Compare only the same prefix/depths; mean time represents tested mix."""
    a, b = reference['step_seconds'], candidate['step_seconds']
    n = min(len(a), len(b))
    if n < MIN_SAMPLES:
        raise ValueError('not enough matched quick timings')
    if reference.get('warmup_steps', 1) != candidate.get('warmup_steps', 1):
        raise ValueError('unmatched quick warmup')
    warmup = reference.get('warmup_steps', 1)
    if reference.get('mtp_depths', [])[:warmup+n] != candidate.get('mtp_depths', [])[:warmup+n]:
        raise ValueError('unmatched quick MTP depth sequence')
    if len(a) != len(b) and (n != MIN_SAMPLES or not
            (reference if len(a) < len(b) else candidate).get('screen_stop')):
        raise ValueError('unmatched timed update counts')
    ratios = [x / y - 1 for x, y in zip(a[:n], b[:n], strict=True)]
    speed = mean(a[:n]) / mean(b[:n]) - 1
    noise = median(abs(r - median(ratios)) for r in ratios)
    # A short screen never earns an acceleration claim.
    if n == MIN_SAMPLES:
        verdict = stop_reason(a, b) or 'SCREEN_INCONCLUSIVE'
    else:
        votes = math.ceil(.8 * n)
        threshold = max(.05, 2 * noise)
        faster = speed > threshold and sum(r > .02 for r in ratios) >= votes
        slower = speed < -threshold and sum(r < -.02 for r in ratios) >= votes
        verdict = ('NOISY' if noise > .1 else 'FASTER' if faster else 'SLOWER' if slower else
                   'INCONCLUSIVE' if abs(speed) > .05 else 'SIMILAR')
    # The control can measure additional updates. Never use its longer peak
    # interval to inflate a shorter candidate's apparent memory savings.
    def peaks(row):
        return row.get('screen_peak_bytes') if n == MIN_SAMPLES else row['measured_peak_bytes']
    base, other = peaks(reference), peaks(candidate)
    saving = 1 - max(other) / max(base) if base and other else None
    return dict(verdict=verdict, speed_delta=speed, peak_saving=saving, relative_mad=noise,
                matched_updates=n, timing='paired-mean', control_tokens_per_second=
                reference['supervised_tokens'] / mean(a[:n]))
