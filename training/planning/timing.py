"""Compare matched update timings independently of numerical verification."""
import math
from statistics import median


def compare_speed(reference, candidate):
    speed = candidate['tokens_per_second'] / reference['tokens_per_second'] - 1
    peaks = candidate['measured_peak_bytes']
    base = reference['measured_peak_bytes']
    saving = 1 - max(peaks) / max(base) if base and peaks else None
    times = candidate['step_seconds']
    jitter = median(abs(x - median(times)) for x in times) / median(times)
    ref_times = reference['step_seconds']
    noise = max(jitter, median(abs(x - median(ref_times)) for x in ref_times) / median(ref_times))
    threshold = max(.05, 2 * noise)
    # Require a consistent direction in at least four of five matched steps.
    ratios = [a / b - 1 for a, b in zip(ref_times, times, strict=True)]
    votes = math.ceil(.8 * len(ratios))
    faster = speed > threshold and sum(r > .02 for r in ratios) >= votes
    slower = speed < -threshold and sum(r < -.02 for r in ratios) >= votes
    verdict = ('NOISY' if noise > .1 else
               'FASTER' if faster else 'SLOWER' if slower else
               'INCONCLUSIVE' if abs(speed) > .05 else 'SIMILAR')
    return dict(verdict=verdict, speed_delta=speed, peak_saving=saving, relative_mad=noise)
