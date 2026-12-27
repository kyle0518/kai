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


def enough_memory(layout, row):
    """Apply the same per-device headroom gate to warm-up, cached and live runs."""
    count = len(layout.cards)
    fields = ('measured_peak_bytes', 'startup_peak_bytes', 'reserved_peak_bytes',
              'startup_reserved_peak_bytes', 'available_bytes', 'startup_available_bytes')
    if not any(key in row for key in fields[:2]):
        return False
    if any(key in row and (not isinstance(row[key], (list, tuple)) or len(row[key]) != count
                           or not all(isinstance(n, int) and n >= 0 for n in row[key])) for key in fields):
        return False
    for i, (card, peak) in enumerate(zip(layout.cards, layout.peaks, strict=True)):
        allocated = max(row[key][i] for key in fields[:2] if key in row)
        reserved = max((row[key][i] for key in fields[2:4] if key in row), default=0)
        available = min([card.free] + [row[key][i] for key in fields[4:] if key in row])
        # The caching allocator can reuse its own unused blocks. Charging
        # the safety margin again on top of reserved bytes double-counts them.
        if max(allocated + peak.margin, reserved) > available:
            return False
    return True
