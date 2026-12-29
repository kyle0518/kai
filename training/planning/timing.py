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



def probe_margin(layout, floor, used):
    """The planner's safety allowance, applied to real measured rescue peaks."""
    gib = 1 << 30
    comms = gib // 2 if layout.mode in ('fsdp2','cp','cp-fsdp2') else gib // 4 if layout.mode == 'ddp' else 0
    return max(5 * gib // 4, (max(floor,used) + 7) // 8) + comms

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
        probing = getattr(layout, 'probe_only', False)
        floor = peak.floor if probing else 0
        margin = probe_margin(layout, floor, allocated) if probing else peak.margin
        if max(max(floor, allocated) + margin, reserved) > available:
            return False
    return True


def memory_headroom(layout,row):
    """Minimum live clearance after the same safety gate used for a pass."""
    if not enough_memory(layout,row):
        return -1
    answer = []
    for i,(card,peak) in enumerate(zip(layout.cards,layout.peaks,strict=True)):
        used = max(row[k][i] for k in ('measured_peak_bytes','startup_peak_bytes') if k in row)
        reserved = max((row[k][i] for k in ('reserved_peak_bytes','startup_reserved_peak_bytes') if k in row),default=0)
        available = min([card.free] + [row[k][i] for k in ('available_bytes','startup_available_bytes') if k in row])
        margin = probe_margin(layout,peak.floor,used) if layout.probe_only else peak.margin
        answer.append(available-max(used+margin,reserved))
    return min(answer)
