"""Bounded Verify workload/timing diagnostics derived from existing workers."""
import math


def lane_timing(runs, elapsed):
    """Missing worker fields stay unknown, rather than inventing zero time."""
    workers = [row for row in runs if 'elapsed_seconds' in row]

    def total(key, *, timed=False):
        values = []
        for row in workers:
            value = row.get(key)
            if timed and isinstance(value, (list, tuple)) and value:
                value = sum(value) if all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0
                                          for x in value) else None
            if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
                values.append(value)
        return (sum(values) if values else None, len(values))

    result = dict(elapsed_seconds=max(0., elapsed), workers=len(workers))
    for label, key in (('worker', 'elapsed_seconds'), ('setup', 'setup_seconds'),
                       ('warmup', 'warmup_seconds'), ('timed', 'step_seconds')):
        result[label + '_seconds'], result[label + '_workers'] = total(key, timed=label == 'timed')
    if workers and all(result[key + '_workers'] == len(workers) for key in ('worker', 'setup', 'warmup', 'timed')):
        result['other_worker_seconds'] = max(0., result['worker_seconds'] -
                                             sum(result[key + '_seconds'] for key in ('setup', 'warmup', 'timed')))
    return result


def workload_label(lane):
    """Show actual decoder lengths and tokens rather than only nominal context."""
    lengths = lane.get('decoder_lengths', [])
    count = lane.get('decoder_length_count', len(lengths))
    if count > len(lengths):
        bounds = lane.get('decoder_length_range', [])
        shape = f'{count} distinct lengths ({bounds[0]}–{bounds[-1]})' if bounds else f'{count} distinct lengths'
    else:
        freq = lane.get('decoder_length_frequencies', [1] * len(lengths))
        shape = ','.join(str(n) if k == 1 else f'{n}×{k}' for n, k in zip(lengths, freq)) or '-'
    return (f"{lane.get('examples', '-')} rows/update | decoder lengths {shape} | "
            f"supervised {lane.get('supervised_tokens', '-')} / valid {lane.get('effective_tokens', '-')} tokens/update")


def matched_rates(comparison):
    # Quick screens compare a same-depth prefix of the longer control.
    # The displayed raw control row can legitimately have a different rate.
    base = comparison.get('control_tokens_per_second')
    delta = comparison.get('speed_delta')
    n = comparison.get('matched_updates')
    if isinstance(base, (int, float)) and isinstance(delta, (int, float)) and n:
        return f"{base:,.1f} → {base * (1 + delta):,.1f} supervised tok/s ({n} matched updates)"


def packed_witness_label(witness):
    pieces = [f"rank {witness.get('rank', '-')} | {witness.get('scope', 'untimed path witness')}"]
    if stats := witness.get('mtp'):
        pieces.append(f"MTP compact {stats['compact_calls']} calls/{stats['compact_documents']} documents, "
                      f"segmented {stats['segmented_calls']} calls")
    if stats := witness.get('lastkv'):
        pieces.append(f"LastKV exact-equal {stats['exact_equal_batches']} batches/{stats['batched_documents']} documents, "
                      f"segmented {stats['segmented_batches']} batches")
    return 'Packed path witness | ' + ' | '.join(pieces)


def print_timing(report):
    """One bounded line per lane/phase; nothing here starts a worker."""
    phases = report.get('phase_timing')
    if not phases:
        return
    print('\nVerify time breakdown | existing worker timings, not extra benchmarks')

    def seconds(value):
        return f'{value:.1f}s' if isinstance(value, (float, int)) else '-'

    for lane in report.get('lanes', ()):
        timing = lane.get('timing')
        if not timing:
            continue
        pieces = []
        for key in ('setup', 'warmup', 'timed'):
            if timing.get(key + '_seconds') is not None:
                count = timing[key + '_workers']
                note = f' ({count}/{timing["workers"]} workers)' if count != timing['workers'] else ''
                pieces.append(f'{key} {seconds(timing[key + "_seconds"])}{note}')
        if 'other_worker_seconds' in timing:
            pieces.append('other worker ' + seconds(timing['other_worker_seconds']))
        print(f"  {lane['id']} | {timing['workers']} worker(s) | lane {seconds(timing['elapsed_seconds'])}"
              + (' | ' + ' | '.join(pieces) if pieces else ''))
    for phase in phases['phases']:
        print(f"  Phase {phase['phase']} | wall {seconds(phase['elapsed_seconds'])} | "
              f"critical lane {phase['critical_lane']} {seconds(phase['critical_lane_seconds'])}")
    print(f"  Phase wall sum {seconds(phases['phase_wall_seconds'])} | "
          f"critical lane sum {seconds(phases['critical_path_seconds'])} | "
          f"outside phases {seconds(phases['outside_phases_seconds'])}")
    print('  Concurrent worker times overlap; lane and phase wall times are not additive GPU time.')
