"""Challenge only the winning layout, with a shared extra budget and a fresh paired control."""
from time import perf_counter

from .. import compilation, plan_benchmark, plan_eta
from ..verify import compare


def _paths(row):
    return (row.get('gdn_dispatch'), {k: v['backend'] for k, v in (row.get('varlen') or {}).items()})


def assess(layout, control, candidate, tokens):
    """Return a decision and keep the economics and parity evidence in the report."""
    if candidate['status'] != 'passed':
        return candidate['status']
    graphs = candidate.get('compile', {}).get('graphs', 0)
    if not graphs or _paths(control) != _paths(candidate):
        return 'unmatched backend'
    peaks = candidate['measured_peak_bytes']
    if startup := candidate.get('startup_peak_bytes'):
        peaks = [max(a, b) for a, b in zip(peaks, startup)]
    if len(peaks) != len(layout.cards) or any(
            peak + estimate.margin > gpu.free
            for peak, estimate, gpu in zip(peaks, layout.peaks, layout.cards)):
        return 'insufficient VRAM headroom'
    try:
        check = candidate['comparison'] = compare(control, candidate, layout.mixed_precision)
    except ValueError:
        return 'gradient or workload mismatch'
    if not check['parity']:
        return 'numerical mismatch'
    candidate['break_even_updates'] = compilation.break_even(control, candidate)
    if check['verdict'] != 'FASTER':
        return check['verdict'].lower()
    if tokens is None:
        return 'unknown training duration'
    extra = max(0., candidate['warmup_seconds'] - control['warmup_seconds'])
    benefit = tokens * (1 / control['tokens_per_second'] - 1 / candidate['tokens_per_second'])
    candidate['net_seconds_saved'] = benefit - extra
    return 'eligible' if benefit > extra else 'warmup exceeds savings'


def challenge(args, layout, selected, visible, payload, progress):
    mode = args.compile_mode
    if 'step_seconds' not in selected:
        return dict(reason='no measured update durations')
    # The trial can have fewer microbatches than a real training update. Use
    # supervised-token totals, including partial epochs, for amortization.
    tokens = None
    if plan_eta.has_training_file(args):
        estimate = plan_eta.report(args, payload.get('revision'), dict(
            runs=[selected], microbatches_per_step=payload['microbatches']))
        if estimate['status'] == 'estimated':
            tokens = estimate['layouts'][0].get('supervised_tokens')
    elif getattr(args, 'max_steps', None):
        # Conservative bound for a synthetic plan. Never count extra microbatches.
        tokens = args.max_steps * selected['supervised_tokens'] * min(
            1., selected['gradient_accumulation'] / selected['microbatches_per_step'])
    if tokens is None and mode == 'auto':
        return dict(reason='supply prepared data or --max-steps to estimate compile payback')
    seconds = payload['startup_timeout'] + payload['measurement_timeout']
    deadline = perf_counter() + seconds
    payload = dict(payload, check_numerics=True, samples=3, end_by=deadline)
    payload.pop('benchmark_cache', None)
    for kind, info in (selected.get('varlen') or {}).items():
        payload['varlen_' + kind] = info['backend']
    trials = []
    report = dict(runs=trials, budget_seconds=seconds, estimated_training_tokens=tokens, selected='off')

    def measure(scope):
        def show(message, *, count=None):
            progress.update(f'torch.compile {scope} | {message}', count=count)

        callback = show if progress and progress.enabled else None
        if callback:
            show('Starting matched trial')
        row = plan_benchmark.worker_command(layout, visible, payload=dict(payload, compile_mode=scope),
                                            show_progress=callback)
        row['compile_mode'] = scope
        trials.append(row)
        if row.get('snapshot_status') == 'saved':
            payload['reuse_snapshot'] = True
        return row

    control = measure('off')
    if control['status'] != 'passed' or _paths(control) != _paths(selected):
        control.pop('gradients', None)
        return dict(report, reason='fresh eager control unavailable or backend changed')
    scopes = ('mlp', 'block') if mode == 'auto' else (mode,)
    best = None
    for scope in scopes:
        if perf_counter() >= deadline:
            report['reason'] = 'compile trial budget reached'
            break
        row = measure(scope)
        row['decision'] = assess(layout, control, row, tokens)
        if row['decision'] == 'eligible' and row['tokens_per_second'] <= selected['tokens_per_second']:
            row['decision'] = 'did not beat original layout timing'
        row.pop('gradients', None)
        if row['decision'] == 'eligible' and (not best or row['net_seconds_saved'] > best['net_seconds_saved']):
            best = row
    control.pop('gradients', None)
    if best:
        report['selected'] = best['compile_mode']
        selected['timed_steps'] = len(best['step_seconds'])
        # Keep workload and layout metadata. Replace only the measured values.
        for key in ('compile_mode', 'compile', 'tokens_per_second', 'effective_tokens_per_second',
                    'step_seconds', 'warmup_seconds', 'setup_seconds', 'measured_peak_bytes', 'cache'):
            selected[key] = best[key]
    return report
