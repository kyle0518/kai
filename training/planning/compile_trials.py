"""Challenge only the winning layout, with a shared extra budget and a fresh paired control."""
from dataclasses import replace
from time import perf_counter

from .. import compilation, plan_benchmark, plan_eta
from .timing import compare_speed


def _paths(row):
    return (row.get('gdn_dispatch'), {k: v['backend'] for k, v in (row.get('varlen') or {}).items()})


def assess(layout, control, candidate, tokens, *, compiled=True):
    """Check timing stability, matched work, headroom and warmup payback."""
    if candidate['status'] != 'passed':
        return candidate['status']
    graphs = candidate.get('compile', {}).get('graphs', 0)
    if (compiled and not graphs) or _paths(control) != _paths(candidate):
        return 'unmatched backend'
    peaks = candidate['measured_peak_bytes']
    if startup := candidate.get('startup_peak_bytes'):
        peaks = [max(a, b) for a, b in zip(peaks, startup)]
    if len(peaks) != len(layout.cards) or any(
            peak + estimate.margin > gpu.free
            for peak, estimate, gpu in zip(peaks, layout.peaks, layout.cards)):
        return 'insufficient VRAM headroom'
    if any(candidate[key] != control[key] for key in ('effective_tokens', 'supervised_tokens')):
        return 'workload mismatch'
    check = candidate['comparison'] = compare_speed(control, candidate)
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
    prepared = plan_eta.has_training_file(args)
    options = dict(layout.activation_options) if prepared else {}
    prefetch = (prepared and getattr(args, 'h2d_prefetch', None) == 'auto' and not layout.mp_pipeline
                and payload['microbatches'] > 1 and selected['gradient_accumulation'] > 1)
    if not options and not prefetch and mode == 'off':
        return dict(reason='no eligible execution variants')
    if prepared:
        estimate = plan_eta.report(args, payload.get('revision'), dict(
            runs=[selected], microbatches_per_step=payload['microbatches']))
        if estimate['status'] == 'estimated':
            tokens = estimate['layouts'][0].get('supervised_tokens')
    elif getattr(args, 'max_steps', None):
        # Conservative bound for a synthetic plan. Never count extra microbatches.
        tokens = args.max_steps * selected['supervised_tokens'] * min(
            1., selected['gradient_accumulation'] / selected['microbatches_per_step'])
    if tokens is None and mode in ('auto', 'off'):
        return dict(reason='supply prepared data or --max-steps to estimate compile payback')
    seconds = payload['startup_timeout'] + payload['measurement_timeout']
    deadline = perf_counter() + seconds
    payload = dict(payload, startup_peak=True, samples=3, end_by=deadline)
    payload.pop('benchmark_cache', None)
    for kind, info in (selected.get('varlen') or {}).items():
        payload['varlen_' + kind] = info['backend']
    trials = []
    report = dict(runs=trials, budget_seconds=seconds, estimated_training_tokens=tokens, selected='off')

    def measure(scope, activation, h2d):
        label = f'checkpoint {activation} | H2D {h2d} | torch.compile {scope}'

        def show(message, *, count=None):
            progress.update(f'{label} | {message}', count=count)

        callback = show if progress and progress.enabled else None
        if callback:
            show('Starting matched trial')
        settings = dict(compile_mode=scope, activation_checkpointing=activation, h2d_prefetch=h2d)
        trial = dict(payload, **settings)
        row = plan_benchmark.worker_command(layout, visible, payload=trial, show_progress=callback)
        row.update(settings)
        trials.append(row)
        if row.get('snapshot_status') == 'saved':
            payload['reuse_snapshot'] = True
        return row

    base = layout.activation_checkpointing
    upload = payload.get('h2d_prefetch', 'off')
    control = measure('off', base, upload)
    if control['status'] != 'passed' or _paths(control) != _paths(selected):
        return dict(report, reason='fresh eager control unavailable or backend changed')

    best = None

    def attempt(scope, activation, h2d):
        nonlocal best
        if perf_counter() >= deadline:
            report['reason'] = 'execution trial budget reached'
            return
        row = measure(scope, activation, h2d)
        candidate = replace(layout, peaks=options.get(activation, layout.peaks))
        row['decision'] = assess(candidate, control, row, tokens, compiled=scope != 'off')
        if row['decision'] == 'eligible' and best and (scope != 'off' or h2d != upload):
            # Require evidence for each added optimization, even when an
            # earlier change already accounted for most of the combined gain.
            if compare_speed(best, row)['verdict'] != 'FASTER':
                row['decision'] = 'no stable gain over current best'
        if row['decision'] == 'eligible' and row['tokens_per_second'] <= selected['tokens_per_second']:
            row['decision'] = 'did not beat original layout timing'
        if row['decision'] == 'eligible' and (not best or row['net_seconds_saved'] > best['net_seconds_saved']):
            best = row

    # One shared deadline. Carry the winning storage policy into the copy and
    # compilation trials without forming their Cartesian product.
    for activation in options:
        attempt('off', activation, upload)
    storage = best['activation_checkpointing'] if best else base
    if prefetch:
        attempt('off', storage, 'on')
    upload = best['h2d_prefetch'] if best else upload
    if mode != 'off':
        for scope in (('mlp', 'block') if mode == 'auto' else (mode,)):
            attempt(scope, storage, upload)
    if best:
        report['selected'] = best['compile_mode']
        selected['timed_steps'] = len(best['step_seconds'])
        # Keep workload and layout metadata. Replace only the measured values.
        for key in ('activation_checkpointing', 'h2d_prefetch', 'compile_mode', 'tokens_per_second', 'effective_tokens_per_second',
                    'step_seconds', 'warmup_seconds', 'setup_seconds', 'measured_peak_bytes', 'cache'):
            selected[key] = best[key]
        if 'compile' in best:
            selected['compile'] = best['compile']
    return report
