"""Bounded workload escalation for the measured Quick finalist.

Only the provisional recommendation gets a training-size witness. Runtime
changes depending on gradient accumulation are compared on at least two
microbatches per rank, never inferred from a one-microbatch screen.
"""
from .. import plan_benchmark
from . import batch_search, workload
from .compile_trials import _paths, training_tokens
from .full_update import _cost
from .timing import enough_memory


def needs_accumulation(args, p):
    row = p.row
    if (row.get('token_budget') or not row.get('global_batch_size')
            or row['gradient_accumulation'] <= 1 or row['microbatches_per_step'] >= 2
            or p.layout.original_required_bytes):
        return False
    return ((p.layout.mode == 'fsdp2' and not p.layout.fsdp_cpu_offload
             and getattr(args, 'fsdp_policy', None) is None)
            or (getattr(args, 'h2d_prefetch', None) == 'auto' and not p.layout.mp_pipeline))


def specimen(args, p, prepared, microbatches, *, samples):
    """Construct actual fixed-batch work; keep the final partial dataset legal."""
    row = p.row
    if row.get('token_budget') or not row.get('global_batch_size'):
        return None
    options = p.layout.batches.options(args) if p.layout.batches else args
    count = options.batch_size * p.layout.replicas * microbatches
    if prepared:
        count = min(count, len(prepared[0]))
        if count < options.batch_size * p.layout.replicas:
            return None
        rows = batch_search.sample_with_longest(prepared, count, getattr(args, 'seed', 42))
    else:
        rows = workload.synthetic_lengths(args, count)
    spec = workload.workload(options, world=p.layout.replicas,
                             accumulation=row['gradient_accumulation'],
                             microbatches=microbatches, prepared=rows, matched=True)
    spec['kind'] = row['workload']
    micro = max(map(len, spec['ranks']))
    if spec['examples'] <= row['trial_global_batch_size'] or micro <= row['microbatches_per_step']:
        return None
    timeout = (getattr(args, 'benchmark_timeout', None)
               or plan_benchmark.TIMEOUT * max(1., micro / plan_benchmark.MICROBATCHES))
    payload = dict(p.payload, workload=spec, microbatches=micro, samples=samples,
                   measurement_timeout=timeout, startup_peak=True)
    payload.pop('benchmark_cache', None)
    return payload


def promote(p, payload, measured, args):
    """Replace only the selected row with its new work; don't pool unequal timings."""
    row, spec = p.row, payload['workload']
    row.setdefault('screening_examples', row['trial_global_batch_size'])
    row.setdefault('screening_tokens_per_second', row['tokens_per_second'])
    row.update(microbatches_per_step=payload['microbatches'],
               measurement_timeout=payload['measurement_timeout'],
               trial_global_batch_size=spec['examples'],
               trial_effective_tokens=spec['effective_tokens'],
               trial_supervised_tokens=spec['supervised_tokens'],
               sequences_per_batch=spec['sequences_per_batch'], padding_ratio=spec['padding_ratio'])
    if row.get('capacity_witness'):
        from .capacity import merge_memory
        measured = dict(measured)
        merge_memory(measured, row)
    row.update(measured, timed_steps=len(measured['step_seconds']), screening_only=False)
    row['_capacity_payload'] = payload
    row.pop('amortized_tokens_per_second', None)
    p.tokens = training_tokens(args, row, payload)
    p.report['estimated_training_tokens'] = p.tokens
    return measured


def related_memory(layout, reference, measured, spec):
    if measured['status'] != 'passed':
        return False
    if not enough_memory(layout, measured):
        measured.update(status='insufficient_vram', error='Larger update exceeded verified VRAM headroom')
    elif _paths(reference) != _paths(measured) or any(
            spec[key] != measured[key] for key in ('effective_tokens', 'supervised_tokens')):
        measured.update(status='unmatched', error='Larger update changed execution backend or workload')
    return measured['status'] == 'passed'


def accumulation_recheck(args, p, prepared, clock, progress):
    """Replace the ordinary winner recheck with a two-microbatch control.

    This is not compared numerically against the shorter rival layouts. It
    permits timing actual delayed reduction / overlap on a bounded specimen.
    """
    if not needs_accumulation(args,p):
        return False
    payload = specimen(args,p,prepared,2,samples=2)
    if payload is None or payload['microbatches'] < 2:
        return False
    estimate = _cost(p.row,payload['workload']['examples'],payload['samples'])
    if not clock.can_start(clock.deadline,estimate=estimate):
        return False
    previous = p.payload
    p.payload, p.full_update = payload, True
    # p.repeat performs the same matched backend, capacity and progress checks
    # as an ordinary control, with the larger workload as the reference.
    p.repeat(clock,progress,clock.deadline)
    if not p.control:
        p.payload, p.full_update = previous, False
        return False
    p.control = promote(p,payload,p.control,args)
    p.accumulation_options(args)
    p.quick_accumulation = True
    p.report['accumulation_witness'] = dict(status='measured',
        examples=payload['workload']['examples'], microbatches=payload['microbatches'],
        configured_gradient_accumulation=p.row['gradient_accumulation'])
    return True


def full_witness(args,p,layout,prepared,clock,progress):
    """Test the chosen exact configuration on one real-size warmup + timed update.

    Only the final winner pays for this larger workload. Do not promote a
    partial/budget-cut result or rerank it against short candidate timings.
    """
    row = p.row
    if row.get('token_budget') or not row.get('global_batch_size'):
        return dict(status='deferred',scope='selected_recipe',
                    reason='variable token batches keep their representative/rare-shape memory evidence')
    actual = row['gradient_accumulation']
    if row.get('capacity_witness',{}).get('status') == 'passed':
        return dict(status='deferred',scope='selected_recipe',
                    reason='actual accumulation capacity already witnessed; representative speed retained')
    if row['microbatches_per_step'] >= actual and row['trial_global_batch_size'] >= row['global_batch_size']:
        return dict(status='already_measured',scope='selected_recipe',
                    examples=row['trial_global_batch_size'],supervised_tokens=row['trial_supervised_tokens'],
                    samples=len(row.get('step_seconds',())),measured_microbatches=row['microbatches_per_step'],
                    configured_gradient_accumulation=actual,tokens_per_second=row['tokens_per_second'])
    payload = specimen(args,p,prepared,actual,samples=1)
    if payload is None:
        return dict(status='deferred',scope='selected_recipe',
                    reason='prepared split is smaller than the configured update')
    spec = payload['workload']
    report = dict(status='deferred',scope='selected_recipe',examples=spec['examples'],
                  supervised_tokens=spec['supervised_tokens'],samples=1,
                  configured_gradient_accumulation=actual, measured_microbatches=payload['microbatches'])
    # A user-pinned enormous accumulation must not turn every Plan into a
    # training run. This bounds additional experimental work, not wall time.
    # Explicitly pinned GA normally already appears in its initial trials.
    if spec['examples'] > 4*row['trial_global_batch_size']:
        report['reason'] = 'full update is over four times the measured specimen; retaining projected speed'
        return report
    estimate = _cost(row,spec['examples'],1)
    report['estimated_seconds'] = estimate
    if not clock.can_start(clock.deadline,estimate=estimate):
        report['reason'] = 'explicit trial budget cannot fit the full update witness'
        return report
    previous = p.payload
    settings = p.best_settings()
    p.payload, p.full_update = payload, True
    measured = p.measure(settings,clock,progress,clock.deadline,phase='selected full update')
    p.payload = previous
    if measured is None:
        report['reason'] = 'explicit trial budget reached before full update witness'
        return report
    if not related_memory(layout,row,measured,spec):
        if measured['status'] == 'timeout' and clock.limited and measured.get('budget_exhausted',not clock.remaining):
            report.update(status='deferred',reason='explicit budget ended before the full update finished')
        else:
            row.update(status=measured['status'],error=measured.get('error',measured['status']))
            report.update(status='failed',reason=row['error'])
        return report
    measured = promote(p,payload,measured,args)
    row['quick_verified'] = True
    report.update(status='measured',tokens_per_second=measured['tokens_per_second'],
                  measured_peak_bytes=measured.get('measured_peak_bytes'))
    return report
