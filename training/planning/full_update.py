"""Escalate a close CPT race to matched, training-size optimizer updates."""
from statistics import median

from .. import plan_benchmark
from . import batch_search, workload
from .compile_trials import training_tokens


def _optional(layout, seen):
    if layout.mode in ('single', 'split') and not layout.mp_pipeline:
        return True
    return (batch_search.placement(layout) in seen and layout.batches is not None
            and not layout.batches.budget and layout.batches.size > 1)


def prioritize_unproven(pending, profiles, reports):
    """After failure, give an untried viable layout family a turn first.

    A failed DDP (or CP) worker must not strand serial MP/FSDP behind
    several expensive retries of the same collective strategy. This changes
    only order, not candidate admission, matching, or measured ranking.
    """
    if not reports or any(r['status'] == 'passed' for r in reports):
        return

    def family(p):
        return p.mode, p.mp_pipeline, getattr(p, 'fsdp_cpu_offload', False)

    seen = {family(p) for p in profiles}
    priority = {('ddp', False): 0, ('single', False): 1, ('split', False): 2,
                ('fsdp2', False): 3, ('split', True): 4,
                ('cp', False): 5, ('cp-fsdp2', False): 6}
    candidate = min((i for i, p in enumerate(pending) if family(p) not in seen),
                    key=lambda i: (pending[i].probe_only, priority[family(pending[i])[:2]],
                                   family(pending[i])[2], i), default=None)
    if candidate is not None and candidate:
        layout = pending[candidate]
        del pending[candidate]
        pending.appendleft(layout)


def prioritize_retries(pending, profiles, reports):
    """Do not strand a parallel strategy's memory retry behind optional controls."""
    seen = {batch_search.placement(p) for p in profiles}
    if not _optional(pending[0], seen):
        return
    failed = {batch_search.placement(p) for p, r in zip(profiles, reports, strict=True)
              if r['status'] in ('oom', 'insufficient_vram')}
    failed.difference_update(batch_search.placement(p) for p, r in zip(profiles, reports, strict=True)
                             if r['status'] == 'passed')
    for i, p in enumerate(pending):
        if batch_search.placement(p) in failed and not _optional(p, seen):
            del pending[i]
            pending.appendleft(p)
            return


def _cost(row, examples, samples):
    """Keep launch and compilation costs fixed. Scale only the work per step."""
    step = median(row['step_seconds'])
    scale = examples / row['trial_global_batch_size']
    warmup = max(step, row.get('warmup_seconds', step))
    once = row.get('initialization_seconds', 0.) if row.get('snapshot_status') == 'saved' else 0.
    measured = 0 if row.get('cache') == 'hit' else sum(row['step_seconds'])
    setup = max(0., row['worker_seconds'] - once - warmup - measured)
    return setup + warmup - step + (samples + 1) * scale * step


def _fits(layout, row, count):
    return (row['global_batch_size'] == count and not row.get('token_budget')
            and row['trial_global_batch_size'] < count
            and row['batch_size'] * row['gradient_accumulation'] * layout.replicas == count)


def _target(pair):
    """Return the shared training batch for a close, short-update comparison."""
    count = pair[0][1]['global_batch_size']
    if not count or not all(row.get('step_seconds') and _fits(layout, row, count) for layout, row in pair):
        return
    # The pipeline fill ratio can reverse a larger screening gap.
    rates = [row['tokens_per_second'] for _, row in pair]
    floor = .75 if any(layout.mp_pipeline for layout, _ in pair) else .85
    if min(rates) >= max(rates) * floor:
        return count


def _seconds(pair, count, samples):
    return 1.10 * sum(_cost(row, count, samples) for _, row in pair)


def reserve_for_finalists(args, profiles, reports, pending, prepared, clock):
    """Bound optional screening by the time needed for both full trials."""
    if (not getattr(clock, 'limited', True)
            or getattr(args, 'stage', None) != 'cpt' or getattr(args, 'parallelism', None)
            or getattr(args, 'compare_fused', False) or getattr(args, 'compare_streamed', False)
            or len(reports) < 2 or not clock.typical):
        return
    seen = {batch_search.placement(p) for p in profiles}
    for p in pending:
        # Keep each new parallel strategy, its batch-one CE alternatives
        # (including OOM retries) and any change of packing policy in the race.
        if not _optional(p, seen):
            return
    passing = [(p, r) for p, r in zip(profiles, reports, strict=True) if r['status'] == 'passed']
    passing.sort(key=lambda item: -item[1]['tokens_per_second'])
    if len(passing) < 2:
        return
    best = passing[0]
    leader = batch_search.placement(best[0])
    runner = next((item for item in passing if batch_search.placement(item[0]) != leader), None)
    if runner is None:
        return
    pair = best, runner
    count = _target(pair)
    if not count or (prepared and len(prepared[0]) < count):
        return
    # A slow control must not consume the full comparison's time even when
    # its expected cost would fit. The caller clamps the worker's deadline.
    cost = _seconds(pair, count, 2)
    if cost <= clock.remaining:
        return cost


class FullUpdate:
    """The screening and full-update samples are never combined in one median."""

    def __init__(self, args, rows, report):
        self.args, self.rows, self.report = args, rows, report

    @classmethod
    def plan(cls, args, pair, comparison, prepared, clock):
        if len(pair) != 2 or getattr(args, 'stage', None) != 'cpt':
            return
        contenders = [(p.layout, p.row) for p in pair]
        count = _target(contenders)
        if not count:
            return
        report = comparison['full_update'] = dict(examples=count, status='skipped', available_seconds=clock.remaining_seconds)
        if prepared and len(prepared[0]) < count:
            report['reason'] = 'too few training rows'
            return
        for samples in (3, 2):
            seconds = _seconds(contenders, count, samples)
            report['estimated_seconds'] = seconds
            if clock.can_start(clock.deadline, estimate=seconds):
                break
        else:
            report['reason'] = 'insufficient time for both finalists'
            return
        rows = (batch_search.sample(prepared, count, getattr(args, 'seed', 42)) if prepared
                else workload.synthetic_lengths(args, count))
        report.update(status='pending', samples=samples, supervised_tokens=sum(rows[1]),
                      min_length=min(rows[0]), max_length=max(rows[0]))
        return cls(args, rows, report)

    def prepare(self, p):
        options = p.layout.batches.options(self.args) if p.layout.batches else self.args
        steps = p.row['gradient_accumulation']
        spec = workload.workload(options, world=p.layout.replicas, accumulation=steps, microbatches=steps,
                                 prepared=self.rows, matched=True)
        spec['kind'] = p.row['workload']
        timeout = (getattr(self.args, 'benchmark_timeout', None)
                   or plan_benchmark.TIMEOUT * max(1., steps / plan_benchmark.MICROBATCHES))
        p.payload = dict(p.payload, workload=spec, samples=self.report['samples'], microbatches=steps,
                         measurement_timeout=timeout)
        p.full_update = True

    def promote(self, p):
        row, spec = p.row, p.payload['workload']
        row.update(screening_only=False, screening_examples=row['trial_global_batch_size'],
                   screening_tokens_per_second=row['tokens_per_second'],
                   microbatches_per_step=p.payload['microbatches'], measurement_timeout=p.payload['measurement_timeout'],
                   trial_global_batch_size=spec['examples'], trial_effective_tokens=spec['effective_tokens'],
                   trial_supervised_tokens=spec['supervised_tokens'], sequences_per_batch=spec['sequences_per_batch'],
                   padding_ratio=spec['padding_ratio'])
        p.tokens = training_tokens(self.args, dict(row, supervised_tokens=spec['supervised_tokens']), p.payload)
        p.accumulation_options(self.args)
        p.report['estimated_training_tokens'] = p.tokens

    def run(self, order, comparison, clock, progress):
        original = [p.payload for p in order]
        for p in order:
            self.prepare(p)
            p.repeat(clock, progress, clock.deadline)
        if not all(p.control for p in order):
            # A budget cutoff proves nothing. Preserve real OOM/failure
            # invalidations from repeat(), and never rank a half pair.
            self.report.update(status='incomplete', reason='no matched full-update pair')
            for p, payload in zip(order, original, strict=True):
                p.control, p.full_update, p.payload = None, False, payload
                p.report.pop('repeat_tokens_per_second', None)
            return False
        self.report['status'] = 'measured'
        for row in comparison['runs']:
            row['screening_only'] = True
        for p in order:
            self.promote(p)
        return True

    def challenge(self, p, clock, progress):
        count = self.report['examples']
        if not _fits(p.layout, p.row, count) or not p.row.get('step_seconds'):
            return
        cost = _cost(p.row, count, self.report['samples'])
        if not clock.can_start(clock.deadline, estimate=cost):
            return
        self.prepare(p)
        p.repeat(clock, progress, clock.deadline)
        if p.control:
            self.promote(p)
