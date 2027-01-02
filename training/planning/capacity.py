"""Capacity witnesses are separate from representative throughput samples."""
from collections import Counter
from copy import copy

from .. import token_batching

MEMORY_KEYS = ('measured_peak_bytes', 'startup_peak_bytes', 'reserved_peak_bytes',
               'startup_reserved_peak_bytes', 'available_bytes', 'startup_available_bytes')


def envelope(args, layout, prepared, accumulation):
    """Build one full conservative microbatch shape, or decline an unsafe rescue.

    A fixed rectangle must cover max decoder length, batch width and target
    length simultaneously. Token batching also varies segment count. Only a
    legal synthetic shape dominating those independent bounds may replace a
    failed analytic estimate; if they cannot coexist, retain that estimate.
    """
    options = copy(args)
    options.gradient_accumulation = accumulation
    policy = token_batching.policy_from_args(options, layout.replicas)
    width = max(prepared[0]) - 1 if prepared else args.max_length - 1
    targets = max(prepared[1]) if prepared else width
    if policy is None:
        batch = min(args.batch_size, len(prepared[0])) if prepared else args.batch_size
        return batch * [(width + 1, targets)], 'off', None
    limit = policy.token_budget
    physical = max(width, limit)
    if prepared:
        lengths = Counter(n - 1 for n in prepared[0])
        if policy.packing:
            remaining, rows = limit, 0
            for n, count in sorted(lengths.items()):
                take = min(count, remaining // n)
                rows += take
                remaining -= take * n
        else:
            available, rows = 0, 1
            for n, count in sorted(lengths.items()):
                available += count
                rows = max(rows, min(available, limit // n))
    else:
        rows = limit
    rows = max(1, rows)
    if not policy.packing:
        if rows * width > physical:
            return None, 'off', limit
        return rows * [(width + 1, targets)], 'off', limit
    # Largest segment, maximum segment count and the physical budget are
    # independent bounds. Never use a smaller arbitrary sample to stand in
    # for a bound that no single legal packed microbatch can demonstrate.
    if width + rows - 1 > physical or rows * width < physical:
        return None, 'bfd', limit
    sizes = [width] + [1] * (rows - 1)
    remaining = physical - sum(sizes)
    for i in range(1, rows):
        add = min(width - 1, remaining)
        sizes[i] += add
        remaining -= add
    assert remaining == 0
    # The maximal packed token count could also be maximally supervised in
    # a different target distribution. Full supervision safely bounds CE.
    return [(n + 1, n) for n in sizes], 'bfd', limit


def workload(args, layout, prepared, accumulation):
    prototype, packing, budget = envelope(args, layout, prepared, accumulation)
    if prototype is None:
        return None
    if prepared:
        # A short prepared split cannot fill the configured update. Fixed
        # batching has ceil(N/B) bins; variable batching has at most N.
        # Replica workers (including dummy ranks) execute at most the largest
        # legal local microbatch count. Resolve global token budget using the
        # configured accumulation above, not this shorter final-update bound.
        from math import ceil
        bins = len(prepared[0]) if budget else ceil(len(prepared[0])/args.batch_size)
        accumulation = min(accumulation, max(1, ceil(bins/layout.replicas)))
    # Exercise the actual accumulation (including pipeline fill/sharding), not
    # merely the short update used to rank throughput candidates.
    rank_rows, index = [], 0
    for _ in range(layout.replicas):
        batches = []
        for _ in range(accumulation):
            batches.append([[index + i, n, t] for i, (n, t) in enumerate(prototype)])
            index += len(prototype)
        rank_rows.append(batches)
    batches = accumulation * layout.replicas
    valid = batches * sum(n - 1 for n, _ in prototype)
    physical = batches * len(prototype) * max(n - 1 for n, _ in prototype)
    return dict(kind='capacity-envelope', ranks=rank_rows, packing=packing, token_budget=budget,
                microbatches=batches, examples=index, sequences_per_batch=len(prototype),
                effective_tokens=valid, supervised_tokens=batches * sum(t for _, t in prototype),
                padding_ratio=0. if packing == 'bfd' else 1 - valid / physical)


def covers(sample, witness, payload):
    """Can the already measured update serve as the conservative witness?"""
    if payload.get('mtp_depth') != payload.get('mtp_min_depth', payload.get('mtp_depth')):
        return False
    if sample['packing'] != witness['packing']:
        return False
    def dimensions(batch):
        lengths = [n - 1 for _, n, _ in batch]
        supervised = [t for _, _, t in batch]
        physical = sum(lengths) if sample['packing'] == 'bfd' else len(lengths) * max(lengths)
        targets = sum(supervised) if sample['packing'] == 'bfd' else len(lengths) * max(supervised)
        return physical, len(batch), max(lengths), targets, max(supervised)
    need = dimensions(witness['ranks'][0][0])
    return all(len(actual) >= len(required) and all(
        all(a >= b for a, b in zip(dimensions(batch), need, strict=True)) for batch in actual)
        for actual, required in zip(sample['ranks'], witness['ranks'], strict=True))


def merge_memory(row, witness):
    """Preserve the conservative witness peaks without pooling its timing."""
    for key in MEMORY_KEYS:
        if key in witness:
            if key in row:
                reducer = min if 'available' in key else max
                row[key] = [reducer(a, b) for a, b in zip(row[key], witness[key], strict=True)]
            else:
                row[key] = witness[key]


def final_witness(args, layout, row, prepared, budget, clock, progress, *, snapshot_path, reuse_snapshot):
    """Validate the selected *actual* recipe, not the short throughput sample.

    Ordinary estimate-fit candidates can also fail on unsampled long rows.
    A completed screen is never a full-capacity claim unless its measured
    shape covers the envelope. Keep the timing sample's throughput unchanged.
    """
    from .budget import perf_counter
    from .. import plan_benchmark
    from ..activations import offload_enabled
    from .timing import enough_memory
    from .trial_progress import worker_view

    if (prior := row.get('capacity_witness')) and prior.get('status') == 'passed':
        return prior
    if not enough_memory(layout, row) or any(row.get(k) != row.get('trial_'+k)
                                             for k in ('effective_tokens','supervised_tokens')):
        return dict(status='unverified', reason='Representative trial lacks verified workload or per-device VRAM evidence.')
    options = layout.batches.options(args) if layout.batches else args
    accumulation = row['gradient_accumulation']
    witness = workload(options, layout, prepared, accumulation)
    if witness is None:
        return dict(status='unverified', reason='No single legal variable-token workload covers the independent capacity bounds; estimate and sample only.')
    evidence = row.get('_capacity_payload') or {}
    if evidence.get('workload') and covers(evidence['workload'], witness, evidence):
        return dict(status='passed', scope='representative update covers full capacity envelope',
                    examples=witness['examples'], microbatches=witness['microbatches'])
    state = dict(status='unverified', scope='selected recipe capacity envelope',
                 examples=witness['examples'], microbatches=witness['microbatches'])
    # A deliberately enormous accumulation should not turn Plan into a
    # training run; like full-update tuning, bound extra experiments.
    if witness['examples'] > 4 * row['trial_global_batch_size']:
        return dict(state, reason='Full capacity update is over four times the measured specimen.')
    # Anticipate a longer shape before spending an explicit time budget.
    # The worker's absolute deadline remains the hard bound.
    scale = max(1., witness['effective_tokens'] / max(1, row['trial_effective_tokens']),
                witness['supervised_tokens'] / max(1, row['trial_supervised_tokens']))
    if not clock.can_start(clock.deadline, estimate=clock.typical * scale):
        clock.skipped += 1
        return dict(state, reason='Trial budget cannot fit the full capacity witness.')
    microbatches = max(map(len, witness['ranks']))
    timeout = (getattr(args, 'benchmark_timeout', None) or
               plan_benchmark.TIMEOUT * max(1., microbatches / plan_benchmark.MICROBATCHES))
    if not evidence or '_capacity_visible' not in row:
        return dict(state, reason='Exact selected worker controls unavailable.')
    payload = dict(evidence, workload=witness, microbatches=microbatches,
                   measurement_timeout=timeout, activation_checkpointing=layout.activation_checkpointing,
                   tf32=layout.tf32)
    if layout.mode == 'fsdp2':
        payload.update(fsdp_policy=layout.fsdp_policy, fsdp_prefetch_depth=layout.fsdp_prefetch_depth)
    if snapshot_path:
        payload.update(snapshot_path=snapshot_path, reuse_snapshot=reuse_snapshot)
    # The finalist can have different runtime settings from its screen.
    # Reuse the actual selected controls and backend evidence. Never time a
    # different compilation, GDN, attention, storage or overlap recipe.
    for key in ('compile_mode', 'fused_ops', 'attention_backend', 'gdn_kernels', 'require_gdn_kernels',
                'ddp_batched_grad_copy', 'h2d_prefetch'):
        if key in row:
            payload[key] = row[key]
    if row.get('prefetch_depth') or 'prefetch_depth' in payload:
        payload['prefetch_depth'] = row.get('prefetch_depth', 0)
        payload.setdefault('prefetch_mib', getattr(args, 'prefetch_mib', 256))
    if row.get('float8_recipe') not in (None, 'off'):
        payload['float8'] = row['float8_recipe']
    else:
        payload.pop('float8', None)
    for kind, info in (row.get('varlen') or {}).items():
        payload['varlen_' + kind] = info['backend']
    if payload.get('mtp_depth'):
        payload['mtp_min_depth'] = payload['mtp_depth']
    payload.update(startup_peak=True, samples=1, end_by=clock.worker_deadline())
    payload.pop('benchmark_cache', None)
    # Preserve the exact device visibility of the representative worker;
    # None is valid when the full original visible CUDA set is selected.
    visible = row['_capacity_visible']
    start = perf_counter()
    view = worker_view(clock, progress, row['mode'], 'selected capacity witness', queued=lambda: 0,
                       started=start, payload=payload)
    if view:
        view.show('Checking full training capacity envelope')
    measured = plan_benchmark.worker_command(layout, visible, payload=payload,
        **({'show_progress': view.show} if view is not None else {}))
    if measured['status'] == 'passed' and (measured.get('gdn_dispatch') != row.get('gdn_dispatch')
            or {k: v.get('backend') for k, v in (measured.get('varlen') or {}).items()} !=
               {k: v.get('backend') for k, v in (row.get('varlen') or {}).items()}
            or any(measured.get(k) != witness[k] for k in ('effective_tokens','supervised_tokens'))
            or offload_enabled(layout.activation_checkpointing) and not (
                measured.get('activation_offload_exercised') and measured.get('offloaded_bytes')
                and measured.get('activation_offload_timed', {}).get('moved_bytes'))):
        measured.update(status='unmatched', error='Final capacity witness lacks matching execution evidence.')
    if measured['status'] == 'passed' and not enough_memory(layout, measured):
        measured.update(status='insufficient_vram', error='Final capacity witness leaves too little VRAM headroom.')
    clock.record(start, measured, phase='selected capacity witness')
    if view:
        view.finish('Capacity witness: ' + measured['status'], status='OK' if measured['status'] == 'passed' else 'WARN')
    if measured['status'] == 'timeout' and clock.limited and measured.get('budget_exhausted', not clock.remaining):
        return dict(state, reason='Explicit budget ended before the full capacity witness finished.')
    if measured['status'] == 'passed':
        combined = dict(row)
        merge_memory(combined, measured)
        if not enough_memory(layout, combined):
            measured.update(status='insufficient_vram', error='Combined timing and capacity peaks exceed verified headroom.')
        else:
            merge_memory(row, measured)
    return dict(measured, scope='full conservative optimizer update', examples=witness['examples'],
                microbatches=witness['microbatches'])
