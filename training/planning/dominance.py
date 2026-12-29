"""Conservative screening preferences, never predicted throughput.

A deferred recipe keeps its exact identity and can return to the measured
race. Only compare identical work and execution policies with extra VRAM
clearance; a capacity or kernel advantage is not redundant.
"""
from dataclasses import asdict

from ..plan_memory import add_workspace


REPLICA = 'replication avoids FSDP collectives on the same workload and has extra VRAM headroom'
CONTEXT = 'context parallel without FSDP has the same workload and extra VRAM headroom'
DDP_SERIAL = 'DDP can run the same fixed global update concurrently; serial MP adds stage transfers without a capacity advantage'
SERIAL = 'one GPU fits the same serial work and storage policies without inter-device transfers'
EQUIVALENT = 'equivalent GPU placement with at least as much VRAM and identical kernel capabilities and peer paths'
CE_SPLIT = 'larger CE tile covers the same storage policies with the required VRAM safety margin'


def policies(layout):
    return {layout.activation_checkpointing: layout.peaks, **dict(layout.activation_options)}


def storage_key(layout):
    # Batch-size refinements may use different workspace byte counts; the
    # distinct tradeoff is which FP8+storage combinations still fit.
    options = policies(layout)
    fp8_fit = tuple(sorted(name for name, peaks in options.items()
                           if layout.float8_recipes and all(
                               peak.required <= gpu.free for gpu, peak in zip(
                                   layout.cards, add_workspace(peaks, layout.float8_workspace), strict=True))))
    return layout.activation_checkpointing, tuple(sorted(options)), tuple(layout.float8_recipes), fp8_fit


def execution_key(layout, *, ce=True):
    # Candidates in one search already share model/architecture/optimizer,
    # length, seed and update recipe. Same replica count and Batches also
    # give the same accumulation, rank-local token budget and matched rows.
    return (layout.replicas, layout.batches, layout.mixed_precision, layout.tf32,
            layout.muon_compute_dtype, layout.memory_kernel,
            tuple(sorted((layout.linear_ce or {}).items())) if ce else None)


def extra_margin(card, peak):
    # In addition to Peak.margin, require half of that safety allowance or
    # 5% of currently free VRAM, whichever is larger. Near-fit estimates
    # are intentionally not grounds for skipping an alternative.
    return max((peak.margin + 1) // 2, (card.free + 19) // 20)


def clear(layout, peaks):
    return all(card.free - peak.required >= extra_margin(card, peak)
               for card, peak in zip(layout.cards, peaks, strict=True))


def covers(control, alternative, *, all_clear=True, base_clear=True):
    if (control.probe_only or alternative.probe_only or
            control.activation_checkpointing != alternative.activation_checkpointing):
        return False
    available, needed = policies(control), policies(alternative)
    if not needed.keys() <= available.keys():
        return False
    if not set(alternative.float8_recipes) <= set(control.float8_recipes):
        return False
    if control.fsdp_cpu_offload != alternative.fsdp_cpu_offload:
        return False
    for name in needed:
        if (name == control.activation_checkpointing and base_clear) or all_clear:
            if not clear(control, available[name]):
                return False
        elif any(p.required > g.free for p, g in zip(available[name], control.cards, strict=True)):
            return False
        if (alternative.float8_recipes and name in storage_key(alternative)[3]
                and not clear(control, add_workspace(available[name], control.float8_workspace))):
            return False
    return True


def _kind(card):
    # Do not assume equal SM counts imply equal speed or kernel support.
    return card.name, card.total, card.sms, card.bf16, card.fp16, card.tf32, card.float8


def _equivalent_cards(a, b):
    # Preserve slotwise capacity and the complete internal/external peer
    # topology. Identical card types with different stage capacities are
    # not equivalent MP orders.
    if len(a) != len(b):
        return False
    if len(a) == 1:
        x, y = a[0], b[0]
        return (_kind(x) == _kind(y) and x.free >= y.free
                and ((y.index in x.peers) == (x.index in y.peers))
                and set(x.peers) - {y.index} == set(y.peers) - {x.index})
    a_ids, b_ids = {g.index for g in a}, {g.index for g in b}
    for x, y in zip(a, b, strict=True):
        if (_kind(x) != _kind(y) or x.free < y.free
                or set(x.peers) - a_ids != set(y.peers) - b_ids):
            return False
        if tuple(g.index in x.peers for g in a) != tuple(g.index in y.peers for g in b):
            return False
    return True


def pinned(args):
    return (getattr(args, 'parallelism', None) is not None
            or getattr(args, 'mp_pipeline', None) is not None
            or getattr(args, 'nproc', None) is not None
            or getattr(args, 'mp_size', None) is not None
            or getattr(args, 'fsdp_policy', None) is not None
            or getattr(args, 'fsdp_prefetch_depth', None) is not None
            or getattr(args, 'fsdp_cpu_offload', False))


def _same_fixed_update(control, candidate, args):
    # Serial MP uses one logical replica; only compare with DDP when the
    # requested *global* fixed workload is identical. Per-rank accumulation
    # pins and variable token grouping do not imply that equivalence.
    if (getattr(args, 'token_budget', None) or getattr(args, 'packing', None) not in (None, 'off')
            or control.batches != candidate.batches
            or (control.batches and control.batches.budget)):
        return False
    size = control.batches.size if control.batches else getattr(args, 'batch_size', 1)
    count = getattr(args, 'global_batch_size', None)
    if count is None:
        units = getattr(args, '_global_units', None)
        if not units or getattr(args, 'gradient_accumulation', None):
            return False
        count = units * getattr(args, 'batch_size', 1)
    quantum = size * control.replicas
    return count % quantum == 0 and count >= 2 * quantum


def layout_reason(control, candidate, args):
    if pinned(args) or not covers(control, candidate):
        return None
    if (control.mode == 'ddp' and candidate.mode == 'split' and not candidate.mp_pipeline
            and control.cards == candidate.cards and all(_kind(control.cards[0]) == _kind(g) for g in control.cards)
            and execution_key(control)[1:] == execution_key(candidate)[1:]
            and _same_fixed_update(control, candidate, args)):
        return DDP_SERIAL
    if execution_key(control) != execution_key(candidate):
        return None
    if (control.mode, candidate.mode) in (('ddp', 'fsdp2'), ('cp', 'cp-fsdp2')):
        if (control.cards == candidate.cards and not candidate.fsdp_cpu_offload
                and candidate.fsdp_policy == 'full' and candidate.fsdp_prefetch_depth == 0):
            return REPLICA if control.mode == 'ddp' else CONTEXT
    if control.mode == 'single' and candidate.mode == 'split' and not candidate.mp_pipeline:
        gpu, = control.cards
        if gpu in candidate.cards and all(_kind(gpu) == _kind(g) for g in candidate.cards):
            return SERIAL
    if (control.mode == candidate.mode and control.mp_pipeline == candidate.mp_pipeline
            and control.cuts == candidate.cuts and control.cards != candidate.cards
            and control.fsdp_policy == candidate.fsdp_policy
            and control.fsdp_prefetch_depth == candidate.fsdp_prefetch_depth
            and _equivalent_cards(control.cards, candidate.cards)):
        return EQUIVALENT
    return None


def ce_reason(control, candidate):
    if (control.mode != candidate.mode or control.cards != candidate.cards or control.cuts != candidate.cuts
            or control.mp_pipeline != candidate.mp_pipeline or control.fsdp_policy != candidate.fsdp_policy
            or control.fsdp_prefetch_depth != candidate.fsdp_prefetch_depth
            or execution_key(control, ce=False) != execution_key(candidate, ce=False)
            or not covers(control, candidate, all_clear=False, base_clear=False)):
        return None
    a, b = dict(control.linear_ce or {}), dict(candidate.linear_ce or {})
    a_size, b_size = a.pop('chunk_size', 0), b.pop('chunk_size', 0)
    if a == b and a.get('backend') in ('chunked', 'streamed', 'fused-hybrid') and a_size > b_size > 0:
        return CE_SPLIT
    return None


def measured_clear(layout, row):
    """Restore the alternative if real memory does not confirm extra clearance."""
    count = len(layout.cards)
    required = ('measured_peak_bytes', 'startup_peak_bytes')
    if not any(key in row for key in required):
        return False
    keys = (*required, 'reserved_peak_bytes', 'startup_reserved_peak_bytes',
            'available_bytes', 'startup_available_bytes')
    if any(key in row and (not isinstance(row[key], (tuple, list))
                           or len(row[key]) != count
                           or not all(isinstance(n, int) and n >= 0 for n in row[key])) for key in keys):
        return False
    for index, (card, peak) in enumerate(zip(layout.cards, layout.peaks, strict=True)):
        used = max(row[key][index] for key in required if key in row)
        reserved = max((row[key][index] for key in keys[2:4] if key in row), default=0)
        available = min([card.free] + [row[key][index] for key in keys[4:] if key in row])
        if available - max(used + peak.margin, reserved) < extra_margin(card, peak):
            return False
    return True


def describe(control):
    return dict(mode=control.mode, mp_pipeline=control.mp_pipeline,
                gpus=[g.index for g in control.cards], mixed_precision=control.mixed_precision,
                tf32=control.tf32, batching=asdict(control.batches) if control.batches else None,
                linear_ce=control.linear_ce, activation_checkpointing=control.activation_checkpointing,
                spare_bytes=control.spare)
