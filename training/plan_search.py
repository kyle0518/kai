"""Bound the planner's CE search and match work per update across layouts."""
from math import lcm

from kai_model import ce, loss_config

from . import plan_eta


CHUNKS = (2048, 1024, 512, 256, 128)
SMALL_CHUNKS = (64, 32)


def compare_fused(args):
    """Default to a Liger challenger only for unpinned, timed CPT searches."""
    if (args.goal != 'throughput' or getattr(args, 'no_benchmark', False)
            or getattr(args, 'mixed_precision', None) == 'fp16'):
        return False
    explicit = getattr(args, 'compare_fused', None)
    if explicit is not None:
        return explicit
    return (getattr(args, 'stage', None) == 'cpt' and getattr(args, 'loss_backend', None) in (None, 'auto')
            and getattr(args, 'logit_chunk_size', None) in (None, 'auto'))


def _fused_policy(args):
    # Reuse the package inventory across lengths, batch sizes and optimizers.
    availability = getattr(args, '_fused_ce', None) or ce.fused_availability()
    if not availability['installed']:
        return None
    return loss_config.liger_policy(availability['version'], getattr(args, 'liger_chunk_mem_const', None))


def policies(args, baseline, length, batch):
    """Respect explicit CE choices and optionally add measured Liger competition."""
    backend = getattr(args, 'loss_backend', None)
    if backend in ('fused', 'cut', 'fused-hybrid'):
        return [baseline]
    fused = _fused_policy(args) if compare_fused(args) else None
    cut = getattr(args, '_cut_ce', None)
    hybrid = None
    if (getattr(args, 'compare_hybrid', False) and getattr(args, 'mixed_precision', None) == 'off'
            and not getattr(args, 'no_benchmark', False) and args.goal == 'throughput'):
        availability = getattr(args, '_fused_ce', None) or ce.fused_availability()
        if availability['installed'] and loss_config.supports_liger_deferred(availability['version']):
            hybrid = loss_config.hybrid_policy(availability['version'], 128 if getattr(args, 'mtp', False) else 256)
    if (args.goal != 'throughput' or baseline is None
            or (not fused and (backend == 'standard'
                or getattr(args, 'logit_chunk_size', None) not in (None, 'auto')))):
        return [baseline]
    tiled = backend in ('chunked', 'streamed')
    choices = [] if tiled else [dict(backend='standard')]
    targets = batch * (length - 1)
    # A single chunk normally projects all positions exactly like standard CE.
    # MTP still checkpoints each head, even if all positions fit in a chunk.
    # Explicit chunked mode excludes standard, so its full-projection chunk is
    # not redundant and must remain a candidate whenever it fits in one chunk.
    if targets <= max(CHUNKS) and (getattr(args, 'mtp', False) or tiled):
        size = min(n for n in CHUNKS if n >= targets)
        choices.append(dict(backend='chunked', chunk_size=size))
    choices.extend(dict(backend='chunked', chunk_size=n) for n in CHUNKS if n < targets)
    # Very short windows may have no regular tile at all. Still consider a
    # genuinely smaller CE tile instead of silently pinning full projection.
    if not any(n < targets for n in CHUNKS):
        choices.extend(dict(backend='chunked', chunk_size=n) for n in SMALL_CHUNKS if n < targets)
    compare_streamed = getattr(args, 'compare_streamed', None)
    if backend == 'streamed':
        choices = [loss_config.streamed_policy(c['chunk_size'], mtp=getattr(args, 'mtp', False)) for c in choices]
    elif (backend in (None, 'auto') and not getattr(args, 'no_benchmark', False)
          and getattr(args, 'mixed_precision', None) != 'fp16' and
          (compare_streamed or (compare_streamed is None and getattr(args, 'stage', None) == 'cpt'))):
        choices.extend(loss_config.streamed_policy(n, mtp=getattr(args, 'mtp', False)) for n in CHUNKS if n < targets)
        if not any(n < targets for n in CHUNKS):
            choices.extend(loss_config.streamed_policy(n, mtp=getattr(args, 'mtp', False)) for n in SMALL_CHUNKS if n < targets)
    if backend == 'standard':
        choices = [baseline]
    elif getattr(args, 'logit_chunk_size', None) not in (None, 'auto'):
        choices = [baseline]
    if fused is not None and fused not in choices:
        choices.append(fused)
        if loss_config.supports_liger_deferred(fused['liger_version']):
            choices.append(dict(fused, liger_mode='deferred'))
    if hybrid is not None and backend in (None, 'auto'):
        choices.append(hybrid)
    if cut and cut['installed'] and backend in (None, 'auto'):
        choices.append(dict(backend='cut', cce_version=cut['version']))
    return choices


def label(policy):
    if not policy:
        return ''
    if policy['backend'] == 'fused':
        return f"fused{'-deferred' if policy.get('liger_mode') == 'deferred' else ''}/{policy.get('chunk_mem_const', 1)}"
    return policy['backend'] + (f"/{policy['chunk_size']}" if 'chunk_size' in policy else '')


def ce_layouts(args, choices, estimate):
    """Try narrow projections only to admit a previously infeasible placement."""
    backends = {p['backend'] for p in choices if p and p['backend'] in ('chunked', 'streamed') and p.get('chunk_size') == min(CHUNKS)}
    backoff = (args.stage == 'cpt' and args.goal == 'throughput' and not args.no_benchmark
               and getattr(args, 'logit_chunk_size', None) in (None, 'auto')
               and backends)

    def key(layout):
        # Track exact replica width/placement and memory-saving backend.
        width = tuple(g.index for g in layout.cards)
        return (layout.mode, layout.mp_pipeline, width, layout.mixed_precision, layout.tf32,
                getattr(layout, 'fsdp_cpu_offload', False), getattr(layout, 'memory_kernel', ()),
                (layout.linear_ce or {}).get('backend', 'standard'))

    blocked, fits, refinements = set(), set(), set()

    def no_recompute(layout):
        from .activations import split_policy
        return (split_policy(getattr(layout, 'activation_checkpointing', None))[0] == 'off' or
                any(split_policy(name)[0] == 'off' for name, _ in getattr(layout, 'activation_options', ())))

    for choice in choices:
        for layout in estimate(choice):
            if backoff:
                ident = key(layout)
                if layout.spare >= 0:
                    fits.add(ident)
                    if no_recompute(layout):
                        refinements.discard(ident)
                    elif (choice.get('chunk_size') == min(CHUNKS)
                          and getattr(args, '_auto_activations', False)):
                        refinements.add(ident)
                elif choice.get('chunk_size') == min(CHUNKS):
                    blocked.add(ident)
            yield layout
    missing = blocked - fits
    for size in SMALL_CHUNKS:
        pending = missing | refinements
        if not pending:
            break
        for backend in sorted(backends):
            modes = {k[0] for k in pending if k[-1] == backend}
            if modes:
                policy = (loss_config.streamed_policy(size, mtp=getattr(args, 'mtp', False))
                          if backend == 'streamed' else dict(backend=backend, chunk_size=size))
                for layout in estimate(policy, modes=modes):
                    ident = key(layout)
                    if ident in pending:
                        if layout.spare >= 0:
                            if ident in missing:
                                missing.discard(ident)
                                if getattr(args, '_auto_activations', False) and not no_recompute(layout):
                                    refinements.add(ident)
                            if no_recompute(layout):
                                refinements.discard(ident)
                        yield layout


def global_units(args, cards):
    """Number of per-device batches in one global training update."""
    if getattr(args, 'global_batch_size', None):
        return args.global_batch_size // args.batch_size
    if args.goal != 'throughput' or getattr(args, 'gradient_accumulation', None):
        return None
    # Round up to a multiple of the available world size, e.g. 18 for three GPUs.
    ranks = getattr(args, 'nproc', None) or len(cards)
    return ((plan_eta.TRAIN_ACCUMULATION + ranks - 1) // ranks) * ranks


def accumulation(args, layout):
    units = getattr(args, '_global_units', None)
    if units is not None:
        return units // layout.replicas
    return getattr(args, 'gradient_accumulation', None) or plan_eta.TRAIN_ACCUMULATION


def trial_units(args, profiles, minimum):
    """Use a shorter but still matched batch unless the user specified the batch."""
    units = getattr(args, '_global_units', None)
    if units is None or getattr(args, 'global_batch_size', None):
        return units
    multiple = lcm(*(layout.replicas for layout in profiles))
    window = max((len(layout.cards) for layout in profiles if layout.mp_pipeline), default=1)
    return min(units, max(minimum, (window + multiple - 1) // multiple) * multiple)


def placement_score(layout):
    cards = layout.cards
    direct = 0
    if layout.mode == 'split':
        direct = sum(b.index in getattr(a, 'peers', ()) for a, b in zip(cards, (*cards[1:], cards[0])))
    return layout.spare >= 0, direct, layout.spare


def representatives(candidates, selected, goal):
    """Keep the placement with most headroom per CE, mode, pipeline and replica count."""
    groups = {}
    for layout in candidates:
        if layout.mixed_precision != selected.mixed_precision or layout.tf32 != selected.tf32:
            continue
        if goal != 'throughput':
            if len(layout.cards) != len(selected.cards) or layout.mode == 'ddp':
                continue
            if layout.mode == selected.mode and layout.mp_pipeline != selected.mp_pipeline:
                continue
            if layout.mode != selected.mode and (selected.mode == 'single' or layout.mp_pipeline):
                continue
        # Deduplicate only the same recipe. A different activation menu,
        # FSDP policy or FP8 capability may change the measured winner.
        key = (layout.mode, layout.mp_pipeline, tuple(sorted((layout.linear_ce or {}).items())), layout.batches,
               getattr(layout, 'fsdp_cpu_offload', False), getattr(layout, 'memory_kernel', ()),
               tuple(g.index for g in layout.cards), layout.cuts, layout.muon_compute_dtype,
               layout.activation_checkpointing, layout.activation_options,
               layout.fsdp_policy, layout.fsdp_prefetch_depth, layout.float8_recipes, layout.float8_workspace,
               layout.probe_only)
        if key not in groups or placement_score(layout) > placement_score(groups[key]):
            groups[key] = layout
    return groups.values()


def best_runs(rows):
    """Summarize each mode by its best completed run, retaining failures if none passed."""
    def score(row):
        if row.get('status', row.get('trial_status')) != 'passed':
            return 0, 0
        return 3 if row.get('selected') else 1 if row.get('screening_only') else 2, row['tokens_per_second']

    best = {}
    for row in rows:
        key = row['mode'], row.get('mp_pipeline', False)
        if key not in best or score(row) > score(best[key]):
            best[key] = row
    return best


def score(row):
    """Prefer useful training time including measured compile warm-up, when known."""
    return row.get('amortized_tokens_per_second', row['tokens_per_second'])


def select_trial(profiles, reports, *, quick=False):
    """Rank completed measurements. Never substitute a placement preference for a timing."""
    passing = []
    for layout, row in zip(profiles, reports, strict=True):
        row.pop('selected', None)
        if row['status'] == 'passed' and not row.get('screening_only'):
            passing.append((layout, row))
    if not passing:
        return None, 'failed'
    if quick:
        from .planning.quick_search import best, near_tie, noisy_comparison
        winner, selected = best(passing)
        rivals = [row for _,row in passing if row is not selected]
        # If the largest measured rival is noisy, the chosen candidate is
        # the current measured leader, not a confidently established gain.
        rival = max(rivals, key=score, default=None)
        decision = ('only_completed' if rival is None else
                    'noisy' if noisy_comparison(rival, selected) else
                    'near_tie' if any(near_tie(row, selected) for row in rivals) else 'faster')
        selected['selected'] = True
        return winner, decision
    passing.sort(key=lambda pair: -score(pair[1]))
    winner, selected = passing[0]
    threshold = .95 * score(selected)
    decision = 'only_completed' if len(passing) == 1 else 'faster'
    if len(passing) > 1 and score(passing[1][1]) >= threshold:
        decision = 'near_tie'

    # A marginal gain does not justify pinning a required native kernel.
    # Only simplify an otherwise identical measured setup.
    def native(row):
        return {kind for kind, value in (row.get('varlen') or {}).items() if value['backend'] == 'native'}

    for layout, row in passing:
        if score(row) < threshold:
            break
        if (layout == winner and native(row) < native(selected)
                and all(row.get(k, default) == selected.get(k, default)
                        for k, default in [('compile_mode', 'off'), ('h2d_prefetch', 'off')])):
            winner, selected, decision = layout, row, 'near_tie'
    selected['selected'] = True
    return winner, decision
