"""Bound the planner's CE search and match work per update across layouts."""
from math import lcm

from kai_model import ce

from . import plan_eta


CHUNKS = (2048, 1024, 512, 256, 128)


def _fused_policy():
    availability = ce.fused_availability()
    if not availability['installed']:
        return None
    return dict(backend='fused', liger_version=availability['version'])


def policies(args, baseline, length, batch):
    """Respect explicit CE choices and optionally add measured Liger competition."""
    backend = getattr(args, 'loss_backend', None)
    if backend == 'fused':
        return [baseline]
    compare_fused = getattr(args, 'compare_fused', False) and args.goal == 'throughput'
    fused = _fused_policy() if compare_fused else None
    if (args.goal != 'throughput' or baseline is None
            or (not compare_fused and (backend == 'standard'
                or getattr(args, 'logit_chunk_size', None) not in (None, 'auto')))):
        return [baseline]
    choices = [] if backend == 'chunked' else [dict(backend='standard')]
    targets = batch * (length - 1)
    # A single chunk normally projects all positions exactly like standard CE.
    # MTP still checkpoints each head, even if all positions fit in a chunk.
    # Explicit chunked mode excludes standard, so its full-projection chunk is
    # not redundant and must remain a candidate whenever it fits in one chunk.
    if targets <= max(CHUNKS) and (getattr(args, 'mtp', False) or backend == 'chunked'):
        size = min(n for n in CHUNKS if n >= targets)
        choices.append(dict(backend='chunked', chunk_size=size))
    choices.extend(dict(backend='chunked', chunk_size=n) for n in CHUNKS if n < targets)
    if backend == 'standard':
        choices = [baseline]
    elif getattr(args, 'logit_chunk_size', None) not in (None, 'auto'):
        choices = [baseline]
    if fused is not None and fused not in choices:
        choices.append(fused)
    return choices


def label(policy):
    if not policy:
        return ''
    return policy['backend'] + (f"/{policy['chunk_size']}" if 'chunk_size' in policy else '')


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
        key = layout.mode, layout.mp_pipeline, len(layout.cards), label(layout.linear_ce), layout.batches
        if key not in groups or placement_score(layout) > placement_score(groups[key]):
            groups[key] = layout
    return groups.values()


def best_runs(rows):
    """Summarize each mode by its best completed run, retaining failures if none passed."""
    def score(row):
        if row.get('status', row.get('trial_status')) != 'passed':
            return 0, 0
        return 2 if row.get('selected') else 1, row['tokens_per_second']

    best = {}
    for row in rows:
        key = row['mode'], row.get('mp_pipeline', False)
        if key not in best or score(row) > score(best[key]):
            best[key] = row
    return best


def select_trial(profiles, reports, choose):
    """Apply the existing layout tie break only after selecting each mode's fastest CE."""
    passing = [(layout, report) for layout, report in zip(profiles, reports, strict=True)
               if report['status'] == 'passed']
    if not passing:
        return None, 'failed'
    passing.sort(key=lambda pair: -pair[1]['tokens_per_second'])
    fastest, top = passing[0]
    close = {}
    for layout, row in passing:
        if row['tokens_per_second'] < 0.95 * top['tokens_per_second']:
            break
        close.setdefault((layout.mode, layout.mp_pipeline), layout)
    winner = fastest
    decision = 'only_completed' if len(passing) == 1 else 'faster'
    if len(close) > 1:
        winner = close.get(('ddp', False)) or choose(close.values(), 'fit')
        decision = 'near_tie'
    # A small apparent gain is insufficient evidence to pin a required
    # native kernel. Only simplify an otherwise identical measured setup.
    selected = next(row for layout, row in passing if layout is winner)

    def native(row):
        return {kind for kind, value in (row.get('varlen') or {}).items() if value['backend'] == 'native'}

    for layout, row in passing:
        if row['tokens_per_second'] < .95 * top['tokens_per_second']:
            break
        if layout == winner and native(row) < native(selected):
            winner, selected, decision = layout, row, 'near_tie'
    for layout, row in passing:
        if layout is winner:
            row['selected'] = True
            break
    return winner, decision
