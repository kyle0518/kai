"""Interpret existing matched Verify evidence; never launch another experiment."""
from collections import Counter
from dataclasses import dataclass
import math

SPEED_LIMIT = .05
VRAM_LIMIT = .05
VRAM_BYTES = 256 << 20


@dataclass(frozen=True)
class Goal:
    target: str
    tradeoff: str
    inspect: str


SPEED = Goal('speed', 'some extra VRAM may be worthwhile',
             'Profile the enabled versus disabled execution path on this workload.')
RECOMPUTE = Goal('speed', 'less recomputation normally retains more activations',
                 'Compare activation storage and measured forward/backward time at identical placement.')
OFFLOAD = Goal('VRAM', 'CPU transfer can cost throughput',
               'Check moved/restored bytes, pinned budget fallback and actual device peak.')
CE_MEMORY = Goal('VRAM', 'tiled/recomputed loss may cost throughput',
                 'Inspect CE tiling, logit/gradient temporaries and the per-device peak.')
CE_BOTH = Goal('speed and VRAM', 'workspace may trade memory against throughput',
               'Profile CE forward/backward and inspect actual kernel/workspace tiling.')
PACKING = Goal('speed and VRAM', 'physical batch shape and padding can change the peak',
               'Check physical positions, per-rank grouping and padding before attributing a gain.')
KERNEL = Goal('speed and VRAM', 'native workspace may change peak VRAM',
              'Check actual kernel dispatch and profile the forward/backward kernels.')
COMPILE = Goal('speed', 'compilation has startup/warmup cost',
               'Check region coverage and profile compiled versus eager cost; do not assume graph breaks.')
FP8 = Goal('speed and VRAM', 'precision drift requires separate model-quality evaluation',
           'Check drift, actual FP8 dispatch and held-out training quality before adopting.')


def _name(name):
    return (name or '').split('@', 1)[0]


def _goal(name, report, row=None):
    """The target belongs to an optimization, not to its observed verdict."""
    name = _name(name)
    focus = report.get('focus')
    if name == 'ce':
        backend = (report.get('recipe') or {}).get('policy', {}).get('backend')
        return CE_MEMORY if backend in ('chunked', 'streamed') else CE_BOTH
    if name in ('chunked', 'streamed', 'standard', 'long-ce'):
        return CE_MEMORY
    if name == 'fused' or name.startswith('fused-') or name == 'cut':
        return CE_BOTH
    if name.startswith('compile') or focus == 'compile' and name in ('mlp', 'block'):
        return COMPILE
    if name in ('checkpoint', 'alternate', 'mixer', 'mlp', 'no-recompute'):
        return RECOMPUTE
    if 'offload' in name:
        return OFFLOAD
    if name in ('bucket', 'packing', 'bfd-padded', 'padding-free', 'padding-free-matched'):
        return PACKING
    if name.startswith('float8'):
        return FP8
    if name in ('native-gdn', 'torch-gdn', 'gdn', 'native-varlen', 'h2d-prefetch', 'h2d',
                'pipeline', 'mp-pipeline', 'grad-copy', 'batched-copy', 'ddp', 'ddp-standard',
                'keep', 'accumulate', 'keep-accumulate', 'prefetch-2') or name.startswith(('fsdp-', 'cp')):
        return SPEED
    if name in ('liger-ops', 'fused-ops', 'attention', 'native-attention') or name.startswith('flash_attention'):
        return KERNEL
    if name == 'overall':
        return Goal('speed and VRAM', 'combined effects cannot be individually attributed',
                    'Inspect the individual feature ablations, not a sum of speedups.')
    return None


def _finite(n):
    return n if type(n) in (int, float) and math.isfinite(n) else None


def _inverse(speed, memory, verdict):
    # A reference arm (stock CE or PyTorch GDN) is sometimes listed against
    # an optimized control. Reorient the *same pair*, not a second comparison.
    speed = 1 / (1 + speed) - 1 if speed is not None and speed > -1 else None
    memory = 1 - 1 / (1 - memory) if memory is not None and memory < 1 else None
    return speed, memory, {'FASTER': 'SLOWER', 'SLOWER': 'FASTER',
                           'CONFIRMED': 'HARMFUL', 'HARMFUL': 'CONFIRMED',
                           'SCREEN_SLOWER': 'SCREEN_REVERSED'}.get(verdict, verdict)


def _peak(row, count):
    if not row:
        return None
    key = 'screen_peak_bytes' if count == 2 and row.get('quick_verify') else 'measured_peak_bytes'
    values = row.get(key) or ()
    return max(values) if values and all(_finite(n) is not None and n > 0 for n in values) else None


def _same_pair(on, off):
    """No cross-card/lane comparison even when a malformed report contains one."""
    if not on or not off:
        return False
    for key in ('lane', 'cuda_indices', 'precision', 'stage_ends', 'effective_tokens', 'supervised_tokens', 'world'):
        if key in on and key in off and on[key] != off[key]:
            return False
    # If lane ownership is recorded on either row it must be recorded on both.
    # Older focused reports without lane IDs use the measured CUDA placement.
    if on.get('lane') != off.get('lane') or on.get('cuda_indices') != off.get('cuda_indices'):
        return False
    return bool(on.get('status') == off.get('status') == 'passed')


def _category(goal, speed, saved, saved_bytes, verdict):
    uncertain = verdict.startswith('SCREEN_') or verdict in ('NOISY', 'INCONCLUSIVE')
    if uncertain:
        why = ('Two-update screen only; no confirmed speed conclusion.' if verdict.startswith('SCREEN_')
               else 'Speed measurements disagree or are noisy; do not infer an implementation defect.')
        return 'uncertain', why
    if verdict not in ('FASTER', 'SLOWER', 'SIMILAR', 'CONFIRMED', 'HARMFUL') or speed is None:
        return 'unverified', 'No valid matched timing verdict.'
    faster = speed >= SPEED_LIMIT and verdict in ('FASTER', 'CONFIRMED')
    slower = speed <= -SPEED_LIMIT and verdict in ('SLOWER', 'HARMFUL')
    memory_gain = saved is not None and (saved >= VRAM_LIMIT or (saved_bytes or 0) >= VRAM_BYTES)
    memory_harm = saved is not None and saved <= -VRAM_LIMIT
    # A memory-focused feature with a small useful saving and modest throughput
    # cost is a limited, ordinary tradeoff, not an observed regression defect.
    modest_memory = saved is not None and .03 <= saved < VRAM_LIMIT
    if goal.target in ('VRAM', 'speed and VRAM') and saved is None:
        if goal.target == 'VRAM' or not faster:
            return 'unverified', 'Device peak memory was not measured; memory benefit is unknown.'
    if goal.target == 'VRAM':
        if memory_gain or modest_memory and speed < -.03:
            if speed < -.03:
                return ('tradeoff', ('Limited VRAM saving with a throughput cost.' if saved < VRAM_LIMIT
                                     else 'VRAM saving with a throughput cost.'))
            return 'meets_goal', 'Measured device-memory saving.'
        if memory_harm and not faster or slower and not memory_gain:
            return 'review', ('Slower and uses more VRAM.' if slower and memory_harm else
                              'Consumes more VRAM without a compensating speed gain.' if memory_harm
                              else 'Slower without a material VRAM saving.')
        if faster:
            return 'tradeoff', 'Speed improves, but the intended VRAM saving was not demonstrated.'
        return 'no_material_benefit', 'No material VRAM saving on this workload.'
    if goal.target == 'speed':
        if faster:
            return ('tradeoff', 'Faster at higher device-memory cost.') if memory_harm else (
                'meets_goal', 'Measured speed gain.')
        if slower and not memory_gain:
            return 'review', 'Measured slowdown without a compensating VRAM saving.'
        if memory_gain:
            return 'tradeoff', 'VRAM saving measured, but the intended speed gain was not demonstrated.'
        return 'no_material_benefit', ('No material speed gain despite additional VRAM.' if memory_harm
                                      else 'No material speed gain on this workload.')
    # Joint speed/memory targets can be useful on either axis; preserve the
    # tradeoff if the other axis is materially worse.
    if faster or memory_gain:
        if slower or memory_harm:
            return 'tradeoff', 'One target improves at the expense of the other.'
        achieved = 'Both targets' if faster and memory_gain else 'Speed' if faster else 'VRAM'
        return 'meets_goal', achieved + ' improvement measured; no material opposing regression.'
    if slower or memory_harm:
        return 'review', ('Slower and uses more VRAM.' if slower and memory_harm else
                          'Measured slowdown without material VRAM saving.' if slower else
                          'Uses more VRAM without a material speed gain.')
    return 'no_material_benefit', 'Neither speed nor peak VRAM improved materially on this workload.'


def _entry(name, report, row, ref, evidence, *, observed_name=None, requested_control=None, reason=None, drift=False, inverse=False):
    goal = _goal(name, report, row)
    if goal is None:
        return None
    raw = evidence or {}
    verdict = raw.get('verdict', '-')
    speed, memory = _finite(raw.get('speed_delta')), _finite(raw.get('peak_saving'))
    count = raw.get('matched_updates')
    if count is None and row and ref and row.get('step_seconds') and ref.get('step_seconds'):
        count = min(len(row['step_seconds']), len(ref['step_seconds']))
    on, off = (ref, row) if inverse else (row, ref)
    peak_on, peak_off = _peak(on, count), _peak(off, count)
    saved_bytes = None if peak_on is None or peak_off is None else peak_off - peak_on
    observed = dict(trial=observed_name or (row or {}).get('name'),
                    control=(ref or {}).get('name') or requested_control,
                    speed_delta=speed, peak_saving=memory, verdict=verdict, parity=raw.get('parity'))
    if inverse:
        speed, memory, verdict = _inverse(speed, memory, verdict)
    label = {'standard': 'chunked CE', 'torch-gdn': 'native GDN'}.get(name, name) if inverse else name
    correct = ('drift only' if drift and raw else 'PASSED' if raw.get('parity') is True else
               'MISMATCH' if raw.get('parity') is False or (row or {}).get('status') == 'mismatch' else
               'not verified')
    item = dict(name=label, goal=goal.target, expected_tradeoff=goal.tradeoff, correctness=correct,
                trial=(on or {}).get('name') or (requested_control if inverse else observed['trial']),
                control=(off or {}).get('name') or (observed['trial'] if inverse else requested_control),
                requested_control=requested_control, lane=(row or ref or {}).get('lane'),
                cuda_indices=(row or ref or {}).get('cuda_indices', []),
                observed=observed, oriented=bool(inverse), speed_delta=speed, peak_saving=memory,
                memory_saved_bytes=saved_bytes, verdict=verdict, matched_updates=count)
    if correct == 'MISMATCH':
        category, why = 'correctness_failure', reason or 'Numerical parity failed; speed is not evidence of usefulness.'
        item.update(speed_delta=None, peak_saving=None, memory_saved_bytes=None)
    elif correct == 'not verified' or not _same_pair(on, off):
        category, why = 'unverified', reason or 'No complete comparison on the same device, layout and workload.'
        if correct == 'PASSED':
            item['correctness'] = 'reported parity; unmatched control'
        # Keep raw observations for audit, but not as an attributable benefit.
        item.update(speed_delta=None, peak_saving=None, memory_saved_bytes=None)
    else:
        category, why = _category(goal, speed, memory, saved_bytes, verdict)
        if drift:
            why += ' FP8 cost/drift only; same-precision parity and training quality were not established.'
        compile_info = (on or {}).get('compile') or {}
        if goal is COMPILE and compile_info.get('coverage_verified') and compile_info.get('stable'):
            why += ' Intended regions ran with no new timed graphs.'
            if (on or {}).get('break_even_updates', 'missing') is None:
                why += ' No warmup payback measured.'
    level = ('not verified' if category == 'unverified' else 'gate failure' if category == 'correctness_failure'
             else 'preliminary screen' if verdict.startswith('SCREEN_') else
             'inconclusive timing' if verdict in ('INCONCLUSIVE', 'NOISY') else
             'reverse-pair confirmed' if verdict in ('CONFIRMED', 'HARMFUL') else
             'single matched timing')
    item.update(category=category, reason=why, evidence_level=level)
    if category == 'correctness_failure':
        item['next_check'] = 'Investigate numerical/path mismatch before assessing throughput.'
    elif category == 'unverified':
        item['next_check'] = ('Use representative lengths with distinct groups if grouping matters.'
                              if 'identical groups' in why or 'no padding' in why else
                              'Resolve the recorded compatibility/measurement constraint before assessing benefit.')
    elif category == 'uncertain':
        item['next_check'] = ('If this effect matters, repeat the same pair in isolation with explicit --repeats; '
                              'do not treat a screen or noisy timing as confirmed.')
    elif category in ('review', 'no_material_benefit'):
        item['next_check'] = goal.inspect
    return item


def _control(rows, checks, name):
    # A grouped arm may explicitly reuse a measured control when memberships
    # are identical. Resolve only that declared alias, never any other skip.
    seen = set()
    while name and name not in seen:
        seen.add(name)
        row = rows.get(name)
        if not row or row.get('reason') != 'identical groups, reusing the control':
            return row
        target = checks.get(name, {}).get('control')
        source = rows.get(target)
        if not source or row.get('lane') != source.get('lane'):
            return row
        if 'cuda_indices' in row and row['cuda_indices'] != source.get('cuda_indices'):
            return row
        name = target
    return None


def diagnose(report):
    """Build one machine-readable item for each requested optimization."""
    rows = {r['name']: r for r in report.get('runs', ()) if 'name' in r}
    items = []

    def add(value):
        if value is not None:
            items.append(value)

    if report.get('effects'):
        for effect in report['effects']:
            add(_entry(effect['feature'], report, rows.get(effect.get('enabled')),
                       rows.get(effect.get('control')), effect, reason=effect.get('reason')))
    elif report.get('focus') == 'float8':
        add(_entry('float8', report, rows.get('float8'), rows.get('bf16'),
                   report.get('cost_comparison'), reason=report.get('inconclusive'), drift=True))
    elif report.get('focus') not in ('lastkv', 'gdn'):
        checks = report.get('checks')
        if checks is None:
            checks = [dict(name=name, control=row.get('control')) for name, row in rows.items()
                      if not name.startswith('repeat-') and (row.get('control') or row.get('status') != 'passed')]
        by_name = {check['name']: check for check in checks}
        for check in checks:
            name = _name(check['name'])
            row = rows.get(check['name'])
            control = check.get('control') or (row or {}).get('control')
            if name == 'standard' and _name(control) != 'chunked':
                continue  # stock CE is a reference, not an unverified optimization
            ref = _control(rows, by_name, control)
            raw = (row or {}).get('comparison') or (row or {}).get('cost_comparison')
            inverse = name == 'standard' and _name(control) == 'chunked' or name == 'torch-gdn'
            reason = ((row or {}).get('reason') or (row or {}).get('error') or check.get('reason'))
            add(_entry(name, report, row, ref, raw, observed_name=check['name'], requested_control=control, reason=reason,
                       drift=bool((row or {}).get('cost_comparison')), inverse=inverse))
    counts = Counter(i['category'] for i in items)
    return dict(scope='each optimization against its own matched control; no cross-device attribution',
                thresholds=dict(speed_fraction=SPEED_LIMIT, memory_fraction=VRAM_LIMIT,
                                memory_bytes=VRAM_BYTES),
                counts=dict(counts), items=items)


def attach(report):
    """Attach exactly once, so terminal, notebook and JSON share the same conclusions."""
    if 'benefit_diagnostics' not in report:
        report['benefit_diagnostics'] = diagnose(report)
    return report['benefit_diagnostics']


def print_summary(report):
    result = attach(report)
    if not result['items']:
        return
    print('\nOptimization benefit diagnosis | PASSED (numerics) does not mean faster or less VRAM')
    counts = result['counts']
    print('  Summary | ' + ' | '.join(f"{counts.get(key, 0)} {label}" for key, label in (
        ('review', 'review'), ('no_material_benefit', 'no material benefit'),
        ('uncertain', 'uncertain'), ('unverified', 'not verified'),
        ('tradeoff', 'tradeoff'), ('meets_goal', 'meets target'), ('correctness_failure', 'gate failure'))))
    print('Guidance thresholds: ≥5% speed with timing agreement; ≥5% or 256 MiB device peak saved.')
    for key, heading in (
            ('correctness_failure', 'CORRECTNESS/PATH FAILURES — fix before judging performance'),
            ('review', 'PRIORITY REVIEW — measured regression'),
            ('no_material_benefit', 'NO MATERIAL BENEFIT on this workload'),
            ('uncertain', 'UNCERTAIN — preliminary/noisy timing'),
            ('unverified', 'NOT VERIFIED — no matched evidence'),
            ('tradeoff', 'TRADEOFF — useful only if the cost fits'),
            ('meets_goal', 'MEETS EXPECTED TARGET (speed gains provisional unless CONFIRMED)')):
        entries = [i for i in result['items'] if i['category'] == key]
        if not entries:
            continue
        print(f'  {heading} ({len(entries)})')
        for item in entries:
            speed, saved = item['speed_delta'], item['peak_saving']
            metrics = f" | speed {speed:+.1%}" if speed is not None else ''
            if saved is not None:
                metrics += f" | VRAM {'saved' if saved >= 0 else 'extra'} {abs(saved):.1%}"
            if item.get('memory_saved_bytes') is not None:
                metrics += f" ({abs(item['memory_saved_bytes']) / (1 << 30):.2f} GiB)"
            scope = f" vs {item['control']}" if item['control'] else ''
            if item.get('oriented') and item.get('trial'):
                scope = f" ({item['trial']} vs {item['control']})"

            level = f" | {item['verdict']}" if item['verdict'] != '-' else ''
            lane = f" [{item['lane']}]" if item.get('lane') else ''
            print(f"    {item['name']} [{item['goal']}]{lane}{scope}{metrics}{level}: {item['reason']}")
            if key in ('review', 'correctness_failure') or (
                    key == 'no_material_benefit' and item['name'].startswith('compile')):
                print('      Inspect: ' + item['next_check'])
    print('  SCREEN is preliminary; a regression is evidence to investigate, not proof of a software bug.')
