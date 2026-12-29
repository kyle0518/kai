"""Shortlist distinct placements, recheck in reverse order and tune them fairly."""
from time import perf_counter

from .. import plan_search
from .batch_search import placement, strategy
from .compile_trials import Finalist
from .full_update import FullUpdate
from .timing import compare_speed


def _shortlist(profiles, rows, args=None):
    passing = sorted((i for i, row in enumerate(rows) if row['status'] == 'passed' and not row.get('screening_only')),
                     key=lambda i: -rows[i]['tokens_per_second'])
    if not passing:
        return []
    first = next(i for i in passing if rows[i].get('selected'))
    # Give another strategy a chance to overtake. On a single placement
    # compare distinct batch / CE choices, never a redundant backend tie.
    alternatives = [i for i in passing if profiles[i] != profiles[first]
                    and (rows[i]['tokens_per_second'] >= .6 * rows[first]['tokens_per_second']
                         or rows[first].get('cache') == 'hit')]
    different = [i for i in alternatives if strategy(profiles[i]) != strategy(profiles[first])]
    if not different:
        different = [i for i in alternatives if placement(profiles[i]) != placement(profiles[first])]
    selected = [first, *(different or alternatives)[:1]]
    from .quick_search import enabled
    if args is not None and enabled(args):
        return selected
    # A slower eager layout can be the only one supporting an optimization.
    # Let a compatible measured representative challenge rather than silently
    # excluding FP8 just because two sharded layouts won the eager screen.
    specialized = [lambda p: bool(getattr(p, 'float8_recipes', ()))]
    if args is not None:
        if getattr(args, 'ddp_batched_grad_copy', None) is None:
            specialized.append(lambda p: p.mode in ('ddp','cp'))
        specialized.append(lambda p: getattr(p, 'fsdp_cpu_offload', False))
        if getattr(args, 'fsdp_policy', None) is None or getattr(args, 'fsdp_prefetch_depth', None) is None:
            specialized.append(lambda p: p.mode == 'fsdp2')
    for supports in specialized:
        if not any(supports(profiles[i]) for i in selected):
            extra = next((i for i in passing if supports(profiles[i])), None)
            if extra is not None:
                selected.append(extra)
    return selected


def _diagnosis(pair):
    if len(pair) < 2:
        return 'single_finalist'
    a, b = pair
    if not a.control or not b.control:
        return 'incomplete'
    if any(a.control[k] != b.control[k] for k in ('effective_tokens', 'supervised_tokens')):
        return 'unequal_work'
    if any(p.row.get('cache') == 'hit' for p in pair):
        return 'fresh_after_cache'
    if a.control['tokens_per_second'] < b.control['tokens_per_second']:
        return 'order_reversed'
    return compare_speed(b.control, a.control)['verdict'].lower()


def _tune(pair, clock, progress):
    # Interleave inexpensive changes on both finalists before allowing a
    # compiler to consume the remaining budget. Each iterator sees its own
    # latest best settings when it advances to a new dimension.
    active = [(p, p.variants()) for p in pair if p.control]
    pending = [(p, it, next(it, None)) for p, it in active]
    while pending:
        pending = [(p, it, s) for p, it, s in pending if s is not None]
        if not pending:
            break
        eager = any(s['compile_mode'] == 'off' for _, _, s in pending)
        again = []
        for j, (p, it, settings) in enumerate(pending):
            if eager and settings['compile_mode'] != 'off':
                again.append((p, it, settings))
                continue
            # Reserve a fair turn for the next compiler. A slow cold start
            # cannot claim both finalists' entire remaining allowance.
            deadline = (perf_counter() + clock.remaining / (len(pending) - j)
                        if clock.limited and not eager else clock.deadline)
            p.attempt(settings, clock, progress, deadline)
            again.append((p, it, next(it, None)))
        pending = again



def _tune_quick(active, clock, progress):
    """Tune the measured leader, plus one informative close-rival variant."""
    if not active:
        return
    leader = active[0]
    for i,p in enumerate(active):
        proposals = p.quick_changes()
        close = (i == 0 or (i == 1 and p.row['tokens_per_second'] >= .9*leader.row['tokens_per_second']
                               and strategy(p.layout) != strategy(leader.layout)))
        axes = ('saved activations','FSDP communication','gradient copies','FP8')
        tested = []
        start = clock.launched
        for axis,change in proposals:
            unique_fp8 = (i == 1 and axis == 'FP8' and not leader.float8
                          and p.row['tokens_per_second'] >= .65*leader.row['tokens_per_second'])
            if (not close and not unique_fp8) or (i and axis not in axes) or clock.launched-start >= (3 if i==0 else 1):
                continue
            before = clock.launched
            p.attempt(dict(p.best_settings(),**change),clock,progress,clock.deadline)
            if clock.launched>before:
                tested.append(axis)
        # An explicit --compile auto asks to compare compiler scopes. The
        # default quick plan does not spend minutes compiling unsolicited
        # optional graphs; thorough mode retains that measurement.
        if i==0 and p.explicit_compile_auto:
            for scope in p.scopes:
                before=clock.launched
                p.attempt(dict(p.best_settings(),compile_mode=scope),clock,progress,clock.deadline)
                if clock.launched>before:
                    tested.append('compile '+scope)
        deferred = [axis for axis,_ in proposals if axis not in tested]
        deferred += ['compile '+scope for scope in p.scopes if 'compile '+scope not in tested]
        if p.async_checkpoint:
            deferred.append('periodic checkpoint staging')
        p.report['quick_runtime'] = dict(tested=tested,deferred=deferred,
                                         reason='quick search: optional unmeasured execution variants held for thorough search')


def run(args, profiles, comparison, recipes, clock, progress, reuse_snapshot, prepared=None, *, recover=None, allow_full=True):
    from .quick_search import enabled
    quick = enabled(args)
    rows = comparison['runs']
    indices = _shortlist(profiles, rows, args)
    pair = [Finalist(args, i, profiles[i], rows[i], recipes[id(profiles[i])], reuse_snapshot=reuse_snapshot)
            for i in indices]
    if len(pair) == 1 and not pair[0].has_variants and pair[0].row.get('cache') != 'hit':
        comparison['recheck'] = 'single_finalist'
        if recover:
            recover()
        return plan_search.select_trial(profiles, rows)
    primary = pair[:2]
    order = sorted(primary, key=lambda p: -p.index)
    comparison['recheck_order'] = [p.index for p in order]
    comparison['finalists'] = [p.report for p in pair]
    full = FullUpdate.plan(args, primary, comparison, prepared, clock) if allow_full else None
    if not full or not full.run(order, comparison, clock, progress):
        full = None
        for p in order:
            if p.row['status'] == 'passed':
                p.repeat(clock, progress, clock.deadline)
    for extra in pair[2:]:
        if full:
            full.challenge(extra, clock, progress)
        else:
            extra.repeat(clock, progress, clock.deadline)
    comparison['recheck'] = _diagnosis(primary)
    # A noisy initial leader can fall behind a third result. Give that
    # challenger one fresh run before spending time on optional variants.
    for p in pair:
        p.commit()
    best = max((plan_search.score(p.row) for p in pair if p.row['status'] == 'passed'), default=0.)
    third = max((i for i, r in enumerate(rows)
                 if i not in indices and r['status'] == 'passed' and (full or not r.get('screening_only'))
                    and plan_search.score(r) > best),
                key=lambda i: plan_search.score(rows[i]), default=None)
    if third is not None:
        challenger = Finalist(args, third, profiles[third], rows[third], recipes[id(profiles[third])],
                              reuse_snapshot=reuse_snapshot)
        comparison['finalists'].append(challenger.report)
        if full:
            full.challenge(challenger, clock, progress)
        else:
            challenger.repeat(clock, progress, clock.deadline)
        challenger.commit()
        pair.append(challenger)
    if recover and recover():
        comparison['recheck'] = 'fallback_after_recheck'
        return plan_search.select_trial(profiles, rows)
    active = sorted((p for p in pair if p.control), key=lambda p: -plan_search.score(p.row))
    if quick:
        _tune_quick(active, clock, progress)
    else:
        _tune(active, clock, progress)
    for p in active:
        if p.best:
            profiles[p.index] = p.commit()
    winner, decision = plan_search.select_trial(profiles, rows)
    chosen = next((p for p in pair if p.row.get('selected')), None)
    if chosen:
        comparison['compilation'] = chosen.report
    if recover and recover():
        comparison['recovery_after_tuning'] = True
        return winner, decision
    if chosen and not quick:
        if chosen.control and winner:
            from .checkpoint_trials import compare
            if checkpoint := compare(args, chosen, winner, clock, progress):
                comparison['checkpoint_trial'] = checkpoint
    if winner and not (chosen and chosen.control):
        comparison['winner_unrechecked'] = True
    return winner, decision
