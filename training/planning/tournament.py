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



def _tune_quick(leader, clock, progress):
    """One high-information experiment; expand only after a measured gain."""
    proposals = leader.quick_changes()
    accumulation = getattr(leader, 'quick_accumulation', False)
    if accumulation:
        # The recheck was enlarged specifically to measure communication
        # and transfer overlap; don't spend it on an unrelated first axis.
        proposals.sort(key=lambda item: item[0] not in ('FSDP communication', 'H2D overlap'))
    tested = []
    # After a real gain another independent mechanism can be worthwhile.
    # A tie, fail, or timeout supplies no reason for an automatic sweep.
    for axis,change in proposals:
        before = clock.launched
        previous = leader.best
        leader.attempt(dict(leader.best_settings(),**change),clock,progress,clock.deadline)
        if clock.launched == before:
            continue
        tested.append(axis)
        if leader.best is previous or len(tested)>=(1 if accumulation else 2):
            break
    if leader.explicit_compile_auto:
        for scope in leader.scopes:
            before=clock.launched
            leader.attempt(dict(leader.best_settings(),compile_mode=scope),clock,progress,clock.deadline)
            if clock.launched>before:
                tested.append('compile '+scope)
    deferred = [axis for axis,_ in proposals if axis not in tested]
    deferred += ['compile '+scope for scope in leader.scopes if 'compile '+scope not in tested]
    if leader.async_checkpoint:
        deferred.append('periodic checkpoint staging')
    leader.report['quick_runtime'] = dict(tested=tested,deferred=deferred,
        reason='quick search: stop automatic refinement without a new stable gain; remaining variants held for thorough search')


def _run_quick(args,profiles,comparison,recipes,clock,progress,reuse_snapshot,recover,prepared=None):
    """Recheck the actual recommendation, not every distant rival.

    All screening passes are real isolated timed updates. Only a live
    recheck of a provisional winner (or its replacement) is required;
    failures remove that evidence and reopen untouched rescue families.
    """
    from .quick_search import best, jitter
    from .quick_workload import accumulation_recheck, full_witness, needs_accumulation
    from .timing import enough_memory
    rows = comparison['runs']
    finalists = {}
    attempted = set()
    suspended = {}
    comparison['finalists'] = []
    comparison['recheck_order'] = []

    def finalist(i):
        if i not in finalists:
            p = Finalist(args,i,profiles[i],rows[i],recipes[id(profiles[i])],reuse_snapshot=reuse_snapshot)
            # Maintain matched sample counts for an eager comparison.
            p.payload['samples'] = len(rows[i]['step_seconds'])
            finalists[i] = p
            comparison['finalists'].append(p.report)
        return finalists[i]

    def select():
        return plan_search.select_trial(profiles,rows,quick=True)

    def isolate(i):
        # Longer specimens only validate the chosen recipe. Never rank
        # their throughput against a different, shorter workload.
        for j,row in enumerate(rows):
            if j != i and row['status']=='passed' and not row.get('screening_only'):
                suspended[j] = row.get('screening_only',False)
                row['screening_only'] = True

    def restore():
        for j,value in suspended.items():
            rows[j]['screening_only'] = value
        suspended.clear()

    def repeat(i, *, accumulated=False):
        p = finalist(i)
        attempted.add(i)
        comparison['recheck_order'].append(i)
        expanded = accumulated and accumulation_recheck(args,p,prepared,clock,progress)
        if not expanded and rows[i]['status']=='passed':
            p.repeat(clock,progress,clock.deadline)
        if p.control:
            profiles[i] = p.commit()
            if not enough_memory(profiles[i],rows[i]):
                rows[i].update(status='insufficient_vram',error='Combined live peak and availability observations fail the safety margin')
                p.control = None
                p.report['reason'] = 'fresh eager control unavailable'
            else:
                rows[i]['quick_verified'] = True
                p.report['quick_verified'] = True
                if expanded:
                    isolate(i)
        return p

    def verify_winner():
        while True:
            winner,decision = select()
            if winner is None:
                return None,decision,None
            i = next(i for i,r in enumerate(rows) if r.get('selected'))
            if i in attempted or not rows[i].get('step_seconds'):
                return winner,decision,finalists.get(i)
            p = repeat(i,accumulated=True)
            if not p.control and rows[i]['status']=='passed':
                # Explicit total budget has run out; retain the real
                # successful trial but label the result provisional.
                return winner,decision,p

    # Two noisy controls are not a reason to call a large rate difference
    # a tie. Remeasure the current winner and at most one credible noisy
    # rival on the original matched specimen before any workload change.
    initial, initial_decision = select()
    comparison['screening_decision'] = initial_decision
    if initial is not None:
        i = next(i for i,r in enumerate(rows) if r.get('selected'))
        contenders = [j for j,r in enumerate(rows) if j!=i and r['status']=='passed'
                      and not r.get('screening_only') and r.get('step_seconds')
                      and r['tokens_per_second'] >= .60*rows[i]['tokens_per_second']
                      and max(jitter(r) or 0.,jitter(rows[i]) or 0.) > .10]
        if contenders and rows[i].get('step_seconds'):
            j = max(contenders,key=lambda j:rows[j]['tokens_per_second'])
            comparison['noisy_recheck'] = [i,j]
            repeat(i)
            repeat(j)

    winner,decision,leader = verify_winner()
    if recover and recover():
        comparison['recheck'] = 'fallback_after_recheck'
        return select()
    comparison['recheck'] = ('selected_recipe_verified' if leader and leader.control else 'incomplete')
    if leader and leader.control:
        # A noisy race used the original matched recheck first. It may still
        # need a bounded accumulation specimen before runtime comparisons.
        if needs_accumulation(args,leader):
            prior = leader.control
            leader.control = None
            if accumulation_recheck(args,leader,prepared,clock,progress):
                profiles[leader.index] = leader.commit()
                isolate(leader.index)
            elif leader.row['status']=='passed':
                leader.control = prior
        if leader.control and leader.row['status']=='passed':
            _tune_quick(leader,clock,progress)
        if leader.best:
            profiles[leader.index] = leader.commit()
            rows[leader.index]['quick_verified'] = True
        # A radically different accelerator capability can justify a
        # separate experiment even when its eager layout is slower.
        rival = best((p,r) for i,(p,r) in enumerate(zip(profiles,rows,strict=True))
                     if i!=leader.index and r['status']=='passed' and not r.get('screening_only')
                     and p.float8_recipes and not leader.float8 and r.get('step_seconds')
                     and r['tokens_per_second']>=.65*leader.row['tokens_per_second'])
        if rival:
            layout,row = rival
            i = next(i for i,r in enumerate(rows) if r is row)
            challenger = finalist(i)
            if i not in attempted:
                challenger = repeat(i)
            if challenger.control:
                challenger.attempt(dict(challenger.best_settings(),float8_recipe=challenger.float8[0]),
                                   clock,progress,clock.deadline)
                if challenger.best:
                    profiles[i] = challenger.commit()
                    row['quick_verified'] = True
        winner,decision,leader = verify_winner()
    # One selected real-size update (one warmup, one timed) is enough for the
    # final capacity/rate witness. It replaces the rate estimate only for
    # this recipe, not the earlier matched race. At most one alternate
    # receives a separate full witness after a genuine failure.
    for attempt in range(2):
        if winner is None or leader is None or not leader.control:
            break
        result = full_witness(args,leader,winner,prepared,clock,progress)
        if result['status'] == 'already_measured':
            if leader.report.get('accumulation_witness') or comparison.get('failed_full_updates'):
                comparison['full_update'] = dict(result,status='measured')
            break
        comparison['full_update'] = result
        if result['status']=='measured':
            isolate(leader.index)
            winner,decision = select()
            break
        if result['status']!='failed':
            break
        restore()
        comparison.setdefault('failed_full_updates',[]).append(result)
        if attempt:
            # Two genuinely failed actual updates are not evidence that
            # another short result is safe. Keep them as diagnostic screens.
            for row in rows:
                if row['status']=='passed':
                    row['screening_only'] = True
            winner,decision = select()
            leader = None
            comparison['full_update_rescue_exhausted'] = True
            break
        winner,decision,leader = verify_winner()
    if leader:
        comparison['compilation'] = leader.report
    chosen = next((r for r in rows if r.get('selected')),None)
    comparison['recheck'] = ('selected_recipe_verified' if chosen and chosen.get('quick_verified') else 'incomplete')
    if winner and not next(r for r in rows if r.get('selected')).get('quick_verified'):
        comparison['winner_unrechecked'] = True
    if not comparison.get('full_update_rescue_exhausted') and recover and recover():
        comparison['recovery_after_tuning'] = True
    return winner,decision


def run(args, profiles, comparison, recipes, clock, progress, reuse_snapshot, prepared=None, *, recover=None, allow_full=True):
    from .quick_search import enabled
    quick = enabled(args)
    if quick:
        return _run_quick(args,profiles,comparison,recipes,clock,progress,reuse_snapshot,recover,prepared)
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
