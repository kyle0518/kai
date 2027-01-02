"""Run matched training trials and compare eligible layouts and backends."""
from collections import deque
from copy import copy
import os
from time import perf_counter

from .. import plan_eta, plan_search
from . import batch_search, capacity, workload as trial_workload
from .batching import batching_lengths
from .budget import TrialBudget, STARTUP_IDLE_SECONDS
from .hardware import selected_visibility
from .recipes import worker_payload
from .shortlist import Shortlist
from .timing import enough_memory
from .layouts import option_name
from .trial_progress import TrialDisplay, worker_view


def compare_layouts(args, selected, candidates, budget, count, *, progress=None):
    """Time eligible CE and layout combinations with real optimizer updates."""
    shared = (getattr(args, 'goal', None) == 'throughput' and not getattr(args, 'no_benchmark', False)
              and hasattr(args, 'data'))
    if selected is not None and (selected.batches or shared):
        from ..benchmarking.weights import snapshot
        with snapshot() as path:
            return _compare(args, selected, candidates, budget, count, progress, path)
    return _compare(args, selected, candidates, budget, count, progress, None)


def _compare(args, selected, candidates, budget, count, progress, snapshot_path):
    from ..activations import offload_enabled
    eta = plan_eta.has_training_file(args) if hasattr(args, 'data') else False
    goal = 'throughput' if getattr(args, 'parallelism', None) == 'ddp' else args.goal
    rescue_optimizer = getattr(args, '_optimizer_memory_rescue', False)
    if (getattr(args, 'no_benchmark', False) or selected is None
            or (not rescue_optimizer and goal != 'throughput' and selected.mode == 'single' and not eta
                and not offload_enabled(selected.activation_checkpointing))):
        return selected, None
    estimates = list(plan_search.representatives(candidates, selected, goal))
    profiles = [layout for layout in estimates if layout.spare >= 0 or layout.probe_only]
    if not profiles or (not rescue_optimizer and len(profiles) < 2 and selected.mode not in ('ddp', 'cp', 'cp-fsdp2') and not eta and
                        not offload_enabled(selected.activation_checkpointing) and
                        (args.goal != 'throughput' or not selected.linear_ce)):
        return selected, None
    order = {'ddp': 0, 'single': 1, 'split': 2, 'fsdp2': 3, 'cp': 4, 'cp-fsdp2': 5}
    if eta:
        order.update(fsdp2=2, split=3)
    reuse_snapshot = False
    profiles.sort(key=lambda x: (order[x.mode], x.mp_pipeline))
    from .. import plan_benchmark

    if progress is not None:
        action = ('Comparing eligible layouts' if len(profiles) > 1
                  else f'Verifying {option_name(selected.mode, selected.mp_pipeline)}')
        progress.stage(4, 'Layout trials', f'{action} with synthetic training')
    prepared = None
    shape_error = None
    if eta:
        try:
            prepared = batching_lengths(args, getattr(args, '_trial_revision', None))
        except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            shape_error = str(error)
    workloads = {}
    reports = []
    startup_timeout = getattr(args, 'benchmark_startup_timeout', STARTUP_IDLE_SECONDS)
    trial_units = plan_search.trial_units(args, profiles, plan_benchmark.MICROBATCHES)
    matched = batch_search.matched_rows(args, profiles, prepared, trial_units, plan_benchmark.MICROBATCHES)
    synthetic = prepared is None
    shortlist = Shortlist(profiles, budget, matched, args) if goal == 'throughput' else None
    if shortlist:
        profiles = shortlist.shortlisted
    from .quick_search import QuickSearch, enabled as quick_enabled, initial_sample
    sample = batch_search.TrialSample(args, matched, trial_units)
    quick = None
    if shortlist and quick_enabled(args):
        # Use one shared matched workload from the start. Do not pay for a
        # pilot worker and immediately discard its timing/reinitialize it.
        sample.rows, sample.pending = initial_sample(args,sample.full,trial_units,profiles), False
        quick = QuickSearch(shortlist, sample.rows,args,full_sample=sample.full)

    def quick_next(profiles,reports):
        choice = quick.next(profiles,reports)
        if sample.rows is not quick.sample:
            sample.rows = quick.sample
            workloads.clear()
        return choice
    calibration = gdn_fallback = None
    first_pass = first_comparison = None
    if quick:
        # Only one initially admitted worker; the next layout depends on
        # actual pass/failure evidence, never an entire pre-filled queue.
        shortlist.hierarchy_pending.update(id(p) for p in profiles)
        shortlist.deferred.update((id(p), 'held for quick representative or evidence-based rescue') for p in profiles)
        choice = quick_next([], [])
        first, later = ([choice[0]] if choice else []), []
    elif shortlist:
        first, later = batch_search.screen(sorted(profiles, key=lambda p: p.probe_only))
        shortlist.round('initial', first)
        shortlist.hierarchy_pending.update(id(p) for p in later)
        shortlist.deferred.update((id(p), 'held for capacity or measured refinement') for p in later)
    else:
        first, later = batch_search.interleave(profiles, batch_search.placement), []
    pending, profiles = deque(first), []
    round_index = 0
    if progress and quick:
        progress.update(f'Quick search | {len(shortlist.all)} fitting candidates; one representative at a time')
    elif progress and shortlist:
        progress.update(f'Estimated {len(estimates)} configurations, {len(shortlist.all)} fit, '
                        f'{len(first)} initial controls across {len(set(map(batch_search.strategy, first)))} strategies; '
                        f'{len(later)} held for capacity/refinement')
    # A supported kernel is not necessarily faster. Challenge automatic
    # native choices on the same layout, with the same CE and workload.
    challenged_recompute = False
    overrides = {}
    recipes = {}
    clock = TrialBudget(getattr(args, 'budget_seconds', None))
    clock.deadline = min(clock.deadline, getattr(args, '_trial_deadline', clock.deadline))
    clock.display = TrialDisplay(clock, progress, reports)
    reserved = None
    def screen(*, recovery=False, full=None):
        nonlocal later, reserved, challenged_recompute, reuse_snapshot, calibration, gdn_fallback, round_index
        nonlocal first_pass, first_comparison
        full_rows = None
        if full is not None:
            full_examples = full['examples']
            full_rows = (batch_search.sample(prepared, full_examples, getattr(args, 'seed', 42)) if prepared
                         else trial_workload.synthetic_lengths(args, full_examples))
        while pending:
            deadline = clock.screen_deadline() if goal == 'throughput' and not recovery else clock.deadline
            if shortlist and not quick and not recovery and reports and not getattr(args, 'parallelism', None):
                from .full_update import prioritize_unproven

                prioritize_unproven(pending, profiles, reports)
            if shortlist and not quick and not recovery and not overrides and len(reports) >= 2:
                from .full_update import prioritize_retries, reserve_for_finalists
                if (getattr(args, 'stage', None) == 'cpt' and not getattr(args, 'parallelism', None)
                        and any(r['status'] == 'passed' for r in reports)):
                    prioritize_retries(pending, profiles, reports)
                reserve = reserve_for_finalists(args, profiles, reports, pending, prepared, clock) if clock.limited else None
                if reserve and clock.deadline - reserve < deadline:
                    deadline = clock.deadline - reserve
                    if not clock.can_start(deadline):
                        reserved = reserve
            if (reports or rescue_optimizer) and not clock.can_start(deadline):
                clock.skipped += len(pending)
                break
            layout = pending.popleft()
            if shortlist:
                shortlist.attempted.add(id(layout))
            microbatches = (trial_units // layout.replicas if trial_units else
                            getattr(args, 'gradient_accumulation', None) or plan_benchmark.MICROBATCHES)
            options = layout.batches.options(args) if layout.batches else args
            train_accumulation = plan_search.accumulation(options, layout)
            full_match = (full is not None and getattr(options, 'token_budget', None) is None
                          and options.batch_size * train_accumulation * layout.replicas == full['examples'])
            if full_match:
                microbatches = train_accumulation
            key = layout.replicas, train_accumulation, microbatches, layout.batches, full_match
            if key not in workloads:
                workloads[key] = trial_workload.workload(
                    options, world=layout.replicas, accumulation=train_accumulation,
                    microbatches=microbatches, prepared=full_rows if full_match else sample.rows or prepared,
                    matched=bool(matched) or full_match)
                if synthetic:
                    workloads[key]['kind'] = 'fixed-synthetic'
            spec = workloads[key]
            if matched or full_match:
                microbatches = max(map(len, spec['ranks']))
                if options.token_budget and args.token_budget is None:
                    # Automatic token batching should target the original update
                    # size even if several examples now share one microbatch.
                    train_accumulation = max(1, round(train_accumulation / spec['sequences_per_batch']))
            grouping = (options.packing if getattr(options, 'token_budget', None) else f'fixed/{options.batch_size}')
            default_timeout = plan_benchmark.TIMEOUT * max(1., microbatches / plan_benchmark.MICROBATCHES)
            measurement_timeout = getattr(args, 'benchmark_timeout', None) or default_timeout
            policy = layout.linear_ce or budget.get('linear_ce')
            indices = tuple(g.index for g in layout.cards)
            visible = selected_visibility(indices, count, os.environ.get('CUDA_VISIBLE_DEVICES'))
            name = option_name(layout.mode, layout.mp_pipeline)
            if layout.mode == 'split':
                name += f' x{len(indices)}'
            if layout.fsdp_cpu_offload:
                name += ' CPU offload'
            if layout.probe_only:
                name += ' | live memory rescue'
            if policy and args.goal == 'throughput':
                name += f' {plan_search.label(policy)}'
            if layout.required_attention:
                name += ' ' + layout.required_attention
            if layout.required_varlen_attention:
                name += ' packed-' + layout.required_varlen_attention
            if matched:
                name += ' ' + grouping
            override = overrides.get(id(layout), {})
            if override:
                name += ' segmented ' + '+'.join(k.removeprefix('varlen_') for k in override)
            phase = ('fallback/recheck' if recovery or shortlist and id(layout) in shortlist.used else
                     ('initial', 'capacity', 'capacity', 'refinement')[round_index])
            phase_kind = ('rescue' if phase == 'fallback/recheck' else phase)
            if quick and not recovery:
                phase_kind = quick.planned.get(id(layout), 'additional challenger')
                phase = f'quick {phase_kind}'
            elif shortlist and not recovery and phase != 'fallback/recheck':
                enrolled = shortlist.rounds.get(phase, set())
                phase = (f'{phase} {len(enrolled & shortlist.attempted)}/{len(enrolled)}'
                         if id(layout) in enrolled else 'additional matched challenger')
                if id(layout) not in enrolled:
                    phase_kind = 'additional challenger'
            payload = worker_payload(options, layout, budget, spec, microbatches=microbatches,
                                     startup_timeout=startup_timeout, measurement_timeout=measurement_timeout,
                                     snapshot_path=snapshot_path, reuse_snapshot=reuse_snapshot)
            payload.update(override, end_by=clock.worker_deadline(deadline))
            if full_match:
                payload['samples'] = full['samples']
                payload['startup_peak'] = True
                payload.pop('benchmark_cache', None)
            if gdn_fallback and not payload['require_gdn_kernels'] and payload['varlen_gdn'] != 'native':
                payload['gdn_kernels'] = 'off'
            if payload['gdn_kernels'] != 'off':
                payload['plan_gdn_progress'] = True
                if probe_limit := getattr(args, 'gdn_probe_seconds', None):
                    payload['probe_seconds'] = probe_limit
            recipes[id(layout)] = visible, payload
            start = perf_counter()
            view = worker_view(clock, progress, name, phase, queued=lambda: len(pending), started=start, payload=payload)
            if view is None:
                timing = plan_benchmark.worker_command(layout, visible, payload=payload)
            else:
                view.show('Starting synthetic worker')
                timing = plan_benchmark.worker_command(layout, visible, payload=payload, show_progress=view.show)
            if (timing['status'] == 'passed' and layout.probe_only and offload_enabled(layout.activation_checkpointing)
                    and (not timing.get('activation_offload_exercised') or not timing.get('offloaded_bytes')
                         or not timing.get('activation_offload_timed', {}).get('moved_bytes'))):
                timing.update(status='failed', error='Activation offload was not exercised during the live memory probe.')
            if (timing['status'] == 'passed' and (layout.probe_only or 'measured_peak_bytes' in timing)
                    and not enough_memory(layout, timing)):
                timing.update(status='insufficient_vram', error='Measured peak leaves too little VRAM headroom.')
            clock.record(start, timing, phase=phase_kind)
            def show_result():
                if view is None:
                    return
                status = timing['status']
                summary = (f'{timing["tokens_per_second"]:,.0f} supervised tokens/s'
                           if status == 'passed' else {
                               'oom': 'CUDA memory exhausted', 'host_oom': 'System RAM exhausted',
                               'timeout': 'Timed out', 'nonfinite': 'Non-finite values',
                               'terminated': 'Worker terminated', 'skipped': 'Worker could not start',
                           }.get(status, 'Trial failed'))
                view.finish(f'Worker returned: {summary}.', status='OK' if status == 'passed' else 'WARN')
            if (timing.get('timeout_phase') == 'gdn_probe'
                    and payload['gdn_kernels'] == 'auto' and not payload['require_gdn_kernels']
                    and payload['varlen_gdn'] != 'native'
                    and not timing.get('budget_exhausted') and not gdn_fallback
                    and not clock.success_times and clock.remaining > 0):
                show_result()
                gdn_fallback = timing
                pending.appendleft(layout)
                if progress:
                    progress.update('GDN probe timed out. Retrying with PyTorch GDN for all measurements.')
                continue
            if timing.get('snapshot_status') == 'saved':
                reuse_snapshot = True
            if not recovery and sample.expand(timing, clock.remaining, len(first)):
                # The pilot used fewer rows. Re-run its recipe on the common
                # workload before allowing it to compete.
                show_result()
                calibration = dict(examples=spec['examples'], worker_seconds=timing['worker_seconds'],
                                   tokens_per_second=timing['tokens_per_second'])
                workloads.clear()
                pending.appendleft(layout)
                continue
            if layout.probe_only and timing['status'] == 'passed':
                witness = capacity.workload(options, layout, prepared, train_accumulation)
                if witness is None:
                    timing.update(status='insufficient_vram', error='No single legal workload covers the token-batching capacity envelope; retaining the conservative VRAM estimate.')
                    timing['capacity_witness'] = dict(status='unverified', reason=timing['error'])
                elif capacity.covers(spec, witness, payload):
                    timing['capacity_witness'] = dict(status='passed', scope='representative update covers full capacity envelope',
                                                       examples=witness['examples'], microbatches=witness['microbatches'])
                elif not clock.can_start(clock.deadline, estimate=clock.typical):
                    timing.update(status='insufficient_vram', error='Trial budget reached before the full capacity witness.')
                    clock.skipped += 1
                    timing['capacity_witness'] = dict(status='unverified', reason=timing['error'])
                else:
                    show_result()
                    view = None  # The next worker has its own, newer dashboard entry.
                    # Throughput ranking stays matched. Only the safety gate sees
                    # this intentionally worst-case full optimizer update.
                    witness_microbatches = max(map(len, witness['ranks']))
                    capacity_payload = dict(payload, workload=witness, microbatches=witness_microbatches,
                                            startup_peak=True, samples=1, end_by=clock.worker_deadline(),
                                            measurement_timeout=(getattr(args, 'benchmark_timeout', None)
                                                or plan_benchmark.TIMEOUT * max(1., witness_microbatches / plan_benchmark.MICROBATCHES)))
                    capacity_payload.pop('benchmark_cache', None)
                    if reuse_snapshot and capacity_payload.get('snapshot_path'):
                        capacity_payload['reuse_snapshot'] = True
                    if capacity_payload.get('mtp_depth'):
                        capacity_payload['mtp_min_depth'] = capacity_payload['mtp_depth']
                    # Do not witness a different automatically selected backend.
                    for kind, info in (timing.get('varlen') or {}).items():
                        capacity_payload['varlen_' + kind] = info['backend']
                    cstart = perf_counter()
                    cview = worker_view(clock, progress, name, 'capacity witness', queued=lambda: len(pending),
                                        started=cstart, payload=capacity_payload)
                    if cview is not None:
                        cview.show('Checking full training capacity envelope')
                    measured = plan_benchmark.worker_command(layout, visible, payload=capacity_payload,
                        **({'show_progress': cview.show} if cview is not None else {}))
                    if measured['status'] == 'passed' and (not enough_memory(layout, measured)
                            or measured.get('gdn_dispatch') != timing.get('gdn_dispatch')
                            or {k: v.get('backend') for k, v in (measured.get('varlen') or {}).items()} !=
                               {k: v.get('backend') for k, v in (timing.get('varlen') or {}).items()}
                            or offload_enabled(layout.activation_checkpointing) and not (
                                measured.get('activation_offload_exercised') and measured.get('offloaded_bytes')
                                and measured.get('activation_offload_timed', {}).get('moved_bytes'))):
                        measured.update(status='insufficient_vram', error='Full capacity witness lacks VRAM headroom or matching execution evidence.')
                    clock.record(cstart, measured, phase='capacity witness')
                    if cview is not None:
                        cview.finish('Capacity witness: ' + measured['status'], status='OK' if measured['status'] == 'passed' else 'WARN')
                    timing['capacity_witness'] = dict(measured, scope='full conservative optimizer update',
                                                     examples=witness['examples'], microbatches=witness['microbatches'])
                    if measured['status'] != 'passed':
                        timing.update(status=measured['status'], error=measured.get('error', 'Full capacity witness did not pass.'))
                    else:
                        capacity.merge_memory(timing, measured)
                        if not enough_memory(layout, timing):
                            timing.update(status='insufficient_vram', error='Combined timing and capacity peaks exceed verified headroom.')
                if timing['status'] == 'passed':
                    estimated = layout
                    layout = layout.confirm_memory_probe(timing)
                    recipes[id(layout)] = recipes[id(estimated)]
                    timing['memory_probe_measured'] = True
                    timing['original_required_bytes'] = list(layout.original_required_bytes)
            if quick:
                quick.observe_failure(layout, timing, override=override)
            profiles.append(layout)
            if not override and goal == 'throughput' and spec['packing'] == 'bfd':
                native = [key for key in ('varlen_attention', 'varlen_gdn')
                          if payload[key] in (None, 'auto') and (
                              (timing.get('varlen') or {}).get(key[7:], {}).get('backend') == 'native')]
                # Only test alternatives to paths the worker actually selected.
                alternatives = [[key] for key in native]
                if len(native) > 1:
                    alternatives.append(native)
                if timing['status'] in ('oom', 'failed', 'timeout', 'insufficient_vram') and not native:
                    fallback = [k for k in ('varlen_attention', 'varlen_gdn') if payload[k] in (None, 'auto')]
                    if fallback:
                        alternatives.append(fallback)
                if quick and timing['status'] != 'passed' and alternatives:
                    # After a failed native path, one combined segmented
                    # rescue is more useful than launching every subset of
                    # the very same fallback path.
                    alternatives = [list(dict.fromkeys(k for group in alternatives for k in group))]
                for keys in alternatives:
                    if quick and not quick.kernel_challenger(layout,keys):
                        continue
                    challenger = copy(layout)
                    overrides[id(challenger)] = dict.fromkeys(keys, 'segmented')
                    pending.append(challenger)
            # Persist actual requested runtime controls even when no finalist recheck fits.
            for key in ('compile_mode', 'fused_ops', 'attention_backend', 'gdn_kernels', 'require_gdn_kernels',
                        'ddp_batched_grad_copy', 'prefetch_depth'):
                timing.setdefault(key, payload.get(key, 'off' if key == 'compile_mode' else 0 if key == 'prefetch_depth' else False))
            timing.setdefault('fsdp_cpu_offload', layout.fsdp_cpu_offload)
            if payload.get('float8') not in (None, 'off'):
                timing.setdefault('float8_recipe', payload['float8'])
            reports.append(dict(screening_round=phase_kind, mode=layout.mode, mixed_precision=layout.mixed_precision, tf32=layout.tf32,
                                gpus=list(indices), mp_pipeline=layout.mp_pipeline, linear_ce=policy,
                                mp_cuts=list(layout.cuts), activation_checkpointing=layout.activation_checkpointing,
                                h2d_prefetch=payload['h2d_prefetch'], fsdp_policy=payload.get('fsdp_policy'),
                                microbatches_per_step=microbatches, measurement_timeout=measurement_timeout,
                                trial_global_batch_size=spec['examples'], workload=spec['kind'],
                                trial_effective_tokens=spec['effective_tokens'],
                                trial_supervised_tokens=spec['supervised_tokens'],
                                gradient_accumulation=train_accumulation,
                                batching=grouping, batch_size=options.batch_size,
                                token_budget=getattr(options, 'token_budget', None),
                                sequences_per_batch=spec['sequences_per_batch'], padding_ratio=spec['padding_ratio'],
                                global_batch_size=(None if spec['token_budget'] else
                                                   options.batch_size * train_accumulation * layout.replicas),
                                required_bytes=[p.required for p in layout.peaks],
                                _capacity_payload=payload, _capacity_visible=visible, **timing))
            # A calibration pilot or an unmatched workload cannot count as
            # the first comparable result. These are observed launch/elapsed
            # milestones, not a promise that the provisional leader wins.
            if timing['status'] == 'passed' and not recovery:
                current = reports[-1]
                if first_pass is None:
                    first_pass = dict(worker=clock.launched, elapsed_seconds=perf_counter()-clock.started,
                                      mode=current['mode'], tokens_per_second=current['tokens_per_second'])
                if first_comparison is None:
                    fields = ('workload','trial_global_batch_size','trial_effective_tokens','trial_supervised_tokens')
                    matched_controls = [r for r in reports[:-1] if r['status'] == 'passed'
                                        and all(r[k] == current[k] for k in fields)]
                    if matched_controls:
                        leader = max([*matched_controls,current], key=lambda r:r['tokens_per_second'])
                        first_comparison = dict(worker=clock.launched, elapsed_seconds=perf_counter()-clock.started,
                                                mode=leader['mode'], tokens_per_second=leader['tokens_per_second'],
                                                examples=current['trial_global_batch_size'])
            if full is not None and not full_match:
                # Never let an unmatched short fallback outrank a measured full
                # training update just because its screening tokens/s looks fast.
                reports[-1]['screening_only'] = True
            show_result()
            if shortlist and not override:
                shortlist.observe(layout, timing)
                waiting = [p for p in pending if not shortlist.retry_redundant(p)]
                pending.clear()
                pending.extend(waiting)
                restored = []
                if rescue := shortlist.rescue(layout, timing['status']):
                    restored.append(rescue)
                restored.extend(shortlist.restore(layout, timing, phase='recovery' if recovery else 'screen'))
                restored.extend(shortlist.restore_slow_replica(profiles, reports))
                if quick:
                    quick.offer(restored)
                else:
                    pending.extendleft(reversed(restored))
            if quick and not pending and (not recovery or not any(r['status']=='passed' for r in reports)):
                choice = quick_next(profiles,reports)
                if choice:
                    pending.append(choice[0])
                    if progress:
                        progress.update('Quick search | '+choice[2])
            while shortlist and not quick and not recovery and not pending and round_index < 3:
                round_index += 1
                next_round = shortlist.narrow(later, profiles, reports, sample.rows, refine=round_index == 3, reopen=round_index == 2)
                pending.extend(next_round)
                admitted = {id(p) for p in next_round}
                later = [p for p in later if id(p) not in admitted and id(p) not in shortlist.attempted]
            if shortlist and not quick and not recovery and not pending and not challenged_recompute:
                pending.extend(shortlist.challenge_recompute(profiles, reports))
                challenged_recompute = True
            if shortlist and not quick and not pending and not any(r['status'] == 'passed' for r in reports):
                if fallback := shortlist.fallback(sample.rows):
                    pending.append(fallback)

    screen()
    if quick:
        quick.finish_expansion(reports)
        sample.rows = quick.sample
    winner, decision = plan_search.select_trial(profiles, reports, quick=bool(quick))
    selected_run = next((r for r in reports if r.get('selected')), None)
    measurement_timeout = max((r['measurement_timeout'] for r in reports), default=plan_benchmark.TIMEOUT)
    comparison = dict(runs=reports, warmup_steps=plan_benchmark.WARMUP, timed_steps=plan_benchmark.SAMPLES,
                      microbatches_per_step=max((r['microbatches_per_step'] for r in reports), default=0), startup_timeout=startup_timeout,
                      measurement_timeout=measurement_timeout, per_layout_timeout=None, progress_timeout=True,
                      gdn_probe_seconds=getattr(args, 'gdn_probe_seconds', None))
    if selected_run and args.goal == 'throughput' and selected_run.get('step_seconds'):
        from . import tournament

        while selected_run:
            original = list(profiles)
            recovered = []

            def recover():
                if not shortlist:
                    return False
                # Fresh/full recheck failure invalidates the evidence that
                # justified deferral. Also admit a sharded/storage backup
                # if a tried optional optimization exceeds the DDP memory.
                fresh_failures = {f['run_index'] for f in comparison.get('finalists', ())
                                  if f.get('reason') == 'fresh eager control unavailable'}
                for index, (p,row) in enumerate(zip(original,reports,strict=True)):
                    if row['status'] != 'passed':
                        recovered.extend(shortlist.restore(p, row, phase='fresh recheck'))
                        if index in fresh_failures:
                            if quick:
                                quick.observe_failure(p, row)
                            shortlist.observe(p, row)
                            recovered.extend(shortlist.hierarchy_rescue(p, row, sample.rows))
                    elif not row.get('screening_only'):
                        recovered.extend(shortlist.restore(p, row, phase='fresh recheck'))
                recovered.extend(shortlist.restore_slow_replica(original, reports))
                for finalist in comparison.get('finalists', ()):
                    if any(r.get('status') in ('oom', 'insufficient_vram') or
                           r.get('decision') == 'insufficient VRAM headroom'
                           for r in finalist.get('runs', ())) or any(
                               r.get('reason') == 'insufficient estimated VRAM' for r in finalist.get('skipped', ())):
                        from . import dominance
                        # An equivalent card assignment with the same or
                        # smaller capacity cannot unlock an estimated variant
                        # memory limit. Actual base failure still restores it.
                        recovered.extend(shortlist.restore(original[finalist['run_index']],
                                                           dict(status='variant memory limit'), phase='finalist',
                                                           rules={dominance.CE_SPLIT, dominance.REPLICA,
                                                                  dominance.CONTEXT, dominance.DDP_SERIAL,
                                                                  dominance.SERIAL}))
                if quick:
                    quick.offer(recovered)
                    recovered.clear()
                    # A failed optional variant does not invalidate a safe
                    # completed control. Do not reopen a whole tournament
                    # merely to try an unneeded automatic optimization.
                    if not any(r['status']=='passed' and not r.get('screening_only') for r in reports):
                        if choice := quick_next(profiles,reports):
                            recovered.append(choice[0])
                    return bool(recovered)
                return bool(recovered)

            winner, decision = tournament.run(args, profiles, comparison, recipes, clock, progress,
                                              reuse_snapshot, prepared, recover=recover)
            selected_run = next((r for r in reports if r.get('selected')), None)
            if not recovered:
                break
            if not clock.can_start(clock.deadline):
                clock.skipped += len(recovered)
                break
            # The previous screen may have stopped to reserve the tournament
            # budget. Recover only newly uncovered backups, not that entire
            # queue, using the same global deadline.
            pending.clear()
            later = []
            pending.extend(recovered)
            comparison.setdefault('recovery_rounds', []).append(dict(
                controls=comparison.get('finalists', []), reason='deferred layout restored by live evidence',
                candidates=len(recovered)))
            full = comparison.get('full_update', {})
            keep_previous = full.get('status') == 'measured' or comparison.get('recovery_after_tuning')
            if keep_previous:
                first_backup = len(reports)
                screen(recovery=True, full=full if full.get('status') == 'measured' else None)
                # Previous measured/tuned controls already have their own
                # evidence. Tune only newly admitted matched backups, never
                # compare a short screen with a full update or retest every
                # already completed variant just to recover one placement.
                backup_profiles, backup_rows = profiles[first_backup:], reports[first_backup:]
                backup_winner, _ = plan_search.select_trial(backup_profiles, backup_rows, quick=bool(quick))
                if backup_winner and next(r for r in backup_rows if r.get('selected')).get('step_seconds'):
                    reverse = dict(runs=backup_rows)
                    tournament.run(args, backup_profiles, reverse, recipes, clock, progress,
                                   reuse_snapshot, prepared, allow_full=False)
                    profiles[first_backup:] = backup_profiles
                    comparison['recovery_rounds'][-1]['tournament'] = {
                        k: v for k, v in reverse.items() if k != 'runs'}
                winner, decision = plan_search.select_trial(profiles, reports, quick=bool(quick))
                selected_run = next((r for r in reports if r.get('selected')), None)
                if selected_run is not None and any(selected_run is r for r in backup_rows):
                    backup_report = comparison['recovery_rounds'][-1].get('tournament', {}).get('compilation')
                    if backup_report is not None:
                        comparison['compilation'] = dict(backup_report, run_index=first_backup + backup_report['run_index'])
                    else:
                        comparison.pop('compilation', None)
                break
            screen(recovery=True)
            winner, decision = plan_search.select_trial(profiles, reports, quick=bool(quick))
            selected_run = next((r for r in reports if r.get('selected')), None)
            if not selected_run or not selected_run.get('step_seconds'):
                break
            for key in ('finalists', 'full_update', 'recheck_order', 'recheck', 'compilation',
                        'checkpoint_trial', 'winner_unrechecked'):
                comparison.pop(key, None)
    # A conventional estimate-fit recipe is not immune to a wrong peak
    # allowance. Check only the final winner, and at most one already timed
    # backup after a real full-shape failure. Do not pool capacity timing.
    for attempt in range(2):
        if winner is None or selected_run is None:
            break
        proof = capacity.final_witness(args, winner, selected_run, prepared, budget, clock, progress,
                                       snapshot_path=snapshot_path, reuse_snapshot=reuse_snapshot)
        selected_run['capacity_witness'] = comparison['capacity_witness'] = proof
        comparison['capacity_verified'] = proof['status'] == 'passed'
        if proof['status'] in ('passed', 'unverified'):
            break
        selected_run.update(status=proof['status'], error=proof.get('error', proof['status']))
        comparison.setdefault('capacity_failures', []).append(proof)
        if attempt:
            for row in reports:
                if row['status'] == 'passed':
                    row['screening_only'] = True
        winner, decision = plan_search.select_trial(profiles, reports, quick=bool(quick))
        selected_run = next((r for r in reports if r.get('selected')), None)
        # Any compilation/checkpoint summary for the failed winner is stale.
        comparison.pop('compilation', None)
        comparison.pop('checkpoint_trial', None)
        comparison.pop('full_update', None)
        comparison['recheck'] = 'capacity_witness_recovery'
        if selected_run is not None and not selected_run.get('quick_verified'):
            comparison['winner_unrechecked'] = True
    for row in reports:
        row.pop('_capacity_payload', None)
        row.pop('_capacity_visible', None)
    if selected_run:
        comparison['microbatches_per_step'] = selected_run['microbatches_per_step']
        measurement_timeout = max(r['measurement_timeout'] for r in reports)
        comparison.update(measurement_timeout=measurement_timeout)
    if shortlist:
        if reserved:
            comparison['reserved_full_update_seconds'] = reserved
        comparison['screening'] = [shortlist.explain(p) for p in estimates]
        comparison['search'] = dict(shortlist.report(), estimated=len(estimates),
                                    initial_trials=len(shortlist.rounds.get('initial', ())),
                                    measured=len(reports), completed=sum(r['status'] == 'passed' for r in reports),
                                    policy='quick' if quick else 'thorough', exhaustive=False)
        if quick:
            comparison['search']['quick'] = quick.report(winner is not None)
    if first_pass is not None:
        comparison['first_completed_trial'] = first_pass
    if first_comparison is not None:
        comparison['first_matched_comparison'] = first_comparison
    if calibration:
        comparison['calibration'] = calibration
    if gdn_fallback:
        comparison['gdn_fallback'] = gdn_fallback
    if matched:
        lengths, targets = sample.rows
        if len(lengths) < len(matched[0]):
            comparison['sample_limited'] = True
        comparison['sample'] = dict(examples=len(lengths), min_length=min(lengths), max_length=max(lengths),
                                    mean_length=sum(lengths) / len(lengths), supervised_tokens=sum(targets))
    if shape_error:
        comparison['workload_warning'] = 'Could not read prepared lengths, using fixed synthetic rows: ' + shape_error
    # A bounded tournament has not proven a global optimum.
    comparison['selection_scope'] = 'best_completed_measurement' if winner is not None else 'no_completed_measurement'
    return winner, dict(comparison, decision=decision, **clock.summary())
