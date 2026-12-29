"""Final reports for interactive experiments; never clear redirected or raw output."""
from contextlib import redirect_stdout
import io
import os
import sys

from . import progress_style


def _items(mapping, fields):
    if not isinstance(mapping, dict):
        return
    for key, label in fields:
        if key in mapping and mapping[key] is not None:
            value = mapping[key]
            if isinstance(value, (list, tuple)):
                value = ', '.join(map(str, value))
            print(f'  {label}: {value}')


def _number(value, spec='.3g'):
    return format(value, spec) if isinstance(value, (float, int)) else '-'


def _peak(values):
    return ', '.join(f'{value / 2**30:.2f}' for value in values) if values else '-'


def _table(columns, rows):
    matrix = [list(columns), *[[str(value) for value in row] for row in rows]]
    widths = [max(map(len, column)) for column in zip(*matrix, strict=True)]
    for row in matrix:
        print('  '.join(value.ljust(width) for value, width in zip(row, widths, strict=True)).rstrip())


def _time_limits(options):
    if not isinstance(options, dict):
        return
    if 'budget_seconds' in options:
        total = options['budget_seconds']
        print('  Total time limit: ' + ('none' if total is None else f'{total}s'))
    if 'idle_timeout_seconds' in options:
        print(f"  No-progress timeout: {options['idle_timeout_seconds']}s")


def _doctor(report):
    elapsed = _number(report.get('duration_seconds'), '.1f')
    print(f"Status: {report['status'].upper()} | elapsed {elapsed}s")
    _time_limits(report.get('options', {}))
    env = report.get('environment', {})
    if env:
        print('\nEnvironment')
        _items(env.get('python', {}), [('version', 'Python'), ('executable', 'Interpreter')])
        if isinstance(env.get('torch'), dict):
            _items(env['torch'], [('version', 'PyTorch'), ('cuda', 'CUDA build'), ('cudnn', 'cuDNN')])
        else:
            _items(env, [('torch', 'PyTorch'), ('cuda', 'CUDA build'), ('devices', 'Devices')])
        for gpu in env.get('gpus', ()):
            name = 'CPU' if gpu.get('index') is None else f"cuda:{gpu['index']}"
            print(f"  {name}: {gpu['name']} ({gpu.get('dtype', '-')})")
            _items(gpu, [('basic_backward', 'Backward'), ('sdpa_backward', 'SDPA backward'),
                         ('capability', 'Compute capability'), ('packed', 'Packed kernels')])
            if 'free_bytes' in gpu and 'total_bytes' in gpu:
                print(f"    VRAM: {_peak([gpu['free_bytes']])}/{_peak([gpu['total_bytes']])} GiB free")
            for dispatch in gpu.get('gdn', ()):
                if isinstance(dispatch, dict):
                    reason = dispatch.get('reason')
                    print(f"    GDN: {dispatch['backend']}" + (f' ({reason})' if reason else ''))
            if ce := gpu.get('ce'):
                from kai_model.ce import format_probe
                print('    CE: ' + format_probe(ce))
        packages = env.get('packages', {})
        if packages:
            print(f'  Pinned package versions checked: {len(packages)}')
        if env.get('training_imports'):
            print('  Training imports verified')
            if not env['training_imports'].get('muon', True):
                print('  Optional Muon unavailable in this PyTorch build.')
    checks = report.get('checks', ())
    print('\nChecks')
    rows = []
    for check in checks:
        message = check.get('reason') or check.get('detail') or check.get('error')
        if isinstance(message, dict):
            message = message.get('message')
        notes = []
        if message:
            notes.append(str(message).splitlines()[0])
        if 'loss' in check:
            notes.append(f"loss {_number(check['loss'])}, gradient norm {_number(check.get('gradient_norm'))}")
        if 'feature_gradient_norms' in check:
            notes.append(f"{len(check['feature_gradient_norms'])} KAI gradient groups")
        if resume := check.get('resume'):
            notes.append(f"checkpoint/resume {resume['status']}")
        if 'peak_memory_bytes' in check:
            notes.append(f"peak {_peak([check['peak_memory_bytes']])} GiB")
        rows.append([check['name'], check['status'].upper(), '; '.join(notes) or '-'])
    _table(('Check', 'Result', 'Evidence'), rows)
    counts = {status: sum(c['status'] == status for c in checks)
              for status in ('passed', 'failed', 'skipped')}
    print('  ' + ' | '.join(f'{count} {status}' for status, count in counts.items()))
    if report['status'] == 'partial':
        print('Skipped checks were not verified on this host.')
    if report.get('options', {}).get('gpu_smoke') == 'off':
        print('Environment checks only; tiny training acceptance was not requested.')


def _comparison(label, value):
    print(f"  {label}: {value.get('verdict', '-')}"
          f" | speed {_number(value.get('speed_delta'), '+.1%')}"
          f" | peak saved {_number(value.get('peak_saving'), '+.1%')}"
          f" | loss Δ {_number(value.get('loss_abs'))}"
          f" | gradient rel-L2 {_number(value.get('gradient_rel_l2'))}")
    if value.get('reason'):
        print('    ' + str(value['reason']))
    if 'norm_relative_error' in value:
        print(f"    full gradient norm relative error {_number(value['norm_relative_error'])}")
    if depth := value.get('mtp_depth_parity'):
        print('    MTP depth parity checked: ' + (', '.join(map(str, depth.get('checked', ()))) or 'none') +
              ' | unmeasured: ' + (', '.join(map(str, depth.get('unmeasured', ()))) or 'none'))
    from .verification.diagnostics import matched_rates
    if rates := matched_rates(value):
        print('    Paired speed: ' + rates)
    elif 'matched_updates' in value:
        print(f"    Matched timed updates: {value['matched_updates']}")
    if 'break_even_updates' in value:
        count = value['break_even_updates']
        print('    Compile break-even: ' + (f'{count} timed updates' if count is not None else 'not established by a material speed gain'))


def _verify(report):
    coverage = report.get('coverage')
    partial = ((coverage is not None and not coverage.get('complete'))
               or (report.get('effects') and report.get('matched', 0) < len(report['effects'])))
    outcome = ('INCOMPLETE' if not report.get('ok') else
               'PARTIAL' if partial else
               str(coverage['status']).replace('_', ' ').upper() if coverage and 'status' in coverage
               else 'COMPLETED')
    print(f"Status: {outcome} | elapsed {_number(report.get('elapsed_seconds'), '.1f')}s")
    from .verification.benefits import print_summary
    print_summary(report)
    from .verification.selection import describe
    describe(report)
    print('\nConfiguration')
    _items(report, [('model', 'Model'), ('revision', 'Revision'), ('stage', 'Stage'), ('focus', 'Focus'),
                    ('precision', 'Precision'), ('optimizer', 'Optimizer'), ('devices', 'Devices'),
                    ('cuda_indices', 'GPU indices'), ('parallelism', 'Layout'),
                    ('mp_cuts', 'Initial fit layer cuts' if report.get('lanes') else 'Layer cuts'),
                    ('max_length', 'Initial fit max length' if report.get('lanes') else 'Max length'),
                    ('examples', 'Initial fit examples/update' if report.get('lanes') else 'Examples/update'), ('warmup', 'Warmup updates'),
                    ('samples', 'Timed updates'),
                    ('shapes', 'Workload'), ('gdn_kernels', 'GDN kernels'), ('mtp_depths', 'MTP depths')])
    _time_limits(report)
    if report.get('quick_verify'):
        print('  Quick sweep: 2–3 paired timed updates, common full controls; SCREEN is preliminary.')
        if ratios := report.get('quick_shape_ratios'):
            print('  Synthetic row-length ratios: ' + ', '.join(ratios))
    if lanes := report.get('lanes'):
        print('\nGPU lanes | matched controls remain local to each lane')
        _table(('Lane', 'GPU indices', 'Layout', 'Precision', 'Max length', 'Groups'),
               [[lane['id'], ','.join(map(str, lane['cuda_indices'])), lane['parallelism'],
                 lane['precision'], str(lane['max_length']), ', '.join(lane['groups'])] for lane in lanes])
        from .verification.diagnostics import workload_label, print_timing
        for lane in lanes:
            if 'supervised_tokens' in lane:
                print(f"  {lane['id']} | " + workload_label(lane))
        print(f"At most {report.get('max_concurrent_lanes', 1)} independent lanes ran at once; multi-GPU phases were exclusive.")
        print_timing(report)
        print('For stable speed estimates, repeat important comparisons in isolation.')
    if architecture := report.get('architecture'):
        from .planning.display import architecture_label
        print('  Architecture: ' + architecture_label(dict(architecture, ple=report.get('ple_groups'),
                                                          mtp=report.get('mtp'),
                                                          lastkv=architecture.get('lastkv_chunk_size'))))
    print('\nMeasurements')
    rows = []
    for run in report.get('runs', ()):
        rows.append([run['name'], *([run.get('lane', '-')] if lanes else []), run['status'].upper(), run.get('control') or '-',
                     _number(run.get('tokens_per_second'), ',.1f'),
                     _number(run.get('effective_tokens_per_second'), ',.1f'),
                     _peak(run.get('measured_peak_bytes')), _number(run.get('first_loss')),
                     _number(run.get('first_grad_norm')), _number(run.get('probe_seconds'), '.2f')])
    _table(('Trial', *(['Lane'] if lanes else []), 'Status', 'Control', 'Own supervised tok/s', 'Own valid tok/s', 'Peak GiB',
            'First loss', 'Grad norm', 'Probe s'), rows)
    if report.get('quick_verify'):
        print('Own rates use each row’s timed samples; matched speed comparisons use the same update prefix.')
    for run in report.get('runs', ()):
        if reason := run.get('error') or run.get('reason'):
            print(f"  {run['name']}: {str(reason).splitlines()[0]}")
        if isinstance(stats := run.get('h2d_prefetch'), dict):
            from .benchmarking.h2d import describe
            print('  ' + run['name'] + ' | ' + describe(stats))
        if stats := run.get('activation_offload'):
            mib = 2**20
            print(f"  {run['name']} | checkpoint {run.get('activation_checkpointing', '-')} | "
                  f"pinned peak {stats['peak_bytes']/mib:.1f}/{stats['limit_bytes']/mib:.0f} MiB | "
                  f"moved {stats['moved_bytes']/mib:.1f} MiB ({stats['moved_tensors']} saves) | "
                  f"restored {stats['restored_bytes']/mib:.1f} MiB | "
                  f"budget fallback {stats['budget_fallback_bytes']/mib:.1f} MiB | "
                  f"host allocation fallback {stats['allocation_fallback_bytes']/mib:.1f} MiB")
            if 'restore_copies' in stats:
                print(f"    {run.get('activation_offload_scope', 'All observed saves')} | "
                      f"restore copies {stats['restore_copies']} | avoided {stats['reused_restores']} "
                      f"({stats['avoided_restore_bytes']/mib:.1f} MiB) | "
                      f"restore cache peak {stats['restore_cache_peak_bytes']/mib:.1f}/"
                      f"{stats['restore_cache_limit_bytes']/mib:.1f} MiB | "
                      f"retired event-held pinned peak {stats.get('retired_event_held_peak_bytes', stats['pending_peak_bytes'])/mib:.1f} MiB")
                if 'cache_reuses' in stats:
                    print(f"    Cache hits {stats['cache_reuses']} (cross-node {stats['cross_node_reuses']}) | "
                          f"weak hits {stats['weak_reuses']} | live-storage hits {stats['resident_reuses']} "
                          f"({stats['resident_avoided_restore_bytes']/mib:.1f} MiB) | "
                          f"resident-alias D2H skipped {stats['resident_alias_skipped_bytes']/mib:.1f} MiB")
                    if stats.get('activation_lookahead_limit_bytes'):
                        print(f"    Experimental lookahead | plans {stats['activation_lookahead_learned_plans']} | "
                              f"copies {stats['prefetch_copies']} ({stats['prefetched_bytes']/mib:.1f} MiB) | "
                              f"hits {stats['prefetch_hits']} ({stats['prefetch_hit_bytes']/mib:.1f} MiB) | "
                              f"wasted {stats['prefetch_wasted_bytes']/mib:.1f} MiB")
                        if not stats['activation_lookahead_learned_plans']:
                            print('      No stable warmup trace; timed lookahead remained disabled.')
                print(f"    Excluded saved bytes (cumulative, not unique storage): "
                      f"parameter {stats['excluded_parameter_bytes']/mib:.1f}, "
                      f"shared {stats['excluded_shared_bytes']/mib:.1f}, "
                      f"other {stats['excluded_other_bytes']/mib:.1f} MiB "
                      f"(leaf {stats['excluded_leaf_bytes']/mib:.1f}, "
                      f"version guard {stats['excluded_version_bytes']/mib:.1f}) | "
                      f"event-held budget fallback {stats.get('retired_budget_fallback_bytes', stats['inflight_fallback_bytes'])/mib:.1f} MiB")
                if timed := run.get('activation_offload_timed'):
                    print(f"    Timed updates only | D2H {timed['moved_bytes']/mib:.1f} | "
                          f"H2D {timed['restored_bytes']/mib:.1f} | "
                          f"avoided H2D {timed['avoided_restore_bytes']/mib:.1f} | "
                          f"budget fallback {timed['budget_fallback_bytes']/mib:.1f} MiB")
                for d in run.get('activation_offload_by_device', ()):
                    print(f"    Rank {d['rank']} {d['device']} | pinned peak {d['peak_bytes']/mib:.1f} MiB | "
                          f"D2H {d['moved_bytes']/mib:.1f} | H2D {d['restored_bytes']/mib:.1f} | "
                          f"avoided H2D {d['avoided_restore_bytes']/mib:.1f} | "
                          f"budget/host allocation fallback {d['budget_fallback_bytes']/mib:.1f}/"
                          f"{d['allocation_fallback_bytes']/mib:.1f} MiB | "
                          f"excluded param/shared/other {d['excluded_parameter_bytes']/mib:.1f}/"
                          f"{d['excluded_shared_bytes']/mib:.1f}/{d['excluded_other_bytes']/mib:.1f} MiB"
                          + (f" | cache/live/weak hits {d['cache_reuses']}/{d['resident_reuses']}/{d['weak_reuses']}"
                             if 'cache_reuses' in d else ''))
        if stats := run.get('cost_comparison'):
            _comparison(run['name'] + ' (FP8 drift, not parity)', stats)
        if info := run.get('compile'):
            from .compilation import describe
            print(f"  {run['name']} compile | warmup {run.get('warmup_seconds', 0):.2f}s | {describe(info)}")
            if workload := run.get('compile_workload'):
                print(f"    {workload['length_mode']} row lengths {workload.get('row_lengths', [])}; physical batches {workload['batch_shapes']}; "
                      "same workload repeated per update")
            if info.get('graph_break_reasons'):
                print('    Graph breaks: ' + '; '.join(info['graph_break_reasons']))
            if info.get('eager_boundary'):
                print('    Eager: ' + '; '.join(info['eager_boundary']))
            if info.get('excluded_targets'):
                print('    Unsupported/custom targets left eager: ' + str(info['excluded_targets']))
        if witness := run.get('packed_execution_witness'):
            from .verification.diagnostics import packed_witness_label
            print(f"  {run['name']} | " + packed_witness_label(witness))
        if run.get('screen_stop'):
            print(f"  {run['name']}: {run['screen_stop']} | {len(run['step_seconds'])} matched updates only")
        if 'break_even_updates' in run:
            count = run['break_even_updates']
            print(f"  {run['name']} compile break-even: " +
                  (f'{count} timed updates' if count is not None else 'not established by a material speed gain'))
    if report.get('effects'):
        print('\nCombined ablations | control = feature disabled')
        for effect in report['effects']:
            _comparison(effect['feature'], effect)
        print(f"Coverage: {report.get('matched', 0)}/{len(report['effects'])} matched.")
        print('Individual effects do not add up to the overall comparison.')
    elif compared := [(r['name'], r['comparison']) for r in report.get('runs', ())
                      if r.get('control') and r.get('comparison') and not r['name'].startswith('repeat-')]:
        print('\nMatched comparisons')
        for name, check in compared:
            _comparison(name, check)
    if comparison := report.get('cost_comparison'):
        print('\nCost comparison')
        _comparison(report.get('focus', 'Architecture'), comparison)
    if 'eval_kv_saving' in report:
        print(f"  Full Attention KV saved: {report['eval_kv_saving']:+.1%} (excludes GDN and training state)")
    if coverage := report.get('coverage'):
        print('\nCoverage')
        _items(coverage, [('scope', 'Scope'), ('matched', 'Parity matched'), ('screened', 'Preliminary speed screens'),
                          ('full_timing_matches', 'Full timing matches'), ('timed_updates_avoided', 'Timed updates avoided'),
                          ('drift_measured', 'Drift measured'),
                          ('unavailable', 'Unavailable'), ('deferred', 'Deferred'),
                          ('pending', 'Pending'), ('filtered', 'Filtered out (not tested)'),
                          ('requested', 'Requested trials'), ('requested_measured', 'Requested measured'),
                          ('requested_unverified', 'Requested unverified'), ('complete', 'Complete'),
                          ('all_requested_tested', 'All requested tested')])
        if coverage.get('pending_groups'):
            if report.get('trial_selection') and coverage.get('requested_unverified'):
                print('  Pending trials: retry with --trials ' + ' '.join(coverage['requested_unverified']))
            else:
                print('  Pending groups: retry with --checks ' + ' '.join(coverage['pending_groups']))
        for check in report.get('checks', ()):
            if check.get('status') in ('unavailable', 'deferred'):
                print(f"  {check['name']} ({check['status']}): {check.get('reason', '-')}")
        retries = list(dict.fromkeys(check['retry'] for check in report.get('checks', ()) if check.get('retry')))
        if retries:
            print('Separate comparisons (same model flags and options):')
            for retry in retries:
                print('  ' + retry)
    if report.get('quality_warning'):
        print(report['quality_warning'])
    elif report.get('focus') == 'lastkv':
        print('Cost only; compare trained checkpoints on held-out long text for quality.')
    elif report.get('focus') != 'gdn':
        print('FASTER is provisional; CONFIRMED requires reverse-order agreement.')
        print('FALLBACK did not test a native kernel; skipped tests do not establish parity.')
    if report.get('gdn_kernels') == 'off' and report.get('cuda_indices'):
        print('PyTorch GDN only; the native CUDA GDN kernels were not measured.')


def render(command, flags, result):
    """Delegate to existing Plan and benchmark renderers; collect portable final text."""
    if not isinstance(result, dict):
        return None
    output = io.StringIO()
    with redirect_stdout(output):
        title = {'doctor': 'Doctor', 'verify': 'Verification', 'plan': 'Training plan',
                 'bench-train': 'Training benchmark'}[command]
        print(f'KAI | {title} report')
        print('=' * (13 + len(title)))
        if command == 'doctor':
            _doctor(result)
        elif command == 'verify':
            _verify(result)
        elif command == 'plan':
            from .planning.display import print_report
            print_report(result, details='--details' in flags,
                         default_data=not any(f.split('=', 1)[0] == '--data' for f in flags))
        elif 'runs' in result:
            print('Status: ' + ('PARTIAL' if any(row['status'] != 'ok' for row in result['runs']) else 'COMPLETED'))
            print('\nConfiguration')
            _items(result, [('model', 'Model'), ('revision', 'Revision'), ('stage', 'Stage'),
                            ('optimizer', 'Optimizer'), ('parallelism', 'Layout'), ('mixed_precision', 'Precision'),
                            ('batch_size', 'Batch size'), ('accumulation', 'Accumulation'),
                            ('warmup', 'Warmup updates'), ('repeats', 'Timed updates')])
            from evaluation.bench_ce import print_results
            print_results(result['runs'])
            for row in result['runs']:
                if row['status'] != 'ok':
                    print(f"  {row['max_length']} tokens {row['case']}: {row.get('reason', '-')}")
        else:
            print('Status: COMPLETED')
            print('\nConfiguration')
            _items(result, [('model', 'Model'), ('revision', 'Revision'), ('stage', 'Stage'),
                            ('optimizer', 'Optimizer'), ('max_length', 'Max length'),
                            ('batch_size', 'Batch size'), ('accumulation', 'Accumulation'),
                            ('warmup_steps', 'Warmup updates'), ('measured_steps', 'Timed updates')])
            print('\nMeasured full optimizer updates')
            rows = []
            for name in ('baseline', 'candidate'):
                row = result[name]
                rows.append([name, _number(row.get('median_ms'), '.2f'),
                             _number(row.get('supervised_tokens_per_second'), ',.1f'),
                             _number(row.get('effective_tokens_per_second'), ',.1f'),
                             _peak(list(row.get('peak_allocated_bytes_by_device', {}).values()))])
            _table(('Arm', 'Median ms', 'Supervised tok/s', 'Valid tok/s', 'Peak GiB'), rows)
            print('\nConfiguration differences and comparison')
            from evaluation.training_speed import print_results
            print_results(result)
        # The CLI still owns any requested JSON file; do not change its schema.
        if command != 'plan':
            for i, flag in enumerate(flags):
                name, _, value = flag.partition('=')
                if name == '--json' or (command == 'doctor' and name == '--output'):
                    path = value or (flags[i + 1] if i + 1 < len(flags) else '')
                    if path:
                        print(f'\nJSON report: {path}')
                    break
    return output.getvalue()


def interactive_terminal():
    """A real POSIX terminal with both output streams on the same visible screen."""
    if (os.name != 'posix' or os.environ.get('TERM', '') in ('', 'dumb')
            or progress_style.notebook_shell() or progress_style.notebook_events()):
        return False
    try:
        out, err = sys.stdout.fileno(), sys.stderr.fileno()
        return os.isatty(out) and os.isatty(err) and os.ttyname(out) == os.ttyname(err)
    except (AttributeError, OSError, ValueError):
        return False


def finish_terminal(text):
    # Clear the visible viewport, not the user's scrollback (ESC[3J).
    sys.stdout.flush()
    sys.stderr.flush()
    sys.stdout.write('\x1b[2J\x1b[H')
    print(text, end='' if text.endswith('\n') else '\n', flush=True)


def run_reported(command, flags, run):
    """Retain the command contract; present the final report only in interactive output."""
    result = run(flags)
    if any(f in ('-h', '--help') for f in flags) or (command == 'plan' and any(f in ('--j', '--js', '--jso', '--json') for f in flags)):
        return result
    if not isinstance(result, dict):
        return result
    # A plan with no recommendation is diagnostic, not a successful experiment.
    # Keep its worker output, even if the planner itself exited zero.
    if command == 'plan' and not result.get('recommendation'):
        return result
    relay = (progress_style.notebook_events() and os.environ.get('KAI_NOTEBOOK_SUMMARY') == 'enabled')
    view = None if progress_style.notebook_events() else progress_style.notebook_view(sys.stdout)
    kernel = callable(getattr(view, 'clear_output', None))
    terminal = not relay and not kernel and interactive_terminal()
    if not (relay or kernel or terminal):
        return result
    try:
        text = render(command, flags, result)
        if text and len(text) <= progress_style.SUMMARY_LIMIT:
            if relay:
                progress_style.event(sys.stdout, progress_style.SUMMARY_CHANNEL, text)
            elif kernel:
                view.finish_report(text)
            else:
                finish_terminal(text)
    except Exception:
        # A presentation failure must not turn completed work into a failure
        # or erase the original evidence.
        print('Final report unavailable; original output retained.', file=sys.stderr, flush=True)
    return result
