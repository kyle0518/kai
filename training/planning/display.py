"""Render the structured Plan report for the terminal."""
from kai_model import loss_config
from .. import execution, plan_search, precision
from ..plan_memory import GIB
from . import choices as plan_choices
from .layouts import MODES, option_name


def gib(value):
    return f'{value / GIB:.2f} GiB'


def print_other_options(result):
    groups = {}
    statuses = {'insufficient_vram': 'VRAM', 'slower': 'slower', 'near_tie': 'within 5%'}
    for option in result.get('layout_options', ()):
        status = option['status']
        if status in ('selected', 'not_requested'):
            continue
        if status == 'trial_failed':
            why = {'oom': 'trial VRAM OOM', 'host_oom': 'trial RAM OOM', 'timeout': 'trial timed out',
                   'nonfinite': 'non-finite trial', 'terminated': 'worker killed',
                   'skipped': 'trial skipped'}.get(option.get('trial_status'), 'trial failed')
            if option.get('trial_status') == 'timeout':
                why = {'startup': 'setup/warm-up timed out', 'measurement': 'measurement timed out'}.get(
                    option.get('timeout_phase'), why)
        else:
            why = statuses.get(status, option['reason'])
        groups.setdefault(why, []).append(option_name(option['mode'], option['mp_pipeline']))
    if groups:
        print('Not chosen: ' + '; '.join(f"{', '.join(names)} ({why})" for why, names in groups.items()) + '.')


def print_details(result, planned, gpus):
    print('\nVRAM details:')
    if 'single_floor_bytes' in result:
        print(f'  Full-replica state and optimizer floor: {gib(result["single_floor_bytes"])}')
    if planned and not result['recommendation']:
        print(f'  Closest layout: {MODES[planned["mode"]]}')
    estimates = {}
    if planned:
        for i, peak, need in zip(planned['selected_gpus'], planned['estimated_peak_bytes'],
                                 planned['required_bytes'], strict=True):
            estimates[i] = (peak, need)
    for i, g in gpus.items():
        line = f'  cuda:{i} ({g["name"]}): {gib(g["free"])} of {gib(g["total"])} free'
        if 'bf16' in g and 'tf32' in g:
            line += f'; native BF16: {"yes" if g["bf16"] else "no"}, TF32: {"yes" if g["tf32"] else "no"}'
        if i in estimates:
            peak, need = estimates[i]
            line += f'; {gib(peak)} estimated peak, {gib(need)} required with margin'
        print(line)
    for note in result['notes']:
        print(f'  - {note}')
    for option in result.get('layout_options', ()):
        if option['status'] == 'insufficient_vram':
            print(f"  {option_name(option['mode'], option['mp_pipeline'])}: cuda:{option['gpu']} "
                  f"has {gib(option['free_bytes'])} free, needs {gib(option['required_bytes'])} with margin.")
    if candidates := result.get('ce_candidates'):
        print('  CE memory estimates with safety margin:')
        for item in candidates:
            name = option_name(item['mode'], item['mp_pipeline'])
            ce = plan_search.label(item['linear_ce'])
            if item.get('batching'):
                ce += ' ' + item['batching']
            needs = ', '.join(f'cuda:{i} {gib(need)}' for i, need in zip(item['gpus'], item['required_bytes']))
            live = item['status'] == 'live_memory_probe'
            status = 'fits' if item['status'] == 'eligible' else 'live probe, estimate non-fit' if live else 'skipped, insufficient VRAM'
            if item.get('screening') and (item['status'] == 'eligible' or live):
                status = item['screening'] + (' | live probe, estimate non-fit' if live else '')
                if item.get('reason'):
                    status += ' | ' + item['reason']
                if restored := (item.get('dominance') or {}).get('restored_because'):
                    status += ' | restored: ' + restored
            print(f'    {name} {ce} ({precision.LABELS[item["mixed_precision"]]}): {needs} ({status})')
    for trial in result.get('benchmark', {}).get('runs', []):
        policy = plan_search.label(trial.get('linear_ce'))
        label = option_name(trial['mode'], trial.get('mp_pipeline', False))
        if policy:
            label += f' {policy}'
        print(f"  {label}: CUDA devices {trial['gpus']}; "
              f"{precision.LABELS[trial['mixed_precision']]}; TF32 {'on' if trial['tf32'] else 'off'}.")
        if trial['status'] == 'passed':
            print(f"    Synthetic trial: {trial['tokens_per_second']:,.0f} supervised tokens/s.")
        else:
            if error := trial.get('error'):
                print(f'    {error}')
            if detail := trial.get('detail'):
                for line in detail.splitlines():
                    print(f'    {line}')


def print_training_time(report, *, details=False):
    if report['status'] != 'estimated':
        if details or report.get('data_supplied'):
            print(f"Estimated training time: unavailable. {report['reason']}")
        return
    from ..progress import duration

    cap = f", cap {report['max_steps']:,} updates" if report['max_steps'] is not None else ''
    print(f"Estimated training time ({report['epochs']} epochs{cap}, training updates only):")
    rows = report['layouts'] if details else plan_search.best_runs(report['layouts']).values()
    for row in rows:
        name = option_name(row['mode'], row['mp_pipeline'])
        if row.get('linear_ce') and details:
            name += ' ' + plan_search.label(row['linear_ce'])
        if details and row.get('batching'):
            name += ' ' + row['batching']
        if row.get('screening_only'):
            name += ' (screen only)'
        if 'estimated_training_seconds' not in row:
            print(f"  {name}: unavailable ({row['trial_status']})")
            continue
        seconds = row['estimated_training_seconds']
        time = '<1s' if seconds < 1 else duration(seconds)
        print(f"  {name}: ~{time} ({row['updates']:,} updates, {row['supervised_tokens']:,} supervised tokens "
              f"at {row['tokens_per_second']:,.0f} tok/s)")
    print('  Based on synthetic trials; excludes data preparation, validation, checkpoints and uploads.')
    if report.get('stage') == 'sft':
        print('  SFT timing can differ when real prompts are long or answers are short.')
    if report['trial_microbatches'] != report['gradient_accumulation']:
        print(f"  Trial uses {report['trial_microbatches']} microbatches/update; "
              f"training uses {report['gradient_accumulation']}. "
              'Training time is projected from supervised tokens/s.')


def print_scaling(benchmark):
    """Compare the fastest observed recipes only when they used the same work."""
    # Fixed batches draw the same seeded prefix. Regrouped rows need the
    # shared sample, since the same token count could describe other examples.
    passed = [r for r in benchmark['runs'] if r['status'] == 'passed' and not r.get('screening_only')
              and (benchmark.get('sample') or not r.get('token_budget'))]
    single = max((r for r in passed if r['mode'] == 'single'), key=lambda r: r['tokens_per_second'], default=None)
    multi = max((r for r in passed if r['mode'] != 'single'), key=lambda r: r['tokens_per_second'], default=None)
    if not single or not multi or single['tokens_per_second'] <= 0:
        return
    fields = ('workload', 'trial_global_batch_size', 'trial_supervised_tokens', 'trial_effective_tokens')
    if any(single.get(k) is None or single[k] != multi.get(k) for k in fields):
        return
    change = multi['tokens_per_second'] / single['tokens_per_second'] - 1
    name = option_name(multi['mode'], multi['mp_pipeline'])
    print(f'  Single GPU baseline | no inter-GPU traffic | best measured multi-GPU ({name}) {change:+.1%} tok/s')


def print_search(benchmark, details):
    if search := benchmark.get('search'):
        if search.get('policy') == 'quick':
            print('Quick search | measured recommendation; untested alternatives remain (use --search thorough to explore more)')
        if quick := search.get('quick'):
            start, full = quick.get('initial_examples'),quick.get('available_examples')
            if start is not None and full is not None and start<full:
                print(f'  Quick matched workload | {start}/{full} available examples per update initially; larger updates deferred unless needed for rescue')
            for reason,count in quick.get('capacity_deferred',{}).items():
                print(f'  Optional capacity held | {count} | {reason}')
        print(f"Search | {search['estimated']} estimated | {search['eligible']} eligible for trials | "
              f"{search['shortlisted']} shortlisted for staged search (not all launched) | {search['rescued']} fallback | "
              f"{search['completed']}/{search['measured']} measured recipe trials passed")
        if hierarchy := search.get('hierarchy'):
            rounds = hierarchy['rounds']
            counts = ' | '.join(f"{name} {row['attempted']}/{row['planned']} attempted"
                                for name, row in rounds.items())
            print(f"  {hierarchy['strategies']} physical strategies | {counts}")
            print(f"  {hierarchy['deferred']} staged alternatives deferred (unmeasured) | "
                  f"{hierarchy['rescues_measured']} bounded rescues measured")
    # Older/failed partial reports may have runs and search evidence but
    # no timing counters. Suppress just the unavailable timing banner.
    if 'elapsed_seconds' in benchmark and 'workers_launched' in benchmark:
        budget = benchmark.get('budget_seconds')
        elapsed = f"{benchmark['elapsed_seconds']:.1f}s" if budget is None else f"{benchmark['elapsed_seconds']:.1f}/{budget}s"
        limit = ' | no total time limit' if budget is None else ''
        print(f"Trial workers | {benchmark['workers_launched']} launches in "
              f"{elapsed} including setup and rechecks{limit}")
    if first := benchmark.get('first_matched_comparison'):
        print(f"  First matched comparison | worker #{first['worker']} after {first['elapsed_seconds']:.1f}s | provisional")
    if phases := benchmark.get('workers_by_phase'):
        print('  Worker launches | ' + ' | '.join(f'{name}: {count}' for name,count in phases.items()))
    if 'startup_timeout' in benchmark and 'measurement_timeout' in benchmark:
        kind = 'without progress' if benchmark.get('progress_timeout') else 'limits'
        print(f"  Per-worker {kind} | startup/warm-up {benchmark['startup_timeout']:g}s | "
              f"measurement up to {benchmark['measurement_timeout']:g}s")
    if benchmark.get('progress_timeout'):
        cap = benchmark.get('gdn_probe_seconds')
        print(f'  GDN probe hard limit: {cap:g}s' if cap else '  GDN probe: no separate time limit')
    if not search:
        if benchmark.get('budget_limited'):
            print('  Time limited | some trials did not run to completion')
        return
    if (dominance := search.get('dominance')) and dominance['deferred']:
        print(f"  Matched candidates deferred | {dominance['deferred']} | "
              f"{dominance['restored']} restored for measurement | "
              f"{dominance['remaining']} left unmeasured (not a speed ranking)")
    print_scaling(benchmark)
    if details:
        if extra := search.get('lower_recompute'):
            print(f"  {extra} extra trials used smaller CE projections to reduce recomputation")
        for reason, count in search['pruned'].items():
            print(f"  Deferred {count} | {reason}")
        for reason, count in search.get('after_initial', {}).items():
            print(f"  After initial trials | {count} deferred | {reason}")
        for reason, count in (dominance or {}).get('restored_because', {}).items():
            print(f"  Restored {count} | {reason}")
        if pilot := benchmark.get('calibration'):
            print(f"  Calibration | {pilot['examples']} examples in {pilot['worker_seconds']:.1f}s | "
                  "excluded from ranking")
    if probe := benchmark.get('gdn_fallback'):
        print(f"  GDN probe timed out after {probe['worker_seconds']:.1f}s including setup | PyTorch GDN only")
    deferred_runtime = sorted({axis for row in benchmark.get('finalists', ())
                               for axis in row.get('quick_runtime',{}).get('deferred',())})
    if deferred_runtime:
        print('  Quick search left optional runtime comparisons unmeasured | ' + ', '.join(deferred_runtime))
    if benchmark.get('selection_scope') == 'best_completed_measurement':
        print('  Best completed measurement | not an exhaustive global optimum')
    if benchmark.get('budget_limited'):
        print('  Time limited | some trials did not run to completion')
    if benchmark.get('sample_limited'):
        if benchmark.get('full_update', {}).get('status') == 'measured':
            print('  Shorter screening updates limited the range of microbatch sizes tested.')
        else:
            print('  Matched trials use a shorter update. Some large batches cannot be compared.')
    if reserve := benchmark.get('reserved_full_update_seconds'):
        print(f'  Deferred screening to reserve {reserve:.0f}s for both training-size trials')
    if full := benchmark.get('full_update'):
        if full['status'] == 'measured':
            if full.get('scope') == 'selected_recipe':
                print(f"  Selected full update | {full['examples']} examples | {full['supervised_tokens']:,} supervised tokens | "
                      f"{full['measured_microbatches']} microbatches | {full['samples']} timed step; "
                      "shorter trials screened alternatives only")
            else:
                print(f"  Full update | {full['examples']} examples | {full['supervised_tokens']:,} supervised tokens | "
                      f"{full['samples']} timed steps per finalist | shorter trials excluded from ranking")
        else:
            reason = full['reason']
            if full['status'] == 'skipped' and 'estimated_seconds' in full and full.get('available_seconds') is not None:
                reason += f" (about {full['estimated_seconds']:.0f}s needed, {full['available_seconds']:.0f}s left)"
            print(f"  Full update {full['status']} | {reason} | speed projected from shorter trials")
    if reason := benchmark.get('recheck'):
        print('  Eager recheck | ' + reason.replace('_', ' '))
        if reason=='selected_recipe_verified':
            print('  Quick search verifies the provisional winner; other completed controls need not repeat.')
    if checkpoint := benchmark.get('checkpoint_trial'):
        if checkpoint['status'] == 'measured':
            print(f"  Periodic checkpoint | measured save + updates | staging {checkpoint['selected_mib']} MiB")
        elif details:
            print('  Periodic checkpoint | ' + checkpoint.get('reason', 'not tested'))
    if proof := benchmark.get('capacity_witness'):
        if proof['status'] == 'passed':
            print('  Capacity witness | ' + proof['scope'])
        elif proof['status'] == 'unverified':
            print('  Provisional capacity | ' + proof['reason'])
        else:
            print('  Capacity witness failed | ' + proof.get('error', proof['status']))
    if benchmark.get('winner_unrechecked'):
        print('  Provisional | the selected recipe did not complete a fresh recheck')


def print_tuning(benchmark, details):
    selected = benchmark.get('compilation')
    if selected:
        attempts = [r for r in selected.get('runs', ()) if r.get('compile_mode', 'off') != 'off']
        status = '' if attempts else ' | no compiled trial for this layout'
        print('torch.compile | selected ' + selected.get('selected', 'off') + status)
    reports = benchmark.get('finalists') if details else None
    for report in reports or ([selected] if selected else []):
        run = benchmark['runs'][report['run_index']] if 'run_index' in report else None
        if run:
            print(f"  {option_name(run['mode'], run['mp_pipeline'])} | {run['batching']} | "
                  f"initial {report['initial_tokens_per_second']:,.1f} tok/s")
            if steps := report.get('pooled_steps'):
                print(f"  Ranked at {run['tokens_per_second']:,.1f} tok/s using median step time "
                      f"over {steps[0]} initial + {steps[1]} recheck updates")
        for key in ('reason', 'compile_skip'):
            if reason := report.get(key):
                print('  ' + reason)
        if details:
            for key in ('skipped', 'unmeasured'):
                if count := len(report.get(key, ())):
                    print(f"  {count} execution variants {key} (VRAM or trial budget)")
        for row in report.get('runs', []):
            label = (f"checkpoint {row.get('activation_checkpointing', 'full')} | "
                     f"H2D {row.get('h2d_prefetch', 'off')} | compile {row['compile_mode']} | TF32 {'on' if row.get('tf32') else 'off'}")
            if row.get('fsdp_policy') and run and run['mode'] == 'fsdp2':
                label += ' | FSDP2 ' + row['fsdp_policy'] + f" | prefetch {row.get('fsdp_prefetch_depth', 0)}"
            if row.get('ddp_batched_grad_copy'):
                label += ' | batched gradient copies'
            if row.get('prefetch_depth'):
                label += f" | CPU prefetch {row['prefetch_depth']}"
            if row.get('float8_recipe', 'off') != 'off':
                label += ' | FP8 ' + row['float8_recipe']
            if row.get('gdn_kernels') == 'off':
                label += ' | GDN torch'
            if row.get('attention_backend', 'auto') != 'auto' or row.get('fused_ops') == 'liger':
                label += f" | {row.get('attention_backend', 'auto')} | {row.get('fused_ops', 'torch')}"
            if row['status'] != 'passed':
                print(f"  {label} | {row['status']} | {row.get('error', '')}")
                if info := row.get('compile'):
                    from ..compilation import describe
                    print('    ' + describe(info))
                continue
            peaks = ', '.join(gib(value) for value in row['measured_peak_bytes'])
            print(f"  {label} | {row['tokens_per_second']:,.1f} tok/s | peak {peaks} | "
                  f"warmup {row['warmup_seconds']:.2f}s | {row.get('compile', {}).get('graphs', 0)} graphs | "
                  f"{row.get('decision', 'control')}")
            if info := row.get('compile'):
                from ..compilation import describe
                print('    ' + describe(info))
            if 'net_seconds_saved' in row:
                print(f"    break-even {row['break_even_updates']} trial updates | "
                      f"estimated net saving {row['net_seconds_saved']:+.1f}s")


def architecture_label(settings):
    from kai_model.architecture_config import public_architecture

    name = public_architecture(settings.get('architecture', 'dense'))
    features = [label for key, label in (
        ('loop_lora', 'Loop LoRA'), ('s0', 'S0'), ('block_attnres', 'Block AttnRes'),
        ('esc', 'ESC'), ('gated_residual', 'Gated Residual'), ('ple', 'PLE'), ('mtp', 'MTP'),
        ('lastkv', 'LastKV')) if settings.get(key)]
    return ' + '.join([name.capitalize(), *features]) if features or name == 'loop' else 'Dense (no KAI architecture extensions)'


def print_report(result, *, details=False, default_data=False):
    mode = result['recommendation']
    gpus = {g['index']: g for g in result['gpus']}
    planned = result if mode else result.get('closest_layout')
    if mode:
        print(f'Recommended usage:\n{result["recommended_usage"]}')
        label = MODES[mode] + (' with pipeline' if result.get('mp_pipeline') else '')
        print(f'\n{label}: {gib(result["spare_bytes"])} spare on the tightest GPU '
              'after the estimated peak and safety margin.')
        print('Architecture | ' + architecture_label(result))
        if result.get('mp_size'):
            print(f"MP | {result['mp_size']} GPUs {result['selected_gpus']} | layer cuts {result['mp_cuts']}")
        if result.get('fsdp_policy'):
            print('FSDP2 communication | ' + result['fsdp_policy']
                  + (' | CPU state offload' if result.get('fsdp_cpu_offload') else ''))
        if lastkv := result.get('lastkv'):
            print(f"LastKV | {lastkv['chunk_size']} tokens/chunk | up to {lastkv['chunks']} chunks | "
                  f"{lastkv['full_attention_layers']} Full Attention layers | trained history blending")
        if 'activation_checkpointing' in result:
            print(f"Activation checkpointing {result['activation_checkpointing']} | "
                  f"activation offload {result.get('activation_offload', 'off')} | H2D prefetch {result['h2d_prefetch']}")
        if cp := result.get('context_parallel'):
            print(f"Context parallel | {cp['world_size']} sequence shards | one data replica | "
                  f"{cp['query_heads_per_rank']} attention heads per rank")
        if recipe := result.get('float8'):
            print(f"Float8 | {recipe['recipe']} | {recipe.get('modules', 0)} projections | FP32 master weights")
        if policy := result.get('linear_ce'):
            print(f'Linear CE: {loss_config.describe(policy)}.')
        if batching := result.get('batching'):
            unit = 'tokens/microbatch' if batching['token_budget_scope'] == 'rank' else 'tokens/update'
            print(f"Token batching: {batching['mode']}; requested budget "
                  f"{batching['requested_token_budget']:,} {unit}, "
                  f"effective {batching['token_budget']:,} tokens/microbatch; "
                  f"shuffle {'on' if batching['shuffle'] else 'off'}.")
            if 'packed_batches' in (metrics := result.get('batching_metrics', {})):
                print(f"Token plan (epoch {metrics['epoch']}): {metrics['packed_batches']:,} microbatches, "
                      f"{metrics['valid_tokens']:,} valid tokens, padding {metrics['padding_ratio']:.1%}, "
                      f"packing utilization {metrics['packing_utilization']:.1%}.")
                if metrics.get('sequences_per_batch'):
                    print(f"Epoch average | {metrics['sequences_per_batch']:.2f} sequences/microbatch")
            elif metrics.get('reason'):
                print(f"Token plan unavailable: {metrics['reason']}")
        if 'global_batch_size' in result or 'batching' in result:
            if 'global_batch_size' in result:
                print(f"Global batch: {result['global_batch_size']} examples/update "
                      f"({result['gradient_accumulation']} microbatches per rank).")
            else:
                print(f"Variable batch | {batching['gradient_accumulation']} microbatches per rank per update")
            if 'tokens_per_second' in result:
                print(f"Measured {result['tokens_per_second']:,.0f} supervised tokens/s "
                      f"with {result['trial_global_batch_size']} examples per trial update.")
            elif result['goal'] == 'throughput':
                print('Estimate only. Throughput was not measured.')
        if reason := result.get('optimizer_reason'):
            print(f'Optimizer: {plan_choices.OPTIMIZER_LABELS[result["optimizer"]]} (auto: {reason}).')
        if target := result.get('automatic_context_target'):
            print(f'Context: {result["max_length"]:,} tokens (auto; target {target:,}).')
            if result['stage'] == 'sft' and result['max_length'] < target:
                print('Check that your prepared conversations fit this shorter context.')
        if default_data and not details:
            print(f'Replace data/{result["stage"]} if your prepared data is elsewhere.')
    else:
        print('No recommended training command.')
        if comparison := result.get('benchmark'):
            print(result['reason'])
            statuses = {r['status'] for r in comparison['runs']}
            if 'oom' in statuses:
                print('Try lowering --max-length or --batch-size, then re-run plan.')
            elif 'host_oom' in statuses:
                print('The trial could not allocate system RAM. Free RAM, then re-run plan.')
            elif 'nonfinite' in statuses:
                print('Try --mixed-precision off, then re-run plan.')
            elif not details:
                print('Use --details to see the worker errors.')
        elif planned:
            needs = dict(zip(planned['selected_gpus'], planned['required_bytes'], strict=True))
            i = min(needs, key=lambda index: gpus[index]['free'] - needs[index])
            length, batch = result['max_length'], result['batch_size']
            print(f'At {length:,} tokens and batch size {batch}, the closest layout '
                  f'({MODES[planned["mode"]]}) needs {gib(needs[i])} on cuda:{i} ({gpus[i]["name"]}) '
                  f'with safety margin; only {gib(gpus[i]["free"])} is free.')
            if alt := result.get('alternative_settings'):
                changes = []
                for flag, key in (('--max-length', 'max_length'), ('--batch-size', 'batch_size')):
                    if alt[key] != result[key]:
                        changes.append(flag)
                print(f"Try lowering {' and '.join(changes)}, then re-run plan.")
            else:
                print('No smaller window or batch checked here fits. Free VRAM or try a smaller '
                      'compatible model with --model and omit --loop, then re-run plan.')
        else:
            print(result['reason'])
    if attempts := result.get('optimizer_attempts'):
        labels = []
        for attempt in attempts:
            optimizer = plan_choices.OPTIMIZER_LABELS[attempt['optimizer']]
            status = 'passed' if attempt['recommendation'] else 'not verified'
            if not attempt['recommendation'] and any(r['status'] in ('oom', 'insufficient_vram')
                                                     for r in attempt['runs']):
                status = 'memory failed'
            labels.append(f"{optimizer}: {status} ({attempt['workers_launched']} workers)")
        print('Auto optimizer rescue | ' + ' | '.join(labels) +
              f" | total {result['optimizer_search_elapsed_seconds']:.1f}s; context unchanged")
    if (storage := result.get('checkpoint_storage')) and storage['status'] == 'ok':
        from ..checkpoint_storage import describe
        print(describe(storage))
    if (fused := result.get('fused_ce')) and not fused['installed'] and not details:
        print(f"Liger fused CE skipped | {fused['reason']}")
    if result.get('goal') == 'throughput' and result.get('benchmark'):
        if warning := result.get('batch_warning'):
            print('Warning: ' + warning)
        if warning := result['benchmark'].get('workload_warning'):
            print('Warning: ' + warning)
        print_search(result['benchmark'], details)
        kind = next(iter(result['benchmark']['runs']),{}).get('workload', 'fixed-synthetic')
        print(f'Synthetic trials (* recommended) | {kind} | random weights and token IDs')
        if sample := result['benchmark'].get('sample'):
            title = ('Screening rows' if result['benchmark'].get('full_update', {}).get('status') == 'measured'
                     else 'Matched rows')
            print(f"{title} | {sample['examples']} examples | length {sample['min_length']}–{sample['max_length']} "
                  f"| mean {sample['mean_length']:.1f} | {sample['supervised_tokens']:,} supervised tokens")
        print('  Layout         CE             GPUs  Trial rows  Tokens/s   Batching   Rows/µB     Pad   Attn/GDN')
        for trial in result['benchmark']['runs']:
            name = option_name(trial['mode'], trial['mp_pipeline'])
            ce = plan_search.label(trial.get('linear_ce'))
            rate = f"{trial['tokens_per_second']:,.1f}" if trial['status'] == 'passed' else trial['status']
            marker = '*' if trial.get('selected') else ' '
            paths = trial.get('varlen') or {}
            kernels = '/'.join(paths.get(k, {}).get('backend', '-') for k in ('attention', 'gdn'))
            if trial.get('screening_only'):
                kernels += ' (screen only)'
            print(f"{marker} {name:<14} {ce:<14} {len(trial['gpus']):>4}  {trial['trial_global_batch_size']:>10}  "
                  f"{rate:>8}   {trial.get('batching', '-'):<9} {trial.get('sequences_per_batch', 0):7.2f}  "
                  f"{trial.get('padding_ratio', 0):6.1%}   {kernels}")
            if trial.get('measured_peak_bytes'):
                peaks = ', '.join(gib(value) for value in trial['measured_peak_bytes'])
                print(f"  valid {trial['trial_effective_tokens']:,} | supervised "
                      f"{trial['trial_supervised_tokens']:,} | peak {peaks} | cache {trial.get('cache', 'off')}")
        print_tuning(result['benchmark'], details)
    elif result.get('benchmark'):
        print_search(result['benchmark'], details)
    if result.get('varlen'):
        print('Packed ' + execution.describe(result['varlen']))
    print_other_options(result)
    if estimate := result.get('training_time'):
        print_training_time(estimate, details=details)
    if planned and 'mixed_precision' in planned:
        print(f'{"Precision" if mode else "Closest layout precision"}: '
              f'{precision.LABELS[planned["mixed_precision"]]} | '
              f'TF32: {"on" if planned["tf32"] else "off"}')
    if planned and (muon_dtype := planned.get('muon_compute_dtype')):
        label = ' (automatic fallback)' if muon_dtype == 'fp32' else ''
        print(f'Muon orthogonalization: {muon_dtype.upper()}{label}.')
    for warning in result.get('precision_warnings', ()):
        print('Warning: ' + warning)
    if details:
        print_details(result, planned, gpus)
