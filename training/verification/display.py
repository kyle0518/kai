"""Render Verify observations. No worker calls or changes to evidence."""
from .. import execution
from ..arguments import CONTEXT_MODES
from ..planning.display import architecture_label
from .recipe import GROUP_FOCUS, fixed_layout
from .budget import budget_label


def header(experiment, report):
    args, focus = experiment.args, experiment.focus
    cpu, indices, rows = experiment.cpu, experiment.indices, experiment.rows
    layout_kind, precision = experiment.layout, experiment.precision
    lastkv, combo = focus == 'lastkv', fixed_layout(args)
    print(f"KAI verify | {args.model} | {args.stage} | {precision} | {args.optimizer} | {report['devices']}")
    if settings := report.get('architecture'):
        print('Architecture | ' + architecture_label(dict(settings, ple=report['ple_groups'],
                                                          mtp=report.get('mtp'), lastkv=settings.get('lastkv_chunk_size'))))
    if report.get('lanes'):
        print('Auto sweep | disjoint single-GPU lanes; multi-GPU phases run exclusively', flush=True)
        from .diagnostics import workload_label
        for lane in report['lanes']:
            print(f"  {lane['id']} | cuda {lane['cuda_indices']} | {lane['precision']} | "
                  f"{lane['max_length']} max length | {', '.join(lane['groups'])}", flush=True)
            print('    ' + workload_label(lane), flush=True)
    elif layout_kind == 'mp':
        label = args.parallelism if combo else 'MP serial vs pipeline'
        print(f'{label} | {args.mp_size} GPUs | cuts {args.mp_cuts}', flush=True)
    elif combo:
        print(f'Fixed layout | {args.parallelism} | {len(indices)} device(s) | '
              + ('common examples and physical token budget' if args.packing == 'bfd' else f'batch {args.batch_size} per rank'))
    elif focus == 'fsdp2':
        print(f'FSDP2 | GPUs {indices} | fixed shards, full sharding vs communication policies')
    elif focus in CONTEXT_MODES:
        print(f"Context parallel | {len(indices)} ranks | input split once | "
              + ('sharded model state' if focus == 'cp-fsdp2' else 'replicated model state'))
    elif focus == 'ddp':
        print(f'DDP | {len(indices)} ranks | ordinary vs batched gradient copies')
    elif not cpu:
        print('Selected ' + ', '.join(f'cuda:{i}' for i in indices) + f' | single-GPU control on cuda:{indices[0]}')
    prefix = 'Initial fit | ' if report.get('lanes') else ''
    print(f"{prefix}{report['shapes']} | max length {args.max_length} | random weights & token IDs | "
          f"{len(rows)} example{'s' if len(rows) != 1 else ''}/update | "
          f"{report.get('warmup', 1)} warmup + "
          f"{'2–' if report.get('quick_verify') else ''}{args.repeats} timed updates | no timing cache", flush=True)
    if report.get('quick_verify'):
        print('Quick sweep | shared full controls; clearly similar/slower candidates stop after two matched updates. '
              'Positive or uncertain candidates continue in the same worker. SCREEN is preliminary.', flush=True)
        if ratios := report.get('quick_shape_ratios'):
            print('Synthetic decoder row-length ratios | ' + ', '.join(ratios))
    from .selection import describe
    describe(report)
    if size := report.get('lastkv_chunk_size'):
        chunks = report['max_sample_chunks']
        print(f"LastKV | {size} tokens/chunk | up to {chunks} chunks per sample"
              + (f" | CE chunk {args.chunk_size} | full activation checkpointing" if lastkv else ''))
        if chunks < 3:
            print('Short sample | older shared KV requires at least three chunks. '
                  'Increase --max-length or use longer examples.')
    purpose = ('different architectures, compare training costs only' if lastkv
               else 'compare BF16 and FP8 cost and numerical drift, no equivalence claim' if focus == 'float8'
               else 'only matched, correct updates are compared')
    print(f"{budget_label(args.budget_seconds)} | {args.timeout}s without progress | {purpose}", flush=True)
    if focus == 'packed-gdn':
        print('Packed GDN | segmented vs native | fixed segmented attention | no PyTorch fallback', flush=True)
    elif not cpu and getattr(args, 'gdn_kernels', 'auto') == 'auto':
        probe_seconds = experiment.probe_seconds
        print((f'GDN probe limit {probe_seconds:g}s' if probe_seconds is not None else 'GDN probe: no separate time limit')
              + ' | fallback before the first measurement only', flush=True)


def worker_result(row, payload):
    if row.get('gdn_dispatch'):
        print('  GDN | ' + ', '.join(row['gdn_dispatch']), flush=True)
    if payload.get('verify_lastkv_blend') and row.get('gated_layers'):
        print(f"  LastKV | {row['gated_layers']} blend layers | warmup gate grad norm "
              f"{row['gate_grad_norm']:.3g}", flush=True)
    if isinstance(stats := row.get('h2d_prefetch'), dict):
        from ..benchmarking.h2d import describe
        print('  ' + describe(stats), flush=True)
    if witness := row.get('packed_execution_witness'):
        from .diagnostics import packed_witness_label
        print('  ' + packed_witness_label(witness), flush=True)
    if status := row.get('snapshot_status'):
        print(f"  Initial weights | {status} in {row['initialization_seconds']:.2f}s", flush=True)


def resources(row, ref, focus, compile_mode):
    control = row['control']
    if row.get('offloaded_bytes'):
        print(f"  Pinned activation payload peak {row['offloaded_bytes'] / 2**20:.1f} MiB", flush=True)
    if focus in ('compile', 'execution') and (rss := row.get('worker_peak_rss_bytes')):
        base_rss = ref.get('worker_peak_rss_bytes')
        delta = f' ({rss / base_rss - 1:+.1%})' if control and base_rss else ''
        print(f'  Host RAM | worker peak RSS {rss / 2**30:.2f} GiB{delta} | excludes child processes', flush=True)
    if focus == 'compile':
        info = row.get('compile', {})
        from ..compilation import describe
        print(f"  torch.compile {compile_mode} | warmup {row['warmup_seconds']:.2f}s | "
              f"{describe(info) if info else 'eager control'}", flush=True)
        if startup := row.get('startup_peak_bytes'):
            print(f'  Startup peak allocated VRAM | {max(startup) / 2**30:.2f} GiB', flush=True)


def comparison(row, packed):
    check = row['comparison']
    if packed:
        print('  ' + execution.describe(row['varlen']), flush=True)
    if row.get('decoder_kernels'):
        print('  Decoder | ' + str(row['decoder_kernels']), flush=True)
    peaks = ', '.join(f'{b / 2**30:.2f}' for b in row['measured_peak_bytes']) or 'n/a'
    memory = '' if check['peak_saving'] is None else f" saved {check['peak_saving']:+.1%}"
    measured = f" | {check['matched_updates']} paired updates" if 'matched_updates' in check else ''
    print(f"  {check['verdict']} | {row['tokens_per_second']:,.1f} supervised tok/s "
          f"({check['speed_delta']:+.1%}) | {row['effective_tokens_per_second']:,.1f} valid tok/s "
          f"| peak GiB [{peaks}]{memory} | loss Δ {check['loss_abs']:.3g} "
          f"| gradient sample rel-L2 {check['gradient_rel_l2']:.3g}{measured}", flush=True)
    from .diagnostics import matched_rates
    if rates := matched_rates(check):
        print('  Paired speed | ' + rates, flush=True)
    if depth := check.get('mtp_depth_parity'):
        status = 'matched' if depth['parity'] else 'MISMATCH'
        print(f"  MTP depth parity {status} | checked {depth['checked']} | unmeasured {depth['unmeasured']}", flush=True)


def summary(experiment, report):
    from .benefits import print_summary
    print_summary(report)
    focus, baseline_name = experiment.focus, experiment.baseline
    packed_gdn = focus == 'packed-gdn'
    baseline_key = 'vs_' + baseline_name
    hide_baseline = packed_gdn or focus in ('compile', 'kernels', *GROUP_FOCUS)
    grouped = bool(report.get('lanes'))
    baseline_header = '' if hide_baseline else ('vs local      ' if grouped else f'vs {baseline_name:<8}   ')
    lane_header = 'GPU(s)     ' if grouped else ''
    print(f'\nAblation             {lane_header}CE         Control        Own tok/s   vs ctrl   {baseline_header}Peak saved    Result')
    for row in report['runs']:
        check = row.get('comparison')
        if not check or row['name'].startswith('repeat-'):
            continue
        memory = '-' if not row['control'] or check['peak_saving'] is None else f"{check['peak_saving']:+.1%}"
        delta = f"{check['speed_delta']:+.1%}" if row['control'] else '-'
        baseline = f"{row[baseline_key]:+.1%}" if baseline_key in row else '-'
        net = '' if hide_baseline else f' {baseline:>13}'
        lane = (f"{','.join(map(str, row.get('cuda_indices', ()))):<10} " if grouped else '')
        policy = row['policy']
        ce_label = (f"fused/{policy.get('chunk_mem_const', 1)}" if policy['backend'] == 'fused' else policy['backend'])
        if policy.get('liger_mode') == 'deferred':
            ce_label = 'fused-defer'
        elif policy.get('shared_mtp') == 'v1':
            ce_label = 'streamed-shared'
        print(f"{row['name']:<20} {lane}{ce_label:<10} {row['control'] or '-':<16} "
              f"{row['tokens_per_second']:>8.1f} {delta:>9}{net} {memory:>12}    {check['verdict']}")
    if report.get('quick_verify'):
        print('Own tok/s uses each row’s timed samples; speed deltas use the same matched update prefix.')
    from .diagnostics import print_timing
    print_timing(report)
    incomplete = [r for r in report['runs'] if r['status'] != 'passed']
    if incomplete:
        print('Unmeasured | ' + ', '.join(f"{r['name']} {r['status']}" for r in incomplete))
    if report['gdn_kernels'] == 'off' and not experiment.cpu:
        print('PyTorch GDN only | these results do not measure the local CUDA GDN kernels.')
    failures = report['failed']
    print(f"Elapsed {report['elapsed_seconds']:.1f}s | first-update loss, full gradient norm and sampled gradients")
    if failures:
        print('Verification failed | ' + ', '.join(failures))
    elif not report['ok']:
        print('Insufficient evidence | requested comparisons incomplete' if report.get('coverage')
              else 'Insufficient evidence | no complete matched pair')
    if report.get('quick_verify'):
        print('SCREEN means two matched updates only, not confirmed lack of benefit; '
              'use --repeats 5 (and --examples as needed) for full measurement.')
    print('FASTER is provisional. CONFIRMED won both runs in reverse order. FALLBACK did not test a native kernel.')
