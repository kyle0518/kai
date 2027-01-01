"""Bounded, architecture-preserving execution ablations with explicit coverage."""
from dataclasses import dataclass, replace

from .. import fsdp2, kernels
from .recipe import DEFAULT_CHECKS, modified_backbone
from .request import Arm


@dataclass(frozen=True)
class Candidate:
    group: str
    name: str
    arm: Arm
    control: str = 'chunked'
    unavailable: str | None = None
    deferred: bool = False
    retry: str | None = None


def candidates(exp, base):
    from kai_model import ce, loss_config
    from .. import float8_training

    args = exp.args
    precision = exp.precision
    multiple = min(map(len, base.workload(exp)['ranks'])) >= 2
    overlap = None if multiple else 'requires two microbatches per rank'
    cuda = 'requires CUDA' if exp.cpu else None
    liger = ce.fused_availability()
    cut = ce.cut_availability()
    valid = 'requires FP32 or BF16' if precision == 'fp16' else None
    varied = len({n for _, n, _ in exp.rows}) > 1
    lastkv = bool(getattr(args, 'lastkv_chunk_size', None))
    custom = modified_backbone(args) or lastkv
    repeated = args.architecture == 'loop' or lastkv
    multi = not exp.cpu and exp.count >= 2

    def case(group, name, reason=None, *, control='chunked', deferred=False, retry=None, **diff):
        return Candidate(group, name, replace(base, **diff), control, reason, deferred, retry)

    yield case('ce', 'standard', policy=dict(backend='standard'))
    yield case('checkpoint', 'alternate', checkpointing='alternate')
    yield case('ce', 'streamed', valid, policy=loss_config.streamed_policy(args.chunk_size, mtp=args.mtp))
    fused_reason = cuda or valid or liger['reason']
    yield case('ce', 'fused', fused_reason, policy=loss_config.liger_policy(liger['version']))
    yield case('ce', 'fused-deferred', fused_reason or (
        None if loss_config.supports_liger_deferred(liger['version']) else 'requires Liger >=0.8.7'),
        policy=loss_config.liger_policy(liger['version'], mode='deferred'))
    hybrid_reason = cuda or ('requires FP32 (--mixed-precision off)' if precision != 'off' else None) \
        or liger['reason'] or (None if loss_config.supports_liger_deferred(liger['version']) else 'requires Liger >=0.8.7')
    yield case('ce', 'fused-hybrid', hybrid_reason,
               policy=loss_config.hybrid_policy(liger['version'], args.chunk_size))
    constant = getattr(args, 'liger_chunk_mem_const', None)
    if constant not in (None, 'auto'):
        yield case('ce', f'fused-{constant}', fused_reason,
                   policy=loss_config.liger_policy(liger['version'], constant))
    yield case('ce', 'cut', cuda or ('requires BF16 on SM80+' if precision != 'bf16' else cut['reason']),
               policy=dict(backend='cut', cce_version=cut['version']))
    yield case('kernels', 'liger-ops', cuda or liger['reason'] or (
        'requires a Qwen3.5 text decoder' if exp.config['model_type'] != 'qwen3_5_text' else None),
        fused_ops='liger')
    has_gdn = 'linear_attention' in exp.config.get('layer_types', ('linear_attention',))
    yield case('kernels', 'torch-gdn', cuda or (
        'model has no Gated DeltaNet layers' if not has_gdn else
        'native GDN disabled' if args.gdn_kernels == 'off' else None),
               reference_gdn=True)
    flash = () if exp.cpu or lastkv else kernels.for_model(exp.config, precision, exp.indices,
                                                           lastkv=lastkv)
    for backend in kernels.FLASH:
        reason = ('LastKV uses segmented SDPA' if lastkv else cuda or
                  ('requires CUDA BF16/FP16' if precision not in ('bf16', 'fp16') else
                   None if backend in flash else
                   f'requires compatible local {kernels.FLASH[backend]} on all selected GPUs'))
        yield case('kernels', backend, reason, dense_attention=backend)

    # FP8 has its own drift evidence; it is not a same-precision parity claim.
    fp8_reason = ('FP8 diagnostic requires the unmodified Dense backbone' if custom else
                  'FP8 requires CPT' if args.stage != 'cpt' else cuda)
    fp8_deferred = False
    if fp8_reason is None:
        if not kernels.installed('torchao'):
            fp8_reason = 'torchao is not installed'
        else:
            import torch

            if not all(float8_training.supported(torch, i) for i in exp.indices):
                fp8_reason = 'requires compatible NVIDIA SM90+ CUDA on selected GPUs'
            elif exp.layout not in ('single', 'ddp'):
                fp8_reason, fp8_deferred = 'FP8 requires single GPU or DDP, not the selected layout', True
            elif precision != 'bf16':
                fp8_reason, fp8_deferred = 'FP8 compares against a BF16 control, not the selected precision', True
    for fp8 in float8_training.RECIPES:
        reason = fp8_reason
        if reason is None:
            try:
                float8_training.validate_config(exp.config, fp8)
            except ValueError as error:
                reason = str(error)
        yield case('kernels', 'float8-' + fp8, reason, fp8=fp8, deferred=fp8_deferred,
                   retry=f'--focus float8 --float8 {fp8}' if fp8_deferred else None)

    # Keep the selected model and fitted placement fixed. A different layout
    # needs its own reference; never time it against an unrelated control.
    fsdp_reason = (None if exp.layout == 'fsdp2' else
                   'different layout: select FSDP2' if multi else 'requires multiple CUDA devices')
    fsdp_deferred = fsdp_reason is not None and multi
    for policy in fsdp2.POLICIES[1:]:
        yield case('parallel', 'fsdp-' + policy,
                   fsdp_reason or (overlap if fsdp2.delay_sync(policy) else None),
                   fsdp_policy=policy, deferred=fsdp_deferred,
                   retry='--checks parallel --parallelism fsdp2' if fsdp_deferred else None)
    for depth in (1, 2):
        yield case('parallel', 'fsdp-prefetch' if depth == 2 else 'fsdp-prefetch-1',
                   'repeated decoder visits preclude FSDP prefetch' if repeated else fsdp_reason,
                   fsdp_depth=depth, deferred=fsdp_deferred and not repeated,
                   retry='--checks parallel --parallelism fsdp2' if fsdp_deferred and not repeated else None)
    ddp_reason = (None if exp.layout == 'ddp' else
                  'different layout: select DDP' if multi else 'requires multiple CUDA devices')
    yield case('parallel', 'batched-copy', ddp_reason or overlap,
               batched_copy=True, deferred=ddp_reason is not None and multi,
               retry='--checks parallel --parallelism ddp' if ddp_reason and multi else None)
    pipeline_block = ('ESC, Block AttnRes, PLE and MTP require serial MP'
                      if args.esc or args.block_attnres or args.ple or args.mtp else None)
    mp_reason = (None if exp.layout == 'mp' else
                 'different layout: select serial MP to compare with pipeline' if multi else 'requires multiple CUDA devices')
    yield case('parallel', 'mp-pipeline', pipeline_block or mp_reason or overlap,
               pipeline=True, deferred=not pipeline_block and mp_reason is not None and multi,
               retry='--checks parallel --parallelism mp' if not pipeline_block and mp_reason and multi else None)
    for focus in ('cp', 'cp-fsdp2'):
        reason = ('context parallel verification requires the unmodified Dense backbone' if custom else
                  'context parallel verification requires CPT' if args.stage != 'cpt' else
                  'requires multiple CUDA devices' if not multi else
                  'requires its own fixed-sequence workload and layout control')
        deferred = not custom and args.stage == 'cpt' and multi
        yield case('parallel', focus, reason, deferred=deferred,
                   retry=f'--focus {focus}' if deferred else None)
    yield case('transfer', 'h2d-prefetch', cuda or overlap, h2d='on')
    for name in ('mixer', 'mlp', 'off'):
        yield case('checkpoint', 'no-recompute' if name == 'off' else name, checkpointing=name)
    from ..activations import offload_supported
    offload_reason = cuda or (None if offload_supported(exp.layout) else
                             'requires single, DDP or serial MP; sharded parameter storage is not supported')
    yield case('transfer', 'offload', offload_reason, checkpointing='offload')
    yield case('checkpoint', 'offload-no-recompute', offload_reason,
               control='no-recompute', checkpointing='off+offload')
    fixed = None if varied else 'uniform lengths, no padding to remove'
    yield case('packing', 'bucket', fixed, bucket=True)
    yield case('packing', 'bfd-padded', fixed, grouped=True)
    # The real training BFD policy may choose different groups under the same
    # budget. Its net speed must be measured against the original control.
    yield case('packing', 'padding-free', fixed, packed=True)
    # Isolate padding removal separately, using exactly the safe padded groups.
    from .workload import padded_positions
    padded = replace(base, grouped=True).workload(exp)
    paired = fixed or ('no padding in the physical-budget groups'
                       if padded_positions(padded) == padded['effective_tokens'] else None)
    yield case('packing', 'padding-free-matched', paired, control='bfd-padded', packed=True, grouped=True)
    segmented = 'LastKV needs independent histories and segmented execution' if lastkv else None
    attention_reason = fixed or segmented or cuda or ('requires CUDA BF16/FP16' if precision == 'off' else None)
    gdn_reason = fixed or segmented or cuda or (
        'model has no Gated DeltaNet layers' if not has_gdn else
        'native GDN disabled' if args.gdn_kernels == 'off' else None)
    yield case('packing', 'native-attention', attention_reason, control='padding-free',
               packed=True, attention='auto')
    yield case('packing', 'native-gdn', gdn_reason, control='padding-free',
               packed=True, gdn='auto')
    yield case('packing', 'native-varlen', attention_reason or gdn_reason, control='native-attention',
               packed=True, attention='native', gdn='native')
    for scope in ('mlp', 'block'):
        yield case('compile', 'compile-' + scope, 'CPU Inductor uses a dedicated focused run' if exp.cpu else None,
                   deferred=exp.cpu, retry='--focus compile --compile ' + scope if exp.cpu else None,
                   compile_mode=scope)


def ordered(tests, selected, explicit):
    """Keep explicit group order; otherwise give each group a chance before more options."""
    groups = [[c for c in tests if c.group == group] for group in selected]
    if explicit:
        return [c for group in groups for c in group]
    # Unavailable alternatives are still reported but should not displace the
    # first eligible candidate in a group under a short shared deadline.
    groups = [sorted(group, key=lambda c: (bool(c.unavailable),)) for group in groups]
    from itertools import zip_longest
    return [c for layer in zip_longest(*groups) for c in layer if c is not None]


def retry_command(exp, options, *, trial_name=None):
    from copy import copy
    from shlex import join, split
    from ..planning.commands import model_flags

    args = copy(exp.args)
    if isinstance(args.ple_groups, (tuple, list)):
        args.ple_groups = ','.join(map(str, args.ple_groups))
    flags = model_flags(args) or ['--dense']
    command = ['./kai', 'verify', args.stage, '--model', args.model, *flags,
               '--device', args.device, '--optimizer', args.optimizer,
               '--max-length', str(args.max_length),
               '--mixed-precision', 'bf16' if '--focus float8' in options else exp.precision]
    if getattr(args, 'optimizer_config', None) is not None:
        command.extend(('--optimizer-config', str(args.optimizer_config)))
    if getattr(args, 'gdn_kernels', 'auto') != 'auto':
        command.extend(('--gdn-kernels', args.gdn_kernels))
    if getattr(args, 'gdn_probe_seconds', None) is not None:
        command.extend(('--gdn-probe-seconds', str(args.gdn_probe_seconds)))
    if getattr(args, 'gdn_compile_workers', None) is not None:
        command.extend(('--gdn-compile-workers', str(args.gdn_compile_workers)))
    if '--focus' not in options:
        # Sweep has an automatic layout-specific batch size, and synthetic
        # token-budget packing is not relevant to a dedicated parallel arm.
        if getattr(args, 'chunk_size', None) is not None:
            command.extend(('--chunk-size', str(args.chunk_size)))
        if args.data and getattr(args, 'token_budget', None) is not None:
            command.extend(('--token-budget', str(args.token_budget)))
    if '--focus compile' in options:
        command.extend(('--examples', str(len(exp.rows)), '--repeats', str(args.repeats),
                        '--warmup-updates', str(getattr(args, 'warmup_updates', 1))))
        if not args.data:
            command.extend(('--synthetic-shapes', 'fixed' if exp.fixed else 'mixed'))
    if exp.revision is not None:
        command.extend(('--revision', exp.revision))
    if args.data and ('--focus' not in options or '--focus compile' in options):
        command.extend(('--data', args.data))
    if getattr(args, '_trial_selection', None) and trial_name and '--checks' in options:
        command.extend(('--trials', trial_name))
    return join([*map(str, command), *split(options)])


def baseline_arm(exp):
    world = len(exp.indices) if exp.layout in ('fsdp2', 'ddp') else 1
    return Arm(policy=dict(backend='chunked', chunk_size=exp.args.chunk_size), world=world, dense_attention='sdpa')


def measure(runner, *, planned=None):
    exp, report = runner.experiment, runner.report
    args = exp.args
    base = baseline_arm(exp)
    spec = base.workload(exp)
    if not all(spec['ranks']):
        raise ValueError('Increase --examples to supply each rank with a microbatch')
    selected = list(args.checks or DEFAULT_CHECKS)
    from . import selection

    cases = list(candidates(exp, base)) if planned is None else planned
    if getattr(args, '_trial_selection', None):
        tests = selection.selected_cases(args, cases)
    else:
        tests = ordered(cases, selected, bool(args.checks) and not getattr(args, '_whole_sweep', False))
    report.update(parallelism=args.parallelism, batch_size=args.batch_size, workload=spec,
                  sweep_groups=selected, checks=[])
    print(f"Execution sweep | {', '.join(selected)} | chunked/{args.chunk_size} + full checkpoint control",
          flush=True)
    # A downstream control is measured completely once, even if its own
    # speed effect is uninteresting. This includes no-recompute and BFD paths.
    runner.full_controls = {case.control for case in tests if not case.unavailable}
    if any(not case.unavailable for case in tests):
        runner.run('chunked', None, base)
    for case in tests:
        record = dict(group=case.group, name=case.name, control=case.control)
        report['checks'].append(record)
        if case.retry:
            record['retry'] = retry_command(exp, case.retry, trial_name=case.name)
        reason = case.unavailable
        if not reason and case.arm.reference_gdn and 'chunked' in runner.results:
            if set(runner.results['chunked'].get('gdn_dispatch', ())) != {'fla+causal-conv1d'}:
                reason = 'no all-native GDN control'
        if not reason and case.arm.gdn == 'auto' and 'padding-free' in runner.results:
            if (runner.gdn_mode == 'off'
                    or set(runner.results['padding-free'].get('gdn_dispatch', ())) != {'fla+causal-conv1d'}):
                reason = 'no all-native GDN control for packed rows'
        if not reason and (case.arm.grouped or case.arm.bucket or case.arm.packed):
            if not all(case.arm.workload(exp)['ranks']):
                reason = 'too few packed groups to supply all ranks'
        if not reason and case.name == 'native-varlen':
            missing = [name for name in ('native-attention', 'native-gdn') if name not in runner.results]
            excluded = {row['name'] for row in report['checks'] if row.get('status') == 'unavailable'}
            excluded.update(row['name'] for row in report['runs'] if row['status'] == 'fallback')
            if set(missing) & excluded:
                reason = 'both native packed backends are required'
            elif missing:
                runner.skip(case.name, 'no completed native backend control: ' + ', '.join(missing))
                continue
        if reason:
            record.update(status='deferred' if case.deferred else 'unavailable', reason=reason)
            runner.skip(case.name, reason)
        else:
            runner.run(case.name, case.control, case.arm, optional=True)


def coverage(report):
    """Report measured parity, drift, exclusions and unfinished work separately."""
    rows = {row['name']: row for row in report['runs']}
    matched, drift, screened = 0, 0, 0
    pending = []
    for item in report['checks']:
        if item.get('status') in ('unavailable', 'deferred'):
            continue
        row = rows[item['name']]
        check = row.get('comparison', {})
        if check.get('parity') and row['status'] == 'passed':
            matched += 1
            if check['verdict'].startswith('SCREEN_'):
                screened += 1
            item.update(status='matched', verdict=check['verdict'])
        elif row.get('cost_comparison') is not None:
            drift += 1
            item.update(status='drift-measured', verdict=row['cost_comparison']['verdict'])
        elif row.get('reason') in ('identical groups, reusing the control',
                                   'no padding in the physical-budget groups'):
            item.update(status='unavailable', reason=row['reason'])
        elif row['status'] == 'fallback':
            item.update(status='unavailable', reason=row.get('error') or 'requested native backend fell back')
        else:
            pending.append(item['group'])
            item.update(status='mismatch' if check else row['status'],
                        reason=row.get('reason') or row.get('error') or check.get('verdict'))
    excluded = sum(item['status'] == 'unavailable' for item in report['checks'])
    deferred = sum(item['status'] == 'deferred' for item in report['checks'])
    remaining = list(dict.fromkeys(pending))
    eligible = matched + drift + len(pending)
    complete = bool(matched + drift and not pending and not report['failed'])
    label = ('FAILED' if report['failed'] else 'SCOPED COMPLETE' if complete and deferred
             else 'COMPLETE' if complete else 'PARTIAL')
    report['coverage'] = dict(matched=matched, drift_measured=drift, unavailable=excluded, deferred=deferred,
                              pending=len(pending), complete=complete, pending_groups=remaining,
                              all_requested_tested=bool(complete and not excluded and not deferred),
                              status=label.lower().replace(' ', '_'),
                              scope=('each scheduled lane: fixed layout, workload, architecture and precision' if report.get('lanes')
                                     else 'selected layout, workload, architecture and precision'))
    if report.get('quick_verify'):
        avoided = sum(max(0, report['samples'] - len(row['step_seconds'])) for row in rows.values()
                      if row.get('screen_stop') and 'step_seconds' in row)
        report['coverage'].update(screened=screened, full_timing_matches=matched-screened,
                                  timed_updates_avoided=avoided)
        print(f"Quick timing evidence | {screened} preliminary screens, {matched-screened} full matched measurements "
              f"| {avoided} timed update(s) avoided", flush=True)
    if info := report.get('trial_selection'):
        requested = set(info['requested'])
        measured = {item['name'] for item in report['checks'] if item['status'] in ('matched', 'drift-measured')}
        remaining_requested = [name for name in info['requested'] if name not in measured]
        report['coverage'].update(filtered=len(info['filtered']), requested=len(requested),
                                  requested_measured=len(requested & measured),
                                  requested_unverified=remaining_requested)
        if info['mode'] == 'include' and remaining_requested:
            # A successful prerequisite is not a successful requested trial.
            complete = False
            label = 'FAILED' if report['failed'] else 'PARTIAL'
            report['coverage'].update(complete=False, all_requested_tested=False,
                                      status=label.lower())
        print(f"Selected scope | {len(requested & measured)}/{len(requested)} requested trials measured | "
              f"{len(info['auto_controls'])} auto controls | {len(info['filtered'])} filtered out", flush=True)
        if remaining_requested and info['mode'] == 'include':
            print('Requested trials not measured | ' + ', '.join(remaining_requested))
    report['ok'] = complete
    print(f"Coverage | {label} | {matched} matched, {drift} drift measured / {eligible} eligible comparisons | "
          f"{excluded} unavailable | {deferred} deferred outside this layout/workload | "
          f"scope: {', '.join(report['sweep_groups'])}")
    if remaining:
        info = report.get('trial_selection')
        if info and info['requested']:
            pending_names = [name for name in info['requested']
                             if name in report['coverage'].get('requested_unverified', [])]
            print('Pending trials | retry with --trials ' + ' '.join(pending_names))
        else:
            print('Pending groups | retry with --checks ' + ' '.join(remaining))
    retries = list(dict.fromkeys(item['retry'] for item in report['checks'] if item.get('retry')))
    if retries:
        print('Separate comparisons (preserve your model flags and options):')
        for retry in retries:
            print('  ' + retry)
    if any(item.get('reason') == 'requires two microbatches per rank' for item in report['checks']):
        print('Overlap | provide at least two microbatches per rank')
    if any(item.get('reason') == 'uniform lengths, no padding to remove' for item in report['checks']):
        print('Mixed lengths | use --checks packing or provide representative --data')
    print('Each parity match checks numerical agreement. Drift is not parity. '
          'SCREEN results are two-update negative/similar screens. Only FASTER or CONFIRMED indicates a speed gain.')
