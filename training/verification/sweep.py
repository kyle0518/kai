"""Bounded KAI ablations on one fitted layout, with explicit coverage per group."""
from dataclasses import dataclass, replace

from .. import fsdp2
from .recipe import CHECKS
from .request import Arm


@dataclass(frozen=True)
class Candidate:
    group: str
    name: str
    arm: Arm
    control: str = 'chunked'
    unavailable: str | None = None


def candidates(exp, base):
    from kai_model import ce
    args = exp.args
    precision = exp.precision
    multiple = min(map(len, base.workload(exp)['ranks'])) >= 2
    overlap = None if multiple else 'requires two microbatches per rank'
    cuda = 'requires CUDA' if exp.cpu else None
    liger = ce.fused_availability()
    cut = ce.cut_availability()
    valid = 'requires FP32 or BF16' if precision == 'fp16' else None
    varied = len({n for _, n, _ in exp.rows}) > 1

    def case(group, name, reason=None, *, control='chunked', **diff):
        return Candidate(group, name, replace(base, **diff), control, reason)

    # Cover one speed and one memory trade-off before exploring alternatives.
    yield case('ce', 'standard', policy=dict(backend='standard'))
    yield case('checkpoint', 'alternate', checkpointing='alternate')
    yield case('ce', 'streamed', valid, policy=dict(backend='streamed', chunk_size=args.chunk_size))
    yield case('ce', 'fused', cuda or valid or liger['reason'],
               policy=dict(backend='fused', liger_version=liger['version']))
    yield case('ce', 'cut', cuda or ('requires BF16 on SM80+' if precision != 'bf16' else cut['reason']),
               policy=dict(backend='cut', cce_version=cut['version']))
    yield case('kernels', 'liger-ops', cuda or liger['reason'] or (
        'requires a Dense Qwen3.5 backbone' if exp.config['model_type'] != 'qwen3_5_text' else None),
        fused_ops='liger')
    yield case('kernels', 'torch-gdn', cuda or ('native GDN disabled' if args.gdn_kernels == 'off' else None),
               reference_gdn=True)
    yield case('kernels', 'flash-attention', 'LastKV uses SDPA')
    yield case('kernels', 'float8', 'FP8 conversion currently requires the unmodified backbone')
    if exp.layout == 'fsdp2':
        for policy in fsdp2.POLICIES[1:]:
            yield case('parallel', 'fsdp-' + policy, overlap if fsdp2.delay_sync(policy) else None,
                       fsdp_policy=policy)
        yield case('parallel', 'fsdp-prefetch', 'repeated decoder visits preclude FSDP prefetch')
    elif exp.layout == 'ddp':
        yield case('parallel', 'batched-copy', overlap, batched_copy=True)
    else:
        yield case('parallel', 'communication',
                   'select --parallelism fsdp2 or ddp' if exp.count >= 2 else 'requires multiple devices')
    yield case('parallel', 'mp-pipeline', 'ESC, Block AttnRes, PLE and MTP require serial MP')
    yield case('parallel', 'cp', 'context parallelism requires the unmodified backbone')
    yield case('transfer', 'h2d-prefetch', cuda or overlap, h2d='on')
    for name in ('mixer', 'mlp', 'off'):
        yield case('checkpoint', 'no-recompute' if name == 'off' else name, checkpointing=name)
    yield case('transfer', 'offload', cuda, checkpointing='offload')
    fixed = None if varied else 'uniform lengths, no padding to remove'
    yield case('packing', 'bucket', fixed, bucket=True)
    yield case('packing', 'bfd-padded', fixed, grouped=True)
    yield case('packing', 'padding-free', fixed, control='bfd-padded', packed=True)
    yield case('packing', 'native-varlen', 'LastKV needs independent histories and segmented execution')
    for scope in ('mlp', 'block'):
        yield case('compile', 'compile-' + scope, 'use --focus compile for CPU Inductor' if exp.cpu else None,
                   compile_mode=scope)


def measure(runner):
    exp, report = runner.experiment, runner.report
    args = exp.args
    world = len(exp.indices) if exp.layout in ('fsdp2', 'ddp') else 1
    base = Arm(policy=dict(backend='chunked', chunk_size=args.chunk_size), world=world, dense_attention='sdpa')
    spec = base.workload(exp)
    if not all(spec['ranks']):
        raise ValueError('Increase --examples to supply each rank with a microbatch')
    selected = list(args.checks or CHECKS)
    tests = [case for case in candidates(exp, base) if case.group in selected]
    if args.checks:
        tests.sort(key=lambda case: selected.index(case.group))
    report.update(parallelism=args.parallelism, batch_size=args.batch_size, workload=spec,
                  sweep_groups=selected, checks=[])
    print(f"KAI sweep | {', '.join(selected)} | chunked/{args.chunk_size} + full checkpoint control",
          flush=True)
    if any(not case.unavailable for case in tests):
        runner.run('chunked', None, base)
    for case in tests:
        record = dict(group=case.group, name=case.name, control=case.control)
        report['checks'].append(record)
        reason = case.unavailable
        if not reason and case.arm.reference_gdn and 'chunked' in runner.results:
            if set(runner.results['chunked'].get('gdn_dispatch', ())) != {'fla+causal-conv1d'}:
                reason = 'no all-native GDN control'
        if not reason and (case.arm.grouped or case.arm.bucket or case.arm.packed):
            if not all(case.arm.workload(exp)['ranks']):
                reason = 'too few packed groups to supply all ranks'
        if reason:
            record.update(status='unavailable', reason=reason)
            runner.skip(case.name, reason)
        else:
            runner.run(case.name, case.control, case.arm, optional=True)


def coverage(report):
    """Keep ineligible cases separate from incomplete work and numerical failures."""
    rows = {row['name']: row for row in report['runs']}
    matched = 0
    pending = []
    for item in report['checks']:
        if item.get('status') == 'unavailable':
            continue
        row = rows[item['name']]
        check = row.get('comparison', {})
        if check.get('parity'):
            matched += 1
            item.update(status='matched', verdict=check['verdict'])
        elif row.get('reason') == 'identical groups, reusing the control':
            item.update(status='unavailable', reason=row['reason'])
        else:
            pending.append(item['group'])
            item.update(status='mismatch' if check else row['status'],
                        reason=row.get('reason') or row.get('error') or check.get('verdict'))
    excluded = len(report['checks']) - matched - len(pending)
    remaining = list(dict.fromkeys(pending))
    complete = bool(matched and not pending and not report['failed'])
    report['coverage'] = dict(matched=matched, unavailable=excluded, pending=len(pending),
                              complete=complete, pending_groups=remaining)
    label = 'FAILED' if report['failed'] else 'COMPLETE' if complete else 'PARTIAL'
    print(f"Coverage | {label} | {matched}/{matched + len(pending)} eligible comparisons matched | "
          f"{excluded} unavailable for this configuration | scope: {', '.join(report['sweep_groups'])}")
    if remaining:
        print('Pending groups | retry with --checks ' + ' '.join(remaining))
    if any(item.get('reason') == 'requires two microbatches per rank' for item in report['checks']):
        print('Overlap | use --checks transfer or provide at least two microbatches per rank')
    if any(item.get('reason') == 'uniform lengths, no padding to remove' for item in report['checks']):
        print('Mixed lengths | use --checks packing or provide representative --data')
    print('Each match checks numerical agreement. Only FASTER or CONFIRMED indicates a speed gain.')
