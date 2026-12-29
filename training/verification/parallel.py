"""Auto-schedule independent sweep groups without sharing a GPU or a timed control."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import copy
from dataclasses import dataclass, replace
from threading import Event

from .. import plan_memory, precision
from ..prep_workers import cpu_workers
from . import budget, display, experiment, selection, sweep
from .recipe import DEFAULT_CHECKS
from .runner import Runner


@dataclass
class Lane:
    spec: experiment.Experiment
    report: dict
    tests: list
    groups: list[str]
    label: str = ''


def eligible(args, spec):
    """An explicit placement (including a single GPU) never starts extra lanes."""
    return (getattr(args, 'sweep', False) and getattr(args, '_combo_auto', False)
            and not spec.cpu and spec.count > 1 and len(args.checks or DEFAULT_CHECKS) > 1
            and getattr(spec.args, '_verify_model_budget', None) is not None
            and 'shape' in spec.args._verify_model_budget[1])


def _required(exp, model, native_bf16, arm):
    """Estimate every microbatch of the actual group (including packed positions)."""
    shape = model['shape']
    state = (model.get('fp32_muon') or model)['single'] if not native_bf16 else model['single']
    from .workload import batch_shapes

    result = sum(state)
    spec = arm.workload(exp)
    for batch, (batch_size, decoder_length) in zip(spec['ranks'][0], batch_shapes(spec)[0], strict=True):
        length = decoder_length + 1
        estimate = plan_memory.stage_estimator(
            shape, mode='single', batch_size=batch_size, max_length=length,
            mixed_precision=exp.precision, mtp_depth=model['mtp_depth'], linear_ce=arm.policy,
            tiled_fused=True, padded_rows=len(batch) if arm.packed else None,
            attention_max_length=max(n for _, n, _ in batch) if arm.packed else None,
            activation_checkpointing=arm.checkpointing,
            activation_offload_mib=exp.args.activation_offload_mib,
            flash=arm.dense_attention.startswith('flash_attention_'))
        result = max(result, estimate(0, 0, len(shape.layer_types), state).required)
    return result


def _single_options(initial, original, torch, model):
    candidates = {group: [] for group in (original.checks or DEFAULT_CHECKS) if group != 'parallel'}
    has_runnable = set()
    for index in range(initial.count):
        try:
            free, total = torch.cuda.mem_get_info(index)
            caps = precision.capable(torch, index)
        except RuntimeError:
            continue
        mixed = original.mixed_precision
        if mixed == 'auto':
            mixed = 'bf16' if caps.bf16 else 'off'
        if mixed == 'bf16' and not caps.bf16 or mixed == 'fp16' and not getattr(caps, 'fp16', True):
            continue
        args = copy(initial.args)
        args.parallelism, args.nproc, args.mp_size, args.mp_cuts = 'single', None, None, None
        args._combo_auto = False
        args._combo_indices = (index,)
        args._whole_sweep = not original.checks
        rows = initial.rows
        if getattr(args, '_quick_shape_ranks', 1) > 1:
            from .workload import shapes

            # A group that fits a single card need not inherit replicated
            # rows from the initial multi-rank memory fit.
            args._quick_shape_ranks, args.examples = 1, 4
            rows = shapes(args, initial.revision)
        exp = replace(initial, args=args, indices=[index], layout='single', precision=mixed, rows=rows)
        base = sweep.baseline_arm(exp)
        tests = selection.selected_cases(args, sweep.candidates(exp, base))
        base_required = _required(exp, model, caps.bf16, base)
        for group in candidates:
            cases = [case for case in tests if case.group == group]
            runnable = [case for case in cases if not case.unavailable]
            if runnable:
                has_runnable.add(group)
            required = max([base_required, *(_required(exp, model, caps.bf16, case.arm) for case in runnable)]) if runnable else 0
            if required <= free:
                # Prefer the card that supports more optional backends in this
                # group. Do not borrow a control measured on another card.
                candidates[group].append((exp, cases, len(runnable), required, free, total))
    # Do not choose an empty group on an incompatible card just because its
    # alternatives would need multiple devices on a compatible card.
    for group in has_runnable:
        candidates[group] = [option for option in candidates[group] if option[2]]
    return candidates


def _same_control(a, b):
    if (a.layout, a.precision, a.indices, a.revision, a.model_options, a.config) != (
            b.layout, b.precision, b.indices, b.revision, b.model_options, b.config):
        return False
    fields = ('parallelism', 'mp_size', 'mp_cuts', 'optimizer', 'gdn_kernels',
              'activation_offload_mib', 'warmup_updates', 'repeats', 'quick_verify')
    if any(getattr(a.args, field, None) != getattr(b.args, field, None) for field in fields):
        return False
    left, right = sweep.baseline_arm(a), sweep.baseline_arm(b)
    return left == right and left.workload(a) == right.workload(b)


def plan(initial, original, torch, *, clock):
    """Disjoint single-device phases; any multi-device test gets an exclusive phase."""
    model = initial.args._verify_model_budget[1]
    choices = _single_options(initial, original, torch, model)
    phases, single = [], {}

    def flush():
        if not single:
            return
        phases.append(list(single.values()))
        single.clear()

    for group in original.checks or DEFAULT_CHECKS:
        options = choices.get(group, ())
        if options:
            # Scheduled arm counts are a simple cost proxy. A lane has one
            # local control, and remains exclusive to its own CUDA index.
            def order(option):
                exp, _, count, required, free, _ = option
                current = single.get(exp.indices[0])
                load = sum(not c.unavailable for c in current.tests) + 1 if current else 0
                return (-count, load, -(free - required), exp.indices[0])
            exp, cases, _, required, free, total = min(options, key=order)
            index = exp.indices[0]
            if index not in single:
                # A GPU can participate in several sequential phases. Its
                # options and metadata must not be mutated by another lane.
                exp = replace(exp, args=copy(exp.args))
                exp.args._memory_fit = dict(mode='single', devices=(index,), max_length=exp.args.max_length,
                                            requested_length=None if original._auto_length else original.max_length,
                                            required_bytes={}, free_bytes=(free,), fits_all=True)
                inventory = [dict(index=index, free_bytes=free, total_bytes=total, eligible=True)]
                report = experiment._metadata(exp, torch, inventory, None)
                single[index] = Lane(exp, report, [], [])
            lane = single[index]
            lane.groups.append(group)
            lane.tests.extend(cases)
            lane.report['memory_fit']['required_bytes'][group] = [required]
            continue
        flush()
        # The multi-card group explicitly prefers a sharded layout. A
        # singleton that cannot accommodate every arm also falls back to an
        # exclusive fitted layout, using the same model and caller limits.
        args = copy(original)
        args.checks = [group]
        args._whole_sweep = not original.checks
        args._prefer_parallel = True
        args._verify_model_budget = initial.args._verify_model_budget
        try:
            exp, report = experiment.prepare(args, torch, clock=clock)
        except ValueError:
            # Keep the ordinary fitted layout if no alternate is possible;
            # unavailable/deferred comparisons remain explicit in coverage.
            args = copy(initial.args)
            args.checks = [group]
            args._whole_sweep = not original.checks
            exp = replace(initial, args=args)
            report = experiment._metadata(exp, torch, [], None)
        cases = [case for case in selection.selected_cases(args, sweep.candidates(exp, sweep.baseline_arm(exp)))
                 if case.group == group]
        # Consecutive compatible fitted groups can share the same control
        # and snapshot; never reuse a timing after a different phase/device.
        if phases and len(phases[-1]) == 1 and _same_control(phases[-1][0].spec, exp):
            lane = phases[-1][0]
            lane.groups.append(group)
            lane.tests.extend(cases)
        else:
            phases.append([Lane(exp, report, cases, [group])])
    flush()
    for phase_number, phase in enumerate(phases, 1):
        used = set()
        for lane in phase:
            if used & set(lane.spec.indices):
                raise RuntimeError('Parallel Verify lanes overlap GPU ownership')
            used.update(lane.spec.indices)
            lane.label = f'p{phase_number}-gpu' + '+'.join(map(str, lane.spec.indices))
            lane.spec.args.checks = lane.groups
            lane.spec.args._verify_lane = lane.label
            if original.gdn_compile_workers is None and len(phase) > 1:
                lane.spec.args.gdn_compile_workers = max(1, cpu_workers() // len(phase))
    return phases


def _lane_summary(lane):
    return dict(id=lane.label, groups=lane.groups, cuda_indices=lane.spec.indices,
                precision=lane.spec.precision, parallelism=lane.spec.args.parallelism,
                max_length=lane.spec.args.max_length, examples=len(lane.spec.rows),
                memory_fit=lane.report.get('memory_fit'), workload=lane.report.get('workload'),
                gdn_kernels=lane.report.get('gdn_kernels'))


def _merge(report, lanes, selected, torch):
    """Retain lane-local control identities; no throughput delta crosses cards."""
    for lane in lanes:
        def scoped(name):
            return f'{name}@{lane.label}' if name and (name.startswith('chunked') or name.startswith('repeat-') or name == 'recheck') else name
        for row in lane.report['runs']:
            row['name'] = scoped(row['name'])
            if 'control' in row:
                row['control'] = scoped(row['control'])
            row.update(lane=lane.label, precision=lane.spec.precision)
            row.setdefault('cuda_indices', lane.spec.indices)
            from .evidence import strip_samples
            strip_samples(row)
            report['runs'].append(row)
        for check in lane.report['checks']:
            check['control'] = scoped(check['control'])
            check.update(lane=lane.label, cuda_indices=lane.spec.indices, precision=lane.spec.precision)
            report['checks'].append(check)
        report['failed'].extend(scoped(name) for name in lane.report['failed'])
    report['checks'].sort(key=lambda item: selected.index(item['group']))
    report['lanes'] = [_lane_summary(lane) for lane in lanes]
    report['cuda_indices'] = sorted({index for lane in lanes for index in lane.spec.indices})
    report['devices'] = [torch.cuda.get_device_name(index) for index in report['cuda_indices']]
    modes = {lane.spec.precision for lane in lanes}
    report['precision'] = next(iter(modes)) if len(modes) == 1 else 'per lane'
    gdn = {lane.report['gdn_kernels'] for lane in lanes}
    report['gdn_kernels'] = next(iter(gdn)) if len(gdn) == 1 else 'per lane'


def run(parent, original, torch):
    """Each phase joins all its workers before another phase acquires devices."""
    exp, report = parent.experiment, parent.report
    with budget.setup_budget(exp.deadline, clock=parent.clock):
        phases = plan(exp, original, torch, clock=parent.clock)
    lanes = [lane for phase in phases for lane in phase]
    if not lanes:
        raise ValueError('No Verify sweep groups to schedule')
    selected = list(original.checks or DEFAULT_CHECKS)
    report.update(parallelism='auto-grouped', sweep_groups=selected, checks=[], failed=[],
                  max_concurrent_lanes=max(map(len, phases)), lanes=[_lane_summary(lane) for lane in lanes])
    display.header(exp, report)
    from .suite import _depths
    _depths(exp, report)
    print('Controls are local to each lane. Concurrent trials can share CPU/I/O; rerun important wins in isolation.', flush=True)
    published, abort = Event(), Event()
    publisher = next((lane.label for lane in lanes if any(not case.unavailable for case in lane.tests)), lanes[0].label)

    def execute(lane):
        def worker(layout, visible, *, payload, **kwargs):
            if abort.is_set():
                raise RuntimeError('Stopped after another verification worker failed')
            # Only one lane may publish the private snapshot. Other lanes can
            # seed until its successful publication; no partial mmap/read race.
            payload = dict(payload)
            if published.is_set():
                payload.update(snapshot_path=parent.snapshot, reuse_snapshot=True)
            elif lane.label != publisher:
                payload.pop('snapshot_path', None)
                payload.pop('reuse_snapshot', None)
            progress = kwargs.get('show_progress')
            if progress:
                def guarded_progress(*args, **options):
                    if abort.is_set():
                        raise RuntimeError('Stopped after another verification worker failed')
                    return progress(*args, **options)
                kwargs['show_progress'] = guarded_progress
            try:
                row = parent.worker(layout, visible, payload=payload, **kwargs)
            except BaseException:
                abort.set()
                raise
            if parent.snapshot and row.get('snapshot_status') == 'saved':
                published.set()
            return row

        runner = Runner(lane.spec, lane.report, worker, parent.clock, parent.snapshot)
        sweep.measure(runner, planned=lane.tests)
        runner.recheck()
        lane.report.update(failed=runner.failures, gdn_kernels=runner.gdn_mode)

    for phase in phases:
        print('Verify phase | ' + ' | '.join(f'{lane.label} {", ".join(lane.groups)} ({lane.spec.precision})' for lane in phase), flush=True)
        with ThreadPoolExecutor(max_workers=len(phase)) as pool:
            futures = [pool.submit(execute, lane) for lane in phase]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                abort.set()
                for future in futures:
                    future.cancel()
                raise
    _merge(report, lanes, selected, torch)
    report['elapsed_seconds'] = parent.clock() - original.started
    sweep.coverage(report)
    display.summary(exp, report)
    return report
