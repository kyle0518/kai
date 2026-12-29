"""Resolve a Verify sweep subset before hardware fitting or worker launches."""
from dataclasses import asdict, dataclass
from copy import copy
from types import SimpleNamespace

from .. import fsdp2, kernels
from ..float8_training import RECIPES
from .recipe import CHECKS, DEFAULT_CHECKS, MP


@dataclass(frozen=True)
class Trial:
    name: str
    group: str
    requires: tuple = ()


def catalog(args):
    """Stable public names, independent of model loading and GPU availability."""
    entries = []

    def group(kind, *names):
        for name in names:
            entries.append(Trial(name, kind))

    group('ce', 'standard', 'streamed', 'fused', 'fused-deferred', 'fused-hybrid', 'cut')
    constant = getattr(args, 'liger_chunk_mem_const', None)
    if constant not in (None, 'auto'):
        try:
            n = int(constant)
        except (TypeError, ValueError):
            n = 0
        if 1 <= n <= 2**31 - 1:
            group('ce', f'fused-{n}')
    group('checkpoint', 'alternate', 'mixer', 'mlp', 'no-recompute')
    entries.append(Trial('offload-no-recompute', 'checkpoint', ('no-recompute',)))
    group('transfer', 'h2d-prefetch', 'offload')
    group('kernels', 'liger-ops', 'torch-gdn', *kernels.FLASH, *('float8-' + x for x in RECIPES))
    group('parallel', *('fsdp-' + x for x in fsdp2.POLICIES[1:]), 'fsdp-prefetch-1',
          'fsdp-prefetch', 'batched-copy', 'mp-pipeline', 'cp', 'cp-fsdp2')
    group('packing', 'bucket', 'bfd-padded', 'padding-free')
    entries.extend((Trial('padding-free-matched', 'packing', ('bfd-padded',)),
                    Trial('native-attention', 'packing', ('padding-free',)),
                    Trial('native-gdn', 'packing', ('padding-free',)),
                    Trial('native-varlen', 'packing', ('native-attention', 'native-gdn'))))
    group('compile', 'compile-mlp', 'compile-block')
    return {entry.name: entry for entry in entries}


def configure(parser, args):
    """Narrow the effective group scope; include all transitive dependencies."""
    include = getattr(args, 'trials', None)
    exclude = getattr(args, 'skip_trials', None)
    if not include and not exclude:
        return
    if not args.sweep:
        parser.error('--trials and --skip-trials select the sweep (--focus all); use --ablate for combo')
    explicit = list(args.checks or ())
    available = catalog(args)
    names = include or exclude
    if len(names) != len(set(names)):
        parser.error('Choose each trial name only once')
    unknown = [name for name in names if name not in available]
    if unknown:
        parser.error('Unknown trial(s): ' + ', '.join(unknown)
                     + '. Use --list-trials. A fused-N trial needs --liger-chunk-mem-const N.')
    if explicit and any(available[name].group not in explicit for name in names):
        parser.error('Trial(s) outside --checks: ' + ', '.join(
            name for name in names if available[name].group not in explicit))
    universe_groups = explicit or list(DEFAULT_CHECKS)
    # Naming a distributed trial explicitly opts in, just like --checks parallel.
    if include and not explicit:
        universe_groups = list(dict.fromkeys([*universe_groups, *(available[name].group for name in include)]))
    if exclude and any(available[name].group not in universe_groups for name in names):
        parser.error('Trial(s) outside the default sweep; use --checks parallel when excluding distributed trials.')
    universe = [name for name, trial in available.items() if trial.group in universe_groups]
    requested = list(include) if include else [name for name in universe if name not in exclude]
    if not requested:
        parser.error('No trials remain after --skip-trials')
    included = []

    def visit(name):
        trial = available[name]
        for dep in trial.requires:
            if available[dep].group != trial.group:
                raise RuntimeError('Sweep control dependencies must share a fitted group: ' + name)
            visit(dep)
        if name not in included:
            included.append(name)

    for name in requested:
        visit(name)
    used_groups = {available[name].group for name in included}
    groups = ([group for group in explicit if group in used_groups] if explicit else
              list(dict.fromkeys(available[name].group for name in included)))
    args.checks = groups
    args._trial_selection = dict(mode='include' if include else 'exclude', requested=requested,
                                 included=included, auto_controls=[name for name in included if name not in requested],
                                 explicitly_skipped=list(exclude or ()), original_groups=universe_groups,
                                 explicit_group_order=bool(explicit),
                                 filtered=[name for name in universe if name not in included])


def workload_groups(args):
    """Retesting fewer arms must not silently change the default workload."""
    info = getattr(args, '_trial_selection', None)
    return info['original_groups'] if info else (getattr(args, 'checks', None) or DEFAULT_CHECKS)


def listing(args):
    inventory = catalog(args)
    print('Verify trial names (hardware/model compatibility is checked at runtime)')
    print('  chunked is the automatic matched control for each fitted lane; it is not a selection.')
    for group in args.checks or CHECKS:
        print(f'  {group}' + (' (opt-in)' if group not in DEFAULT_CHECKS else ''))
        for trial in inventory.values():
            if trial.group == group:
                note = ' | also runs ' + ', '.join(trial.requires) if trial.requires else ''
                print(f'    {trial.name}{note}')
    if not args.checks or 'ce' in args.checks:
        print('  fused-N: set --liger-chunk-mem-const N to list/use that exact workspace trial.')
    print('Use --trials NAME ... or --skip-trials NAME ... with the optional --checks group scope.')
    print('Without --checks, selected single-GPU trials are grouped for efficient parallel execution.')


def selected_cases(args, cases):
    cases = list(cases)
    selection = getattr(args, '_trial_selection', None)
    if not selection:
        return cases
    groups = set(args.checks or DEFAULT_CHECKS)
    inventory = catalog(args)
    names = [name for name in selection['included'] if inventory[name].group in groups]
    if selection.get('explicit_group_order'):
        order = list(args.checks or DEFAULT_CHECKS)
        names.sort(key=lambda name: order.index(inventory[name].group))
    found = {case.name: case for case in cases}
    missing = [name for name in names if name not in found]
    if missing:
        raise ValueError('Selected trials not present in this build: ' + ', '.join(missing))
    # Fail closed if a new candidate adds an unregistered measured control.
    # Otherwise the parser could silently omit a necessary comparison arm.
    for name in names:
        case = found[name]
        if case.control != 'chunked' and case.control not in names:
            raise ValueError(f'Selected trial {name} is missing required control {case.control}')
    return [found[name] for name in names]


def report_selection(args, report):
    selection = getattr(args, '_trial_selection', None)
    if selection:
        report['trial_selection'] = dict(selection)


def describe(report):
    info = report.get('trial_selection')
    if not info:
        return
    print('Trial selection | ' + ', '.join(info['requested']))
    if info['auto_controls']:
        print('  Required trials auto-included as controls | ' + ', '.join(info['auto_controls']))
    print('  Filtered out (not tested; not a compatibility failure) | ' +
          (', '.join(info['filtered']) or 'none'))


def fit_arms(args, opts, model, mode, devices, mixed):
    """Capacity preview uses the actual selected sweep Arm recipes.

    This is not a kernel probe or data scan. Real packed rectangles are
    bounded by the planner's shape estimator after constructing these arms.
    """
    from . import sweep, workload

    preview = copy(opts)
    preview.liger_chunk_mem_const = getattr(args, 'liger_chunk_mem_const', None)
    world = len(devices) if mode in ('ddp', 'fsdp2') else 1
    groups = workload_groups(preview)
    varied = 'packing' in groups or getattr(preview, 'synthetic_shapes', None) == 'mixed'
    workload.configure_combo_workload(preview, world=world, layout=mode, varied=varied, selected=groups)
    # A prepared-data fit may not read/tokenize the corpus. Its shape estimator
    # still accounts for real-data worst physical rectangles; only capability
    # and selected recipes are resolved from the synthetic preview here.
    inputs = copy(preview)
    inputs.data = None
    rows = workload.shapes(inputs, None, fixed=workload.fixed_workload(preview, combo=True, varied=varied))
    exp = SimpleNamespace(args=preview, cpu=False, precision=mixed, layout='mp' if mode in MP else mode,
                          config=model['config'], indices=list(devices), count=len(devices), rows=rows,
                          token_budget=preview.token_budget or preview.max_length * 5 // 4,
                          batch_size=preview.batch_size)
    base = sweep.baseline_arm(exp)
    cases = selected_cases(preview, sweep.candidates(exp, base))
    arms = dict(combined=asdict(base))
    for case in cases:
        # Prepared lengths may create padding even where a synthetic preview
        # had none; fit those requested paths conservatively.
        if not case.unavailable or preview.data and case.unavailable in (
                'uniform lengths, no padding to remove', 'no padding in the physical-budget groups'):
            arms[case.name] = asdict(case.arm)
    return arms
