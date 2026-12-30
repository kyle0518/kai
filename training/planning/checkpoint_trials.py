"""Bounded I/O-only comparison using the real training checkpoint writer.

Optimizer throughput remains measured without periodic writes. This matched
probe measures one completed periodic save plus the following updates on the
selected recipe, using synthetic state on the actual destination filesystem.
"""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

from .. import plan_benchmark, plan_eta
from .timing import enough_memory
from .trial_progress import worker_view


def available_host_bytes():
    """Respect both available physical memory and the current cgroup limit."""
    try:
        values = dict((line.split()[0].rstrip(':'), int(line.split()[1]) << 10)
                      for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        available = values['MemAvailable']
        for current, maximum in (('/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory.max'),
                                 ('/sys/fs/cgroup/memory/memory.usage_in_bytes',
                                  '/sys/fs/cgroup/memory/memory.limit_in_bytes')):
            try:
                limit = Path(maximum).read_text().strip()
                if limit != 'max':
                    available = min(available, int(limit) - int(Path(current).read_text()))
            except OSError:
                continue
        return max(0, available)
    except (KeyError, OSError, ValueError):
        return 0


def compare(args, finalist, layout, clock, progress):
    """Recommend staging only after a matched, fully completed save beats sync."""
    if not getattr(args, '_auto_async_checkpoint', False):
        return None
    interval = getattr(args, 'save_every', 50)
    row = finalist.row
    # A final-only checkpoint cannot overlap training. Do not allocate RAM
    # or disk testing staging for a run that will never write periodically.
    examples = max(1, row['trial_global_batch_size'])
    ratio = (row.get('global_batch_size') or examples) / examples
    updates = getattr(args, 'max_steps', None)
    if finalist.tokens and plan_eta.has_training_file(args):
        estimated = finalist.tokens / max(1, row['supervised_tokens'] * ratio)
        updates = min(updates, estimated) if updates is not None else estimated
    report = dict(status='not_tested', selected_mib=0, scope='periodic_checkpoint_and_following_updates')
    if updates is None or updates <= interval:
        report['reason'] = 'No known periodic checkpoint before the end of training'
        return report
    # The memory floor includes weights, gradients and optimizer state.
    # It conservatively upper-bounds the unique checkpoint tensor payload.
    floors = [p.floor for p in layout.peaks]
    size = max(4 * finalist.payload['parameters'],
               max(floors) if layout.mode in ('single', 'ddp', 'cp') else sum(floors))
    mib = (size + (1 << 20) - 1) // (1 << 20) + 16
    if (mib << 20) * 4 > available_host_bytes():
        report['reason'] = 'Insufficient verified host RAM for conservative checkpoint staging'
        return report
    base = Path(getattr(args, 'output', None) or f'runs/{args.stage}-01').absolute().parent
    while not base.is_dir() and base != base.parent:
        base = base.parent
    try:
        if shutil.disk_usage(base).free < (mib << 20) * 2 + (1 << 30):
            report['reason'] = 'Insufficient space on the destination filesystem'
            return report
    except OSError:
        report['reason'] = 'Could not verify checkpoint destination space'
        return report
    estimate = max(1., (finalist.control or row).get('worker_seconds', clock.typical))
    if not clock.can_start(clock.deadline, estimate=2 * estimate):
        clock.skipped += 2
        report['reason'] = 'Trial budget reached before matched checkpoint pair'
        return report
    try:
        with TemporaryDirectory(prefix='.kai-checkpoint-trial-', dir=base) as folder:
            results = []
            for limit in (0, mib):
                if not clock.can_start(clock.deadline, estimate=estimate):
                    clock.skipped += 1
                    report['reason'] = 'Trial budget reached before matched checkpoint pair'
                    break
                path = str(Path(folder) / ('async.pt' if limit else 'sync.pt'))
                settings = finalist.best_settings()
                payload = dict(finalist.payload, **settings, end_by=clock.worker_deadline(), samples=2,
                               checkpoint_trial=dict(path=path, mib=limit))
                recipe = payload.pop('float8_recipe', 'off')
                if recipe != 'off':
                    payload['float8'] = recipe
                if layout.mode != 'fsdp2':
                    payload.pop('fsdp_policy', None)
                if 'prefetch_depth' not in finalist.payload:
                    payload.pop('prefetch_depth', None)
                started = perf_counter()
                view = worker_view(clock, progress, ('background' if limit else 'synchronous') + ' periodic checkpoint',
                                   'checkpoint pair', queued=0 if limit else 1, started=started, payload=payload)
                if view:
                    view.show('Starting matched trial')
                measured = plan_benchmark.worker_command(layout, finalist.visible, payload=payload,
                                                         **({'show_progress': view.show} if view else {}))
                clock.record(started, measured, phase='checkpoint pair')
                if measured['status'] == 'passed' and not enough_memory(layout, measured):
                    measured.update(status='insufficient_vram', error='Checkpoint probe exceeded GPU headroom')
                if view:
                    view.finish('Worker returned: ' + measured['status'],
                                status='OK' if measured['status'] == 'passed' else 'WARN')
                results.append(dict(measured, staging_mib=limit))
                if measured['status'] != 'passed':
                    report['reason'] = 'Checkpoint probe failed or exceeded GPU headroom'
                    break
                # Avoid keeping two full synthetic checkpoint files.
                Path(path).unlink(missing_ok=True)
                estimate = max(estimate, measured['worker_seconds'])
            report['runs'] = results
    except OSError as exc:
        report['reason'] = f'Checkpoint trial storage unavailable: {exc}'
        return report
    if len(results) != 2 or any(r['status'] != 'passed' for r in results):
        return report
    sync, asynchronous = results
    if (not sync.get('checkpoint_cycle_seconds') or not asynchronous.get('checkpoint_cycle_seconds')
            or not (asynchronous.get('checkpoint_writer') or {}).get('completed')
            or not sync.get('checkpoint_bytes') or not asynchronous.get('checkpoint_bytes')
            or any(sync.get(k) != asynchronous.get(k) for k in ('effective_tokens', 'supervised_tokens'))):
        report['reason'] = 'Workers did not confirm a matched completed checkpoint pair'
        return report
    report['status'] = 'measured'
    if asynchronous['checkpoint_cycle_seconds'] < .95 * sync['checkpoint_cycle_seconds']:
        # Keep the conservative cap: later MTP depths or optimizer updates
        # can materialize more state. The writer only copies actual tensors.
        report['selected_mib'] = mib
    return report
