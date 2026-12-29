"""Budget a cold probe and a fresh-process probe of the same CUDA backend."""
import os
import math
from types import SimpleNamespace

from .. import qwen
from ..planning import hardware
from .devices import default_precision
from .budget import budget_label, end_time, setup_budget


def run(args, torch, *, worker, clock):
    deadline = end_time(args)
    with setup_budget(deadline, clock=clock):
        count = torch.cuda.device_count()
        if not count:
            raise ValueError('No CUDA GPUs visible. Run kai doctor on the GPU host.')
        index = max(range(count), key=lambda i: torch.cuda.mem_get_info(i)[0])
        visible = hardware.selected_visibility((index,), count, os.environ.get('CUDA_VISIBLE_DEVICES'))
        precision = args.mixed_precision
        if precision == 'auto':
            precision = default_precision(torch, [index])
        revision = hardware.model_revision(args.model, args.revision)
        config = qwen.config_for_model(args.model, revision).to_dict()
    print(f'KAI verify | GDN diagnostic | {args.model} | cuda:{index} {torch.cuda.get_device_name(index)} '
          f'| {precision} | {budget_label(args.budget_seconds)} | no training weights or fallback', flush=True)
    report = dict(focus='gdn', model=args.model, revision=revision, precision=precision,
                  cuda_indices=[index], budget_seconds=args.budget_seconds, idle_timeout_seconds=args.timeout, runs=[])
    payload = dict(verify=True, gdn_diagnostic=True, mode='single', device='cuda',
                   end_by=None if math.isinf(deadline) else deadline, progress_timeout=True,
                   model=args.model, revision=revision, config=config, stage=args.stage, architecture='dense',
                   mixed_precision=precision, optimizer=args.optimizer, tf32=False, batch_size=1, max_length=64,
                   require_gdn_kernels=True, gdn_compile_workers=args.gdn_compile_workers,
                   probe_seconds=args.gdn_probe_seconds)
    layout = SimpleNamespace(mode='single', cards=[index])
    for name in ('initial', 'fresh-process'):
        remaining = deadline - clock()
        if remaining < (10 if report['runs'] else 1):
            print(f'{name} SKIP | insufficient budget', flush=True)
            break
        available = '' if math.isinf(remaining) else f' | {remaining:.0f}s total left'
        print(f'{name} | {args.timeout}s without progress{available}', flush=True)
        events = []

        def show(message, *, count=None):
            events.append(message)
            print(f'  {message}', flush=True)

        started = clock()
        row = worker(layout, visible, payload=payload, timeout=args.timeout,
                                            startup_timeout=args.timeout, show_progress=show)
        row.update(name=name, elapsed_seconds=clock()-started, events=events)
        report['runs'].append(row)
        if row['status'] != 'passed':
            print(f"{name} {row['status'].upper()} | {row.get('error', '')}", flush=True)
            if row.get('detail') and row['status'] != 'timeout':
                print(row['detail'], flush=True)
            break
        print(f"{name} PASS | native forward/backward {row['probe_seconds']:.2f}s including imports "
              f"| worker {row['elapsed_seconds']:.2f}s", flush=True)
    report['ok'] = len(report['runs']) == 2 and all(r['status'] == 'passed' for r in report['runs'])
    report['elapsed_seconds'] = clock() - args.started
    print(f"GDN diagnostic | {report['elapsed_seconds']:.1f}s | "
          + ('both probes passed' if report['ok'] else 'incomplete'), flush=True)
    return report
