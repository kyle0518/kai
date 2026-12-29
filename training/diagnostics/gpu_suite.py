"""Run offline hardware regressions independently of the normal Doctor preflight."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from .. import acceptance
from ..benchmarking import process


# Fast device-local checks first. Cold native GDN tuning can consume the rest
# of a short session, so it goes last unless the caller specifies an order.
GROUPS = ('transfer', 'ce', 'parallel', 'attention', 'resume', 'gdn')


def add_option(parser):
    parser.add_argument('--gpu-tests', nargs='*', choices=GROUPS,
                        help='run hardware regressions only, in the given order (default all). '
                             'See kai doctor --gpu-tests --help for budget and report options')


def execute(args, report):
    groups = args.gpu_tests or list(GROUPS)
    report['options'].update(gpu_tests=groups, budget_seconds=args.budget_seconds,
                             idle_timeout_seconds=args.timeout)
    budget = ('no total time limit' if args.budget_seconds is None else f'budget {args.budget_seconds}s')
    print(f"KAI doctor | GPU tests | {', '.join(groups)} | {budget} | {args.timeout}s without progress",
          flush=True)
    deadline = None if args.budget_seconds is None else perf_counter() + args.budget_seconds
    with TemporaryDirectory(prefix='kai-doctor-') as directory:
        # The worker publishes after every case. A timeout must retain completed
        # checks and must never turn a half-finished suite into a pass.
        path = Path(directory) / 'progress.json'
        try:
            status = process.run_live([sys.executable, '-u', '-m', 'tests.gpu', str(path), *groups],
                                      deadline=deadline, progress_path=path, idle_timeout=args.timeout)
        finally:
            # Cleanup can itself raise after several successful checks. Read the
            # atomic progress snapshot even then, before the directory is removed.
            if path.is_file():
                progress = json.loads(path.read_text(encoding='utf-8'))
                report.update(progress)
    active = report.get('active') or ('between checks or worker cleanup' if report['checks'] else 'worker startup')
    if status == process.IDLE_TIMEOUT_EXIT:
        print(f"GPU tests | {len(report['checks'])} completed | no progress during {active}", flush=True)
        raise TimeoutError(f'No GPU test progress for {args.timeout}s during {active}. Completed checks are retained.')
    if status == 124:
        print(f"GPU tests | {len(report['checks'])} completed | timeout during {active}", flush=True)
        raise TimeoutError(f'GPU test budget exhausted during {active}. Completed checks are retained.')
    if status or not report.get('complete'):
        raise RuntimeError(report.get('worker_error') or f'GPU test worker stopped during {active} (exit {status})')
    checks = report['checks']
    passed = sum(c['status'] == 'passed' for c in checks)
    failed = sum(c['status'] == 'failed' for c in checks)
    skipped = sum(c['status'] == 'skipped' for c in checks)
    print(f'GPU tests | {passed} passed | {failed} failed | {skipped} skipped', flush=True)
    if failed or not passed:
        raise RuntimeError('Hardware regressions failed.' if failed else 'No hardware check completed.')
    if skipped:
        print('GPU tests | PARTIAL: skipped checks were not verified on this host.', flush=True)
    return 'partial' if skipped else 'passed'


def main(argv):
    parser = argparse.ArgumentParser(prog='kai doctor', description=__doc__)
    add_option(parser)
    parser.add_argument('--budget-seconds', type=int, help='optional total including startup (default: no total limit)')
    parser.add_argument('--timeout', type=int, default=900,
                        help='maximum seconds without a new check progress record (default 900)')
    parser.add_argument('--output', '--json', dest='output', type=Path, metavar='FILE',
                        help='save the completed checks, skips and any failures')
    args = parser.parse_args(argv)
    if args.budget_seconds is not None and args.budget_seconds < 1:
        parser.error('--budget-seconds must be positive')
    if args.timeout < 1:
        parser.error('--timeout must be positive')
    if len(args.gpu_tests) != len(set(args.gpu_tests)):
        parser.error('Each GPU test group can be requested once')
    report = acceptance.new_report(args, argv)
    try:
        result = execute(args, report)
    except (OSError, RuntimeError, ValueError) as error:
        acceptance.record_failure(report, error)
        result = 'failed'
    acceptance.finish(report, result)
    if args.output:
        try:
            acceptance.write_report(args.output, report)
        except OSError as error:
            parser.exit(1, f'Could not write doctor report: {error}\n')
        print(f'Doctor report: {args.output}', flush=True)
    if result == 'failed':
        parser.exit(1, report['error']['message'] + '\n')
    return report
