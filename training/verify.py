"""Run isolated, matched training updates on the target machine. No model weights required."""
import json
from time import perf_counter

from .benchmarking.checks import sample_gradients
from .verification import options
from .verification.budget import end_time, setup_budget
from .verification.devices import cuda_setup, default_precision, mp_setup
from .verification.evidence import compare
from .verification.recipe import GROUP_FOCUS, SINGLE_SEQUENCE
from .verification.workload import padded_positions, prepared_shapes, shapes, spec_for

__all__ = ['main', 'run', 'compare', 'sample_gradients', 'setup_budget', 'default_precision', 'cuda_setup',
           'mp_setup', 'padded_positions', 'prepared_shapes', 'shapes', 'spec_for', 'GROUP_FOCUS', 'SINGLE_SEQUENCE']


def run(args, torch):
    """Wire the CLI to the clock, snapshot and isolated worker implementation."""
    from . import plan_benchmark
    from .benchmarking.weights import snapshot
    from .verification import experiment, gdn, suite
    from .verification.runner import Runner

    if getattr(args, 'focus', None) == 'gdn':
        return gdn.run(args, torch, worker=plan_benchmark.worker_command, clock=perf_counter)
    with snapshot() as path:
        spec, report = experiment.prepare(args, torch, clock=perf_counter)
        runner = Runner(spec, report, plan_benchmark.worker_command, perf_counter, path)
        from .verification import parallel
        if parallel.eligible(args, spec):
            return parallel.run(runner, args, torch)
        return suite.run(runner)


def main(argv=None):
    started = perf_counter()
    p, args = options.parse(argv, started=started, description=__doc__)
    from .verification import selection
    if args.list_trials:
        selection.listing(args)
        return
    try:
        with setup_budget(end_time(args), clock=perf_counter):
            import torch
        result = run(args, torch)
        if 'benefit_diagnostics' not in result:
            from .verification.benefits import print_summary
            print_summary(result)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            with args.json.open('x', encoding='utf-8') as file:
                json.dump(result, file, indent=2, allow_nan=False)
    except (RuntimeError, ValueError, OSError) as error:
        p.error(str(error))
    if not result['ok']:
        raise SystemExit(1)
    return result
