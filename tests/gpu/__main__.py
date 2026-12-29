"""Child process for explicit hardware checks. Never used by CPU test discovery."""
from importlib import import_module
from pathlib import Path
import sys
from time import perf_counter
import unittest

from training import acceptance
from training.diagnostics.gpu_suite import GROUPS


class Results(unittest.TestResult):
    """Publish one record per test, including failed subtests and setup errors."""

    def __init__(self, path, report):
        super().__init__()
        self.path = path
        self.report = report
        self.current = None

    def publish(self):
        acceptance.write_report(self.path, self.report)

    def startTest(self, test):
        super().startTest(test)
        self.started = perf_counter()
        self.current = test.id().removeprefix('tests.gpu.')
        self.report['active'] = self.current
        self.issue = None
        self.publish()
        print(f'  RUN  | {self.current}', flush=True)

    def _record(self, name, status, reason='', seconds=0.):
        entry = dict(name=name, status=status, duration_seconds=seconds)
        if reason:
            entry['detail'] = reason[-2400:]
        self.report['checks'].append(entry)
        self.report['active'] = None
        self.publish()
        print(f'  {status.upper()} | {name} | {seconds:.2f}s', flush=True)
        if reason:
            print(entry['detail'], flush=True)

    def _issue(self, test, status, reason):
        if self.current is None:
            # setUpClass and tearDownClass failures have no start/stop events.
            self._record(str(test), status, reason)
        elif self.issue is None or status == 'failed':
            self.issue = (status, reason)

    def addError(self, test, err):
        super().addError(test, err)
        self._issue(test, 'failed', self.errors[-1][1])

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self._issue(test, 'failed', self.failures[-1][1])

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self._issue(test, 'skipped', reason)

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            self._issue(test, 'failed', f'{subtest} | {err[0].__name__} | {err[1]}')

    def stopTest(self, test):
        status, reason = self.issue or ('passed', '')
        self._record(self.current, status, reason, perf_counter() - self.started)
        self.current = None
        super().stopTest(test)


def run_groups(path, report, groups, *, load=import_module):
    for group in groups:
        if group not in GROUPS:
            raise ValueError(f'Unknown GPU test group {group}')
        report['active'] = group
        result = Results(path, report)
        result.publish()
        suite = unittest.TestLoader().loadTestsFromModule(load('tests.gpu.' + group))
        if not suite.countTestCases():
            raise RuntimeError(f'No checks found in GPU group {group}')
        suite.run(result)
    report.update(complete=True, active=None)
    acceptance.write_report(path, report)


def main(path, groups):
    report = dict(checks=[], active='CUDA initialization', complete=False)
    acceptance.write_report(path, report)
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('No CUDA GPUs visible. Run kai doctor --gpu-tests on the GPU host.')
        devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        report['environment'] = dict(devices=devices, torch=str(torch.__version__), cuda=torch.version.cuda)
        print(f"CUDA {torch.version.cuda} | PyTorch {torch.__version__} | {', '.join(devices)}", flush=True)
        torch.set_num_threads(1)
        run_groups(path, report, groups)
    except Exception as exc:
        report['worker_error'] = f"{report['active']} | {type(exc).__name__} | {exc}"
        acceptance.write_report(path, report)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main(Path(sys.argv[1]), sys.argv[2:]))
