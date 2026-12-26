"""Exercise the real Plan/Verify launcher with idle, detached stand-ins for GPU ranks."""
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest


# torchrun and its ranks have different sessions. A group signal to the
# launcher alone cannot reach these ranks. They also inherit the output pipe.
LAUNCHER = """
import os, signal, subprocess, sys, time
from pathlib import Path
Path('launcher').write_text(str(os.getpid()))
for number in range(2):
    subprocess.Popen([sys.executable, '-c',
        "import os, signal, sys, time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "Path('rank' + sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)",
        str(number)], start_new_session=True)
while not all(Path('rank' + str(n)).exists() for n in range(2)):
    time.sleep(.01)
print('KAI_PLAN_BENCHMARK_PHASE {"name":"ready"}', flush=True)
if os.environ['CASE'] == 'launcher_exit':
    sys.exit(3)
time.sleep(30)
"""

DRIVER = """
import os, sys, time
from pathlib import Path
from types import SimpleNamespace
from training import plan_benchmark as bench
bench.ROOT = Path(sys.argv[1])
bench.POLL_SECONDS = .05

def progress(name, **kwargs):
    if name == 'ready' and os.environ['CASE'] == 'callback':
        raise KeyboardInterrupt
    if name == 'ready' and os.environ['CASE'] == 'blocked':
        time.sleep(5)

result = bench.worker_command(SimpleNamespace(mode='ddp', cards=[0, 1]), '',
                              payload={}, timeout=.5,
                              startup_timeout=1 if os.environ['CASE'] in ('timeout', 'blocked') else 20,
                              show_progress=progress)
print(result['status'], flush=True)
"""


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


@unittest.skipUnless(sys.platform == 'linux', 'Linux GPU launcher')
class TrialCleanupTests(unittest.TestCase):
    def exercise(self, case, sig=None):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / 'torch' / 'distributed'
            package.mkdir(parents=True)
            (package.parent / '__init__.py').touch()
            (package / '__init__.py').touch()
            (package / 'run.py').write_text(LAUNCHER)
            driver = subprocess.Popen([sys.executable, '-c', DRIVER, tmp],
                                      cwd=Path(__file__).resolve().parents[1],
                                      env=dict(os.environ, CASE=case), text=True,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            records = [root / name for name in ('launcher', 'rank0', 'rank1')]
            try:
                deadline = time.monotonic() + 5
                while not all(p.exists() and p.stat().st_size for p in records):
                    if driver.poll() is not None or time.monotonic() > deadline:
                        self.fail('trial failed to start')
                    time.sleep(.01)
                pids = [int(p.read_text()) for p in records]
                if sig:
                    driver.send_signal(sig)
                if case == 'blocked':
                    # The parent is still inside its callback. The independent
                    # watchdog must reclaim both ranks without its help.
                    deadline = time.monotonic() + 4.5
                    while any(map(alive, pids)) and time.monotonic() < deadline:
                        time.sleep(.02)
                    self.assertIsNone(driver.poll())
                    self.assertFalse(any(map(alive, pids)))
                output, _ = driver.communicate(timeout=8)
                if case in ('timeout', 'blocked'):
                    self.assertEqual(output.strip(), 'timeout')
                if case == 'launcher_exit':
                    self.assertEqual(output.strip(), 'failed')
                if case == 'callback':
                    self.assertIn('KeyboardInterrupt', output)
                deadline = time.monotonic() + 2
                while any(map(alive, pids)) and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertFalse([pid for pid in pids if alive(pid)], case)
            finally:
                driver.kill()
                driver.wait(timeout=2)
                driver.stdout.close()
                for path in records:
                    if path.exists() and path.stat().st_size:
                        pid = int(path.read_text())
                        try:
                            # Limit fixture cleanup to this unique scratch directory.
                            if Path(f'/proc/{pid}/cwd').resolve(strict=True) == root:
                                os.kill(pid, signal.SIGKILL)
                        except (FileNotFoundError, ProcessLookupError):
                            pass

    def test_stopped_plan(self):
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
            with self.subTest(sig=sig):
                self.exercise('stop', sig)

    def test_deadline(self):
        self.exercise('timeout')

    def test_cancel_from_progress(self):
        self.exercise('callback')

    def test_blocked_parent(self):
        self.exercise('blocked')

    def test_launcher_exit(self):
        self.exercise('launcher_exit')
