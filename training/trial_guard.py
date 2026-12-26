"""Linux lifetime guard for one Plan/Verify trial. Never imports torch or opens CUDA."""
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


PR_SET_CHILD_SUBREAPER = 36
CHILDREN = Path('/proc/thread-self/children')


def adopt_orphans():
    # torchrun starts a new session for each rank. As the nearest subreaper
    # we inherit them if torchrun exits, including on SIGKILL or a crash.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f'Cannot supervise benchmark workers: {os.strerror(err)}')
    CHILDREN.read_text()  # Require access before launching any GPU work.


def drain():
    # Only direct children of this single-threaded guard are signalled.
    # Reap first, then rescan as each dead parent's children are adopted.
    # A PID cannot be reused until we reap it. Never match by command name.
    while True:
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        except ChildProcessError:
            return
        for pid in CHILDREN.read_text().split():
            try:
                os.kill(int(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(.01)


def supervise(owner, deadline, command):
    cancelled = False

    def cancel(signum, frame):
        nonlocal cancelled
        cancelled = True

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, cancel)
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    adopt_orphans()
    if cancelled or os.getppid() != owner or time.perf_counter() >= deadline:
        return 1
    launcher = subprocess.Popen(command, stdin=subprocess.DEVNULL)
    try:
        while launcher.poll() is None:
            # The CLI may be killed without running any Python cleanup.
            if cancelled or os.getppid() != owner:
                return 1
            if time.perf_counter() >= deadline:
                return 124
            time.sleep(.1)
        return launcher.returncode
    finally:
        # Reap the Popen child through its owner, then drain adopted workers.
        if launcher.poll() is None:
            launcher.kill()
            launcher.wait()
        drain()


if __name__ == '__main__':
    code = supervise(int(sys.argv[1]), float(sys.argv[2]), sys.argv[3:])
    if code == -signal.SIGKILL:
        # Preserve the worker's termination status for the planner.
        os.kill(os.getpid(), signal.SIGKILL)
    sys.exit(code if code >= 0 else 128 - code)
