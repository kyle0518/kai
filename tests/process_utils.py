"""Subprocess helpers for tests that launch process trees such as torchrun."""
from __future__ import annotations

import os
import signal
import subprocess


def run_command(args, *, cwd=None, env=None, text=True, capture_output=True, timeout=None):
    """Run a command in its own session and kill the whole tree on timeout.

    ``subprocess.run(timeout=...)`` only terminates its direct child.  A timed
    out torchrun can otherwise leave rank workers alive and poison later tests
    with open ports, CPU load, and stale process groups.
    """
    popen_options = {'start_new_session': True} if os.name == 'posix' else {}
    process = subprocess.Popen(
        args,
        cwd=cwd,
        env=env,
        text=text,
        stdout=subprocess.PIPE if capture_output else None,
        stderr=subprocess.PIPE if capture_output else None,
        **popen_options,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except BaseException as error:
        # torchrun workers call setsid(), so killing only the direct child's
        # process group can leave detached ranks alive (and holding the output
        # pipes open). Capture the tree before killing the parent, then kill
        # every descendant as well.
        descendants = []
        try:
            import psutil
            descendants = psutil.Process(process.pid).children(recursive=True)
        except Exception:
            pass
        try:
            if os.name == 'posix':
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
        for child in descendants:
            try:
                child.kill()
            except Exception:
                pass
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            # A detached descendant may still hold a pipe open after a race.
            # Do not let diagnostics turn a timeout into a second hang.
            for stream in (process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
            process.wait()
            empty = '' if text else b''
            stdout = stderr = empty
        if isinstance(error, subprocess.TimeoutExpired):
            raise subprocess.TimeoutExpired(
                process.args, timeout, output=stdout, stderr=stderr) from error
        raise
    return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
