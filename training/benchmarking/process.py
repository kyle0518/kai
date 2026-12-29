"""Run supervised single-host workers without inheriting a distributed job."""
import os
import math
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter

from ..trial_guard import IDLE_TIMEOUT_EXIT, ProgressWatch


ROOT = Path(__file__).resolve().parents[2]
GUARDED = sys.platform == 'linux'


def environment(visible=None):
    env = dict(os.environ)
    for key in ('LOCAL_RANK', 'RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
                'MASTER_ADDR', 'MASTER_PORT', 'TORCHELASTIC_RUN_ID'):
        env.pop(key, None)
    if visible is not None:
        env['CUDA_VISIBLE_DEVICES'] = visible
    env.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    return env


def supervised(command, deadline, *, progress_path=None, idle_timeout=None):
    if not GUARDED:
        return command
    guard = ROOT / 'training/trial_guard.py'
    prefix = [sys.executable, str(guard), str(os.getpid()), str(deadline)]
    if progress_path is not None:
        prefix.extend(('--idle-seconds', str(idle_timeout), '--progress-file', str(progress_path), '--'))
    return [*prefix, *command]


def stop(worker):
    """Let the guard reap torchrun's separate rank sessions before returning."""
    try:
        if GUARDED:
            worker.terminate()
        else:
            os.killpg(worker.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        return worker.communicate(timeout=5)[0]
    except subprocess.TimeoutExpired as error:
        raise RuntimeError('Trial cleanup did not finish within 5s. Stopping further trials. '
                           'Check nvidia-smi before retrying.') from error


def run_live(command, *, deadline, progress_path=None, idle_timeout=None):
    """Keep an optional total deadline and an independent progress watchdog."""
    deadline = math.inf if deadline is None else deadline
    started = perf_counter()
    if deadline <= started:
        return 124
    watch = (ProgressWatch(progress_path, idle_timeout, started) if progress_path is not None else None)
    # Give the independently supervised guard a small cleanup grace beyond
    # the parent's idle detection; the total budget is still absolute.
    guarded_idle = idle_timeout + 2 if watch is not None else None
    worker = subprocess.Popen(supervised(command, deadline, progress_path=progress_path,
                                         idle_timeout=guarded_idle),
                              cwd=ROOT, env=environment(), start_new_session=True)
    try:
        if watch is None:
            if math.isinf(deadline):
                return worker.wait()
            try:
                return worker.wait(timeout=max(0., deadline - perf_counter()) + (1. if GUARDED else 0.))
            except subprocess.TimeoutExpired:
                return 124
        while True:
            now = perf_counter()
            if now >= deadline:
                return 124
            if watch.expired(now):
                return IDLE_TIMEOUT_EXIT
            try:
                return worker.wait(timeout=min(.25, deadline - now, watch.deadline - now))
            except subprocess.TimeoutExpired:
                continue
    finally:
        if worker.returncode is None:
            stop(worker)
