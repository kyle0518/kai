"""Run supervised single-host workers without inheriting a distributed job."""
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter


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


def supervised(command, deadline):
    if not GUARDED:
        return command
    guard = ROOT / 'training/trial_guard.py'
    return [sys.executable, str(guard), str(os.getpid()), str(deadline), *command]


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


def run_live(command, *, deadline):
    """Inherit the terminal for diagnostics and keep one absolute end time."""
    if deadline <= perf_counter():
        return 124
    worker = subprocess.Popen(supervised(command, deadline), cwd=ROOT, env=environment(), start_new_session=True)
    try:
        return worker.wait(timeout=max(0., deadline - perf_counter()) + (1. if GUARDED else 0.))
    except subprocess.TimeoutExpired:
        return 124
    finally:
        if worker.returncode is None:
            stop(worker)
