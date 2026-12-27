"""Use a deterministic clock to exercise real cold startup and watchdog logic."""
from types import SimpleNamespace as NS
import json
import subprocess

import pytest

from training import plan_benchmark, update_stream
from training.benchmarking import warmup as verify_warmup


def simulate(monkeypatch, *, limit, events, finish=999, deadline=300):
    now = [6.]
    monkeypatch.setattr(plan_benchmark, 'perf_counter', lambda: now[0])

    def poll(timeout):
        now[0] = min(finish, now[0] + timeout)
        output = ''.join(plan_benchmark.PHASE_MARKER + json.dumps(
            dict(name=stage, at=stamp, completed=step, timing=step == 1)) + '\n'
            for stamp, stage, step in events if stamp <= now[0])
        if now[0] == finish:
            return output, ''
        raise subprocess.TimeoutExpired('trial', timeout, output=output.encode())

    _, failure = plan_benchmark.wait_for_trial(NS(communicate=poll), lambda: None, started=6.,
                                               startup_timeout=120, warmup_limit=limit, timeout=120, end_by=deadline)
    return now[0], failure


def test_120s_is_extended_only_when_cuda_warmup_is_under_way(monkeypatch):
    args = NS(_auto_timeout=True, device='cuda', timeout=120)
    limit = verify_warmup.limit(args, 294.)
    assert limit == 205 and verify_warmup.limit(args, 600.) == 240
    assert verify_warmup.limit(args, 140.) is None
    events = [(18., 'Installing kernels', None), (30., 'Warmup | forward + loss', 0),
              (150., 'Warmup | backward', 0), (158., 'timing', 1)]
    assert simulate(monkeypatch, limit=limit, events=events, finish=186.) == (186., None)
    # A new microbatch does not restart the clock.
    stamp, failure = simulate(monkeypatch, limit=limit, events=events[:-1])
    assert stamp == 211. and failure['timeout_phase'] == 'startup'
    assert '205s' in failure['error'] and failure['last_stage'] == 'Warmup | backward'
    stamp, failure = simulate(monkeypatch, limit=limit, events=events[:1])
    assert stamp == 126. and failure['last_stage'] == 'Installing kernels'
    args._auto_timeout = False
    assert verify_warmup.limit(args, 294.) is None
    stamp, failure = simulate(monkeypatch, limit=None, events=events)
    assert stamp == 126. and '120s' in failure['error']


def test_warmup_cannot_override_a_reserved_deadline_or_measurement_limit(monkeypatch):
    events = [(20., 'Warmup', 0), (144., 'Measuring', 1)]
    stamp, failure = simulate(monkeypatch, limit=205, events=events, deadline=137.)
    assert stamp == 137. and failure['budget_exhausted']
    stamp, failure = simulate(monkeypatch, limit=205, events=events)
    assert stamp == 264. and failure['timeout_phase'] == 'measurement'
    assert not failure['budget_exhausted']


def test_only_warmup_spans_are_reported_even_on_failure():
    messages = []
    payload = dict(microbatches=2, linear_ce=dict(backend='chunked'), fused_ops='torch')
    hw = dict(gdn_kernel_dispatch=[dict(backend='torch')])
    with pytest.raises(ValueError):
        with verify_warmup.progress(lambda label, **kw: messages.append((label, kw)), payload, hw):
            for name in ('forward_loss', 'backward', 'forward_loss', 'optimizer'):
                with update_stream.span(name):
                    pass
            raise ValueError
    with update_stream.span('backward'):
        pass
    assert len(messages) == 4 and all(kw == {'completed': 0} for _, kw in messages)
    assert 'forward + loss | microbatch 2/2 | CE chunked | ops torch | compile off | GDN torch' in messages[2][0]
