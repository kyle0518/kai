"""CPU-only checks for optional Liger trials and their memory screen."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training import plan_benchmark, plan_memory, plan_search, plan_training

from .test_plan_autotune import plan


@pytest.mark.parametrize('options,enabled', [
    ({}, True), (dict(compare_fused=False), False), (dict(stage='sft'), False),
    (dict(goal='fit'), False), (dict(no_benchmark=True), False), (dict(mixed_precision='fp16'), False),
    (dict(loss_backend='standard'), False), (dict(loss_backend='chunked'), False),
    (dict(logit_chunk_size=256), False), (dict(logit_chunk_size='auto'), True),
    (dict(loss_backend='standard', compare_fused=True), True),
])
def test_optional_fused_scope(options, enabled):
    args = SimpleNamespace(**dict({'goal': 'throughput', 'stage': 'cpt'}, **options))
    assert plan_search.compare_fused(args) is enabled


@pytest.mark.parametrize('tokens,hidden,vocab,expected', [
    (2048, 1024, 248320, 16), (4096, 2048, 248320, 64), (9, 8, 8, 9), (1, 8, 320, 1),
])
def test_liger_default_tiles(tokens, hidden, vocab, expected):
    assert plan_memory.liger_tile_rows(tokens, hidden, vocab) == expected


def test_tiled_estimate_only_used_with_cpt_measurement():
    from .test_plan_training import PlanTests, card

    model = dict(PlanTests.budget, linear_ce=dict(backend='fused', liger_version='fixture'))

    def peak(stage='cpt', goal='throughput', measure=True, depth=0):
        return next(plan_training.layouts(
            [card(0, 64)], dict(model, mtp_depth=depth), goal=goal, stage=stage, optimizer='adafactor',
            nccl=False, batch_size=1, max_length=4096, measure=measure)).peaks[0].backward

    conservative = peak(measure=False)
    assert peak(goal='fit') == peak(stage='sft') == conservative
    assert peak() + 6 * plan_memory.GIB < conservative
    assert peak(depth=2) >= peak() + 2 * 4 * model['shape'].head_elements


@pytest.mark.parametrize('failure', [None, 'failed', 'oom', 'insufficient_vram'])
def test_measured_fused_only_wins_when_usable(tmp_path, monkeypatch, failure):
    inventory = Mock(return_value=dict(installed=True, version='fixture', reason=None))
    monkeypatch.setattr(plan_search.ce, 'fused_availability', inventory)

    def speed(payload):
        if payload['linear_ce']['backend'] != 'fused':
            return 100
        if failure == 'insufficient_vram':
            return dict(rate=300, measured_peak_bytes=[64 * plan_memory.GIB] * len(payload['workload']['ranks']))
        return dict(status=failure, error='simulated') if failure else 300

    report, calls = plan(tmp_path, monkeypatch, speed, '--loss-backend', 'auto', '--batch-size', '1')
    inventory.assert_called_once_with()
    assert {p['linear_ce']['backend'] for p in calls} == {'standard', 'chunked', 'streamed', 'fused'}
    assert ('--loss-backend fused' in report['recommended_usage']) == (failure is None)
    assert all(row['status'] == (failure or 'passed') for row in report['benchmark']['runs']
               if row['linear_ce']['backend'] == 'fused')


def test_missing_optional_dependency_and_explicit_opt_out(tmp_path, monkeypatch, capsys):
    inventory = Mock(return_value=dict(installed=False, reason='liger-kernel is not installed'))
    monkeypatch.setattr(plan_search.ce, 'fused_availability', inventory)
    report, calls = plan(tmp_path, monkeypatch, lambda p: 100, '--loss-backend', 'auto')
    assert all(p['linear_ce']['backend'] != 'fused' for p in calls)
    plan_training.print_report(report)
    assert 'Liger fused CE skipped | liger-kernel is not installed' in capsys.readouterr().out
    report, _ = plan(tmp_path, monkeypatch, lambda p: 100, '--loss-backend', 'auto', '--no-compare-fused')
    assert 'fused_ce' not in report
    inventory.assert_called_once_with()


def test_fused_worker_must_report_measured_memory(monkeypatch):
    from .test_plan_training import card

    marker = plan_benchmark.MARKER + '{"tokens_per_step": 2048, "step_seconds": [1.5, 2.5]}'
    process = SimpleNamespace(returncode=0, communicate=lambda **_: (marker, None))
    monkeypatch.setattr(plan_benchmark.subprocess, 'Popen', Mock(return_value=process))
    layout = plan_training.Layout('single', (card(0, 16),), ())
    row = plan_benchmark.worker_command(layout, '0', payload=dict(parameters=1000, linear_ce=dict(backend='fused')))
    assert row['status'] == 'failed' and 'VRAM peak' in row['error']
