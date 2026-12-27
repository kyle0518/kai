"""The short race screens candidates. Only equal full updates can settle a close race."""
import pytest

from training import plan_training
from .test_plan_autotune import plan


def race(p):
    if p['mode'] == 'ddp':
        return 130 if p['workload']['examples'] < 16 else 112
    if p['mode'] == 'fsdp2':
        return 125 if p['workload']['examples'] < 16 else 145
    return 62


@pytest.mark.parametrize('prepared', [True, False])
def test_full_training_update_can_reverse_order(tmp_path, monkeypatch, capsys, prepared):
    doc, calls = plan(tmp_path, monkeypatch, race, '--batch-size', '1', '--benchmark-cache', str(tmp_path),
                      prepared=prepared, lengths=[31, 63, 52, 16] * 40)
    b = doc['benchmark']
    assert doc['parallelism'] == 'fsdp2' and b['recheck'] == 'order_reversed'
    assert doc['trial_global_batch_size'] == doc['global_batch_size'] == 16
    assert b['full_update']['status'] == 'measured' and 'batch_warning' not in doc
    assert b['microbatches_per_step'] == doc['gradient_accumulation'] == 8
    rows = [r for r in b['runs'] if not r['screening_only']]
    assert {r['mode'] for r in rows} == {'ddp', 'fsdp2'}
    assert all(r['screening_examples'] == 4 and len(r['step_seconds']) == 3 for r in rows)
    assert all(r['trial_supervised_tokens'] == r['supervised_tokens'] == b['full_update']['supervised_tokens']
               for r in rows)
    assert all(r['trial_global_batch_size'] == 4 for r in b['runs'] if r['screening_only'])
    full = [p for p in calls if p['workload']['examples'] == 16]
    assert [p['mode'] for p in full[:2]] == ['fsdp2', 'ddp']
    expected = full[0]['workload']['ranks']
    assert all(p['workload']['ranks'] == expected and 'benchmark_cache' not in p for p in full)
    assert all(p['microbatches'] == len(expected[0]) == 8 for p in full)
    assert '--gradient-accumulation 8' in doc['recommended_usage']
    capsys.readouterr()
    plan_training.print_report(doc)
    text = capsys.readouterr().out
    assert 'Full update | 16 examples' in text and 'screen only' in text
    assert 'Trial uses 2 microbatches' not in text and 'Single GPU baseline' not in text


def test_explicit_global_batch_already_timed(tmp_path, monkeypatch):
    doc, calls = plan(tmp_path, monkeypatch, race, '--global-batch-size', '16')
    assert all(p['workload']['examples'] == 16 for p in calls)
    assert 'full_update' not in doc['benchmark']


def test_no_partial_promotion_when_budget_is_too_small(tmp_path, monkeypatch):
    doc, calls = plan(tmp_path, monkeypatch, race, '--batch-size', '1', '--budget-seconds', '60', seconds=6)
    assert doc['benchmark']['full_update']['status'] == 'skipped'
    assert all(p['workload']['examples'] == 4 and p['end_by'] <= 160 for p in calls)
    assert doc['trial_global_batch_size'] == 4 and doc['global_batch_size'] == 16


@pytest.mark.parametrize('failure', ['oom', 'unmatched', 'timeout'])
def test_half_pair_never_mixes_short_and_full_timings(tmp_path, monkeypatch, failure):
    def speed(p):
        if p['mode'] == 'ddp' and p['workload']['examples'] == 16:
            if failure == 'unmatched':
                return dict(rate=999, supervised_tokens=1)
            return dict(status=failure, budget_exhausted=failure == 'timeout')
        return race(p)

    doc, _ = plan(tmp_path, monkeypatch, speed, '--batch-size', '1')
    b = doc['benchmark']
    assert b['full_update']['status'] == 'incomplete'
    assert doc['trial_global_batch_size'] == 4
    assert all(r['trial_global_batch_size'] == 4 for r in b['runs'])
    assert all(r['tokens_per_second'] < 140 for r in b['runs'])
    if failure != 'timeout':
        assert doc['parallelism'] == 'fsdp2'
        assert next(r for r in b['runs'] if r['mode'] == 'ddp')['status'] == failure


def test_small_dataset_never_repeats_rows_to_manufacture_a_full_batch(tmp_path, monkeypatch):
    doc, calls = plan(tmp_path, monkeypatch, race, '--batch-size', '1', lengths=[63] * 9)
    assert doc['benchmark']['full_update']['reason'] == 'too few training rows'
    assert all(p['workload']['examples'] == 4 for p in calls)
