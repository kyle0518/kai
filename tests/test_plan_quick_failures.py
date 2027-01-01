"""Quick Plan must avoid weak safety ties and duplicate failed cold launches."""
from collections import Counter
from dataclasses import replace

import pytest

from training import host_memory, plan_search
from training.plan_memory import GIB, Peak
from training.planning import batch_search
from training.planning.failure_search import FailureSearch
from training.planning.layouts import Layout
from training.planning.quick_search import near_tie
from .test_plan_hierarchy import t4_plan
from .test_plan_training import card


def prototype():
    return Layout('single', (card(0, 24),), (Peak(8*GIB, 10*GIB, GIB),),
                  batches=batch_search.Batches(1), linear_ce=dict(backend='standard'))


def test_high_jitter_does_not_promote_far_slower_memory_recipe():
    fast = prototype()
    safer = replace(fast, peaks=(Peak(4*GIB, 5*GIB, GIB),),
                    linear_ce=dict(backend='chunked', chunk_size=128))
    def observed(rate, times, peak):
        return dict(status='passed', tokens_per_second=rate, step_seconds=times,
                    measured_peak_bytes=[peak*GIB], startup_peak_bytes=[peak*GIB])
    rows = [observed(200., [2., 8.], 20), observed(120., [5., 12.], 5)]
    assert not near_tie(*rows)
    winner, decision = plan_search.select_trial([fast, safer], rows, quick=True)
    assert winner == fast and decision == 'noisy' and rows[0]['selected']
    # The bounded safety tie still applies if the recipes are genuinely close.
    rows = [observed(200., [5., 5.], 20), observed(198., [5.05, 5.05], 5)]
    winner, decision = plan_search.select_trial([fast, safer], rows, quick=True)
    assert winner == safer and decision == 'near_tie'


def test_failure_ledger_shares_allowance_across_backup_sources_and_preserves_new_paths():
    base = prototype()
    trial = FailureSearch(requested_ce=('streamed',))
    trial.observe(base, dict(status='oom'))
    # An unused activation menu is not a different executed recipe.
    duplicate = replace(base, activation_options=(('off', base.peaks),))
    assert trial.reason(duplicate) == 'identical execution path already failed'
    alternate = replace(base, linear_ce=dict(backend='chunked', chunk_size=128))
    assert trial.allow(alternate)
    trial.observe(alternate, dict(status='timeout', timeout_phase='startup'))
    # A generic startup timeout does not prove the prerequisite is shared.
    another = replace(alternate, activation_checkpointing='off')
    assert trial.allow(another)
    trial.observe(another, dict(status='timeout', timeout_phase='startup'))
    # An explicit segmented runtime is a different executed path, but its
    # failure consumes the same strategy's actual cold worker allowance.
    override = {'varlen_attention': 'segmented'}
    assert trial.allow(another, override=override)
    trial.observe(another, dict(status='failed'), override=override)
    assert not trial.allow(replace(another, activation_checkpointing='mixer'))
    independent = replace(base, cards=(card(1, 25),))
    assert trial.allow(independent)
    explicit = replace(base, linear_ce=dict(backend='streamed', chunk_size=64))
    assert trial.allow(explicit)
    trial.observe(explicit, dict(status='failed'))
    assert not trial.allow(replace(explicit, linear_ce=dict(backend='streamed', chunk_size=32)))


def test_shared_prerequisite_is_not_an_optional_kernel_failure():
    base = prototype()
    alt = replace(base, activation_checkpointing='off')
    third = replace(base, activation_checkpointing='mixer')
    required = FailureSearch()
    missing = dict(status='failed', detail="ModuleNotFoundError: No module named 'transformers'")
    required.observe(base, missing)
    assert required.allow(alt)
    required.observe(alt, missing)
    assert not required.allow(third)
    assert required.allow(replace(third, cards=(card(1, 25),)))
    optional = FailureSearch()
    missing_flash = dict(status='failed', detail="ModuleNotFoundError: No module named 'flash_attn'")
    optional.observe(base, missing_flash)
    optional.observe(alt, missing_flash)
    assert optional.allow(third)


@pytest.mark.parametrize('kai', [False, True])
def test_all_failed_quick_launch_bound_vs_thorough_with_full_hardware(tmp_path, monkeypatch, capsys, kai):
    # The planner uses the real 0.8B meta-model, but returns simulated worker
    # failures. Fix host RAM explicitly; host pressure must not make this
    # regression accidentally omit sharded families.
    monkeypatch.setattr(host_memory, 'available_bytes', lambda: 64*GIB)
    quick_dir, thorough_dir = tmp_path/'quick', tmp_path/'thorough'
    quick_dir.mkdir()
    thorough_dir.mkdir()
    doc, quick = t4_plan(quick_dir, monkeypatch, kai, fail=True, search='quick')
    other, thorough = t4_plan(thorough_dir, monkeypatch, kai, fail=True, search='thorough')
    capsys.readouterr()
    report = doc['benchmark']
    counts = Counter(batch_search.strategy(layout) for layout, _ in quick)
    failures = report['search']['quick']['failure_rescue']
    with capsys.disabled():
        print('KAI' if kai else 'Dense', 'all-failed:', len(quick), 'quick vs', len(thorough),
              'thorough; max failed launches/family', max(counts.values()))
    assert not doc['recommendation'] and not other['recommendation']
    assert report['budget_seconds'] is None
    assert all(p['end_by'] is None for _, p in quick)
    assert {layout.mode for layout, _ in quick} >= {'single', 'split', 'fsdp2'}
    assert len(quick) < len(thorough)
    assert max(counts.values()) <= 1 + batch_search.RESCUE_PER_STRATEGY
    assert failures['failures'] == len(quick) == report['workers_launched']
    assert failures['deferred']


def test_repeated_shared_worker_failure_still_checks_independent_family(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(host_memory, 'available_bytes', lambda: 64*GIB)
    def fail(layout, payload, row):
        return dict(status='failed', detail="ModuleNotFoundError: No module named 'transformers'")
    doc, calls = t4_plan(tmp_path, monkeypatch, True, search='quick', override=fail)
    capsys.readouterr()
    failures = doc['benchmark']['search']['quick']['failure_rescue']
    counts = Counter(batch_search.strategy(layout) for layout, _ in calls)
    assert not doc['recommendation']
    assert len(counts) >= 3 and max(counts.values()) <= 2
    assert failures['shared_prerequisite_strategies'] >= 1
    assert failures['failures'] == len(calls)
