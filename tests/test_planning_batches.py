"""CPU tests for matched batching trials, selection and checkpoint replay."""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from training import cli, data_cache_compat, plan_benchmark, plan_eta, plan_training, token_batching
from training.engine.policy import resolve_batching_args
from training.planning import batch_search
from training.verify import padded_positions, spec_for


@pytest.mark.parametrize('prepared', [False, True])
def test_cpt_context_search_reads_documents_once_and_preserves_eod(tmp_path, monkeypatch, prepared):
    from array import array
    from unittest.mock import Mock
    from training import cpt_tokens, prepare_stage, qwen
    from training.planning.batching import batching_lengths

    (tmp_path / 'train.jsonl').write_text('{"text":"1234567"}\n{"text":"12345678"}\n')
    tokenizer = NS(model_max_length=17, encode=Mock(side_effect=lambda text, **_: [1] * len(text)))
    load = Mock(return_value=tokenizer)
    index = NS(offsets=array('Q', [0, 7, 15]))
    lookup = Mock(return_value=(None, index, None) if prepared else None)
    monkeypatch.setattr(qwen, 'load_tokenizer', load)
    monkeypatch.setattr(cpt_tokens, 'load', lookup)
    monkeypatch.setattr(cpt_tokens, '_eod', lambda _: 0)
    monkeypatch.setattr(prepare_stage, 'verify', lambda *_: None)
    args = NS(stage='cpt', model='fixture', data=tmp_path, _kai_cpt_offsets={})
    for size, expected in [(17, [8, 9]), (9, [8, 8, 1]), (5, [4, 4, 4, 4, 1])]:
        lengths, targets = batching_lengths(args, 'v1', max_length=size)
        assert list(targets) == expected and sum(targets) == 17
        assert list(lengths) == [n + 1 for n in expected]
    with pytest.raises(ValueError, match='tokenizer limit'):
        batching_lengths(args, 'v1', max_length=18)
    assert load.call_count == lookup.call_count == 1
    assert tokenizer.encode.call_count == (0 if prepared else 2)
    batching_lengths(args, 'v2', max_length=5)
    assert load.call_count == lookup.call_count == 2
    assert list(tmp_path.iterdir()) == [tmp_path / 'train.jsonl']


def test_length_buckets_bound_physical_work_and_preserve_long_rows():
    lengths = [129, 80, 80, 32, 32, 16, 8, 8, 8, 8, 1, 1]
    rows = [[i, n + 1, n] for i, n in enumerate(lengths)]
    from training.variable import pack_indices
    legacy = sum(len(b) * max(lengths[i] for i in b) for b in pack_indices(lengths, 96))
    bucket = spec_for(rows, 1, False, 96, True, bucket=True)
    physical = spec_for(rows, 1, False, 96, True, grouped=True)
    assert padded_positions(bucket) < legacy
    assert padded_positions(physical) < legacy
    assert bucket['supervised_tokens'] == physical['supervised_tokens'] == sum(lengths)
    bins = token_batching.length_buckets(lengths, 96)
    assert bins[0] == (0,)
    assert sorted(i for b in bins for i in b) == list(range(len(rows)))
    for b in bins[1:]:
        assert len(b) * max(lengths[i] for i in b) <= 96
    assert bins == token_batching.length_buckets(lengths, 96)
    data = NS(example_lengths=lambda: [n + 1 for n in lengths], supervised_lengths=lambda: lengths)
    args = NS(packing=None, token_budget=96, gradient_accumulation=2)
    policy = token_batching.policy_from_args(resolve_batching_args(args), 2)
    assert policy.bucket and not policy.packing
    plan = token_batching.build_epoch_plan(data, policy, world=2, epoch=1)
    assert sorted(i for group in range(len(plan)) for i in plan.group_indices(group)) == list(range(len(rows)))


def test_old_padded_resume_inherits_bfd_and_new_bucket_is_pinned():
    c = data_cache_compat
    old = {**c.INTEGRATED_EXECUTION, **{k: v for k, v in c.ENGINE_SPLIT.items() if k != 'rl.py'}}
    new = {**old, **{name: pair[1] for name, pair in c.LENGTH_BUCKETS.items()}}
    record = dict(mode='padded-tokens', token_budget=80)
    previous = dict(stage='cpt', batching=record, source_sha256=old)
    current = dict(previous, source_sha256=new)
    assert c.pre_cpt_tokens_match(previous, current)
    assert not c.pre_cpt_tokens_match(previous, dict(current, source_sha256={**new, 'token_batching.py': 'other'}))
    assert resolve_batching_args(NS(), previous).packing == 'off'
    changed = dict(current, batching=dict(record, grouping='length-v1'))
    assert resolve_batching_args(NS(), changed).packing == 'bucket'
    assert not c.pre_cpt_tokens_match(previous, changed)


def test_stratification_keeps_supervision_pairs():
    data = ([100] * 50 + [5] * 50, [20] * 50 + [2] * 50)
    subset = batch_search.sample(data, 8, 3)
    assert subset == batch_search.sample(data, 8, 3)
    assert sorted(zip(*subset)) == [(5, 2)] * 4 + [(100, 20)] * 4


def plan(tmp_path, monkeypatch, rates, *flags, search='thorough'):
    from .test_plan_training import PlanTests, card

    (tmp_path / 'train.jsonl').touch()
    lengths = [31, 15, 12, 2] * 60
    data = plan_eta.Targets(len(lengths), sum(lengths), lengths.__getitem__)
    monkeypatch.setattr(plan_eta, 'prepared_targets', lambda *_: nullcontext(data))
    monkeypatch.setattr(plan_training, 'detect', lambda _: ([card(0, 64), card(1, 64)], 2, True, []))
    model = dict(PlanTests.budget, parameters=100, config={}, linear_ce=dict(backend='standard'))
    monkeypatch.setattr(plan_training, 'model_budget', lambda *_: ('test', model))
    workloads = []

    def run(layout, visible, *, payload, **kwargs):
        spec = payload['workload']
        workloads.append(sorted(tuple(row) for shard in spec['ranks'] for b in shard for row in b))
        assert len(workloads[-1]) == spec['examples']
        assert payload['microbatches'] == max(map(len, spec['ranks']))
        name = layout.batches.label if layout.batches else spec['packing']
        paths = None
        if spec['packing'] == 'bfd':
            name = payload['varlen_gdn'] or 'native'
            paths = dict(gdn=dict(backend=name, reason='test'), attention=dict(backend='segmented', reason='test'))
        rate = rates.get(name, 90) * (1 if layout.mode == 'ddp' else .6)
        if rate == 0:
            return dict(status='timeout', error='native startup timed out')
        return dict(status='passed', tokens_per_second=rate, varlen=paths)

    monkeypatch.setattr(plan_benchmark, 'worker_command', run)
    doc = cli.main(['plan', 'cpt', '--goal', 'throughput', *(['--search',search] if search else []), '--json', '--data', str(tmp_path),
                    '--max-length', '64', '--optimizer', 'adafactor', *flags])
    assert all(rows == workloads[0] for rows in workloads)
    assert doc['training_time']['status'] == 'estimated'
    assert len([r for r in doc['benchmark']['runs'] if r.get('selected')]) == 1
    assert doc['recommendation'] == 'ddp'
    return doc


@pytest.mark.parametrize('speed, choice', [(101.6, 'segmented'), (140, 'native'), (0, 'segmented')])
def test_auto_gdn_requires_measured_win_or_falls_back(tmp_path, monkeypatch, speed, choice):
    doc = plan(tmp_path, monkeypatch, dict(native=speed, segmented=100))
    assert '--varlen-gdn ' + choice in doc['recommended_usage']
    assert '--packing bfd --token-budget 63' in doc['recommended_usage']
    assert 'global_batch_size' not in doc
    assert doc['batching']['gradient_accumulation'] == doc['gradient_accumulation']
    measured = {r['batching'] for r in doc['benchmark']['runs']}
    assert {'fixed/1', 'fixed/2', 'bucket', 'bfd'} <= measured
    assert any(r['batch_size'] > 2 for r in doc['benchmark']['runs'])
    # Unique labels can be identical across very different placements;
    # count actual deferred configurations, not aggregate batch labels.
    search = doc['benchmark']['search']
    assert search['shortlisted'] < search['eligible']
    assert search['pruned']
    assert doc['benchmark']['sample']['examples'] == 16
    assert doc['batching_metrics']['sequences_per_batch'] > 1


def test_budget_only_compares_bucket_and_packed_with_per_policy_eta(tmp_path, monkeypatch):
    doc = plan(tmp_path, monkeypatch, dict(bucket=120), '--token-budget', '64', '--max-steps', '2')
    assert doc['batching']['grouping'] == 'length-v1'
    assert '--packing bucket --token-budget 64' in doc['recommended_usage']
    assert '--varlen-gdn' not in doc['recommended_usage']
    rows = doc['training_time']['layouts']
    assert {r['batching'] for r in rows} == {'bucket', 'bfd'}
    assert all(r['updates'] == 2 for r in rows)
    assert len({r['supervised_tokens'] for r in rows}) > 1


def test_batch_size_search_preserves_global_batch(tmp_path, monkeypatch):
    doc = plan(tmp_path, monkeypatch, {'fixed/2': 200})
    assert '--batch-size 2' in doc['recommended_usage']
    assert doc['global_batch_size'] == 16
    assert doc['gradient_accumulation'] == 4
    assert 'batching' not in doc


def test_explicit_flags_disable_automatic_challenges(tmp_path, monkeypatch):
    doc = plan(tmp_path, monkeypatch, {}, '--packing', 'bfd', '--varlen-gdn', 'native', '--token-budget', '64')
    assert all(r['batching'] == 'bfd' and r['varlen']['gdn']['backend'] == 'native'
               for r in doc['benchmark']['runs'])
    doc = plan(tmp_path, monkeypatch, {}, '--batch-size', '2')
    assert all(r['batching'] == 'fixed/2' for r in doc['benchmark']['runs'])


def test_no_extra_packed_compile_for_singleton_groups():
    from dataclasses import replace
    from training.plan_memory import Peak
    from training.planning.layouts import Layout
    from .test_plan_training import card
    trial = Layout('ddp', (card(0, 32), card(1, 32)), (Peak(20, 30, 2),) * 2,
                   linear_ce=dict(backend='standard'))
    candidate = replace(trial, batches=batch_search.Batches(1, 'bfd', 64))
    report = [dict(status='passed', tokens_per_second=100)]
    assert not batch_search.finalists([candidate], [trial], report, ([35, 60, 62], [34, 59, 61]))
    assert batch_search.finalists([candidate], [trial], report, ([5, 60, 62], [4, 59, 61])) == [candidate]
    native = replace(candidate, required_varlen_attention='native')
    assert batch_search.finalists([native], [trial], report, ([35, 60, 62], [34, 59, 61])) == [native]
