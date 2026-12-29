"""Conservative dominance preferences and actual matched Plan recovery."""
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from training import plan_training
from training.plan_memory import GIB, Peak
from training.planning import batch_search, dominance
from training.planning.layouts import Layout
from training.planning.shortlist import Shortlist
from .test_plan_autotune import plan
from .test_plan_training import card


def args(**overrides):
    return NS(stage='cpt', goal='throughput', optimizer='mix', **overrides)


def pair():
    cards = (card(0, 24), card(1, 24))
    ddp = Layout('ddp', cards, (Peak(8 * GIB, 10 * GIB, GIB),) * 2,
                 linear_ce=dict(backend='standard'), batches=batch_search.Batches(1))
    fsdp = replace(ddp, mode='fsdp2', peaks=(Peak(4 * GIB, 6 * GIB, GIB),) * 2)
    return ddp, fsdp


def select(*profiles, **overrides):
    return Shortlist(list(profiles), {}, None, args(**overrides))


def test_same_replica_work_is_deferred_not_ranked_and_can_return():
    ddp, fsdp = pair()
    scan = select(ddp, fsdp)
    assert scan.shortlisted == [ddp]
    info = scan.explain(fsdp)
    assert info['screening'] == 'deferred'
    assert info['dominance']['preferred_control']['mode'] == 'ddp'
    assert info['dominance']['control_evidence'] == 'not measured'
    assert scan.restore(ddp, dict(status='passed', measured_peak_bytes=[10 * GIB] * 2)) == []
    assert scan.explain(fsdp)['dominance']['control_evidence'] == 'passed with extra measured headroom'
    assert scan.restore(ddp, dict(status='oom'), phase='fresh recheck') == [fsdp]
    assert scan.restore(ddp, dict(status='oom'), phase='fresh recheck') == []
    scan.attempted.add(id(fsdp))
    assert scan.explain(fsdp)['screening'] == 'rescue'
    assert scan.report()['dominance']['restored_trials'] == 1


@pytest.mark.parametrize('change', [
    dict(batches=batch_search.Batches(2)),
    dict(batches=batch_search.Batches(1, 'bfd', 512)),
    dict(linear_ce=dict(backend='chunked', chunk_size=128)),
    dict(activation_options=(('off', (Peak(4 * GIB, 8 * GIB, GIB),) * 2),)),
    dict(activation_checkpointing='offload'),
    dict(required_attention='flash_attention_2'),
    dict(required_varlen_attention='native'),
    dict(memory_probe=(('compile_mode', 'mlp'),), probe_only=True),
    dict(fsdp_cpu_offload=True),
    dict(fsdp_policy='keep'),
    dict(fsdp_prefetch_depth=1),
    dict(mixed_precision='off'),
    dict(tf32=True),
    dict(muon_compute_dtype='fp32'),
])
def test_new_storage_kernel_or_workload_is_not_dominated(change):
    ddp, fsdp = pair()
    other = replace(fsdp, **change)
    assert other in select(ddp, other).shortlisted
    assert dominance.layout_reason(ddp, other, args()) is None


def test_ddp_near_fit_or_different_cards_are_not_proof():
    ddp, fsdp = pair()
    tight = replace(ddp, peaks=(Peak(8*GIB, 23*GIB - 1, GIB),) * 2)
    assert set(select(tight, fsdp).shortlisted) == {tight, fsdp}
    other = replace(fsdp, cards=(card(0, 24), card(2, 24)))
    assert set(select(ddp, other).shortlisted) == {ddp, other}
    assert set(select(ddp, fsdp, parallelism='fsdp2').shortlisted) == {ddp, fsdp}
    assert set(select(ddp, fsdp, fsdp_policy='full').shortlisted) == {ddp, fsdp}


def test_same_gpu_kind_and_topology_are_required_for_serial_and_equivalent_screening():
    ddp, _ = pair()
    gpu = ddp.cards[0]
    single = replace(ddp, mode='single', cards=(gpu,), peaks=(ddp.peaks[0],))
    duplicate = replace(single, cards=(ddp.cards[1],))
    serial = replace(ddp, mode='split', cuts=(2,))
    pipeline = replace(serial, mp_pipeline=True)
    scan = select(single, duplicate, serial, pipeline)
    assert set(scan.shortlisted) == {single, pipeline}
    assert set(scan.fallbacks) == {duplicate, serial}
    faster_gpu = replace(ddp.cards[1], name='faster', sms=80, float8=True)
    distinct = replace(duplicate, cards=(faster_gpu,))
    heterogeneous_mp = replace(serial, cards=(gpu, faster_gpu))
    assert set(select(single, distinct, heterogeneous_mp).shortlisted) == {single, distinct, heterogeneous_mp}
    asymmetric = replace(duplicate, cards=(replace(ddp.cards[1], peers=(3,)),))
    assert set(select(single, asymmetric).shortlisted) == {single, asymmetric}
    widths = [replace(ddp, cards=tuple(card(i, 24) for i in range(n)), peaks=(ddp.peaks[0],) * n)
              for n in (2, 3, 4)]
    assert set(select(*widths).shortlisted) == set(widths)


@pytest.mark.parametrize('backend', ['chunked', 'streamed', 'fused-hybrid'])
def test_ce_tile_screening_preserves_memory_challenger(backend):
    ddp, _ = pair()
    large = replace(ddp, linear_ce=dict(backend=backend, chunk_size=512))
    small = replace(large, linear_ce=dict(backend=backend, chunk_size=128))
    scan = select(large, small)
    assert scan.shortlisted == [large]
    assert scan.restore(large, dict(status='insufficient_vram')) == [small]
    unique = replace(small, activation_options=(('off', (Peak(8*GIB, 12*GIB, GIB),) * 2),))
    assert set(select(large, unique).shortlisted) == {large, unique}


@pytest.mark.parametrize('flags', [('--batch-size', '1'), ('--global-batch-size', '12')])
def test_plan_does_not_spend_workers_on_covered_sharding(tmp_path, monkeypatch, flags):
    doc, calls = plan(tmp_path, monkeypatch, lambda p: 200 if p['mode'] == 'fsdp2' else
                      120 if p['mode'] == 'ddp' else 90, *flags)
    assert doc['recommendation'] == 'ddp'
    assert not any(p['mode'] == 'fsdp2' for p in calls)
    report = doc['benchmark']['search']['dominance']
    assert report['reasons'][dominance.REPLICA] > 0
    assert report['restored'] == 0
    assert doc['benchmark']['selection_scope'] == 'best_completed_measurement'
    fsdp = [c for c in doc['ce_candidates'] if c['mode'] == 'fsdp2']
    assert all(c['screening'] == 'deferred' and c['dominance']['preferred_control']['mode'] == 'ddp' for c in fsdp)


@pytest.mark.parametrize('failure', ['oom', 'timeout', 'measured_margin'])
def test_plan_reopens_fsdp_when_preferred_ddp_is_not_confirmed(tmp_path, monkeypatch, failure):
    def speed(p):
        if p['mode'] == 'ddp':
            if failure == 'measured_margin':
                return dict(rate=120, measured_peak_bytes=[60 * GIB] * 2)
            return dict(status=failure, budget_exhausted=False)
        return 200 if p['mode'] == 'fsdp2' else 90

    doc, calls = plan(tmp_path, monkeypatch, speed, '--batch-size', '1')
    assert doc['recommendation'] == 'fsdp2'
    assert any(p['mode'] == 'fsdp2' for p in calls)
    report = doc['benchmark']['search']['dominance']
    assert report['restored_trials'] > 0
    assert any('screen:' in why for why in report['restored_because'])
    assert all(r['status'] == 'passed' for r in doc['benchmark']['runs'] if r.get('selected'))


def test_larger_sharded_batch_is_still_measured_when_small_ddp_fits(tmp_path, monkeypatch):
    doc, calls = plan(tmp_path, monkeypatch,
                      lambda p: 300 if p['mode'] == 'fsdp2' and p['batch_size'] == 8 else
                      120 if p['mode'] == 'ddp' else 100,
                      '--global-batch-size', '16', free=23)
    assert doc['recommendation'] == 'fsdp2' and doc['batch_size'] == 8
    assert any(p['mode'] == 'fsdp2' and p['batch_size'] == 8 for p in calls)
    assert all(p['workload']['examples'] == 16 for p in calls)


def test_mp_offload_empirical_probe_is_bounded_and_not_pruned(monkeypatch):
    from training.planning.search import SearchSpace
    from training.planning import checkpoint_trials
    ddp, _ = pair()
    cards = (card(0, 10), card(1, 10))
    near = replace(ddp, mode='split', cards=cards, cuts=(2,),
                   peaks=(Peak(4*GIB, 9*GIB + GIB//2, GIB), Peak(4*GIB, 8*GIB, GIB)),
                   activation_checkpointing='off+offload')
    space = object.__new__(SearchSpace)
    cfg = NS(activation_offload_mib=1024, activation_offload='auto', compile_mode='auto', float8='off')
    monkeypatch.setattr(checkpoint_trials, 'available_host_bytes', lambda: 4*GIB)
    probe, = space.memory_probes(cfg, near, {})
    assert probe.probe_only and probe.spare == near.spare < 0
    assert probe.peaks == near.peaks and dict(probe.memory_probe) == {'activation_offload': 'on'}
    assert probe in select(ddp, probe).shortlisted
    for overrides in (dict(activation_offload='off'), dict(compile_mode='block'),
                      dict(float8='rowwise'), dict(activation_offload_mib=128)):
        assert not list(space.memory_probes(NS(**{**vars(cfg), **overrides}), near, {}))
    monkeypatch.setattr(checkpoint_trials, 'available_host_bytes', lambda: GIB)
    assert not list(space.memory_probes(cfg, near, {}))


@pytest.mark.parametrize('exercised,expected', [(True, 'split'), (False, None)])
def test_plan_mp_offload_probe_requires_real_movement_and_safe_live_peak(tmp_path, monkeypatch, exercised, expected):
    from training.planning import checkpoint_trials

    monkeypatch.setattr(checkpoint_trials, 'available_host_bytes', lambda: 8*GIB)

    def speed(p):
        assert p['mode'] == 'split'
        assert p['activation_offload'] == 'on' and p['activation_checkpointing'] == 'offload'
        assert p['activation_offload_mib'] == 1024
        # The serial split forecast stays over 10.30 GiB. Only actual
        # measured allocations and exercised transfers admit this probe.
        return dict(rate=100, measured_peak_bytes=[9*GIB, 9*GIB],
                    startup_peak_bytes=[9*GIB, 9*GIB],
                    activation_offload_exercised=exercised, offloaded_bytes=(256 << 20) if exercised else 0,
                    activation_offload_timed={'moved_bytes': (256 << 20) if exercised else 0})

    doc, calls = plan(tmp_path, monkeypatch, speed, '--parallelism', 'mp', '--batch-size', '1',
                      '--activation-offload-mib', '1024', '--activation-checkpointing', 'full',
                      '--compile', 'off', '--float8', 'off', '--gdn-kernels', 'off', free=10.30)
    assert calls and doc['recommendation'] == expected
    if exercised:
        assert doc['memory_probe_measured'] and '--activation-offload on' in doc['recommended_usage']
        assert max(doc['original_required_bytes']) > int(10.30 * GIB)
        assert doc['spare_bytes'] >= 0
    else:
        assert not doc.get('recommended_usage')
        assert any(r['status'] == 'failed' and 'not exercised' in r['error'] for r in doc['benchmark']['runs'])


def test_ddp_serial_dominance_requires_known_fixed_global_work_and_not_pipeline():
    ddp, _ = pair()
    serial = replace(ddp, mode='split', cuts=(2,))
    pipeline = replace(serial, mp_pipeline=True)
    scan = select(ddp, serial, pipeline, _global_units=16, batch_size=1)
    assert set(scan.shortlisted) == {ddp, pipeline}
    assert scan.explain(serial)['dominance']['reason'] == dominance.DDP_SERIAL
    for opts in (dict(gradient_accumulation=4, _global_units=16, batch_size=1),
                 dict(_global_units=2, batch_size=1), dict(_global_units=16, batch_size=1, token_budget=512)):
        assert serial in select(ddp, serial, **opts).shortlisted
    assert serial in select(ddp, serial).shortlisted


def test_no_replication_gain_reopens_matched_sharded_and_serial_alternatives(tmp_path, monkeypatch):
    def speed(p):
        return dict(ddp=90, single=100, fsdp2=150, split=105)[p['mode']]
    doc, calls = plan(tmp_path, monkeypatch, speed, '--batch-size', '1')
    assert any(p['mode'] == 'fsdp2' for p in calls)
    assert doc['recommendation'] == 'fsdp2'
    report = doc['benchmark']['search']['dominance']
    assert any('replication gain not confirmed' in reason for reason in report['restored_because'])


def test_measured_no_recompute_defers_standalone_extra_storage_work(tmp_path, monkeypatch):
    def speed(p):
        if p['mode'] == 'ddp':
            return 180 if p['activation_checkpointing'] == 'off' else 130
        return 90
    doc, calls = plan(tmp_path, monkeypatch, speed, '--batch-size', '1',
                      '--activation-checkpointing', 'auto', '--activation-offload', 'off')
    assert doc['recommendation'] == 'ddp'
    assert doc['activation_checkpointing'] == 'off'
    assert {p['activation_checkpointing'] for p in calls if p['mode'] == 'ddp'} <= {'full', 'off'}
    chosen = doc['benchmark']['compilation']
    assert any('measured no-recompute' in r['reason'] for r in chosen['skipped'])


def test_real_variant_memory_failure_retries_with_saved_storage_policy(tmp_path, monkeypatch):
    def speed(p):
        if p['mode'] != 'ddp':
            return 90
        if p['h2d_prefetch'] == 'on':
            if p['activation_checkpointing'] == 'off':
                return dict(status='oom')
            return 200
        return 150 if p['activation_checkpointing'] == 'off' else 120
    doc, calls = plan(tmp_path, monkeypatch, speed, '--batch-size', '1',
                      '--activation-checkpointing', 'auto', '--activation-offload', 'off',
                      '--h2d-prefetch', 'auto')
    assert doc['recommendation'] == 'ddp'
    assert doc['h2d_prefetch'] == 'on'
    assert doc['activation_checkpointing'] != 'off'
    attempts = [p for p in calls if p['mode'] == 'ddp' and p['h2d_prefetch'] == 'on']
    assert any(p['activation_checkpointing'] == 'off' for p in attempts)
    assert any(p['activation_checkpointing'] != 'off' for p in attempts)
