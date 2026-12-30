"""Deterministic races through the public CLI, with no CUDA or loaded weights."""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from training import cli, plan_benchmark, plan_eta, plan_training
from training.planning import budget, compile_trials, timing, tournament, trials


def plan(tmp_path, monkeypatch, speed, *flags, devices=2, lengths=None, seconds=0, prepared=True, config=None, free=64):
    from .test_plan_training import PlanTests, card

    if prepared:
        (tmp_path / 'train.jsonl').touch()
    lengths = lengths or [63] * 160
    data = plan_eta.Targets(len(lengths), sum(lengths), lengths.__getitem__)
    monkeypatch.setattr(plan_eta, 'prepared_targets', lambda *_: nullcontext(data))
    cards = [card(i, free) for i in range(devices)]
    monkeypatch.setattr(plan_training, 'detect', lambda _: (cards, len(cards), True, []))
    model = dict(PlanTests.budget, parameters=790000000, config=config or {}, linear_ce=dict(backend='standard'))
    monkeypatch.setattr(plan_training, 'model_budget', lambda *_: ('rev', model))
    now = [100.]
    for module in (budget, trials, tournament, compile_trials):
        monkeypatch.setattr(module, 'perf_counter', lambda: now[0])
    calls = []

    def worker(layout, visible, *, payload, **kwargs):
        assert not payload.get('verify') and not payload.get('check_numerics')
        deadline = payload.get('end_by')
        assert deadline is None or now[0] < deadline
        calls.append(payload)
        rate = speed(payload)
        if deadline is not None and now[0] + seconds > deadline:
            now[0] = deadline
            return dict(status='timeout', error='time up')
        now[0] += seconds
        changes = dict(rate) if isinstance(rate, dict) else {}
        rate = changes.pop('rate', 100) if isinstance(rate, dict) else rate
        spec = payload['workload']
        effective, total = spec['effective_tokens'], spec['supervised_tokens']
        duration = total / rate
        row = dict(status='passed', tokens_per_second=rate, effective_tokens_per_second=effective / duration,
                   step_seconds=[duration] * payload.get('samples', 2), warmup_seconds=1., setup_seconds=1.,
                   effective_tokens=effective, supervised_tokens=total, measured_peak_bytes=[100] * len(layout.cards),
                   startup_peak_bytes=[100] * len(layout.cards), cache='off', gdn_dispatch=['torch'])
        return {**row, **changes}

    monkeypatch.setattr(plan_benchmark, 'worker_command', worker)
    defaults = {'--search': 'thorough', '--compile': 'off', '--activation-checkpointing': 'full', '--h2d-prefetch': 'off',
                '--loss-backend': 'standard', '--prefetch-depth': '0', '--async-checkpoint-mib': '0',
                '--tf32': 'on'}
    base = [item for key, value in defaults.items() if key not in flags for item in (key, value)]
    doc = cli.main(['plan', 'cpt', '--json', '--data', str(tmp_path), '--max-length', '64',
                    '--optimizer', 'adafactor', *base, *flags])
    assert len([r for r in doc['benchmark']['runs'] if r.get('selected')]) == int(bool(doc['recommendation']))
    return doc, calls


def test_larger_batch_is_filled_and_pinned_to_exact_global_work(tmp_path, monkeypatch):
    doc, calls = plan(tmp_path, monkeypatch,
                      lambda p: 300 if (p['mode'], p['batch_size']) == ('ddp', 6) else 100,
                      '--global-batch-size', '12')
    assert doc['recommendation'] == 'ddp' and doc['batch_size'] == 6
    assert '--batch-size 6' in doc['recommended_usage'] and '--gradient-accumulation 1' in doc['recommended_usage']
    # All four legal DDP sizes were estimated, only a boundary pair and
    # one intermediate size merit a worker.
    estimates = {p['batching'] for p in doc['ce_candidates'] if p['mode'] == 'ddp'}
    assert estimates == {'fixed/1', 'fixed/2', 'fixed/3', 'fixed/6'}
    measured = {p['batch_size'] for p in calls if p['mode'] == 'ddp'}
    assert {1, 6} < measured < {1, 2, 3, 6}
    for p in calls:
        spec = p['workload']
        assert spec['examples'] == 12 and spec['supervised_tokens'] == 12 * 63
        assert all(len(b) == p['batch_size'] for rank in spec['ranks'] for b in rank)
        assert len(spec['ranks']) * p['microbatches'] * p['batch_size'] == 12
        assert not p.get('fsdp_policy') or p['mode'] == 'fsdp2' or p['fsdp_policy'] == 'full'
    assert not any('token_budget' in r and r['token_budget'] for r in doc['benchmark']['runs'])


def test_fsdp_can_overtake_ddp_and_every_setting_reaches_train(tmp_path, monkeypatch):
    def rate(p):
        if p['mode'] == 'ddp':
            return 125
        if p['mode'] == 'fsdp2':
            return {'full': 100, 'keep': 112, 'accumulate': 135, 'keep-accumulate': 160}[p['fsdp_policy']]
        return 80

    # DDP fits but has little reserve: FSDP remains a distinct memory tradeoff.
    doc, calls = plan(tmp_path, monkeypatch, rate, '--batch-size', '1', '--benchmark-cache', str(tmp_path), free=22)
    assert doc['parallelism'] == 'fsdp2'
    assert doc['fsdp_policy'] == 'keep-accumulate'
    assert '--fsdp-policy keep-accumulate' in doc['recommended_usage']
    assert doc['tokens_per_second'] == 160
    runs = doc['benchmark']['runs']
    assert [runs[i]['mode'] for i in doc['benchmark']['recheck_order']] == ['fsdp2', 'ddp']
    fresh = [p for p in calls if 'compile_mode' in p]
    assert [p['mode'] for p in fresh[:2]] == ['fsdp2', 'ddp']
    assert all('benchmark_cache' not in p for p in fresh)
    trial = next(r for r in runs if r.get('selected'))
    assert trial['required_bytes'] == doc['required_bytes']
    assert trial['timed_steps'] == 3
    assert doc['training_time']['layouts'][runs.index(trial)]['selected']


def test_no_layout_bias_when_small_speedup_repeats(tmp_path, monkeypatch):
    def speed(p):
        return dict(ddp=100, fsdp2=103, split=50, single=70)[p['mode']]

    doc, _ = plan(tmp_path, monkeypatch, speed, '--batch-size', '1', free=22)
    assert doc['recommendation'] == 'fsdp2' and doc['benchmark']['decision'] == 'near_tie'
    assert doc['benchmark']['recheck'] == 'similar'
    assert doc['fsdp_policy'] == 'full'


def test_recheck_rejects_a_spike_and_uses_matching_steps(tmp_path, monkeypatch):
    def speed(p):
        if p['mode'] == 'ddp':
            return 90 if 'compile_mode' in p else 170
        return 110 if p['mode'] == 'fsdp2' else 80

    doc, _ = plan(tmp_path, monkeypatch, speed, '--batch-size', '1', free=22)
    assert doc['recommendation'] == 'fsdp2'
    assert doc['benchmark']['recheck'] == 'order_reversed'
    selected = next(r for r in doc['benchmark']['runs'] if r.get('selected'))
    assert selected['timed_steps'] == 5 and selected['tokens_per_second'] == pytest.approx(110)


def test_fresh_memory_failure_invalidates_cache_hit(tmp_path, monkeypatch):
    def speed(p):
        if p['mode'] == 'ddp':
            if 'compile_mode' not in p:
                return dict(rate=160, cache='hit')
            return dict(rate=160, startup_available_bytes=[64 << 30, 1024])
        return 115 if p['mode'] == 'fsdp2' else 80

    doc, _ = plan(tmp_path, monkeypatch, speed, '--batch-size', '1')
    assert doc['recommendation'] == 'fsdp2'
    assert doc['benchmark']['runs'][0]['status'] == 'insufficient_vram'


def test_budget_includes_rechecks_and_stops_launching(tmp_path, monkeypatch):
    doc, calls = plan(tmp_path, monkeypatch, lambda p: 100, '--budget-seconds', '45', seconds=10)
    assert all(p['end_by'] <= 145 for p in calls)
    report = doc['benchmark']
    assert report['budget_limited'] and report['skipped_for_budget'] > 0
    assert report['elapsed_seconds'] <= 45 and len(calls) <= 5
    assert doc['recommendation']
    rejected, failed = plan(tmp_path, monkeypatch, lambda p: 100, '--budget-seconds', '1', seconds=10)
    assert len(failed) == 1 and not rejected.get('recommended_usage')
    assert rejected['benchmark']['budget_limited']


def test_manual_sharding_is_fixed_and_no_accumulation_is_invented(tmp_path, monkeypatch):
    doc, calls = plan(tmp_path, monkeypatch, lambda p: 100, '--batch-size', '1',
                      '--parallelism', 'fsdp2', '--fsdp-policy', 'keep')
    assert {p['fsdp_policy'] for p in calls} == {'keep'}
    assert '--fsdp-policy keep' in doc['recommended_usage']
    doc, calls = plan(tmp_path, monkeypatch, lambda p: 100, '--batch-size', '1',
                      '--parallelism', 'fsdp2', '--gradient-accumulation', '1')
    assert {p['fsdp_policy'] for p in calls} == {'full', 'keep'}
    assert doc['gradient_accumulation'] == 1


def test_sharded_state_rejects_a_too_large_variant_before_launch(tmp_path, monkeypatch):
    from training import plan_memory

    original = plan_memory.fsdp_peaks

    def oversized(peaks, policy, parameters, mixed):
        return original(peaks, policy, 80 << 30, mixed)

    monkeypatch.setattr(plan_memory, 'fsdp_peaks', oversized)
    doc, calls = plan(tmp_path, monkeypatch, lambda p: 100, '--batch-size', '1', '--parallelism', 'fsdp2')
    assert {p['fsdp_policy'] for p in calls} == {'full'}
    assert len(doc['benchmark']['finalists'][0]['skipped']) == 3


def test_live_memory_capacity_and_cache_are_not_double_counted():
    layout = NS(cards=[NS(free=200)] * 2, peaks=[NS(margin=20)] * 2)
    row = dict(measured_peak_bytes=[130, 100], startup_peak_bytes=[140, 130],
               reserved_peak_bytes=[189, 192], available_bytes=[195, 198])
    assert timing.enough_memory(layout, row)
    assert not timing.enough_memory(layout, dict(row, startup_available_bytes=[195, 140]))
    assert not timing.enough_memory(layout, dict(row, reserved_peak_bytes=[195, 200]))
    assert not timing.enough_memory(layout, dict(row, measured_peak_bytes=[100]))


@pytest.mark.parametrize('flags', [('--budget-seconds', '0'), ('--fsdp-policy', 'keep'),
                                  ('--parallelism', 'ddp', '--fsdp-policy', 'keep')])
def test_invalid_flags(flags):
    with pytest.raises(SystemExit):
        cli.main(['plan', 'cpt', *flags])


def test_auto_probe_cannot_consume_all_measurements_or_change_native_requirement(tmp_path, monkeypatch):
    def rate(p):
        if p['gdn_kernels'] == 'auto':
            return dict(status='timeout', timeout_phase='gdn_probe', error='cold probe')
        return 150 if p['mode'] == 'ddp' else 110

    doc, calls = plan(tmp_path, monkeypatch, rate, '--budget-seconds', '180', '--gdn-probe-seconds', '60', '--batch-size', '1', seconds=10)
    assert calls[0]['probe_seconds'] == 60 and calls[1]['mode'] == calls[0]['mode']
    assert all(p['gdn_kernels'] == 'off' for p in calls[1:])
    assert doc['benchmark']['gdn_fallback']['timeout_phase'] == 'gdn_probe'
    assert '--gdn-kernels off' in doc['recommended_usage']
    doc, calls = plan(tmp_path, monkeypatch, rate, '--require-gdn-kernels', '--batch-size', '1')
    assert not doc['recommendation'] and 'gdn_fallback' not in doc['benchmark']
    assert all(p['require_gdn_kernels'] and not p.get('probe_seconds') for p in calls)


@pytest.mark.parametrize('extra,expected', [((), {'standard','chunked','streamed'}),
                                               (('--no-compare-streamed',), {'standard','chunked'})])
def test_ce_families_are_measured_even_when_standard_fits(tmp_path, monkeypatch, extra, expected):
    def speed(p):
        return {'standard':77, 'chunked':120, 'streamed':160}[p['linear_ce']['backend']]

    flags = ('--loss-backend','auto','--batch-size','1','--max-length','1024',*extra)
    doc,calls = plan(tmp_path,monkeypatch,speed,*flags,devices=1)
    assert {p['linear_ce']['backend'] for p in calls} == expected
    assert doc['linear_ce']['backend'] == ('streamed' if 'streamed' in expected else 'chunked')
    assert all('reason' in c for c in doc['ce_candidates'] if c['screening']=='deferred')


def test_narrow_projection_can_admit_ddp_without_retesting_feasible_modes(tmp_path, monkeypatch):
    gib = 2**30
    cards = [plan_training.GPU(i, 'fixture', int(14.46 * gib), int(14.56 * gib), False, True, False, 40, ())
             for i in range(2)]
    monkeypatch.setattr(plan_training, 'detect', lambda _: (cards, 2, True, []))
    measured, measured_layouts = [], []
    ddp_oom = False

    def worker(layout, visible, *, payload, **kwargs):
        measured.append((layout.mode, payload['linear_ce']))
        measured_layouts.append(layout)
        if ddp_oom and layout.mode == 'ddp':
            return dict(status='oom')
        return dict(status='passed', tokens_per_second=500 if layout.mode == 'ddp' else 400,
                    measured_peak_bytes=[8 * gib] * len(layout.cards))

    monkeypatch.setattr(plan_benchmark, 'worker_command', worker)
    args = ['plan', 'cpt', '--model', 'Qwen/Qwen3.5-0.8B', '--json', '--max-length', '1024', '--batch-size', '1',
            '--optimizer', 'mix', '--data', str(tmp_path), '--no-compare-fused']
    result = cli.main([*args, '--no-compare-streamed'])
    small = dict(backend='chunked', chunk_size=64)
    assert result['recommendation'] == 'ddp' and result['linear_ce'] == small
    assert '--logit-chunk-size 64' in result['recommended_usage']
    assert ('ddp', small) in measured
    # Other placements may need a narrow tile for less recomputation or
    # real near-fit headroom; do not ban these genuinely different recipes.
    from training.planning.dominance import ce_reason
    for narrow in measured_layouts:
        if narrow.linear_ce.get('chunk_size', 128) < 128 and narrow.mode not in ('ddp', 'cp', 'cp-fsdp2'):
            assert not any(ce_reason(larger, narrow) for larger in measured_layouts)
    assert ('ddp', small) in [(r['mode'],r['linear_ce']) for r in result['ce_candidates']
                              if r['linear_ce'].get('chunk_size',128)<128]
    assert any(r['mode'] == 'ddp' and r['linear_ce'].get('chunk_size') == 128 and r['spare_bytes'] < 0
               for r in result['ce_candidates'])
    measured.clear()
    enabled = cli.main(args)
    # Since shared CE workspace accounting, this fixture's streamed DDP
    # estimates are all non-fit; keep the candidate evidence, not a fake
    # successful trial. A separate fixture covers eligible streamed wins.
    assert ('ddp', small) in measured
    streamed = [r for r in enabled['ce_candidates'] if r['mode'] == 'ddp'
                and r['linear_ce']['backend'] == 'streamed']
    assert streamed and all(r['spare_bytes'] < 0 and r['screening'] == 'excluded' for r in streamed)
    assert not any(mode == 'ddp' and ce['backend'] == 'streamed' for mode, ce in measured)
    assert enabled['linear_ce'] == small
    ddp_oom = True
    measured.clear()
    result = cli.main(args)
    assert ('ddp', small) in measured
    assert result['recommendation'] in ('fsdp2', 'single', 'split', 'cp', 'cp-fsdp2')
    assert result['recommendation'] != 'ddp'
    assert all(r['status'] == 'passed' for r in result['benchmark']['runs'] if r.get('selected'))


def test_small_projection_search_stops_at_first_fit_and_respects_pins():
    from training import plan_search
    from training.plan_memory import Peak
    from .test_plan_training import card

    defaults = dict(stage='cpt', goal='throughput', no_benchmark=False, logit_chunk_size=None)
    gpu = card(0, 8)

    def sizes(limit, **changes):
        args = NS(**{**defaults, **changes})

        def estimate(ce, *, modes=None):
            assert modes == ({'single'} if ce['chunk_size'] < 128 else None)
            requested = gpu.free + ce['chunk_size'] - limit
            yield plan_training.Layout('single', (gpu,), (Peak(0, requested, 0),), linear_ce=ce)
        return [p.linear_ce['chunk_size'] for p in
                plan_search.ce_layouts(args, [dict(backend='chunked', chunk_size=128)], estimate)]

    assert sizes(128) == [128]
    assert sizes(75) == [128, 64]
    assert sizes(40) == [128, 64, 32]
    for changes in (dict(logit_chunk_size=128), dict(no_benchmark=True), dict(goal='fit'), dict(stage='sft')):
        assert sizes(40, **changes) == [128]


def test_recheck_can_promote_a_third_placement(tmp_path, monkeypatch):
    def speed(p):
        if p['mode'] == 'ddp':
            return 130 if 'compile_mode' not in p else 80
        if p['mode'] == 'fsdp2':
            return 125 if 'compile_mode' not in p else 85
        return 100 if p['mode'] == 'single' else 60

    doc, calls = plan(tmp_path, monkeypatch, speed, '--batch-size', '1', free=22)
    assert doc['recommendation'] == 'single'
    assert len(doc['benchmark']['finalists']) == 3
    assert any(p['mode'] == 'single' and p.get('compile_mode') == 'off' for p in calls)


def test_cross_order_peaks_keep_the_maximum_and_show_the_budget(tmp_path, monkeypatch, capsys):
    def speed(p):
        n = len(p['workload']['ranks'])
        return dict(rate=150 if p['mode'] == 'ddp' else 120,
                    measured_peak_bytes=[100 if 'compile_mode' in p else 300] * n)

    doc, calls = plan(tmp_path, monkeypatch, speed, '--batch-size', '1', '--budget-seconds', '240')
    selected = next(r for r in doc['benchmark']['runs'] if r.get('selected'))
    assert selected['measured_peak_bytes'] == [300, 300]
    assert doc['benchmark']['workers_launched'] == len(calls)
    capsys.readouterr()
    plan_training.print_report(doc, details=True)
    output = capsys.readouterr().out
    assert 'estimated' in output and 'shortlisted' in output and '/240s' in output
    assert 'Eager recheck' in output and 'FSDP2' in output
    assert 'Single GPU baseline' in output and '+25.0% tok/s' in output
    for row in doc['benchmark']['runs']:
        if row['mode'] == 'single':
            row['trial_supervised_tokens'] -= 1
    plan_training.print_report(doc)
    assert 'Single GPU baseline' not in capsys.readouterr().out


def test_live_worker_failure_does_not_retain_a_faster_cached_result(tmp_path, monkeypatch):
    def speed(p):
        if p['mode'] == 'ddp':
            if 'compile_mode' in p:
                return dict(status='timeout', timeout_phase='measurement', budget_exhausted=False)
            return dict(rate=150, cache='hit')
        return 120 if p['mode'] == 'fsdp2' else 80

    doc, _ = plan(tmp_path, monkeypatch, speed, '--batch-size', '1')
    assert doc['recommendation'] == 'fsdp2'
    assert next(r for r in doc['benchmark']['runs'] if r['mode'] == 'ddp')['status'] == 'timeout'


def test_smaller_ce_projection_gets_a_trial_if_it_saves_recomputation():
    from dataclasses import replace
    from training.plan_memory import Peak
    from training.planning.shortlist import Shortlist
    from .test_plan_training import card

    standard = plan_training.Layout('single', (card(0, 64),), (Peak(20, 28, 4),),
                                    linear_ce=dict(backend='standard'))
    chunk = replace(standard, linear_ce=dict(backend='chunked', chunk_size=512),
                    peaks=(Peak(20, 23, 4),), activation_options=(('off', (Peak(20, 27, 4),)),))
    options = Shortlist([standard, chunk], {}, None, NS())
    assert options.shortlisted == [standard]
    row = dict(tokens_per_second=555, status='passed')
    trial, = options.challenge_recompute([standard], [row])
    assert trial.linear_ce == chunk.linear_ce and trial.activation_checkpointing == 'off'
    assert trial.peaks == chunk.activation_options[0][1]
    options.attempted.add(id(trial))
    assert options.report()['lower_recompute'] == 1
    assert options.explain(chunk)['trial_activation_checkpointing'] == 'off'
    same = replace(chunk, activation_options=())
    options = Shortlist([standard, same], {}, None, NS())
    assert not options.challenge_recompute([standard], [row])
