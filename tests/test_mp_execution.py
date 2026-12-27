"""Device-independent training parity and planner contracts for multi-stage placement."""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from training import activations, data_cache_compat, mp_layout, plan_benchmark, plan_training, verify


def costs(depth=8, cores=()):
    return mp_layout.Costs((4, 2), ((2, 1),) * depth, (2,) * depth, 4, cores)


def test_nonempty_stage_placement_and_capacity():
    grouped = costs(12, ((2, 3, 4), (5, 6, 7)))
    assert grouped.partition(3, fits=lambda i, a, b: b - a <= (2, 6, 4)[i]) == (2, 8)
    assert grouped.partition(3, fits=lambda i, a, b: b - a <= 3) is None
    with pytest.raises(ValueError):
        grouped.layout((3, 8))
    with pytest.raises(ValueError):
        grouped.partition(9)
    for n in range(2, 9):
        cuts = grouped.partition(n)
        stages = grouped.layout(cuts)
        assert len(stages) == n
        assert all(s > 0 for s, _ in stages)
        assert sum(s for s, _ in stages) == 28
    assert costs().partition(3, speeds=(3, 1, 1))[0] > costs().partition(3)[0]


def test_mp_checkpoints_preserve_width_and_boundaries():
    for cuts in (None, (2,), (2, 4, 7)):
        args = NS(device='cuda')
        sig = mp_layout.signature(NS(split_model=True, mp_cuts=cuts))
        mp_layout.restore(args, dict(sig, mp_pipeline='active'))
        assert args.mp_pipeline and args.split_model and args.mp_size == len(cuts or (2,)) + 1
        assert args.mp_cuts == cuts
        args.mp_size += 1
        with pytest.raises(ValueError):
            mp_layout.restore(args, sig)


def test_legacy_resume_only_accepts_reviewed_helpers():
    c = data_cache_compat
    old = {name: pair[0] for name, pair in c.NWAY_MP.items()}
    new = {name: pair[1] for name, pair in c.NWAY_MP.items()}
    new.update(c.NWAY_HELPERS)
    prev = dict(stage='cpt', placement=mp_layout.LEGACY, source_sha256=old, data='same')
    current = dict(prev, source_sha256=new)
    assert c.pre_cpt_tokens_match(prev, current)
    assert not c.pre_cpt_tokens_match(prev, dict(current, data='other'))
    assert not c.pre_cpt_tokens_match(prev, dict(current, placement=mp_layout.VERSION))
    for key in new:
        assert not c.pre_cpt_tokens_match(prev, dict(current, source_sha256={**new, key: 'unknown'}))
        assert not c.pre_cpt_tokens_match(prev, dict(current, source_sha256={n: v for n, v in new.items() if n != key}))


class Transport:
    window = 3

    def compute_on(self, _):
        return nullcontext()

    def send(self, source, dest, values):
        return tuple(t.detach().clone() if t is not None else None for t in values)

    def receive(self, dest, message):
        return message

    def inputs(self, rows, pad):
        from training.mp_dual import collate
        import torch
        return collate(rows, pad, torch.device('cpu'))


@pytest.mark.parametrize('architecture,cuts', [('dense', (1, 3)), ('dense', (1, 2, 3)), ('dualloop', (8, 12, 16))])
def test_serial_and_pipeline_parameter_updates_match(tmp_path, architecture, cuts):
    import torch
    from .test_sft import tiny_model
    from kai_model.architecture_config import architecture_settings
    from kai_model.forward import CachelessBackbone
    from training import full, train
    from training.mp_dual import backward_stages

    device = torch.device('cpu')
    path = tmp_path / 'tiny'
    tiny_model(path, (('linear_attention',) * 3 + ('full_attention',)) * (6 if architecture == 'dualloop' else 1))
    args = NS(model=str(path), revision=None, device='cpu', method='full',
              architecture_config=architecture_settings(architecture))
    models = [full.create(args, torch.float32, device, {}) for _ in range(2)]
    for model in models:
        if not isinstance(model.model, CachelessBackbone):
            model.model = CachelessBackbone(model.model)
        model._kai_no_cache = True
    a, b = models
    b._kai_mp_pipeline = NS(backward=lambda m, rows, pad, n, scaler:
                            backward_stages(torch, Transport(), cuts, m, rows, pad, n, scaler))
    activations.configure(b, NS(activation_checkpointing='alternate'), {})
    assert [m.gradient_checkpointing for m in b.model.layers[:4]] == [True, False, True, False]
    rows = [train.Example([1, 2], [3, 4, 5]), train.Example([2], [4, 2])] * 4 + [train.Example([2], [5, 6])]
    def update(model):
        optimizer = full.optimizer(model, .0003)
        return train.update(model, optimizer, torch.amp.GradScaler('cuda', enabled=False), rows, 2, 0, device)
    torch.testing.assert_close(torch.tensor(update(a)), torch.tensor(update(b)), rtol=3e-5, atol=1e-5)
    for left, right in zip(a.parameters(), b.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, rtol=3e-5, atol=1e-6)
        torch.testing.assert_close(left, right, rtol=3e-5, atol=1e-6)


def test_plan_pins_measured_mp_cuts_without_verification(monkeypatch, tmp_path):
    from .test_plan_training import PlanTests, card
    from training import cli

    cards = [card(i, 64) for i in range(4)]
    monkeypatch.setattr(plan_training, 'detect', lambda _: (cards, len(cards), False, []))
    budget = dict(PlanTests.budget, parameters=100, config={}, linear_ce=dict(backend='standard'), mp_costs=costs(4))
    monkeypatch.setattr(plan_training, 'model_budget', lambda *_: ('revision', budget))
    trials = []

    def worker(layout, visible, *, payload, **kwargs):
        assert not payload.get('verify') and not payload.get('check_numerics')
        if layout.mode == 'split':
            assert len(layout.cards) == payload['mp_size'] == len(payload['mp_cuts']) + 1
            trials.append((len(layout.cards), layout.mp_pipeline))
        rate = 300 if len(layout.cards) == 3 and layout.mp_pipeline else 100
        return dict(status='passed', tokens_per_second=rate, measured_peak_bytes=[100] * len(layout.cards))

    monkeypatch.setattr(plan_benchmark, 'worker_command', worker)
    args = ['plan', 'cpt', '--json', '--goal', 'throughput', '--loss-backend', 'standard',
            '--max-length', '64', '--optimizer', 'adafactor', '--data', str(tmp_path)]
    result = cli.main(args)
    estimated = {(len(r['gpus']), r['mp_pipeline']) for r in result['ce_candidates'] if r['mode'] == 'split'}
    assert estimated == {(n, p) for n in range(2, 5) for p in (True, False)}
    assert (3, True) in trials and set(trials) < estimated
    assert all(pipeline for _, pipeline in trials)  # single already fits
    assert result['parallelism'] == 'mp-pipeline'
    assert result['mp_size'] == 3
    cuts = ','.join(map(str, result['mp_cuts']))
    assert f'--parallelism mp-pipeline --mp-size 3 --mp-cuts {cuts}' in result['recommended_usage']
    assert len(result['required_bytes']) == 3


def test_mp_verify_compares_same_stages(monkeypatch):
    from training.benchmarking import weights as verify_weights
    from training.planning import hardware
    budget = dict(mp_costs=costs(), config=dict(max_position_embeddings=128))
    monkeypatch.setattr(hardware, 'model_budget', lambda *_: ('rev', budget))
    monkeypatch.setattr(verify_weights, 'snapshot', lambda: nullcontext(None))
    fake = NS(cuda=NS(device_count=lambda: 3, mem_get_info=lambda i: (18, 20),
                      get_device_name=lambda _: 'test'), __version__='test', version=NS(cuda='test'))
    args = NS(device='cuda', model='mock', revision=None, stage='cpt', started=verify.perf_counter(), budget_seconds=60,
              parallelism='single', nproc=None, mixed_precision='off', max_length=32, data=None, examples=None,
              token_budget=None, repeats=3, chunk_size=16, optimizer='adafactor', fused=False, focus='mp',
              timeout=30, mp_size=None, mp_cuts=(1, 4))
    calls = []
    def worker(layout, visible, *, payload, **kwargs):
        assert layout.cards == [0, 1, 2] and len(payload['workload']['ranks']) == 1
        assert payload['mp_cuts'] == (1, 4) and payload['verify'] and payload['mode'] == 'split'
        calls.append(payload)
        return dict(status='passed', gradients=[1.], first_loss=4., first_grad_norm=3., step_seconds=[1.] * 3,
                    effective_tokens=90, supervised_tokens=90, measured_peak_bytes=[1, 2, 3],
                    tokens_per_second=90, effective_tokens_per_second=90)
    monkeypatch.setattr(plan_benchmark, 'worker_command', worker)
    assert verify.run(args, fake)['ok']
    assert [p['mp_pipeline'] for p in calls] == [False, True]
    assert calls[0]['workload'] == calls[1]['workload']


def test_plan_recommends_only_measured_execution_settings(tmp_path, monkeypatch):
    from training import cli, plan_eta
    from .test_plan_training import PlanTests, card

    (tmp_path / 'train.jsonl').touch()
    lengths = [31, 15, 12, 2] * 60
    data = plan_eta.Targets(len(lengths), sum(lengths), lengths.__getitem__)
    monkeypatch.setattr(plan_eta, 'prepared_targets', lambda *_: nullcontext(data))
    monkeypatch.setattr(plan_training, 'detect', lambda _: ([card(0, 64)], 1, False, []))
    model = dict(PlanTests.budget, parameters=100, config={}, linear_ce=dict(backend='standard'))
    monkeypatch.setattr(plan_training, 'model_budget', lambda *_: ('test', model))
    settings = []

    def run(layout, visible, *, payload, **kwargs):
        assert not payload.get('verify') and not payload.get('check_numerics')
        mode = payload['activation_checkpointing'], payload['h2d_prefetch']
        settings.append(mode)
        elapsed = {('off', 'off'): .6, ('alternate', 'off'): .8, ('alternate', 'on'): .5}.get(mode, 1.)
        # No-recompute is faster but leaves too little VRAM at startup.
        return dict(status='passed', tokens_per_second=100 / elapsed, effective_tokens_per_second=100 / elapsed,
                    step_seconds=[elapsed] * payload.get('samples', 2), warmup_seconds=1., setup_seconds=1.,
                    effective_tokens=100, supervised_tokens=100, measured_peak_bytes=[100],
                    startup_peak_bytes=[64 << 30 if mode[0] == 'off' else 100], cache='off')

    monkeypatch.setattr(plan_benchmark, 'worker_command', run)
    flags = ['plan', 'cpt', '--json', '--batch-size', '1', '--data', str(tmp_path),
             '--max-length', '64', '--optimizer', 'adafactor', '--compile', 'off']
    doc = cli.main(flags)
    assert doc['goal'] == 'throughput'
    assert settings[-1] == ('alternate', 'on')
    assert doc['tokens_per_second'] == 200
    assert '--activation-checkpointing alternate --h2d-prefetch on' in doc['recommended_usage']
    settings.clear()
    cli.main(flags + ['--activation-checkpointing', 'full', '--h2d-prefetch', 'off'])
    assert settings == [('full', 'off')]


def test_partition_reconsiders_a_long_prefix_for_asymmetric_cards():
    # Taking the first two layers leaves a large layer stranded on a small GPU.
    shape = mp_layout.Costs((1, 0), ((1, 0), (1, 0), (8, 0), (1, 0)), (1,) * 4, 0, ())
    def fits(i, start, end):
        return shape.memory(start, end)[0] <= (3, 2, 9)[i]

    assert shape.partition(3, fits=fits) == (1, 2)


def test_cuda_offload_and_input_stream():
    import torch
    from torch.utils.checkpoint import checkpoint
    from training import train
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    pool = activations.Offload(4096)
    call = pool.wrap(checkpoint)
    x = torch.randn(1024, device='cuda', requires_grad=True)
    y = call(torch.sin, x, use_reentrant=False)
    z = call(torch.cos, x, use_reentrant=False)
    assert pool.peak == pool.live == 4096
    (y + z).sum().backward()
    torch.testing.assert_close(x.grad, x.cos() - x.sin())
    assert pool.live == 0
    batch = [train.Example([1], [2, 3, 4]), train.Example([1, 3], [3])]
    model = NS(_kai_copy_stream=torch.cuda.Stream())
    rows = list(activations.prefetch(model, [batch, None, [], batch], 0))
    assert rows[1:3] == [None, []]
    inputs, labels = train.collate(batch, 0, torch.device('cuda'))
    for item in (rows[0], rows[-1]):
        torch.testing.assert_close(item.inputs, inputs)
        torch.testing.assert_close(item.labels, labels)
