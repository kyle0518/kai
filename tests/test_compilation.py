"""Numerical, replay, and planner acceptance checks for regional compilation."""
from functools import partial
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from training import cli, data_cache_compat, execution, plan_benchmark, plan_training
from training.planning import compile_trials


@pytest.mark.parametrize('scope', ['block', 'mlp'])
def test_dynamic_training_replay_and_eager_restore(scope, monkeypatch):
    torch = pytest.importorskip('torch')
    from torch._dynamo.backends import registry
    from torch.utils.checkpoint import checkpoint

    # Exercise Dynamo with a lightweight graph executor in the CPU test suite.
    lookup = registry.lookup_backend
    monkeypatch.setattr(registry, 'lookup_backend', lambda name: (lambda graph, inputs: graph.forward)
                        if name == 'inductor' else lookup(name))

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.SiLU())
            self.gradient_checkpointing = True
            self._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)

        def body(self, x, scale):
            return x + self.mlp(x) * scale

        def forward(self, x):
            if self.training:
                return self._gradient_checkpointing_func(partial(Block.body, self, scale=2), x)
            return self.body(x, 2)

    def build():
        m = torch.nn.Module()
        m.model = torch.nn.Module()
        m.model.layers = torch.nn.ModuleList([Block()])
        return m

    original, compiled = build(), build()
    compiled.load_state_dict(original.state_dict())
    before = list(compiled.parameters())
    hw = {}
    execution.configure(compiled, NS(compile_mode=scope), torch.float32, torch.device('cpu'), hw)
    assert list(compiled.parameters()) == before
    assert original.state_dict().keys() == compiled.state_dict().keys()
    with torch.no_grad():
        compiled.eval().model.layers[0](torch.randn(2, 6, 8))
    assert not hw['compile'].get('graphs')
    opts = [torch.optim.AdamW(m.parameters()) for m in (original, compiled)]
    for length in (5, 9):
        x = torch.randn(2, length, 8)
        for m, opt in zip((original, compiled), opts):
            opt.zero_grad()
            m.train().model.layers[0](x).square().mean().backward()
            opt.step()
        for left, right in zip(original.parameters(), compiled.parameters()):
            torch.testing.assert_close(left.grad, right.grad)
            torch.testing.assert_close(left, right)
    assert hw['compile']['graphs'] > 0
    restored = build()
    restored.load_state_dict(compiled.state_dict(), strict=True)
    opt = torch.optim.AdamW(restored.parameters())
    opt.load_state_dict(opts[1].state_dict())
    assert opt.state[next(restored.parameters())]['step'] == 2


def test_packed_source_pin():
    old, new = data_cache_compat.COMPILE_EXECUTION['execution.py']
    before, current = data_cache_compat.FSDP_POLICIES['execution.py']
    assert (new, before) == data_cache_compat.NWAY_MP['execution.py']
    start, middle = data_cache_compat.LASTKV_OFF['execution.py']
    assert current == start
    assert (middle, sha256(Path(execution.__file__).read_bytes()).hexdigest()) == data_cache_compat.CPT_EXECUTION['execution.py']
    sig = dict(stage='sft', packed_execution={'gated_delta_net': 'native-varlen'},
               source_sha256={'execution.py': new, 'train.py': data_cache_compat.ENGINE_SPLIT['train.py'],
                              'plan_storage.py': data_cache_compat.PLAN_STORAGE_SHA256})
    previous = dict(sig, source_sha256={**sig['source_sha256'], 'execution.py': old})
    assert data_cache_compat.pre_cpt_tokens_match(previous, sig)
    assert not data_cache_compat.pre_cpt_tokens_match(previous, dict(sig, packed_execution={}))


def timing(seconds=1., **overrides):
    return dict(dict(status='passed', tokens_per_second=100 / seconds, step_seconds=[seconds] * 3,
                     first_loss=2., first_grad_norm=4., gradients=[1., 2.], effective_tokens=100,
                     supervised_tokens=100, measured_peak_bytes=[100], warmup_seconds=3., gdn_dispatch=['torch'],
                     compile=dict(graphs=1), effective_tokens_per_second=100 / seconds,
                     setup_seconds=1., cache='off'), **overrides)


@pytest.mark.parametrize('change, decision', [
    (dict(supervised_tokens=99), 'workload mismatch'),
    (dict(compile=dict(graphs=0)), 'unmatched backend'),
    (dict(gdn_dispatch=['fla']), 'unmatched backend'),
    (dict(measured_peak_bytes=[199]), 'insufficient VRAM headroom'),
    (dict(warmup_seconds=600.), 'warmup exceeds savings'),
    (dict(status='timeout'), 'timeout'),
    (dict(seconds=1.2), 'slower'),
    (dict(seconds=.99), 'similar'),
    ({}, 'eligible'),
])
def test_recommendation_gates(change, decision):
    layout = NS(mixed_precision='off', cards=[NS(free=200)], peaks=[NS(margin=10)])
    row = timing(**{'seconds': .75, **change})
    assert compile_trials.assess(layout, timing(), row, 10000) == decision


@pytest.mark.parametrize('change', [dict(first_loss=3.), dict(gradients=[-1., 2.])])
def test_only_verify_runs_numerical_comparisons(change):
    from training import verify
    assert verify.compare(timing(), timing(**change), 'off')['verdict'] == 'MISMATCH'


def test_plan_single_recipe_renders_measured_compile_mode(tmp_path, monkeypatch):
    from .test_plan_training import PlanTests, card

    monkeypatch.setattr(plan_training, 'detect', lambda _: ([card(0, 64)], 1, True, []))
    model = dict(PlanTests.budget, parameters=100, config={}, linear_ce=dict(backend='standard'))
    monkeypatch.setattr(plan_training, 'model_budget', lambda *_: ('test', model))
    calls = []

    def worker(layout, visible, *, payload, **kwargs):
        if 'compile_mode' not in payload:
            return timing()
        calls.append(payload)
        scope = payload['compile_mode']
        row = timing({'off': 1., 'mlp': .75, 'block': .5}[scope], effective_tokens=99 if scope == 'block' else 100)
        for field in ('first_loss', 'first_grad_norm', 'gradients'):
            del row[field]
        return row

    monkeypatch.setattr(plan_benchmark, 'worker_command', worker)
    args = ['plan', 'cpt', '--goal', 'throughput', '--json', '--batch-size', '1', '--max-steps', '100',
            '--activation-checkpointing', 'full', '--h2d-prefetch', 'off',
            '--max-length', '64', '--optimizer', 'adafactor', '--data', str(tmp_path)]
    result = cli.main(args)
    assert [p['compile_mode'] for p in calls] == ['off', 'mlp', 'block']
    assert all(p['workload'] == calls[0]['workload'] and not p.get('check_numerics') and not p.get('verify') for p in calls)
    assert '--compile mlp' in result['recommended_usage']
    assert result['tokens_per_second'] == 100 / .75
    assert all('gradients' not in r for r in result['benchmark']['compilation']['runs'])
    calls.clear()
    assert '--compile' not in cli.main(args + ['--compile', 'off'])['recommended_usage']
    assert not calls


def test_verify_reverse_pair_keeps_compile_scope():
    from .test_verify import VerifyTests

    eager = dict(warmup_seconds=1., worker_peak_rss_bytes=100)
    candidate = dict(warmup_seconds=5., compile=dict(graphs=2), step_seconds=[.75] * 5,
                     tokens_per_second=100 / .75, worker_peak_rss_bytes=120)
    result, calls = VerifyTests().simulate(eager, candidate, focus='compile', compile_mode='mlp',
                                          extra=(candidate, eager))
    assert [p['compile_mode'] for p in calls] == ['off', 'mlp', 'mlp', 'off']
    assert all(p['workload'] == calls[0]['workload'] for p in calls)
    assert result['runs'][1]['break_even_updates'] == 16
    assert result['runs'][1]['comparison']['verdict'] == 'CONFIRMED'


def test_verify_mix_config_matches_training_and_gpu_preflight(monkeypatch, tmp_path):
    from training import optimizer_mix, precision, verify
    import json

    config = optimizer_mix.load()
    config['groups']['mlp']['weight_decay'] = .2
    monkeypatch.setattr(precision, 'capable', lambda torch, i: NS(bf16=i == 1))
    monkeypatch.setattr(plan_training, 'model_budget', lambda args, torch:
                        ('rev', dict(single=(5, 1), fp32_muon=dict(single=(5, 3)), config={})))
    fake = NS(cuda=NS(mem_get_info=lambda i: ([9, 7][i], 16)))
    args = NS(optimizer='mix', optimizer_mix=config, nproc=None, parallelism='auto')
    assert verify.cuda_setup(args, fake, 2)[2] == [0]
    args.parallelism = 'ddp'
    with pytest.raises(ValueError, match='enough free memory'):
        verify.cuda_setup(args, fake, 2)
    from training import qwen
    config_path = tmp_path / 'mix.json'
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr(plan_training, 'model_revision', lambda *_: 'rev')
    monkeypatch.setattr(qwen, 'config_for_model', lambda *_: NS(to_dict=lambda: dict(max_position_embeddings=1024)))
    calls = []

    def run(layout, visible, *, payload, **kwargs):
        calls.append(payload)
        return timing()

    monkeypatch.setattr(plan_benchmark, 'worker_command', run)
    result = verify.main(['--device', 'cpu', '--optimizer', 'mix', '--optimizer-config', str(config_path),
                          '--focus', 'compile'])
    assert result['optimizer_mix'] == config
    assert len(calls) == 2
    assert all(p['optimizer'] == 'mix' and p['optimizer_mix'] == config for p in calls)
