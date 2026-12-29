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
    (dict(compile=dict(graphs=1, stable=False)), 'unverified compile coverage'),
    (dict(compile=dict(graphs=1, coverage_verified=False)), 'unverified compile coverage'),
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


def test_shared_tensor_regions_capture_loop_weights_and_replay_without_breaks(monkeypatch):
    """Use actual Dynamo but a graph executor, so CPU CI needs no native compiler."""
    torch = pytest.importorskip('torch')
    from copy import deepcopy
    from torch.utils.checkpoint import checkpoint
    from training.compilation import _Regions, _swiglu, _rms_norm, _residual, snapshot, timing_report

    class Region(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projections = torch.nn.ModuleList([torch.nn.Linear(8, 16), torch.nn.Linear(8, 16),
                                                    torch.nn.Linear(16, 8)])
            self.adapters = torch.nn.ModuleList([
                torch.nn.Sequential(torch.nn.Linear(p.in_features, 4, bias=False),
                                    torch.nn.Linear(4, p.out_features, bias=False))
                for p in self.projections])

        def forward(self, x, second):
            gate, up, down = self.projections
            a, b, c = self.adapters
            def project(y, p, adapter):
                result = p(y)
                return result + adapter(y) if second else result

            hidden = torch.nn.functional.silu(project(x, gate, a)) * project(x, up, b)
            return project(hidden, down, c)

    def inputs(module, x, second):
        return (x, *[(p.weight, p.bias, *((a[0].weight, a[1].weight) if second else ()))
                     for p, a in zip(module.projections, module.adapters, strict=True)])

    torch._dynamo.reset()
    before = torch.nn.ModuleList([Region(), Region()])
    after = deepcopy(before)
    stats = dict(graphs=0, regions={}, observe_shapes=True)
    book = _Regions(torch, lambda graph, _: graph.forward, stats)
    names = list(after.state_dict())
    identities = list(after.parameters())
    for module in after:
        book.install('decoder-swiglu', _swiglu, module, 'forward', module.forward,
                     lambda x, second, m=module: inputs(m, x, second),
                     children=tuple(m for m in module.modules() if m is not module))
    assert list(after.parameters()) == identities and list(after.state_dict()) == names

    def update():
        for length in (5, 9):
            x = torch.randn(1, length, 8, requires_grad=True)
            for eager, compiled in zip(before, after, strict=True):
                for second in (False, True):
                    left = checkpoint(lambda z: eager(z, second), x, use_reentrant=False)
                    right = checkpoint(lambda z: compiled(z, second), x, use_reentrant=False)
                    torch.testing.assert_close(left, right)
                    torch.testing.assert_close(
                        torch.autograd.grad(left.square().mean(), (x, *eager.parameters()), allow_unused=True),
                        torch.autograd.grad(right.square().mean(), (x, *compiled.parameters()), allow_unused=True))

    update()
    warm = snapshot(stats)
    update()
    info = timing_report(warm, snapshot(stats))
    assert info['stable'] and info['coverage_verified']
    assert info['regions']['decoder-swiglu']['targets'] == 2
    assert info['regions']['decoder-swiglu']['timed']['calls'] > 0
    # Shared functions specialize by shape/visit if needed, not per module.
    assert info['graphs'] <= 4
    # Hooks on a bypassed child still run, and a timed eager fallback is not
    # allowed to masquerade as complete compiled-region coverage.
    seen = []
    handle = after[0].projections[0].register_forward_hook(lambda *args: seen.append(True))
    x = torch.randn(1, 5, 8)
    try:
        torch.testing.assert_close(after[0](x, True), before[0](x, True))
    finally:
        handle.remove()
    assert seen
    assert not timing_report(warm, snapshot(stats))['coverage_verified']
    # Check block's pure tensor arithmetic under the eager FX executor too.
    torch.testing.assert_close(torch.compile(_rms_norm, backend='eager', fullgraph=True)(x, torch.zeros(8), 1e-5),
                               _rms_norm(x, torch.zeros(8), 1e-5))
    values = (x, x * .5, x * 2, torch.zeros(8), torch.zeros(8), x.dtype)
    torch.testing.assert_close(torch.compile(_residual, backend='eager', fullgraph=True)(*values), _residual(*values))


@pytest.mark.parametrize('kind', ['fixed', 'mixed'])
def test_compile_cli_keeps_matched_warmup_and_synthetic_shapes(kind, monkeypatch, tmp_path):
    """Public entry point and JSON report with a deliberately simulated worker."""
    pytest.importorskip('torch')
    from contextlib import nullcontext
    from training import qwen, verify
    from training.benchmarking import weights
    from training.planning import hardware

    monkeypatch.setattr(weights, 'snapshot', lambda: nullcontext(None))
    monkeypatch.setattr(hardware, 'model_revision', lambda *a: 'rev')
    config = dict(num_hidden_layers=24, max_position_embeddings=32, model_type='qwen3_5_text')
    monkeypatch.setattr(qwen, 'config_for_model', lambda *a: NS(to_dict=lambda: config))
    calls = []

    def worker(layout, visible, *, payload, **kwargs):
        calls.append(payload)
        spec = payload['workload']
        row = dict(status='passed', first_loss=2., first_grad_norm=4., gradients=[1., 2.],
                   effective_tokens=spec['effective_tokens'], supervised_tokens=spec['supervised_tokens'],
                   tokens_per_second=100., effective_tokens_per_second=100., step_seconds=[1.] * payload['samples'],
                   warmup_seconds=2., warmup_steps=payload['warmup_steps'], measured_peak_bytes=[], gdn_dispatch=['torch'])
        if payload['compile_mode'] != 'off':
            row['compile'] = dict(mode='block', graphs=2, stable=True, coverage_verified=True)
        return row

    monkeypatch.setattr(plan_benchmark, 'worker_command', worker)
    report = cli.main(['verify', 'cpt', '--device', 'cpu', '--model', 'fixture',
                       '--focus', 'compile', '--kai', '--optimizer', 'mix', '--max-length', '16', '--lastkv-chunk-size', '4',
                       '--examples', '4', '--warmup-updates', '3', '--synthetic-shapes', kind,
                       '--repeats', '3', '--json', str(tmp_path / 'compile.json')])
    assert report['ok'] and report['warmup'] == 3
    assert len(report['mtp_depths']) == 6
    assert len(calls) == 2 and calls[0]['workload'] == calls[1]['workload']
    assert all(p['warmup_steps'] == 3 for p in calls)
    lengths = {n for rank in calls[0]['workload']['ranks'] for batch in rank for _, n, _ in batch}
    assert (len(lengths) == 1) == (kind == 'fixed')


def test_actual_tiny_kai_compile_matches_eager_under_lastkv(monkeypatch, tmp_path):
    """Run the real worker through Verify on CPU when pinned Transformers is installed."""
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    from contextlib import nullcontext, redirect_stdout
    from io import StringIO
    import json
    from statistics import median
    from torch._dynamo.backends import registry
    from kai_model import ple_config
    from training import qwen
    from training.benchmarking import weights
    from training.planning import hardware

    torch._dynamo.reset()
    monkeypatch.setattr(registry, 'lookup_backend', lambda _: lambda graph, inputs: graph.forward)
    # Retain the actual reader/optimizer path with small test-only embeddings.
    monkeypatch.setattr(ple_config, 'ROWS', 256)
    monkeypatch.setitem(ple_config.ROWS_BY_VERSION, ple_config.VERSION, 256)
    config = transformers.Qwen3_5TextConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=24, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
        layer_types=(['linear_attention'] * 3 + ['full_attention']) * 6, tie_word_embeddings=True,
        mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False,
        rope_parameters=dict(rope_type='default', rope_theta=10000, mrope_section=[1, 1, 0], partial_rotary_factor=.25))
    monkeypatch.setattr(weights, 'snapshot', lambda: nullcontext(None))
    monkeypatch.setattr(hardware, 'model_revision', lambda *a: 'fixture')
    monkeypatch.setattr(qwen, 'config_for_model', lambda *a: config)

    def worker(layout, visible, *, payload, **kwargs):
        # The real loader, native reference GDN, ancestral chunk scheduler,
        # loss, checkpoint replay, gradients and optimizer run in-process.
        # No subprocess watchdog or accelerator needed for this CPU fixture.
        torch._dynamo.reset()
        output = StringIO()
        with redirect_stdout(output):
            plan_benchmark.train_trial(payload)
        record = json.loads(next(line[len(plan_benchmark.MARKER):] for line in output.getvalue().splitlines()
                                 if line.startswith(plan_benchmark.MARKER)))
        if record.get('status') == 'compile_unstable':
            return record
        return dict(status='passed', tokens_per_second=record['tokens_per_step'] / median(record['step_seconds']), **record)

    monkeypatch.setattr(plan_benchmark, 'worker_command', worker)
    report = cli.main(['verify', 'cpt', '--focus', 'combo', '--device', 'cpu', '--kai', '--optimizer', 'mix',
                       '--model', 'fixture', '--lastkv-chunk-size', '4', '--mtp-depth', '1', '--loop-lora-rank', '4',
                       '--max-length', '13', '--examples', '2', '--batch-size', '1', '--synthetic-shapes', 'mixed',
                       '--compile', 'block', '--ablate', 'compile', '--activation-checkpointing', 'full',
                       '--warmup-updates', '2', '--repeats', '3', '--gdn-kernels', 'off',
                       '--json', str(tmp_path / 'tiny-compile.json')])
    assert report['ok'] and report['effects'][0]['parity']
    info = report['runs'][0]['compile']
    assert info['coverage_verified'] and info['stable'] and info['timed_new_graphs'] == 0
    assert set(info['regions']) == {'decoder-swiglu', 'decoder-rmsnorm', 'gated-writeback'}
    assert info['regions']['decoder-swiglu']['targets'] == 24
    assert info['regions']['decoder-rmsnorm']['targets'] == 48
    assert info['regions']['gated-writeback']['targets'] == 48
    assert report['runs'][0]['compile_workload']['length_mode'] == 'mixed'
