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
    cpt_old, cpt_new = data_cache_compat.CPT_EXECUTION['execution.py']
    assert middle == cpt_old
    prefetch_old, prefetch_new = data_cache_compat.PLAN_PREFETCH_DEFAULTS['execution.py']
    assert cpt_new == prefetch_old
    assert (prefetch_new, sha256(Path(execution.__file__).read_bytes()).hexdigest()) == data_cache_compat.PACKED_PROJECTION_BATCH['execution.py']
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
    lookup = registry.lookup_backend
    monkeypatch.setattr(registry, 'lookup_backend', lambda name: (lambda graph, inputs: graph.forward)
                        if name == 'inductor' else lookup(name))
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
                       '--loss-backend', 'streamed', '--logit-chunk-size', '4',
                       '--warmup-updates', '2', '--repeats', '3', '--gdn-kernels', 'off',
                       '--json', str(tmp_path / 'tiny-compile.json')])
    assert report['ok'] and report['effects'][0]['parity']
    assert report['runs'][0]['policy'].get('shared_mtp') == 'v1'
    info = report['runs'][0]['compile']
    assert info['coverage_verified'] and info['stable'] and info['timed_new_graphs'] == 0
    assert set(info['regions']) == {'decoder-post-mixer', 'decoder-rmsnorm'}
    # 24 trunk layers plus the MTP decoder, and its three predictor norms.
    assert info['regions']['decoder-post-mixer']['targets'] == 25
    assert info['regions']['decoder-rmsnorm']['targets'] == 28
    assert report['runs'][0]['compile_workload']['length_mode'] == 'mixed'


def test_production_regions_cache_absent_hooks_without_timed_counters(monkeypatch):
    """No hot-path reporting or module-tree scan on a stable hook-free region."""
    torch = pytest.importorskip('torch')
    from training import compilation

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(3, 3, bias=False)

        def forward(self, x):
            return self.proj(x)

    m = M()
    original = m.forward
    scans = []
    scan = compilation._hooks
    monkeypatch.setattr(compilation, '_hooks', lambda children: (scans.append(True), scan(children))[1])
    stats = dict(graphs=0, regions={}, observe_calls=False)
    book = compilation._Regions(torch, lambda graph, inputs: graph.forward, stats)
    book.install('linear-fixture', compilation._linear, m, 'forward', original,
                 lambda x: (x, (m.proj.weight, m.proj.bias)), children=(m.proj,))
    x = torch.randn(1, 5, 3)
    for _ in range(3):
        torch.testing.assert_close(m(x), original(x))
    assert len(scans) == 1 and stats['graphs'] == 1
    info = stats['regions']['linear-fixture']
    assert info['calls'] == info['compiled_calls'] == info['eager_calls'] == 0
    hook = m.proj.register_forward_hook(lambda module, args, output: output + 2)
    try:
        torch.testing.assert_close(m(x), original(x))
    finally:
        hook.remove()
    torch.testing.assert_close(m(x), original(x))
    n = len(scans)
    torch.testing.assert_close(m(x), original(x))
    assert len(scans) == n  # Cached again after hook removal.
    events = []
    global_hook = torch.nn.modules.module.register_module_forward_hook(
        lambda module, args, output: events.append(module))
    try:
        m(x)
        assert m.proj in events
    finally:
        global_hook.remove()


@pytest.mark.parametrize('policy', ['full', 'mlp', 'mixer'])
def test_post_mixer_region_preserves_lastkv_loop_lora_mtp_and_selective_boundaries(policy, monkeypatch):
    """Actual modules, nonzero adapters/gates, checkpoint replay and child hooks."""
    torch = pytest.importorskip('torch')
    pytest.importorskip('transformers')
    from copy import deepcopy
    from kai_model import mtp, projection
    from kai_model.architecture import apply_architecture
    from training import compilation, train
    from .test_selective_recompute import tiny, configure
    from torch._dynamo.backends import registry

    torch._dynamo.reset()
    lookup = registry.lookup_backend
    monkeypatch.setattr(registry, 'lookup_backend', lambda name: (lambda graph, inputs: graph.forward)
                        if name == 'inductor' else lookup(name))
    base = apply_architecture(tiny(6), 'loop', loop_lora=True, loop_lora_rank=4,
                              gated_residual=True, lastkv_chunk_size=4)
    base.config.mtp_num_hidden_layers = 1
    base.config.mtp_use_dedicated_embeddings = False
    mtp.attach(base, mtp.Predictor(base.config), .3, 2)
    projection.attach(base, dict(backend='chunked', chunk_size=4))
    with torch.no_grad():
        for name, p in base.named_parameters():
            if any(tag in name for tag in ('kai_lora_b', 'kai_second_norm', 'kai_attn_residual', 'kai_mlp_residual')):
                p.normal_(std=.03)
    reference, actual = deepcopy(base), deepcopy(base)
    configure(reference, policy)
    hw = configure(actual, policy, compile_mode='block')
    stats = hw['compile']
    stats['observe_calls'] = True
    batch = [train.Example([1, 2], [3, 4, 5, 6, 7, 8, 9])]
    for _ in range(2):
        for model in (reference, actual):
            model.zero_grad(set_to_none=True)
            loss = train.loss_sum(model, batch, 0, torch.device('cpu'))
            loss.backward()
            if model is reference:
                expected = loss.detach()
            else:
                torch.testing.assert_close(loss.detach(), expected, rtol=2e-5, atol=1e-6)
        for (name, a), (other, b) in zip(reference.named_parameters(), actual.named_parameters(), strict=True):
            assert name == other
            assert a.grad is not None and b.grad is not None, name
            torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=3e-6, msg=name)
        if _ == 0:
            warm = compilation.snapshot(stats)
    info = compilation.timing_report(warm, compilation.snapshot(stats))
    assert info['stable'] and info['coverage_verified'], info
    assert info['regions']['decoder-post-mixer']['targets'] == (1 if policy == 'mlp' else 25)
    if policy == 'mlp':
        # MTP prediction uses its own existing wrapper; only the trunk MLPs
        # have the separate selective checkpoint boundary.
        assert info['regions']['decoder-swiglu']['targets'] == 24
        assert all(hasattr(layer.mlp, '_kai_plain_forward') for layer in actual.model.layers)
    else:
        assert 'decoder-swiglu' not in info['regions'] and 'gated-writeback' not in info['regions']
        # A late child hook must execute instead of disappearing in fusion.
        seen = []
        hook = actual.model.layers[0].mlp.gate_proj.register_forward_hook(lambda *args: seen.append(True))
        try:
            train.loss_sum(actual, batch, 0, torch.device('cpu')).backward()
        finally:
            hook.remove()
        assert seen
        assert not compilation.timing_report(warm, compilation.snapshot(stats))['coverage_verified']


def test_lastkv_compile_seam_resume_source_bridge():
    from training.data_cache_compat import LASTKV_COMPILE_SEAM, PACKING_RUNTIME, PACKED_PROJECTION_BATCH, pre_cpt_tokens_match

    old, new = LASTKV_COMPILE_SEAM['lastkv.py']
    path = Path(__file__).resolve().parents[1] / 'kai_model' / 'lastkv.py'
    assert new == PACKING_RUNTIME['lastkv.py'][0]
    assert PACKING_RUNTIME['lastkv.py'][1] == PACKED_PROJECTION_BATCH['lastkv.py'][0]
    assert sha256(path.read_bytes()).hexdigest() == PACKED_PROJECTION_BATCH['lastkv.py'][1]
    previous = dict(stage='cpt', architecture=dict(lastkv_chunk_size=4), source_sha256={'lastkv.py': old})
    current = dict(previous, source_sha256={'lastkv.py': PACKED_PROJECTION_BATCH['lastkv.py'][1]})
    assert pre_cpt_tokens_match(previous, current)
    assert not pre_cpt_tokens_match(previous, dict(current, architecture=dict(lastkv_chunk_size=8)))
    assert not pre_cpt_tokens_match(previous, dict(current, source_sha256={'lastkv.py': 'unreviewed'}))


def test_native_inductor_post_mixer_gradients(monkeypatch):
    """Optional native CPU compiler witness, not a GPU throughput claim."""
    import os
    if os.environ.get('KAI_TEST_NATIVE_INDUCTOR') != '1':
        pytest.skip('set KAI_TEST_NATIVE_INDUCTOR=1 to exercise native Inductor codegen')
    torch = pytest.importorskip('torch')
    from training.compilation import _post_mixer
    from torch import nn

    torch._dynamo.reset()
    torch.manual_seed(8)
    x = torch.randn(2, 5, 8, requires_grad=True)
    norm = nn.Parameter(torch.randn(8) * .04)
    gate_params = tuple(nn.Parameter(torch.randn(8) * .05) for _ in range(4))
    mlp_params = tuple((nn.Parameter(torch.randn(o, i) * .1), None,
                        nn.Parameter(torch.randn(4, i) * .1),
                        nn.Parameter(torch.randn(o, 4) * .1))
                       for i, o in ((8, 16), (8, 16), (16, 8)))
    all_params = (x, norm, *gate_params, *(p for proj in mlp_params for p in proj if p is not None))
    compiled = torch.compile(_post_mixer, dynamic=True, fullgraph=True, backend='inductor')

    # Independent stock arithmetic, with nonzero LoRA and both writebacks.
    def eager(residual, normalized, update, weight, eps, projections, gates):
        from torch.nn import functional as F

        def gate(residual, normed, update, gain, bias):
            score = torch.addcmul(bias.float(), normed.float(), gain.float())
            return torch.addcmul(residual.float(), update.float(), 2 * score.sigmoid()).to(
                torch.result_type(residual, update))

        def project(tensor, values):
            return F.linear(tensor, values[0], values[1]) + F.linear(F.linear(tensor, values[2]), values[3])

        hidden = gate(residual, normalized, update, *gates[:2])
        normed = (hidden.float() * torch.rsqrt(hidden.float().square().mean(-1, keepdim=True) + eps)
                  * (1 + weight.float())).type_as(hidden)
        update = project(F.silu(project(normed, projections[0])) * project(normed, projections[1]),
                         projections[2])
        return gate(hidden, normed, update, *gates[2:])

    for length in (5, 3):
        values = (x[:, :length], x[:, :length] / 3, x[:, :length] * .2,
                  norm, 1e-6, mlp_params, gate_params)
        baseline, actual = eager(*values), compiled(*values)
        torch.testing.assert_close(actual, baseline, atol=3e-6, rtol=3e-5)
        expected_grads = torch.autograd.grad(baseline.square().mean(), all_params, retain_graph=True)
        actual_grads = torch.autograd.grad(actual.square().mean(), all_params)
        torch.testing.assert_close(actual_grads, expected_grads, atol=3e-6, rtol=3e-5)


def test_post_mixer_mixed_autocast_stock_cast_order():
    """FP32 residual writeback and BF16 autocast MLP, including weight grads."""
    torch = pytest.importorskip('torch')
    pytest.importorskip('transformers')
    from copy import deepcopy
    from kai_model.architecture import apply_architecture
    from .test_selective_recompute import tiny, configure
    from torch._dynamo.backends import registry
    from unittest.mock import patch

    torch._dynamo.reset()
    lookup = registry.lookup_backend
    base = apply_architecture(tiny(6), gated_residual=True)
    ref, actual = deepcopy(base), deepcopy(base)
    configure(ref, 'off')
    with patch.object(registry, 'lookup_backend', lambda name: (lambda graph, inputs: graph.forward)
                      if name == 'inductor' else lookup(name)):
        hw = configure(actual, 'off', compile_mode='block')
        for model in (ref, actual):
            with torch.autocast('cpu', dtype=torch.bfloat16):
                logits = model(torch.arange(1, 7).unsqueeze(0), use_cache=False).logits
                loss = logits.float().square().mean()
            loss.backward()
            if model is ref:
                expected = (logits.detach(), loss.detach(), [p.grad for p in model.parameters()])
            else:
                torch.testing.assert_close((logits.detach(), loss.detach(), [p.grad for p in model.parameters()]),
                                           expected, rtol=2e-5, atol=1e-6)
        assert hw['compile']['graphs'] > 0


@pytest.mark.parametrize('packed_gdn', ['native-varlen', 'segmented-stock-forward'])
def test_plan_prefetch_defaults_bridge_unchanged_packed_training(packed_gdn):
    import argparse

    old, new = data_cache_compat.PLAN_PREFETCH_DEFAULTS['execution.py']
    assert sha256(Path(execution.__file__).read_bytes()).hexdigest() == new
    options = argparse.ArgumentParser()
    execution.add_options(options, runtime=True, planner=False)
    defaults = options.parse_args([])
    assert (defaults.prefetch_depth, defaults.async_checkpoint_mib) == (0, 0)
    options = argparse.ArgumentParser()
    execution.add_options(options, runtime=True, planner=True)
    defaults = options.parse_args([])
    assert (defaults.prefetch_depth, defaults.async_checkpoint_mib) == (None, None)
    pinned = options.parse_args(['--prefetch-depth', '0', '--async-checkpoint-mib', '0'])
    assert (pinned.prefetch_depth, pinned.async_checkpoint_mib) == (0, 0)

    # Chain through the prior reviewed CPT execution transition as well as
    # direct same-stage resume; only the exact two source pins may change.
    previous = dict(stage='cpt', packed_execution={'gated_delta_net': packed_gdn, 'full_attention': 'segmented-sdpa'},
                    architecture={'lastkv_chunk_size': 512}, source_sha256={
                        **{name: pair[1] for name, pair in data_cache_compat.CPT_EXECUTION.items()},
                        'execution.py': old, 'plan_storage.py': data_cache_compat.PLAN_STORAGE_SHA256})
    current = dict(previous, source_sha256={**previous['source_sha256'], 'execution.py': new})
    assert data_cache_compat.pre_cpt_tokens_match(previous, current)
    earlier = data_cache_compat.before_cpt_execution(previous)
    assert earlier is not None and data_cache_compat.pre_cpt_tokens_match(earlier, current)
    assert not data_cache_compat.pre_cpt_tokens_match(
        previous, dict(current, packed_execution={'gated_delta_net': 'changed'}))
    assert not data_cache_compat.pre_cpt_tokens_match(
        previous, dict(current, source_sha256={**current['source_sha256'], 'execution.py': 'unknown'}))
    assert not data_cache_compat.pre_cpt_tokens_match(
        previous, dict(current, source_sha256={k: v for k, v in current['source_sha256'].items() if k != 'plan_storage.py'}))
