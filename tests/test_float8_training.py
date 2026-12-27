"""FP8 CLI, layout, conversion and checkpoint checks independent of CUDA availability."""
from argparse import ArgumentParser
import io
import json
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from training import float8_training as fp8
from training import optimizers, qwen
from training.verification import float8 as verify_float8


def test_off_is_lazy_and_legacy_checkpoints_stay_off(monkeypatch):
    monkeypatch.setattr(fp8, 'version', lambda _: pytest.fail('unrequested dependency check'))
    for planner in (True, False):
        parser = ArgumentParser()
        fp8.add_options(parser, planner=planner)
        args = parser.parse_args([])
        assert args.float8 == ('off' if planner else None)
        assert fp8.resolve(args, {}) is None
        assert list(fp8.flags(args)) == []
        hardware = {}
        fp8.configure(None, args, None, hardware)
        assert hardware == {}
        fp8.validate_config(None, args.float8)
    with pytest.raises(ValueError, match='Resume mismatch'):
        fp8.resolve(NS(float8='tensorwise'), {})


@pytest.mark.parametrize('recipe', fp8.RECIPES)
def test_resume_pins_recipe_and_torchao_version(monkeypatch, recipe):
    parser = ArgumentParser()
    fp8.add_options(parser)
    monkeypatch.setattr(fp8, 'version', lambda package: '0.18.0')
    args = parser.parse_args(['--float8', recipe])
    fp8.check(parser, args)
    saved = dict(float8=fp8.resolve(args))
    resumed = parser.parse_args([])
    assert fp8.resolve(resumed, saved) == saved['float8']
    assert list(fp8.flags(resumed)) == ['--float8', recipe]
    with pytest.raises(ValueError, match='Resume mismatch'):
        fp8.resolve(NS(float8='off'), saved)
    monkeypatch.setattr(fp8, 'version', lambda package: 'other')
    with pytest.raises(ValueError, match='torchao version'):
        fp8.resolve(NS(), saved)
    with pytest.raises(ValueError, match='Invalid checkpoint'):
        fp8.resolve(NS(), dict(float8='invalid'))

    def missing(package):
        raise fp8.PackageNotFoundError(package)

    monkeypatch.setattr(fp8, 'version', missing)
    with pytest.raises(ValueError, match='Install optional torchao'):
        fp8.resolve(args)


@pytest.mark.parametrize('options', [
    dict(stage='sft'), dict(stage='qat'), dict(device='cpu'), dict(device='tpu'),
    dict(mixed_precision='fp16'), dict(mixed_precision='off'), dict(fsdp2=True),
    dict(parallelism='fsdp2'), dict(parallelism='mp'), dict(split_model=True), dict(mp_pipeline=True),
    dict(parallelism='cp'), dict(context_parallel=True),
])
def test_explicit_and_inherited_incompatible_settings_fail(options):
    with pytest.raises(SystemExit):
        fp8.check(ArgumentParser(), NS(float8='rowwise', **options))
    with pytest.raises(ValueError, match='--float8'):
        fp8.resolve(NS(**options), dict(float8=dict(recipe='rowwise')))


def test_preflight_needs_real_nvidia_sm90_bf16_and_fp32_masters(monkeypatch):
    cuda = NS(is_available=lambda: True, get_device_capability=lambda i: ((8, 9), (9, 0), (10, 0))[i])
    fake = NS(version=NS(cuda='13.0', hip=None), cuda=cuda)
    assert [fp8.supported(fake, i) for i in range(3)] == [False, True, True]
    fake.version.hip = '6'
    assert not fp8.supported(fake, 1)
    args = NS(float8='rowwise', parallelism='ddp')
    model = nn.Linear(1, 1)
    with pytest.raises(ValueError, match='SM90'):
        fp8.configure(model, args, torch.device('cpu'), {})
    monkeypatch.setattr(fp8, 'supported', lambda *_: True)
    with pytest.raises(ValueError, match='BF16'):
        fp8.configure(model, args, torch.device('cuda'), dict(mixed_precision='bf16'))
    model._kai_amp = torch.bfloat16
    with pytest.raises(ValueError, match='FP32 CUDA'):
        fp8.configure(model, args, torch.device('cuda'), dict(mixed_precision='bf16'))


@pytest.mark.parametrize('size,tensorwise,rowwise', [('0.8B', 42, 0), ('2B', 90, 42), ('4B', 120, 120)])
def test_guide_and_real_meta_decoder_agree(size, tensorwise, rowwise):
    from training.plan_memory import Shape

    config = qwen.pinned_text_config('Qwen/Qwen3.5-' + size)
    _, causal_lm = qwen.text_classes(config.model_type)
    with torch.device('meta'):
        model = causal_lm(config)
    for recipe, count in zip(fp8.RECIPES, (tensorwise, rowwise), strict=True):
        if not count:
            with pytest.raises(ValueError, match='no eligible'):
                fp8.validate_config(config, recipe)
            with pytest.raises(ValueError, match='no eligible'):
                fp8.inventory(model, recipe)
            continue
        fp8.validate_config(config.to_dict(), recipe)
        info = fp8.inventory(model, recipe)
        assert info['modules'] == count == sum(info['projections'].values())
        assert 0 < info['parameters'] < sum(p.numel() for p in model.parameters())
        assert not any('gate' in k or 'self_attn.q_proj' in k for k in info['projections'])
    shape = Shape.from_model(model, config)
    assert 0 < fp8.workspace_bytes(shape, 16) < fp8.workspace_bytes(shape, 17) == fp8.workspace_bytes(shape, 32)


def _model():
    model = nn.Module()
    model.config = NS(model_type='qwen3_5_text')
    model.model = nn.Module()
    model.model.embed_tokens = nn.Embedding(1040, 16)
    model.lm_head = nn.Linear(16, 1040, bias=False)
    model.lm_head.weight = model.model.embed_tokens.weight
    block = nn.Module()
    block.mlp = nn.Module()
    block.mlp.up_proj = nn.Linear(16, 4112, bias=False)
    block.mlp.gate_proj = nn.Linear(16, 4112, bias=False)
    block.mlp.down_proj = nn.Linear(4112, 16, bias=False)
    model.model.layers = nn.ModuleList([block])
    return model


def test_only_plain_large_aligned_decoder_linears_are_selected():
    class LoopProjection(nn.Linear):
        pass

    model = _model()
    block = model.model.layers[0]
    block.mlp.down_proj = LoopProjection(4112, 16, bias=False)
    block.self_attn = nn.Module()
    block.self_attn.k_proj = nn.Linear(16, 1041, bias=False)
    block.self_attn.v_proj = nn.Linear(16, 1040, bias=True)
    block.self_attn.q_proj = nn.Linear(16, 1040, bias=False)
    model.mtp = nn.Module()
    model.mtp.up_proj = nn.Linear(16, 1040, bias=False)
    assert list(fp8._targets(model, 'tensorwise')) == ['model.layers.0.mlp.up_proj']
    model.config.model_type = 'qwen3_5_moe_text'
    with pytest.raises(ValueError, match='dense'):
        fp8.validate_config(model.config, 'tensorwise')
    with pytest.raises(ValueError, match='dense'):
        fp8.inventory(model, 'rowwise')


class _Converted(nn.Linear):
    pass


def _convert(model, *, module_filter_fn, config):
    for name, original in list(model.named_modules()):
        if module_filter_fn(original, name):
            new = _Converted(original.in_features, original.out_features, bias=False, device='meta')
            new.weight = original.weight
            model.set_submodule(name, new, strict=True)


def _mock_setup(monkeypatch):
    monkeypatch.setattr(fp8, '_require_runtime', lambda *_: None)
    monkeypatch.setattr(fp8, 'version', lambda package: 'test')
    monkeypatch.setattr(fp8, '_backend', lambda recipe: (_convert, None))
    monkeypatch.setattr(fp8, '_probe', lambda *_: None)


def test_conversion_preserves_tie_checkpoint_optimizer_and_training_flags(monkeypatch):
    _mock_setup(monkeypatch)
    model = _model().eval()
    ids = [id(p) for p in model.parameters()]
    matrices = optimizers.hidden_matrices(model)
    optimizer = torch.optim.AdamW(model.parameters())
    hardware = {}
    fp8.configure(model, NS(float8='tensorwise'), torch.device('cpu'), hardware)
    assert hardware['float8']['modules'] == 2
    assert ids == [id(p) for p in model.parameters()]
    assert matrices == optimizers.hidden_matrices(model)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert type(model.lm_head) is nn.Linear
    mlp = model.model.layers[0].mlp
    assert not mlp.up_proj.training and type(mlp.up_proj) is _Converted
    assert type(mlp.gate_proj) is nn.Linear
    x = model.train().model.embed_tokens(torch.arange(17))
    y = mlp.down_proj(nn.functional.silu(mlp.gate_proj(x)) * mlp.up_proj(x))
    model.lm_head(y).square().mean().backward()
    optimizer.step()
    assert all(p.dtype == p.grad.dtype == torch.float32 for p in model.parameters())
    restored = _model()
    restored.load_state_dict(model.state_dict(), strict=True)
    resumed = torch.optim.AdamW(restored.parameters())
    resumed.load_state_dict(optimizer.state_dict())
    torch.testing.assert_close(resumed.state_dict(), optimizer.state_dict())
    assert restored.lm_head.weight is restored.model.embed_tokens.weight


def test_failure_on_any_rank_or_silent_conversion_is_fatal(monkeypatch):
    _mock_setup(monkeypatch)
    args, hw, device = NS(float8='tensorwise'), {}, torch.device('cpu')
    votes = []
    group = NS(all_finite=lambda ok, _: votes.append(ok) or False)
    with pytest.raises(RuntimeError, match='another rank'):
        fp8.configure(_model(), args, device, hw, group=group)
    monkeypatch.setattr(fp8, '_backend', lambda recipe: (lambda *a, **kw: None, None))
    with pytest.raises(RuntimeError, match='conversion failed'):
        fp8.configure(_model(), args, device, hw, group=group)

    def replace_master(model, **kwargs):
        model.lm_head.weight = nn.Parameter(model.lm_head.weight.clone())

    monkeypatch.setattr(fp8, '_backend', lambda recipe: (replace_master, None))
    with pytest.raises(RuntimeError, match='checkpoint'):
        fp8.configure(_model(), args, device, hw, group=group)

    def unavailable(*args):
        raise RuntimeError('no kernel')

    monkeypatch.setattr(fp8, '_probe', unavailable)
    with pytest.raises(RuntimeError, match='probe failed.*no kernel'):
        fp8.configure(_model(), args, device, hw, group=group)
    assert votes == [True, False, False, False]
    assert not hw


@pytest.mark.parametrize('recipe', fp8.RECIPES)
def test_optional_torchao_runs_real_scaled_mm_with_odd_token_count(recipe):
    pytest.importorskip('torchao.float8')
    convert, config = fp8._backend(recipe)
    assert config.pad_inner_dim and not config.emulate and not config.enable_fsdp_float8_all_gather
    original = nn.Linear(128, 128, bias=False)
    nn.init.constant_(original.weight, .125)
    layer = convert(original, config=config)
    assert layer.weight is original.weight
    x = torch.full((1, 17, 128), .125, requires_grad=True)
    y = layer(x.bfloat16())
    dx, dw = torch.autograd.grad(y.float().sum(), (x, layer.weight))
    assert y.dtype == torch.bfloat16 and dx.dtype == dw.dtype == torch.float32
    for actual, expected in ((y, 2.), (dx, 16.), (dw, 17 / 8)):
        torch.testing.assert_close(actual, torch.full_like(actual, expected), atol=0, rtol=.05)


def test_optional_torchao_replayed_step_after_reload_matches_continuous_training():
    pytest.importorskip('torchao.float8')
    from torch.utils.checkpoint import checkpoint

    def convert(model):
        backend = fp8._backend('tensorwise')
        state = torch.get_rng_state()
        fp8._convert(model, fp8._targets(model, 'tensorwise'), *backend)
        assert torch.equal(torch.get_rng_state(), state)

    def step(model, opt):
        mlp = model.train().model.layers[0].mlp

        def body(x):
            gate = nn.functional.silu(mlp.gate_proj(x)).bfloat16()
            # torchao uses CUDA autocast. Supply its BF16 inputs explicitly on CPU.
            return mlp.down_proj(gate * mlp.up_proj(x.bfloat16())).float()

        opt.zero_grad()
        y = checkpoint(body, model.model.embed_tokens(torch.arange(17)), use_reentrant=False)
        loss = model.lm_head(y).square().mean()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        return loss.detach(), norm

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(18)
        model = _model()
        opt = torch.optim.AdamW(model.parameters())
        convert(model)
        step(model, opt)
        file = io.BytesIO()
        torch.save(dict(full=model.state_dict(), optimizer=opt.state_dict()), file)
        file.seek(0)
        saved = torch.load(file, weights_only=True)
        restored = _model()
        restored.load_state_dict(saved['full'], strict=True)
        convert(restored)
        resumed = torch.optim.AdamW(restored.parameters())
        resumed.load_state_dict(saved['optimizer'])
        torch.testing.assert_close(step(model, opt), step(restored, resumed), rtol=0, atol=0)
        torch.testing.assert_close(model.state_dict(), restored.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(opt.state_dict(), resumed.state_dict(), rtol=0, atol=0)


def _pair():
    control = dict(name='bf16', status='passed', first_loss=3., first_grad_norm=5., gradients=[3., 4.],
                   step_seconds=[1.] * 5, tokens_per_second=100., measured_peak_bytes=[80, 100],
                   effective_tokens=100, supervised_tokens=100, policy=dict(backend='chunked'),
                   cuda_indices=[1, 0], gdn_dispatch=['torch'])
    candidate = dict(control, name='tensorwise', first_loss=3.5, first_grad_norm=6., gradients=[6., 8.],
                     step_seconds=[.8] * 5, tokens_per_second=125., measured_peak_bytes=[75, 60],
                     float8=dict(recipe='tensorwise', modules=42))
    report = dict(runs=[control, candidate], precision='bf16', float8='tensorwise', samples=5)
    return report, control, candidate


def test_verify_reports_cost_and_drift_without_parity_claim(capsys):
    report, control, candidate = _pair()
    result = verify_float8.finish(report, control, candidate)
    assert result['ok'] and not result['failed'] and result['quality_warning']
    stats = result['cost_comparison']
    assert stats['verdict'] == 'FASTER' and 'parity' not in stats
    assert stats['speed_delta'] == stats['peak_saving'] == .25
    assert stats['loss_delta'] == .5 and stats['gradient_rel_l2'] == 1.
    assert stats['norm_relative_error'] == pytest.approx(.2)
    assert all('gradients' not in row for row in result['runs'])
    assert all('gradients' in row for row in report['runs'])
    assert 'held-out' in capsys.readouterr().out
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('invalid', [
    dict(gradients=[]), dict(gradients=[0., 0.]), dict(gradients=[1.]), dict(gradients=[float('nan'), 3.]),
    dict(first_loss=float('inf')), dict(first_grad_norm=0), dict(tokens_per_second=float('nan')),
    dict(step_seconds=[.8] * 4), dict(step_seconds=[0.] * 5), dict(measured_peak_bytes=[]),
    dict(measured_peak_bytes=[0, 1]), dict(measured_peak_bytes=[1]), dict(effective_tokens=101),
    dict(supervised_tokens=99), dict(policy=dict(backend='standard')), dict(gdn_dispatch=['fla']),
    dict(status='oom'), dict(float8=None), dict(float8=dict(recipe='rowwise', modules=42)),
    dict(float8=dict(recipe='tensorwise', modules=0)),
])
def test_verify_rejects_incomplete_or_unmatched_evidence(invalid):
    report, control, candidate = _pair()
    candidate.update(invalid)
    result = verify_float8.finish(report, control, candidate)
    assert not result['ok'] and result['inconclusive'] and 'cost_comparison' not in result
    json.dumps(result, allow_nan=False)


def test_verify_missing_arm_is_inconclusive():
    report, control, candidate = _pair()
    assert not verify_float8.finish(report, control, None)['ok']
    assert not verify_float8.finish(report, None, candidate)['ok']
