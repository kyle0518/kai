"""Decoder kernel selection, instance-local wiring and end-to-end command tests."""
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch
from torch.nn import functional as F

from training import kernels
from .test_plan_autotune import plan
from .test_selective_recompute import tiny


def test_liger_wiring_preserves_zero_centered_rms_and_tied_gradients():
    class RMS:
        @staticmethod
        def apply(x, weight, eps, offset, casting, inplace):
            assert (offset, casting, inplace) == (1., 'gemma', False)
            y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
            return (y * (weight.float() + offset)).to(x.dtype)

    model = tiny()
    with torch.no_grad():
        for param in model.parameters():
            if param.ndim == 1 and not param.count_nonzero():
                param.uniform_(-.2, .2)
    ref = deepcopy(model)
    pointers = {n: t.data_ptr() for n, t in model.state_dict().items()}
    counts = kernels._liger(model, RMS, NS(apply=lambda a, b: F.silu(a) * b))
    assert counts['rms_norm'] >= 9 and counts['swiglu'] == 4
    assert pointers == {n: t.data_ptr() for n, t in model.state_dict().items()}
    assert model.model.embed_tokens.weight is model.lm_head.weight
    assert 'forward' not in vars(ref.model.norm)
    ids = torch.tensor([[1, 3, 4, 7, 8, 2]])
    for net in (model, ref):
        net(ids, use_cache=False).logits.square().sum().backward()
    for (name, a), (other, b) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
        assert name == other
        torch.testing.assert_close(a.grad, b.grad, msg=name)


def test_non_silu_is_rejected_before_modifying_the_first_layer():
    model = tiny()
    model.config.hidden_act = 'gelu'
    with pytest.raises(ValueError, match='SwiGLU'):
        kernels._liger(model, None, None)
    assert 'forward' not in vars(model.model.layers[0].input_layernorm)


def test_flash_filters_all_cards_and_imports(monkeypatch):
    from transformers import modeling_flash_attention_utils as fa

    monkeypatch.setattr(kernels, 'installed', lambda _: '1')
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (device, 0))
    matrix = {i: dict(pkg_availability_check=lambda: True, general_availability_check=lambda: True,
                      cuda_min_major_version=9 if i == 4 else 8) for i in (2, 3, 4)}
    monkeypatch.setattr(fa, 'FLASH_ATTENTION_COMPATIBILITY_MATRIX', matrix)
    assert kernels.choices('bf16', [9, 9]) == tuple(kernels.FLASH)
    assert kernels.choices('bf16', [8, 9]) == ('flash_attention_2',)
    assert kernels.choices('fp16', [10]) == ('flash_attention_4', 'flash_attention_2')
    assert not kernels.choices('fp16', [7, 9])
    assert not kernels.choices('off', [9])
    assert not kernels.choices('bf16', [9], packed=True)
    assert not kernels.choices('bf16', [9], lastkv=True)
    matrix[4]['pkg_availability_check'] = lambda: False
    assert 'flash_attention_4' not in kernels.choices('bf16', [9])
    with pytest.raises(ValueError, match='flash_attention_4'):
        kernels.require_attention(NS(attention_backend='flash_attention_4'), torch.bfloat16, [9])


def test_unselected_and_dropout_paths_cannot_claim_flash():
    args = NS(attention_backend='flash_attention_4')
    with pytest.raises(ValueError, match='did not select'):
        kernels.configure(tiny(), args, torch.device('cuda'), {})
    with pytest.raises(ValueError, match='dropout'):
        kernels.configure(tiny(dropout=.1), args, torch.device('cuda'), {})


@pytest.mark.parametrize('gain', [True, False])
def test_plan_only_pins_decoder_kernels_after_a_measured_gain(tmp_path, monkeypatch, gain):
    monkeypatch.setattr(kernels, 'installed', lambda _: 'fixture')
    monkeypatch.setattr(kernels, 'choices', lambda *a, **kw: ('flash_attention_2',))
    def speed(p):
        fast = p['attention_backend'] == 'flash_attention_2'
        fused = p['fused_ops'] == 'liger'
        return 100 + (30 * fast + 40 * fused) * (1 if gain else -1)
    doc, calls = plan(tmp_path, monkeypatch, speed, '--batch-size', '1', devices=1,
                      config=dict(model_type='qwen3_5_text'))
    assert any(p['attention_backend'] == 'flash_attention_2' for p in calls)
    assert any(p['fused_ops'] == 'liger' for p in calls)
    assert ('--attention-backend flash_attention_2' in doc['recommended_usage']) == gain
    assert ('--fused-ops liger' in doc['recommended_usage']) == gain


@pytest.mark.parametrize('mode,field,flag', [
    ('ddp', 'ddp_batched_grad_copy', '--ddp-batched-grad-copy'),
    ('fsdp2', 'fsdp_prefetch_depth', '--fsdp-prefetch-depth 2')])
def test_planner_keeps_the_measured_communication_policy(tmp_path, monkeypatch, mode, field, flag):
    doc, calls = plan(tmp_path, monkeypatch, lambda p: 130 if p.get(field) else 100,
                      '--parallelism', mode, '--batch-size', '1')
    assert any(p.get(field) for p in calls)
    assert flag in doc['recommended_usage'] and doc['tokens_per_second'] == 130


def test_polynomial_workspace_can_only_be_waived_for_a_bound_live_flash_trial():
    from dataclasses import replace
    from training import plan_training
    from training.planning.recipes import worker_payload
    from .test_plan_training import PlanTests, card

    model = dict(PlanTests.budget, config={}, parameters=123, linear_ce={'backend': 'chunked', 'chunk_size': 256})
    def layout(device, **kw):
        return next(plan_training.layouts(
            [device], model, goal='throughput', optimizer='adafactor', batch_size=1,
            max_length=8192, nccl=False, **kw))
    gpu = card(0, 100)
    baseline = layout(gpu)
    compact = layout(gpu, flash=True)
    assert baseline.peaks[0].required > compact.peaks[0].required
    tight = replace(gpu, free=compact.peaks[0].required)
    def inventory(dtype, devices):
        assert dtype == 'bf16' and devices == (0,)
        return ('flash_attention_3',)
    rescued = layout(tight, flash_rescue=inventory)
    assert rescued.required_attention == 'flash_attention_3' and rescued.spare == 0
    assert layout(tight, flash_rescue=inventory, measure=False).spare < 0
    assert layout(tight, flash_rescue=lambda *_: ()).spare < 0
    assert layout(gpu, flash_rescue=inventory).required_attention is None
    args = NS(model='test', stage='cpt', architecture='dense', optimizer='adafactor', max_length=8192, batch_size=1)
    payload = worker_payload(args, rescued, model, {}, microbatches=4, startup_timeout=20,
                             measurement_timeout=20, snapshot_path=None, reuse_snapshot=False)
    assert payload['attention_backend'] == 'flash_attention_3'
    assert plan_training.layout_report(rescued)['required_attention'] == payload['attention_backend']


def test_liger_covers_both_loop_norm_visits_and_mtp_during_checkpoint_replay():
    from collections import Counter
    from kai_model import mtp, projection
    from kai_model.architecture import apply_architecture
    from training import train
    from .test_selective_recompute import configure

    base = apply_architecture(tiny(6), 'loop', loop_lora=True, loop_lora_rank=4,
                              gated_residual=True, lastkv_chunk_size=4)
    base.config.mtp_num_hidden_layers = 1
    base.config.mtp_use_dedicated_embeddings = False
    mtp.attach(base, mtp.Predictor(base.config), .3, 2)
    projection.attach(base, dict(backend='chunked', chunk_size=4))
    with torch.no_grad():
        for name, p in base.named_parameters():
            if 'kai_lora_b' in name or 'norm.weight' in name:
                p.normal_(std=.1)
    model, ref = deepcopy(base), deepcopy(base)
    names = {p.data_ptr(): n for n, p in model.named_parameters()}
    calls = Counter()
    def rms(x, weight, eps, offset, casting, inplace):
        assert (offset, casting, inplace) == (1., 'gemma', False)
        calls[names[weight.data_ptr()]] += 1
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
                * (1 + weight.float())).type_as(x)

    counts = kernels._liger(model, NS(apply=rms), NS(apply=lambda a, b: F.silu(a) * b))
    assert counts['loop_first_visit_rms_norm'] == 16
    assert counts['mtp_rms_norm'] == 7 and counts['mtp_swiglu'] == 1 and counts['swiglu'] == 25
    assert names == {p.data_ptr(): n for n, p in model.named_parameters()}
    batch = [train.Example([1, 2], [3, 4, 5, 6, 7, 8, 9])]
    for net in (ref, model):
        configure(net, 'full')
        loss = train.loss_sum(net, batch, 0, torch.device('cpu'))
        loss.backward()
        if net is ref:
            expected = loss.detach()
        else:
            torch.testing.assert_close(loss.detach(), expected)
    for (name, p), (other, q) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
        assert name == other
        torch.testing.assert_close(p.grad, q.grad, msg=name)
        if 'kai_second_norm.weight' in name or (name.startswith('mtp.') and 'norm.weight' in name):
            assert calls[name] > 0, name
        if any(name == n.replace('.kai_second_norm', '') for n in calls if 'kai_second_norm' in n):
            assert calls[name] > 0, name
    first = [name for name in calls if name.endswith('.input_layernorm.weight')
             and name.replace('.weight', '.kai_second_norm.weight') in calls]
    assert len(first) == 8


def test_legacy_liger_scope_and_exact_resume_bridge():
    from hashlib import sha256
    from pathlib import Path
    from kai_model import mtp
    from kai_model.architecture import apply_architecture
    from training.data_cache_compat import LIGER_OPS_COVERAGE, pre_cpt_tokens_match

    old, new = LIGER_OPS_COVERAGE['kernels.py']
    assert old == kernels.LEGACY_SOURCE and new == sha256(Path(kernels.__file__).read_bytes()).hexdigest()
    model = apply_architecture(tiny(6), 'loop', loop_lora=True, loop_lora_rank=4)
    model.config.mtp_num_hidden_layers, model.config.mtp_use_dedicated_embeddings = 1, False
    model.mtp = mtp.Predictor(model.config)
    legacy_counts = kernels._liger(model, NS(apply=None), NS(apply=None), scope=kernels.LIGER_LEGACY)
    assert 'loop_first_visit_rms_norm' not in legacy_counts and 'mtp_rms_norm' not in legacy_counts
    assert all('forward' not in vars(layer.input_layernorm) for layer in model.model.layers
               if hasattr(layer.input_layernorm, 'kai_second_norm'))
    assert 'forward' not in vars(model.mtp.layers[0].mlp)
    old_sig = dict(stage='cpt', decoder_kernels=dict(fused_ops='liger', **legacy_counts),
                   source_sha256={'kernels.py': old})
    args = NS()
    kernels.resolve(args, old_sig)
    assert args._kai_liger_scope == kernels.LIGER_LEGACY
    current = dict(old_sig, decoder_kernels=dict(old_sig['decoder_kernels'], liger_scope=kernels.LIGER_LEGACY),
                   source_sha256={'kernels.py': new})
    assert pre_cpt_tokens_match(old_sig, current)
    kernels.resolve(args, current)
    assert args._kai_liger_scope == kernels.LIGER_LEGACY
    corrected = dict(current, decoder_kernels=dict(current['decoder_kernels'], liger_scope=kernels.LIGER_CURRENT))
    assert not pre_cpt_tokens_match(old_sig, corrected)
    assert not pre_cpt_tokens_match(old_sig, dict(current, source_sha256={'kernels.py': 'unreviewed'}))
    kernels.resolve(args, None)
    assert args._kai_liger_scope == kernels.LIGER_CURRENT
    flash = dict(stage='cpt', decoder_kernels={'attention': 'flash_attention_2'}, source_sha256={'kernels.py': old})
    assert pre_cpt_tokens_match(flash, dict(flash, source_sha256={'kernels.py': new}))


def test_liger_loop_rmsnorm_bf16_keeps_gemma_cast_and_independent_parameters():
    from kai_model.architecture import apply_architecture
    from kai_model.loop_lora import _active_layer, LoopRMSNorm

    model = apply_architecture(tiny(6), 'loop', loop_lora=True, loop_lora_rank=4).to(torch.bfloat16)
    norm = next(layer.input_layernorm for layer in model.model.layers
                if isinstance(layer.input_layernorm, LoopRMSNorm))
    with torch.no_grad():
        norm.weight.uniform_(-.25, .25)
        norm.kai_second_norm.weight.uniform_(-.25, .25)
    expected = []
    x = torch.randn(2, 4, norm.weight.numel(), dtype=torch.bfloat16, requires_grad=True)
    for second in (False, True):
        token = _active_layer.set(norm.kai_layer_key if second else None)
        try:
            y = norm(x)
            param = norm.kai_second_norm.weight if second else norm.weight
            expected.append((y.detach(), torch.autograd.grad(y.float().square().mean(), (x, param))))
        finally:
            _active_layer.reset(token)

    def rms(x, weight, eps, offset, casting, inplace):
        assert (offset, casting, inplace) == (1., 'gemma', False)
        hidden = x.float()
        return (hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + eps)
                * (1. + weight.float())).type_as(x)

    calls = []
    hook = norm.kai_second_norm.register_forward_hook(lambda *_: calls.append(True))
    kernels._liger(model, NS(apply=rms), NS(apply=lambda a, b: F.silu(a) * b))
    try:
        for second in (False, True):
            token = _active_layer.set(norm.kai_layer_key if second else None)
            try:
                y = norm(x)
                selected = norm.kai_second_norm.weight if second else norm.weight
                grads = torch.autograd.grad(y.float().square().mean(), (x, selected))
                assert y.dtype == torch.bfloat16
                torch.testing.assert_close((y, grads), expected[int(second)], rtol=0, atol=0)
            finally:
                _active_layer.reset(token)
    finally:
        hook.remove()
    assert calls == [True]
