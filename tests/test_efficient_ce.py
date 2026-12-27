"""Linear CE kernels, pinned choices and bounded planning."""
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from kai_model import ce, loss_config, projection


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('size', [1, 7, 64])
@pytest.mark.parametrize('flat', [False, True])
def test_streamed_ce_differentiates_tied_rows_and_respects_upstream_scaling(size, dtype, flat):
    torch.manual_seed(314)
    head = nn.Linear(19, 73, bias=False)
    ids = torch.randint(73, (3, 9))
    labels = torch.randint(73, (3, 9))
    labels[0, 5:] = -100
    labels[1, 3] = -100
    if flat:
        labels = labels.flatten()
    x = torch.randn(3, 19, 9, requires_grad=True)

    def run(policy):
        hidden = x.transpose(-1, -2) + nn.functional.embedding(ids, head.weight)
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
            loss = projection.linear_ce(head, hidden, labels, policy, (5, 9, 9))
        first = torch.autograd.grad(loss * .125, (x, head.weight), retain_graph=True)
        twice = torch.autograd.grad(loss * .25, (x, head.weight))
        torch.testing.assert_close(twice, tuple(2 * v for v in first))
        return loss.detach(), first

    expected = run(dict(backend='standard'))
    actual = run(dict(backend='streamed', chunk_size=size))
    torch.testing.assert_close(actual, expected, **(dict(atol=.002, rtol=.04) if dtype == torch.bfloat16
                                                   else dict(atol=2e-6, rtol=1e-5)))


def test_streamed_ce_does_not_reproject_in_backward_or_save_logits(monkeypatch):
    head = nn.Linear(16, 4096, bias=False)
    x = torch.randn(1, 29, 16, requires_grad=True)
    labels = torch.randint(4096, (1, 29))
    policy = dict(backend='streamed', chunk_size=8)
    seen, saved = [], []
    linear = nn.functional.linear

    def project(rows, weight, *args):
        seen.append(rows.shape[0])
        return linear(rows, weight, *args)

    def record(tensor):
        saved.append(tensor.shape)
        return tensor

    monkeypatch.setattr(nn.functional, 'linear', project)
    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        loss = projection.linear_ce(head, x, labels, policy, (29,))
    loss.backward()
    assert seen == [8, 8, 8, 5]
    assert saved == [(29, 16), (4096, 16)]
    with torch.no_grad():
        torch.testing.assert_close(loss, projection.linear_ce(head, x, labels, policy, (29,)))


def test_streamed_ce_handles_zero_targets_frozen_weights_and_amp_guard():
    layer = nn.Linear(4, 17, bias=False)
    x = torch.randn(2, 5, 4, requires_grad=True)
    labels = torch.full((2, 5), -100)
    policy = dict(backend='streamed', chunk_size=3)
    loss = projection.linear_ce(layer, x, labels, policy)
    loss.backward()
    assert loss.item() == 0 and not x.grad.any() and not layer.weight.grad.any()
    labels[0, 0] = 1
    layer.requires_grad_(False)
    projection.linear_ce(layer, x, labels, policy).backward()
    assert x.grad.norm() > 0
    with torch.autocast('cpu', dtype=torch.float16), pytest.raises(ValueError, match='FP32'):
        projection.linear_ce(layer, x, labels, policy)


def test_cut_requires_compatible_backend_and_pins_version(monkeypatch):
    with pytest.raises(ValueError, match='CUDA'):
        projection.linear_ce(nn.Linear(16, 32, bias=False), torch.ones(1, 4, 16),
                             torch.ones(1, 4, dtype=torch.long), dict(backend='cut'))
    args = NS(loss_backend='cut', device='cuda')
    monkeypatch.setattr(loss_config, 'version', lambda _: 'test')
    saved = dict(linear_ce=loss_config.resolve(args))
    assert saved['linear_ce'] == dict(backend='cut', cce_version='test')
    monkeypatch.setattr(loss_config, 'version', lambda _: 'other')
    with pytest.raises(ValueError, match='Resume mismatch'):
        loss_config.resolve(args, saved)
    assert not ce.probe(torch, 'cpu', requested='cut')['ok']
    assert ce.probe(torch, 'cpu', requested='streamed')['ok']


@pytest.mark.parametrize('backend', ['streamed', 'cut'])
def test_plan_measures_and_pins_fast_ce_only_when_it_wins(tmp_path, monkeypatch, backend):
    from .test_plan_autotune import plan

    monkeypatch.setattr(ce, 'cut_availability', lambda: dict(installed=True, version='test', reason=None))
    monkeypatch.setattr(ce, 'fused_availability', lambda: dict(installed=False, reason='no Liger'))
    flags = ['--loss-backend', 'auto', '--max-length', '1024', '--batch-size', '1', '--compare-streamed']
    for rate in (120, 80):
        doc, calls = plan(tmp_path, monkeypatch, lambda payload: (
            rate if payload['linear_ce']['backend'] == backend else 100), *flags, devices=1)
        assert {p['linear_ce']['backend'] for p in calls} >= {'standard', backend}
        assert (f'--loss-backend {backend}' in doc['recommended_usage']) == (rate > 100)
        if rate > 100 and backend == 'cut':
            assert doc['linear_ce']['cce_version'] == 'test'
