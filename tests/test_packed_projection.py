"""Compact packed logits, including auxiliary targets and empty horizons."""
from unittest.mock import patch

import pytest
import torch

from kai_model import mtp, projection, varlen
from training import activations, train, variable
from .test_selective_recompute import tiny


def batch(masked):
    return variable.pack([train.Example([1, 2, 3] if masked else [1], [4, 5, 6, 7]),
                          train.Example([1, 8] if masked else [1], [9]),
                          train.Example([1], [10, 11])], token_budget=32)[0]


@pytest.mark.parametrize('masked', [False, True])
def test_packed_targets_preserve_absolute_positions_without_device_scan(masked):
    p = activations.collate(batch(masked), 0, 'cpu')
    expected = mtp.packed_positions_and_labels(p.inputs, p.labels, 6)
    valid = p.labels.ne(-100)
    with patch.object(torch, 'repeat_interleave', side_effect=AssertionError), \
            patch.object(torch.Tensor, 'nonzero', side_effect=AssertionError):
        selected, labels, lengths = activations.packed_selection(p)
        positions, targets = activations.packed_mtp(selected, labels, lengths, 6)
    if not masked:
        assert p.supervised is None and labels is p.labels and selected is p.inputs['logits_to_keep']
    assert torch.equal(selected, p.inputs['logits_to_keep'][valid])
    assert torch.equal(labels, p.labels[valid])
    assert sum(lengths) == 7
    for i, (pos, y) in enumerate(zip(positions, targets, strict=True)):
        keep = expected[1][i] != -100
        assert torch.equal(pos, expected[0][i][keep])
        assert torch.equal(y, expected[1][i][keep])
    assert targets[-1].numel() == 0
    full = activations.collate(batch(masked), 0, 'cpu', selective_logits=False)
    assert full.supervised is full.lengths is None
    with pytest.raises(ValueError):
        activations.packed_selection(full)


@pytest.mark.parametrize('backend', ['standard', 'chunked', 'streamed'])
def test_flat_external_masks_and_empty_ranks(backend):
    head = torch.nn.Linear(8, 16, bias=False)
    policy = dict(backend=backend, chunk_size=2)
    for ids in ([-100, 1, -100, 2, 8], [-100] * 5, []):
        x = torch.randn(1, len(ids), 8, requires_grad=True)
        labels = torch.tensor(ids, dtype=torch.long)
        actual = projection.linear_ce(head, x, labels, policy)
        expected = torch.nn.functional.cross_entropy(head(x[0]), labels, reduction='sum')
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, (head.weight, x)),
                                   torch.autograd.grad(expected, (head.weight, x)))


@pytest.mark.parametrize('masked', [False, True])
@pytest.mark.parametrize('auxiliary', [False, True])
def test_real_model_loss_and_gradients_agree_with_uncompacted_path(masked, auxiliary):
    model = tiny()
    varlen.attach(model)
    if auxiliary:
        model.config.mtp_num_hidden_layers = 1
        model.config.mtp_use_dedicated_embeddings = False
        mtp.attach(model, mtp.Predictor(model.config), .3, 4)
    projection.attach(model, dict(backend='chunked', chunk_size=2))
    def gradients(compact):
        model.zero_grad(set_to_none=True)
        loss = train.loss_sum(model, batch(masked), 0, torch.device('cpu'), selective_logits=compact)
        loss.backward()
        return loss.detach(), {k: p.grad for k, p in model.named_parameters()}
    actual, expected = gradients(True), gradients(False)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
