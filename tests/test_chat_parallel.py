"""Offline algebra/cache checks. Physical CUDA parity is in tests/gpu/parallel.py."""
from unittest.mock import Mock, patch

import pytest
import torch

from .fixtures.chat_parallel import make_model, replay
from training.chat_parallel import (_split, ParallelMLP, ParallelLMHead,
                                    benchmark, select_dual, load_chat_model, _witness, _parity)


@pytest.fixture(autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize('complete', [False, True])
def test_cpu_fixture_dense_and_full_kai_cached_logits(complete):
    model = make_model(complete)
    expected = replay(model, 'cpu')
    witness = _witness(model, 'cpu')
    tie = model.model.embed_tokens.weight
    _split(model, 'cpu', cpu_fixture=True)
    assert model.lm_head.weight is tie
    assert isinstance(model.lm_head, ParallelLMHead)
    assert all(isinstance(layer.mlp, ParallelMLP) for layer in model.model.layers)
    assert model.model.layers[0].mlp.local.gate_proj.weight.shape[0] == 33
    assert model.model.layers[0].mlp.remote.gate_proj.weight.shape[0] == 32
    assert _parity(witness, _witness(model, 'cpu'), torch.float32)['passed']
    for wanted, observed in zip(expected, replay(model, 'cpu')):
        torch.testing.assert_close(wanted, observed, atol=3e-5, rtol=3e-4)


def test_benchmark_fixed_length_actual_generate():
    model = make_model(False)
    proof = benchmark(model, torch.device('cpu'), pad_token_id=0, repeats=1, new_tokens=2)
    assert proof['prompt_tokens'] == 30
    assert proof['generated_tokens'] == 2
    assert proof['median_end_to_end_tps'] > 0
    assert proof['median_decode_tps'] > 0
    assert proof['median_first_token_seconds'] > 0


def results(values):
    import statistics
    return dict(prompt_tokens=128, generated_tokens=16, repeats=3,
                end_to_end_tps=values, median_end_to_end_tps=statistics.median(values),
                decode_tps=values, median_decode_tps=statistics.median(values))


def test_selection_requires_real_gain_not_noisy_overlap():
    single = results([10, 10.2, 10.1])
    assert select_dual(single, results([11.1, 10.9, 11]))
    assert not select_dual(single, results([10.1, 10.9, 11]))
    assert not select_dual(single, results([10.3, 10.4, 10.5]))
    candidate = results([11, 11, 11])
    candidate.update(decode_tps=[9, 9, 9], median_decode_tps=9)
    assert not select_dual(single, candidate)
    candidate['generated_tokens'] = 20
    with pytest.raises(ValueError, match='workloads'):
        select_dual(single, candidate)


def test_cpu_rejects_explicit_dual_and_auto_stays_single():
    load = Mock(return_value=object())
    model, report = load_chat_model(load, device='cpu', mode='auto')
    assert model is load.return_value
    assert report['selected'] == 'single'
    with pytest.raises(ValueError, match='two visible CUDA GPUs'):
        load_chat_model(load, device='cpu', mode='dual')
    assert load.call_count == 1


def test_qat_and_trainable_precheck_fail_before_replacement():
    model = make_model(False)
    source = model.model.layers[0].mlp
    model._kai_qat = True
    with pytest.raises(ValueError, match='QAT'):
        _split(model, 'cpu', cpu_fixture=True)
    assert model.model.layers[0].mlp is source
    model._kai_qat = False
    model.requires_grad_(True)
    with pytest.raises(ValueError, match='frozen eval-mode'):
        _split(model, 'cpu', cpu_fixture=True)
    assert model.model.layers[0].mlp is source


def test_parity_rejects_bad_logits_and_changed_argmax():
    base = torch.tensor([[[.2, .1]]])
    assert _parity(base, base, torch.float32)['passed']
    assert not _parity(base, base + 1., torch.float32)['passed']
    close_tie = torch.tensor([[[.1, .10001]]])
    assert not _parity(close_tie, close_tie.flip(-1), torch.float32)['passed']
    assert not _parity(base, torch.full_like(base, float('nan')), torch.float32)['passed']


@pytest.mark.parametrize('parity,fast,selected,reloads', [(True, True, 'dual', 1),
                                                          (True, False, 'single', 2),
                                                          (False, True, 'single', 2)])
def test_auto_only_selects_correct_measured_gain(parity, fast, selected, reloads):
    from types import SimpleNamespace
    model = SimpleNamespace(model=SimpleNamespace(embed_tokens=SimpleNamespace(
        weight=SimpleNamespace(device=torch.device('cuda:0'), dtype=torch.float32))))
    reloaded = object()
    load = Mock(side_effect=[model, reloaded])
    single = results([10, 10.1, 10])
    dual = results([11, 11.1, 10.9] if fast else [10.2, 10.1, 10.2])
    with patch('training.chat_parallel._secondary_device', return_value=torch.device('cuda:1')),             patch('training.chat_parallel._preflight'), patch('training.chat_parallel._split'),             patch('training.chat_parallel._witness'),             patch('training.chat_parallel._parity', return_value={'passed': parity}),             patch('training.chat_parallel.benchmark', side_effect=[single, dual]),             patch('torch.cuda.can_device_access_peer', return_value=True), patch('torch.cuda.empty_cache'):
        result, report = load_chat_model(load, device='cuda:0', mode='auto', pad_token_id=0)
    assert report['selected'] == selected
    assert load.call_count == reloads
    assert result is (model if selected == 'dual' else reloaded)
