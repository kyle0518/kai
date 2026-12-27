"""Explicit FSDP2 all-gather scheduling and two-rank trainer parity."""
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist

from training import fsdp2, full


@pytest.mark.parametrize('depth', [None, 0, 1, 2])
def test_runtime_only_prefetch_and_workspace(depth):
    model, hardware = NS(model=NS()), {}
    args = NS() if depth is None else NS(fsdp_prefetch_depth=depth)
    fsdp2.configure(model, args, hardware, {'fsdp_policy': 'full'})
    assert model._kai_fsdp_policy == 'full'
    if depth:
        assert model._kai_fsdp_prefetch_depth == hardware['fsdp_prefetch_depth'] == depth
    else:
        assert hardware == {'fsdp_policy': 'full'}
        assert not hasattr(model, '_kai_fsdp_prefetch_depth')
    shape = NS(layer_elements=(12, 30, 16))
    assert fsdp2.workspace_bytes(shape, depth, 'bf16') == 120 * (depth or 0)
    assert fsdp2.workspace_bytes(shape, depth, 'off') == 240 * (depth or 0)


def test_prefetch_rejects_ambiguous_visits_and_missing_api():
    for decoder in (NS(schedule=(0, 1, 0, 1)), NS(kai_lastkv_chunk_size=4)):
        with pytest.raises(ValueError, match='Loop or LastKV'):
            fsdp2.configure(NS(model=decoder), NS(fsdp_prefetch_depth=1), {}, None)
    for depth in (True, -1, 3, 1.5):
        with pytest.raises(ValueError, match='--fsdp-prefetch-depth'):
            fsdp2.configure(NS(), NS(fsdp_prefetch_depth=depth), {}, None)
    with pytest.raises(RuntimeError, match='prefetch APIs'):
        fsdp2._prefetch([NS(), NS()], 1, 'full')


@pytest.mark.parametrize('policy', fsdp2.POLICIES)
@pytest.mark.parametrize('depth', [1, 2])
def test_nearest_first_and_no_backward_prefetch_for_retained_weights(depth, policy):
    layers = [Mock() for _ in range(4)]
    fsdp2._prefetch(layers, depth, policy)
    for i, layer in enumerate(layers):
        if i == 3:
            layer.set_modules_to_forward_prefetch.assert_not_called()
        else:
            layer.set_modules_to_forward_prefetch.assert_called_once_with(layers[i + 1:i + 1 + depth])
        if i == 0 or fsdp2.keep_weights(policy):
            layer.set_modules_to_backward_prefetch.assert_not_called()
        else:
            layer.set_modules_to_backward_prefetch.assert_called_once_with(list(reversed(layers[:i]))[:depth])


def _build(policy, depth, dtype, replay):
    from .test_selective_recompute import configure, tiny

    model = tiny()
    configure(model, replay)
    fsdp2.configure(model, NS(fsdp_prefetch_depth=depth, fsdp_policy=policy), {}, None)
    fsdp2.wrap(model, torch.device('cpu'), NS(size=2), dtype, False)
    model._kai_muon_compute_dtype = 'fp32'
    return model, full.optimizer(model, 2e-5, 'mix', stage='cpt')


def _step(model, optimizer, ids):
    full.zero_grad(model, optimizer)
    with (patch.object(dist, 'all_gather_into_tensor', wraps=dist.all_gather_into_tensor) as gather,
          patch.object(dist, 'reduce_scatter_tensor', wraps=dist.reduce_scatter_tensor) as scatter):
        # A hook after FSDP's pre-forward observes the root, the first layer,
        # and exactly the requested number of already issued lookahead calls.
        issued = []
        with torch.no_grad(), model.model.layers[0].register_forward_pre_hook(
                lambda *_: issued.append(gather.call_count)):
            eval_logits = model.eval()(ids, use_cache=False).logits
        assert issued == [2 + getattr(model, '_kai_fsdp_prefetch_depth', 0)]
        eval_gathers = gather.call_count
        model.train()
        losses = []
        for index, batch in enumerate((ids, ids.flip(1))):
            with fsdp2.defer_sync(model) if not index and model._kai_fsdp_delay else nullcontext():
                logits = model(batch[:, :-1], use_cache=False).logits.float()
                loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
                loss.backward()
                losses.append(loss.detach())
        assert gather.call_count > eval_gathers > 0 and scatter.call_count > 0
        communication = (eval_gathers, [call.args[0].numel() for call in gather.call_args_list],
                         [call.kwargs['output'].numel() for call in scatter.call_args_list])
    gradients = [p.grad.to_local().clone() for p in model.parameters()]
    optimizer.step()
    weights = [p.to_local().detach().clone() for p in model.parameters()]
    return eval_logits, losses, gradients, weights, communication


def _worker(rank, directory):
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False  # deterministic CPU depthwise conv
    dist.init_process_group('gloo', init_method=(directory / 'store').as_uri(), rank=rank,
                            world_size=2, timeout=timedelta(seconds=60))
    try:
        ids = torch.arange(1 + rank, 10 + rank).unsqueeze(0)
        for policy, dtype, replay in [('full', torch.float32, 'full'),
                                      ('keep-accumulate', torch.bfloat16, 'mixer')]:
            base, opt = _build(policy, 0, dtype, replay)
            first = _step(base, opt, ids)
            state = fsdp2.portable_state(base, opt, rank == 0)
            path = directory / f'{policy}.pt'
            if not rank:
                weights, optim = state
                torch.save(dict(full=weights, optimizer=optim), path)
            dist.barrier()
            second = _step(base, opt, ids)
            for depth in (1, 2):
                model, optimizer = _build(policy, depth, dtype, replay)
                torch.testing.assert_close(_step(model, optimizer, ids), first, rtol=0, atol=0)
                # Restore a standard checkpoint on a new, explicitly scheduled model.
                model, optimizer = _build(policy, depth, dtype, replay)
                fsdp2.restore_state(model, optimizer, torch.load(path, weights_only=True), rank == 0)
                torch.testing.assert_close(_step(model, optimizer, ids), second, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason='requires Gloo')
def test_two_ranks_eval_replay_mixed_update_resume_and_collective_counts(tmp_path, monkeypatch):
    monkeypatch.setenv('GLOO_SOCKET_IFNAME', 'lo')
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=2)
