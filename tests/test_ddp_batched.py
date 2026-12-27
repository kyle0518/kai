"""DDP gradient copy compatibility and token-weighted CPU/Gloo update parity."""
from datetime import timedelta
from inspect import signature
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist
from torch import nn

from training import distributed, full
from training.engine.examples import Example


def test_older_ddp_keeps_original_constructor_and_rejects_opt_in(monkeypatch):
    def older(model, *, device_ids, broadcast_buffers, gradient_as_bucket_view):
        assert device_ids == [1] and not broadcast_buffers and gradient_as_bucket_view
        return NS(module=model)

    monkeypatch.setattr(nn.parallel, 'DistributedDataParallel', older)
    group = distributed.Group(1, 2, 1, 'nccl')
    model = NS(_kai_amp=torch.bfloat16)
    device = torch.device('cuda:1')
    assert group.wrap(model, device)._kai_amp == torch.bfloat16
    with pytest.raises(RuntimeError, match='batched_grad_copy'):
        group.wrap(model, device, batched_grad_copy=True)


class TokenModel(nn.Module):
    """Small tied head with the trainer's mixed Lion/Muon parameter roles."""
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(32, 8)
        self.model.layers = nn.ModuleList([nn.Module()])
        self.model.layers[0].mlp = nn.Sequential(nn.Linear(8, 24), nn.SiLU(), nn.Linear(24, 8))
        self.model.norm = nn.LayerNorm(8)
        self._kai_muon_compute_dtype = 'fp32'

    def forward(self, input_ids, logits_to_keep, **kwargs):
        hidden = self.model.embed_tokens(input_ids)
        hidden = self.model.norm(hidden + self.model.layers[0].mlp(hidden))
        selected = hidden.gather(1, logits_to_keep.unsqueeze(-1).expand(-1, -1, hidden.size(-1)))
        return NS(logits=nn.functional.linear(selected, self.model.embed_tokens.weight))


def _run(group, batched):
    device = torch.device('cpu')
    torch.manual_seed(31)
    model = TokenModel()
    wrapper = group.wrap(model, device, batched_grad_copy=batched)
    assert wrapper.gradient_as_bucket_view and wrapper.batched_grad_copy is batched
    optimizer = full.optimizer(model, 2e-5, 'mix', stage='cpt')
    assert {g['kai_update'] for g in optimizer.param_groups} == {'lion', 'muon'}
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    first = Example([1 + group.rank], [2, 3, 4])
    second = Example([5], [6, 7 + group.rank])
    trace = []
    for step in range(3):
        batches = [[first], [second]]
        fallback = first
        if group.rank and step == 1:
            batches[-1] = []  # only the final, synchronizing microbatch is a dummy
        if group.rank and step == 2:
            batches = [None, None]  # an entirely empty token-planned rank
            fallback = [first]
        local = sum(len(row.target) for batch in batches if batch for row in batch)
        tokens = sum(group.numbers(local, device))
        full.zero_grad(model, optimizer)
        assert all(p.grad is None for p in model.parameters())
        loss = distributed.backward(wrapper, batches, fallback, group, tokens, scaler, 0, device)
        # The small FP32 model fits in one bucket, including after DDP rebuilds it.
        if step:
            assert len({p.grad.untyped_storage().data_ptr() for p in model.parameters()}) == 1
        trace.append((loss, [p.grad.clone() for p in model.parameters()]))
        optimizer.step()
    return trace, model.state_dict(), optimizer.state_dict()['state']


def _worker(rank, world, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=45))
    try:
        group = distributed.Group(rank, world, rank, 'gloo')
        torch.testing.assert_close(_run(group, True), _run(group, False), rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available() or
                    'batched_grad_copy' not in signature(nn.parallel.DistributedDataParallel).parameters,
                    reason='requires Gloo and batched DDP gradients')
@pytest.mark.parametrize('world', [1, 2])
def test_batched_copy_matches_regular_reduction_and_mixed_steps(world, tmp_path, monkeypatch):
    monkeypatch.setenv('GLOO_SOCKET_IFNAME', 'lo')
    torch.multiprocessing.spawn(_worker, args=(world, (tmp_path / 'store').as_uri()), nprocs=world)


@pytest.mark.parametrize('mode, flags', [('cp', ['--parallelism', 'cp']), ('ddp', ['--ddp']),
                                         ('fsdp2', ['--fsdp2']), ('cp-fsdp2', ['--parallelism', 'cp-fsdp2'])])
def test_launcher_preserves_parallelism(mode, flags, monkeypatch, capsys):
    monkeypatch.delenv('LOCAL_RANK', raising=False)
    monkeypatch.setenv('KAI_LOG_FORMAT', 'json')
    calls = []

    def run(cmd, check):
        calls.append(cmd)
        return NS(returncode=0)

    monkeypatch.setattr(distributed.subprocess, 'run', run)
    args = ['--optimizer', 'mix']
    distributed.launch('cpt', args, 2, 'cpu', context_parallel=mode.startswith('cp'), fsdp2=mode.endswith('fsdp2'))
    cmd, = calls
    assert cmd[cmd.index('train'):] == ['train', 'cpt', *flags, *args]
    if mode == 'cp':
        assert 'optimizer replicated' in capsys.readouterr().err
        with pytest.raises(ValueError, match='requires CPT'):
            distributed.launch('sft', args, 2, 'cpu', context_parallel=True, fsdp2=True)
