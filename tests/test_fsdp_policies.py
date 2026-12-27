"""Single-process coverage of communication policies and the verification protocol."""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from training import distributed, fsdp2, plan_benchmark, verify
from training.benchmarking import checks, weights as verify_weights
from training.planning import hardware


def test_policy_is_inherited_and_cannot_silently_change():
    model, hardware = NS(), {}
    args = NS(fsdp_policy=None)
    fsdp2.configure(model, args, hardware, {'distribution': 'fsdp2'})
    assert model._kai_fsdp_policy == hardware['fsdp_policy'] == 'full'
    fsdp2.configure(model, args, hardware, {'fsdp_policy': 'keep-accumulate'})
    assert model._kai_fsdp_policy == hardware['fsdp_policy'] == 'keep-accumulate'
    args.fsdp_policy = 'full'
    with pytest.raises(ValueError, match='checkpoint'):
        fsdp2.configure(model, args, hardware, {'fsdp_policy': 'keep'})
    args.fsdp_policy = 'accumulate'
    with pytest.raises(ValueError, match='checkpoint'):
        fsdp2.configure(model, args, hardware, {'distribution': 'fsdp2'})
    args.fsdp_cpu_offload = True
    with pytest.raises(ValueError, match='offload'):
        fsdp2.configure(model, args, hardware, None)


@pytest.mark.parametrize('tail', [None, [], [1]])
@pytest.mark.parametrize('fails', [True, False])
def test_delayed_sync_restored_for_final_and_exceptional_backward(monkeypatch, tail, fails):
    import torch
    from training import train

    model = NS(_kai_fsdp2=True, _kai_fsdp_delay=True, sync=True, last=True)
    model.set_requires_gradient_sync = lambda yes: setattr(model, 'sync', yes)
    model.set_is_last_backward = lambda yes: setattr(model, 'last', yes)
    seen = []
    value = torch.tensor(2., requires_grad=True)

    def loss(wrapper, batch, *args, **kwargs):
        seen.append((wrapper.sync, wrapper.last))
        assert batch
        if fails:
            raise ValueError('interrupted')
        return value * 1

    monkeypatch.setattr(train, 'loss_sum', loss)
    monkeypatch.setattr(torch.distributed, 'all_reduce', lambda x: None)
    with pytest.raises(ValueError, match='interrupted') if fails else nullcontext():
        distributed.backward(model, [[1], [2], tail], [1], NS(size=2), 6, NS(scale=lambda x: x), 0, 'cpu')
    assert model.sync and model.last
    assert seen == ([(False, False)] if fails else [(False, False)] * 2 + [(True, True)])
    if not fails:
        assert value.grad.item() == pytest.approx((3 if tail else 2) / 3)


def test_shard_samples_are_gathered_in_rank_order_even_with_empty_shard(monkeypatch):
    import torch

    group = NS(size=3, numbers=lambda n, device: [2, 0, n])

    def gather(out, piece):
        assert piece.tolist() == [9., 0.]
        out.copy_(torch.tensor([1., 2., 0., 0., 9., 0.]))

    monkeypatch.setattr(torch.distributed, 'all_gather_into_tensor', gather)
    assert checks.collect_gradients([9.], group, 'cpu') == [1., 2., 9.]
    group.numbers = lambda n, device: [0, 0, 0]
    with pytest.raises(RuntimeError, match='Missing gradients'):
        checks.collect_gradients([], group, 'cpu')


def test_fsdp_verification_uses_same_shards_and_rechecks_fastest(monkeypatch):
    budget = dict(shapes=[(16, 16)], config=dict(max_position_embeddings=128))
    monkeypatch.setattr(hardware, 'model_budget', lambda *_: ('rev', budget))
    monkeypatch.setattr(verify_weights, 'snapshot', lambda: nullcontext(None))
    fake = NS(cuda=NS(device_count=lambda: 3, mem_get_info=lambda i: ((4, 9, 7)[i] << 30, 10 << 30),
                      device=nullcontext, get_device_capability=lambda: (8, 0),
                      is_bf16_supported=lambda **k: False, get_device_name=lambda _: 'test'),
              __version__='test', version=NS(cuda='test'))
    args = NS(device='cuda', model='mock', revision=None, stage='cpt', started=verify.perf_counter(),
              budget_seconds=60, parallelism='auto', nproc=2, mixed_precision='auto', max_length=32,
              data=None, examples=None, token_budget=None, repeats=3, chunk_size=16, optimizer='adafactor',
              fused=False, focus='fsdp2', timeout=30)
    calls = []

    def worker(layout, visible, *, payload, **kwargs):
        assert layout.cards == [1, 2] and payload['verify'] and payload['mode'] == 'fsdp2'
        assert payload['mixed_precision'] == 'off'
        assert [len(rank) for rank in payload['workload']['ranks']] == [2, 2]
        calls.append(payload)
        duration = .7 if payload['fsdp_policy'] == 'keep-accumulate' else 1.
        return dict(status='passed', gradients=[1.], first_loss=4., first_grad_norm=3.,
                    step_seconds=[duration] * 3, effective_tokens=90, supervised_tokens=90,
                    measured_peak_bytes=[1, 2], tokens_per_second=90 / duration,
                    effective_tokens_per_second=90 / duration)

    monkeypatch.setattr(plan_benchmark, 'worker_command', worker)
    result = verify.run(args, fake)
    assert result['ok']
    assert [p['fsdp_policy'] for p in calls] == [*fsdp2.POLICIES, 'full', 'keep-accumulate', 'full']
    assert [p['fsdp_prefetch_depth'] for p in calls] == [0, 0, 0, 0, 2, 0, 0]
    assert all(p['workload'] == calls[0]['workload'] for p in calls)
    assert result['runs'][3]['comparison']['verdict'] == 'CONFIRMED'
    args.examples = 6
    with pytest.raises(ValueError, match='microbatches per rank'):
        verify.run(args, fake)
