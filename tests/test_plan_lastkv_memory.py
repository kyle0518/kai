"""The user's 4K 0.8B KAI Plan must budget overlapping backward storage."""
from contextlib import nullcontext
from dataclasses import replace
import shlex
from types import SimpleNamespace

import pytest
import torch

from kai_model import ce
from training import checkpoint_storage, cli, host_memory, kernels, plan_benchmark, plan_eta, plan_training
from training.plan_memory import GIB, Shape, estimate
from training.planning import hardware, options


@pytest.fixture(scope='module')
def budgets():
    _, args = options.parse(['cpt', '--kai', '--model', 'Qwen/Qwen3.5-0.8B'])
    args.optimizer_candidates = ('muon', 'adafactor')
    _, result = hardware.model_budget(args, torch)
    return result['by_optimizer']


def peak(budget, chunk, accumulation=2, *, length=4096, precision='bf16'):
    return estimate(budget['shape'], (budget['single'],), mode='single', cut=None,
                    batch_size=1, max_length=length, mixed_precision=precision,
                    mtp_depth=budget['mtp_depth'], gradient_accumulation=accumulation,
                    linear_ce=dict(backend='chunked', chunk_size=chunk))[0]


def test_exact_3090_shape_and_accumulation(budgets):
    muon, factored = budgets['muon'], budgets['adafactor']
    shape = muon['shape']
    assert muon['parameters'] == 813585767
    assert len(shape.layer_elements) == 24 and len(shape.checkpoint_groups) == 32
    assert shape.lastkv_chunk_size == 256 and muon['mtp_depth'] == 2
    assert peak(muon, 1024).floor / GIB == pytest.approx(12.082, abs=.001)
    # The reported 21.90/18.28 GiB forecasts omitted the concurrently
    # live history and parameter gradients. After fixing the legacy cache
    # cycle, charge the real backward overlap, not the former leaked casts.
    # Loss/MTP precedes decoder replay: only shared pending gradients
    # can overlap the head-dominated peak, excluding the one-time PLE tables.
    from kai_model.ple_config import ROWS, WIDTH
    pending_shared = 4 * (shape.shared_elements - 2 * ROWS * WIDTH)
    for chunk in (1024, 32):
        one = peak(muon, chunk, 1)
        two = peak(muon, chunk, 2)
        assert two.backward - one.backward == pending_shared
    assert peak(muon, 1024).required / GIB == pytest.approx(23.048, abs=.01)
    assert peak(muon, 32).required / GIB == pytest.approx(19.435, abs=.01)
    assert peak(factored, 32).required / GIB == pytest.approx(14.803, abs=.01)
    # Force a decoder-dominated peak (small language head and no drafts).
    # There the pending *physical* replica matters, not 32 logical visits.
    small = replace(shape, vocab=32, head_elements=32 * shape.hidden,
                    shared_elements=shape.shared_elements - shape.head_elements + 32 * shape.hidden)
    def decoder_peak(accumulation):
        return estimate(small, (muon['single'],), mode='single', cut=None, batch_size=1,
                        max_length=4096, mixed_precision='bf16', mtp_depth=0,
                        gradient_accumulation=accumulation,
                        linear_ce=dict(backend='chunked',chunk_size=32))[0].backward
    assert decoder_peak(2)-decoder_peak(1) == 4*(sum(small.layer_elements)+small.shared_elements-2*ROWS*WIDTH)
    # A single LastKV chunk still runs Loop's repeated physical layers,
    # shared tied head and MTP, but cannot retain every layer's seam gradients.
    one = peak(muon, 32, 1, length=256)
    two = peak(muon, 32, 2, length=256)
    repeat = {g[0] for g in shape.checkpoint_groups
              if shape.checkpoint_groups.count(g) > 1}
    bound = 4 * (sum(shape.layer_elements[i] for i in repeat)
                 + shape.head_elements + shape.mtp_elements)
    assert 0 < two.backward - one.backward <= bound


def test_gradient_overlap_uses_physical_ownership_and_actual_reuse():
    # Deliberately tiny activations and a small vocabulary isolate the
    # physical parameter term, rather than depending on a real GPU model.
    shape = Shape(16, 32, 32, 2, 8, 2, 4, 4, 512, 10_000,
                  (100_000, 200_000, 300_000, 400_000),
                  ('linear_attention', 'full_attention') * 2,
                  ((0,), (1,), (0,), (1,), (2,), (3,)),
                  lastkv_chunk_size=8, kv_heads=1)

    def difference(model, mode, cut=None, depth=0):
        states = ((0, 0),) if mode == 'single' else ((0, 0),) * 2
        def peak_for(acc):
            return estimate(model, states, mode=mode, cut=cut, batch_size=1,
                            max_length=32, mixed_precision='off',
                            mtp_depth=depth, linear_ce=dict(backend='chunked',chunk_size=32),
                            gradient_accumulation=acc)
        return tuple(b.backward-a.backward for a,b in zip(peak_for(1), peak_for(2), strict=True))

    assert difference(shape, 'single') == (4_040_000,)
    assert difference(shape, 'ddp') == (4_040_000,)*2
    # The shared root and two physical layers live on stage 0, not both.
    assert difference(shape, 'split', 2) == (1_240_000, 2_800_000)
    assert difference(shape, 'fsdp2') == (0, 0)
    no_seams = replace(shape, lastkv_chunk_size=None)
    single_chunk = replace(shape, lastkv_chunk_size=64)
    # Only layers 0 and 1 have two uses without LastKV seams.
    assert difference(no_seams, 'single') == difference(single_chunk, 'single') == (1_200_000,)
    assert difference(no_seams, 'split', 2) == (1_200_000, 0)

    dense = replace(no_seams, checkpoint_groups=((0,), (1,), (2,), (3,)))
    assert difference(dense, 'single') == (0,)
    assert difference(dense, 'cp') == (0, 0)
    assert difference(dense, 'cp-fsdp2') == (0, 0)
    # A tied vocabulary head may wait for the embedding contribution even
    # in an ordinary dense run. An untied/non-reused weight is not charged.
    assert difference(replace(dense, tied_head=True), 'single') == (4 * dense.head_elements,)
    draft = replace(dense, layer_types=('full_attention',)*4, mtp_elements=100_000)
    assert difference(draft, 'single', depth=2) == (400_000,)


def test_replicas_use_local_not_global_accumulation(budgets):
    from training.planning import candidates

    b = budgets['muon']
    cards = [hardware.GPU(i, 'fixture', 80 * GIB, 81 * GIB, True) for i in range(2)]

    def required(units):
        profile = dict(b, global_units=units, linear_ce=dict(backend='chunked', chunk_size=32))
        layout, = candidates.layouts(cards, profile, goal='throughput', optimizer='muon',
                                     batch_size=1, max_length=4096, nccl=True,
                                     mixed_precision='bf16', tf32='on', parallelism='ddp',
                                     nproc=2, accumulation=units)
        return layout.peaks[0].backward

    # Two global batches on two ranks are a single local forward/backward.
    assert required(4) - required(2) == peak(b, 32, 2).backward - peak(b, 32, 1).backward


def test_reused_leaf_holds_pending_gradient_alongside_previous_microbatch():
    from torch.multiprocessing.reductions import StorageWeakRef

    pending = []
    observations = []
    weight = torch.nn.Parameter(torch.ones(3, 3))
    old = torch.full_like(weight, 7.)
    weight.grad = old

    class Visit(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, label):
            ctx.save_for_backward(x, w)
            ctx.label = label
            return x @ w

        @staticmethod
        def backward(ctx, dy):
            x, w = ctx.saved_tensors
            dw = (x.T @ dy).contiguous()
            if ctx.label == 'last':
                pending.append(StorageWeakRef(dw.untyped_storage()))
            else:
                # The last visit's contribution cannot yet have reached
                # AccumulateGrad. Its storage and the prior .grad coexist.
                observations.append((not pending[0].expired(), w.grad is old,
                                     torch.equal(w.grad, torch.full_like(w, 7.))))
            return dy @ w.T, dw, None

    x = torch.ones(2, 3, requires_grad=True)
    Visit.apply(Visit.apply(x, weight, 'first'), weight, 'last').sum().backward()
    assert observations == [(True, True, True)]
    assert weight.grad is old and torch.all(weight.grad > 7.)


def test_public_plan_keeps_4096_and_kai_on_3090(tmp_path, monkeypatch):
    # Two actual maximum-length decoder rows (the user's workload). The
    # model shape, policy selection and CLI are real; GPU timing is mocked.
    (tmp_path / 'train.jsonl').touch()
    targets = plan_eta.Targets(2, 8190, lambda _: 4095)
    monkeypatch.setattr(plan_eta, 'prepared_targets', lambda *_: nullcontext(targets))
    card = hardware.GPU(0, 'NVIDIA GeForce RTX 3090', int(23.30 * GIB),
                        int(23.56 * GIB), True, True, True, 82)
    monkeypatch.setattr(plan_training, 'detect', lambda _: ([card], 1, False, []))
    monkeypatch.setattr(kernels, 'for_model', lambda *a, **k: ())
    monkeypatch.setattr(kernels, 'installed', lambda *_: None)
    monkeypatch.setattr(ce, 'fused_availability', lambda: dict(installed=True, version='0.8.7'))
    monkeypatch.setattr(host_memory, 'available_bytes', lambda: 64 * GIB)
    monkeypatch.setattr(checkpoint_storage.shutil, 'disk_usage', lambda _: SimpleNamespace(free=100 * GIB))
    calls = []

    def worker(layout, visible, *, payload, **kwargs):
        calls.append((layout, payload.copy()))
        spec = payload['workload']
        assert payload['max_length'] == 4096
        assert payload['architecture_config']['lastkv_chunk_size'] == 256
        assert payload['architecture_config']['architecture'] == 'dualloop'
        assert payload['mtp_depth'] == 2 and payload['ple_groups']
        if layout.spare < 0:
            return dict(status='oom', error='fixture: empirical non-fit probe did not fit')
        seconds = spec['supervised_tokens'] / 100.
        return dict(status='passed', tokens_per_second=100., effective_tokens_per_second=100.,
                    measured_peak_bytes=[int(19 * GIB)], startup_peak_bytes=[int(19 * GIB)],
                    step_seconds=[seconds] * payload.get('samples', 2), warmup_seconds=1.,
                    setup_seconds=1., effective_tokens=spec['effective_tokens'],
                    supervised_tokens=spec['supervised_tokens'], gdn_dispatch=['fla+causal-conv1d'],
                    cache='off')

    monkeypatch.setattr(plan_benchmark, 'worker_command', worker)
    result = cli.main(['plan', 'cpt', '--kai', '--model', 'Qwen/Qwen3.5-0.8B',
                       '--data', str(tmp_path), '--output', str(tmp_path / 'run'), '--json'])
    assert result['recommendation'] == 'single'
    assert result['optimizer'] == 'muon' and result['max_length'] == 4096
    assert calls and all(p['optimizer'] == 'muon' for _, p in calls)
    command = shlex.split(result['recommended_usage'])
    assert '--kai' in command
    assert command[command.index('--max-length') + 1] == '4096'
    assert command[command.index('--optimizer') + 1] == 'muon'
    selected = next(r for r in result['benchmark']['runs'] if r.get('selected'))
    assert selected['status'] == 'passed' and selected['microbatches_per_step'] == 2
