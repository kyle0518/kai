"""Training execution choices must be explicit, reproducible and safe to resume."""

from .fixtures.profile_bridge import live_expected
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from training import data_cache_compat as compat, hub_resume, plan_benchmark, plan_memory, plan_search, plan_training
from training.planning.shortlist import Shortlist
from .test_plan_autotune import plan
from .test_plan_training import card


def legacy():
    return dict(stage='cpt', distribution='fsdp2', linear_ce={'backend': 'chunked', 'chunk_size': 256},
                source_sha256={name: pair[1] for name, pair in compat.CPT_EXECUTION.items()})


def test_reviewed_transition_is_pinned_and_does_not_rewrite_architecture():
    sig = legacy()
    sig['architecture'] = {'lastkv_chunk_size': 512}
    for name, (prev, current) in compat.CPT_EXECUTION.items():
        directory = 'kai_model' if name in ('projection.py', 'loss_config.py') else 'training'
        path = Path(__file__).resolve().parents[1] / directory / name
        live = current
        for reviewed_pair in (compat.CHECKPOINT_CONSISTENCY, compat.LIGER_WORKSPACE,
                              compat.PLAN_PREFETCH_DEFAULTS, compat.INDEPENDENT_OFFLOAD,
                              compat.SHARED_CE, compat.LASTKV_COMPILE_SEAM,
                              compat.LIGER_OPS_COVERAGE, compat.PACKING_RUNTIME, compat.HYBRID_CE,
                              compat.PACKED_PROJECTION_BATCH, compat.CHECKPOINT_STORAGE,
                              compat.MODEL_RUNTIME_FIXES, compat.CPT_CONTINUATION_SOURCES,
                              compat.LR_TELEMETRY, compat.CPT_WANDB_CONTINUOUS, compat.CHECKPOINT_TIMER,
                              compat.CONTEXT_DEFAULT):
            if name in reviewed_pair:
                reviewed, after = reviewed_pair[name]
                assert reviewed == live
                live = after
        assert sha256(path.read_bytes()).hexdigest() == live_expected(name, live) and current != prev
        sig['source_sha256'][name] = 'unknown'
        assert compat.before_cpt_execution(sig) is None
        sig['source_sha256'][name] = current
    earlier = compat.before_cpt_execution(sig)
    assert earlier['architecture'] == sig['architecture']
    assert earlier['source_sha256'] == {k: v[0] for k, v in compat.CPT_EXECUTION.items()}
    assert sig['source_sha256'] == legacy()['source_sha256']
    for name in ('activations.py', 'distributed.py', 'fsdp2.py', 'engine/signature.py'):
        broken = legacy()
        del broken['source_sha256'][name]
        assert compat.before_cpt_execution(broken) is None


@pytest.mark.parametrize('feature', [
    dict(context_parallel={}), dict(distribution='cp'), dict(float8={}), dict(decoder_kernels={}),
    dict(ddp_batched_grad_copy=True), dict(linear_ce={'backend': 'streamed'}), dict(linear_ce={'backend': 'cut'})])
def test_new_training_paths_have_no_legacy_equivalent(feature):
    assert compat.before_cpt_execution({**legacy(), **feature}) is None


@pytest.mark.parametrize('mode,distribution', [
    ('cp', 'cp'), ('cp-fsdp2', 'fsdp2'), ('fsdp2', 'fsdp2'), ('ddp', 'ddp')])
def test_hub_resume_selects_the_original_process_group(tmp_path, monkeypatch, mode, distribution):
    monkeypatch.delenv('LOCAL_RANK', raising=False)
    sig = dict(stage='cpt', method='full', distribution=distribution, world_size=4)
    if mode.startswith('cp'):
        sig['context_parallel'] = dict(world_size=4, algorithm='ulysses')
    file = tmp_path / 'checkpoint.pt'
    torch.save({'signature': sig}, file)
    assert hub_resume._defaults(file, 'cpt', []) == ['--parallelism', mode, '--nproc', '4']
    assert hub_resume._defaults(file, 'cpt', ['--parallelism', mode, '--nproc=4']) == []
    monkeypatch.setenv('LOCAL_RANK', '1')
    assert hub_resume._defaults(file, 'cpt', []) == ['--parallelism', mode]


@pytest.mark.parametrize('flag,result', [
    (dict(attention_backend='flash_attention_3'), dict(decoder_kernels={'attention': 'flash_attention_3'})),
    (dict(fused_ops='liger'), dict(decoder_kernels={'fused_ops': 'liger', 'rms_norm': 4, 'swiglu': 2})),
    (dict(float8='rowwise'), dict(float8={'recipe': 'rowwise', 'modules': 28})),
    (dict(mode='cp-fsdp2'), dict(context_parallel={'world_size': 2})),
    (dict(ddp_batched_grad_copy=True), dict(ddp_batched_grad_copy=True)),
    (dict(fsdp_prefetch_depth=2), dict(fsdp_prefetch_depth=2))])
def test_worker_cannot_claim_an_unconfirmed_optimization(flag, result):
    assert plan_benchmark._unconfirmed(flag, {}, 2)
    assert not plan_benchmark._unconfirmed(flag, result, 2)
    assert not plan_benchmark._unconfirmed({}, {}, 2)


def test_context_exchanges_are_deferred_only_when_replicas_cover_the_same_work():
    cards = (card(0, 20), card(1, 20))
    def layout(mode, activation='full'):
        return plan_training.Layout(mode, cards, (plan_memory.Peak(20, 30, 2),) * 2,
                                    linear_ce={'backend': 'standard'}, activation_checkpointing=activation)
    cp, sharded, ddp = layout('cp'), layout('cp-fsdp2'), layout('ddp')
    choices = Shortlist([cp, sharded, ddp], {}, None, NS())
    # CP splits a sequence rather than replicating independent microbatches:
    # it is not mathematically the same work per physical rank as DDP.
    assert set(choices.shortlisted) == {cp, ddp}
    assert set(choices.fallbacks) == {sharded}
    assert Shortlist([cp], {}, None, NS()).shortlisted == [cp]
    cheaper = layout('cp', 'off')
    assert cheaper in Shortlist([ddp, cheaper], {}, None, NS()).shortlisted


@pytest.mark.parametrize('mode', ['cp', 'cp-fsdp2'])
def test_explicit_context_recipe_uses_one_logical_replica(tmp_path, monkeypatch, mode):
    config = dict(model_type='qwen3_5_text', num_attention_heads=8, num_key_value_heads=1,
                  linear_num_key_heads=4, linear_num_value_heads=8)
    doc, calls = plan(tmp_path, monkeypatch, lambda p: 120, '--parallelism', mode, '--nproc', '2',
                      '--batch-size', '1', '--global-batch-size', '8', config=config)
    assert doc['parallelism'] == mode
    assert doc['gradient_accumulation'] == 8 and doc['context_parallel']['world_size'] == 2
    assert f'--parallelism {mode}' in doc['recommended_usage'] and '--nproc 2' in doc['recommended_usage']
    assert all(len(p['workload']['ranks']) == 1 and p['microbatches'] == 8 for p in calls)
    assert all(p['mode'] == mode for p in calls)


def test_pinned_streamed_ce_never_introduces_cut_as_a_side_effect():
    opts = NS(stage='cpt', goal='throughput', loss_backend='streamed', compare_fused=True,
              _cut_ce={'installed': True, 'version': 'test'}, _fused_ce={'installed': True, 'version': 'test'})
    assert {p['backend'] for p in plan_search.policies(
        opts, dict(backend='streamed', chunk_size=512), 2048, 1)} == {'streamed', 'fused'}
