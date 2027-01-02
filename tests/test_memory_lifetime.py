"""Storage-lifetime regressions; exercise the real CPU kernels on both profiles."""
import gc
from pathlib import Path
from weakref import ref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten


@pytest.fixture(autouse=True)
def single_cpu_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(n)


def test_loop_cached_requests_release_without_cyclic_gc():
    from kai_model.architecture import apply_architecture
    from kai_model.hf_compat import cache_kw, output_cache
    from training.qwen import text_classes

    config_cls, model_cls = text_classes('qwen3_5_text')
    cfg = config_cls(vocab_size=320, hidden_size=32, intermediate_size=64, head_dim=16,
                     num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=24,
                     linear_num_key_heads=2, linear_num_value_heads=2,
                     linear_key_head_dim=8, linear_value_head_dim=8,
                     layer_types=(['linear_attention'] * 3 + ['full_attention']) * 6,
                     attn_implementation='sdpa',
                     rope_parameters=dict(rope_type='default', rope_theta=10000000,
                                          mrope_section=[1, 1, 0], partial_rotary_factor=.25))
    torch.manual_seed(31)
    model = apply_architecture(model_cls(cfg).eval(), 'loop')
    with torch.no_grad():
        ids = torch.arange(1, 33).view(1, -1)
        reference = model(ids, use_cache=False).logits
        gc.collect()
        enabled = gc.isenabled()
        gc.disable()
        try:
            for _ in range(3):
                prefill = model(ids[:, :-1], use_cache=True)
                cache = output_cache(prefill)
                witness = ref(cache)
                final = model(ids[:, -1:], use_cache=True, **cache_kw(cache))
                torch.testing.assert_close(final.logits[:, -1], reference[:, -1],
                                           atol=2e-5, rtol=2e-4)
                del prefill, final, cache
                assert witness() is None, 'Finished request still owns a cache until cyclic GC'
        finally:
            if enabled:
                gc.enable()
            gc.collect()


class ScratchPeak(TorchDispatchMode):
    """Track live unique CPU storage, not RSS or allocator reservations.

    Storage handles remain weak; unlike a tensor list this witness cannot
    keep the measured buffers alive. Ignore pre-existing optimizer state.
    """
    def __init__(self, persistent):
        from torch.distributed.tensor import DTensor

        self.dtensor = DTensor
        self.protected = {self.storage(t).data_ptr() for t in persistent}
        self.refs = {}
        self.peak = 0

    def storage(self, tensor):
        local = tensor.to_local() if isinstance(tensor, self.dtensor) else tensor
        return local.untyped_storage()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        for ptr, (handle, _) in tuple(self.refs.items()):
            if torch.UntypedStorage._expired(handle):
                torch.UntypedStorage._free_weak_ref(handle)
                del self.refs[ptr]
        for tensor in tree_flatten(output)[0]:
            if not torch.is_tensor(tensor) or isinstance(tensor, self.dtensor):
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr not in self.protected and ptr not in self.refs:
                self.refs[ptr] = storage._weak_ref(), storage.nbytes()
        self.peak = max(self.peak, sum(size for _, size in self.refs.values()))
        return output

    def close(self):
        for handle, _ in self.refs.values():
            torch.UntypedStorage._free_weak_ref(handle)
        self.refs.clear()


def measure(optimizer, params):
    persistent = [*params, *(p.grad for p in params),
                  *(state for p in params for state in optimizer.state[p].values())]
    probe = ScratchPeak(persistent)
    try:
        with probe:
            optimizer.step()
        return probe.peak
    finally:
        probe.close()


def params(shape, make=lambda x: x):
    result = [torch.nn.Parameter(make(torch.randn(shape))) for _ in range(2)]
    for p in result:
        p.grad = make(torch.randn(shape))
    return result


def test_lion_one_chunk_scratch(monkeypatch):
    from training import lion

    monkeypatch.setattr(lion, 'CHUNK_ELEMENTS', 4096)
    torch.manual_seed(32)
    p = params((128, 64))
    optimizer = lion.Lion(p, lr=2e-5)
    for t in p:
        optimizer.state[t]['exp_avg'] = torch.zeros_like(t)
    assert measure(optimizer, p) <= lion.scratch_bytes(p[0].shape)


def test_fp32_muon_releases_one_matrix_and_prior_gram():
    from training.muon_precision import FP32Muon

    torch.manual_seed(32)
    p = params((64, 96))
    optimizer = FP32Muon(p, lr=2e-5)
    for t in p:
        optimizer.state[t]['momentum_buffer'] = torch.zeros_like(t)
    matrix, gram = p[0].numel() * 4, min(p[0].shape) ** 2 * 4
    # One direction, two Newton-Schulz matrices, two current Gram buffers.
    assert measure(optimizer, p) <= 3 * matrix + 2 * gram + 64


@pytest.mark.parametrize('kind', ['muon', 'adafactor'])
def test_sharded_optimizers_release_completed_workspace(kind):
    from torch import distributed as dist
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard
    from training.fsdp_optimizers import ShardedAdafactor, ShardedMuon

    # One-rank real CPU DTensors establish scratch ownership and arithmetic;
    # this is not a physical multi-GPU collective or allocator benchmark.
    dist.init_process_group('fake', rank=0, world_size=1, store=FakeStore())
    try:
        mesh = init_device_mesh('cpu', (1,))
        shard = lambda t: DTensor.from_local(t, mesh, [Shard(0)], run_check=False)
        torch.manual_seed(32)
        p = params((64, 96), make=shard)
        cls = ShardedMuon if kind == 'muon' else ShardedAdafactor
        optimizer = cls(p, lr=2e-5)
        optimizer.step()  # persistent states already created in measured update
        matrix, gram = p[0].numel() * 4, min(p[0].shape) ** 2 * 4
        # On one rank the gathered direction aliases the input; the BF16
        # Newton-Schulz matrices and Gram buffers take half an FP32 copy.
        expected = 2 * matrix + gram + 64 if kind == 'muon' else matrix + 4096
        assert measure(optimizer, p) <= expected
    finally:
        dist.destroy_process_group()


def test_memory_lifetime_source_pins_preserve_exact_resume():
    from hashlib import sha256
    from training.data_cache_compat import MEMORY_LIFETIME
    from training.engine.checkpoints import resume_signature_matches
    from .test_runtime_identity import profile, sample

    root = Path(__file__).resolve().parents[1]
    current_sources = {name: after for name, (_, after) in MEMORY_LIFETIME.items()}
    old_sources = {name: before for name, (before, _) in MEMORY_LIFETIME.items()}
    for name, after in current_sources.items():
        source = root / ('kai_model' if name == 'loop_cache.py' else 'training') / name
        assert sha256(source.read_bytes()).hexdigest() == after
    _, base = sample()
    for name in ('primary', 'legacy'):
        current = dict(base, runtime_profile=profile(name),
                       source_sha256={**base['source_sha256'], **current_sources})
        previous = dict(current, source_sha256={**current['source_sha256'], **old_sources})
        assert resume_signature_matches(previous, current, 1)
        for field in current_sources:
            tampered = dict(current, source_sha256={**current['source_sha256'], field: 'unknown'})
            assert not resume_signature_matches(previous, tampered, 1)
            bad = dict(previous, source_sha256={**previous['source_sha256'], field: 'unknown'})
            assert not resume_signature_matches(bad, current, 1)
        assert not resume_signature_matches(dict(previous, data={'train':'new'}), current, 1)
        other = 'legacy' if name == 'primary' else 'primary'
        assert not resume_signature_matches(previous, dict(current, runtime_profile=profile(other)), 1)
    previous, current = sample()
    # Historical primary path normalizes the adapter via REVIEWED, and then
    # reverses the independently pinned optimizer source-only changes.
    previous['source_sha256'].update({n: s for n,s in old_sources.items() if n != 'loop_cache.py'})
    current['source_sha256'].update(current_sources)
    assert resume_signature_matches(previous, current, 1)
