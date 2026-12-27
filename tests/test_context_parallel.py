"""Offline checks for sequence-sharded dense CPT, including real Gloo collectives."""
from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kai_model import context_parallel as cp


class LayoutTests(unittest.TestCase):
    def test_minimal_kv_replication_and_constraints(self):
        config = SimpleNamespace(model_type='qwen3_5_text', num_attention_heads=8, num_key_value_heads=2,
                                 linear_num_key_heads=8, linear_num_value_heads=16)
        for world in (2, 4, 8):
            layout = cp.validate_config(config, world)
            self.assertEqual(cp.validate_config(vars(config), world), layout)
            self.assertEqual(layout['query_heads_per_rank'], 8 // world)
            self.assertEqual(layout['kv_heads_per_rank'], 1)
            self.assertEqual(layout['kv_copies'], world // 2)
        for world in (0, 1, 3, 16):
            with self.assertRaisesRegex(ValueError, 'ranks|divisible'):
                cp.validate_config(config, world)
        for key, value in [('model_type', 'qwen3_5_moe_text'), ('attention_dropout', .1),
                           ('rope_parameters', {'rope_type': 'dynamic'}), ('_attn_implementation', 'unknown'),
                           ('num_key_value_heads', 3), ('linear_num_value_heads', 10), ('linear_num_key_heads', 1)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                cp.validate_config(SimpleNamespace(**{**vars(config), key: value}), 2)

    def test_target_counts_include_uneven_rows_and_empty_rank(self):
        def batch(*lengths):
            return [SimpleNamespace(prompt=[0], target=list(range(n))) for n in lengths]

        rows = [batch(5, 2), batch(1), batch(8, 3)]
        self.assertEqual([cp.local_token_count(rows, i, 2) for i in range(2)], [13, 6])
        self.assertEqual([cp.local_token_count([batch(1)], i, 4) for i in range(4)], [1, 0, 0, 0])
        for invalid in ([[]], [None], [batch(0)], [[SimpleNamespace(prompt=[1, 2], target=[3])]]):
            with self.assertRaisesRegex(ValueError, 'CPT'):
                cp.local_token_count(invalid, 0, 2)


def _model(backend, kv, deep):
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from kai_model import architecture, varlen

    layers = (['linear_attention'] * 3 + ['full_attention']) * 6 if deep else ['linear_attention', 'full_attention']
    config = Qwen3_5TextConfig(
        vocab_size=79, hidden_size=32, intermediate_size=48, num_hidden_layers=len(layers),
        num_attention_heads=4, num_key_value_heads=kv, head_dim=16, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4, layer_types=layers,
        tie_word_embeddings=True, use_cache=False, attention_dropout=0.,
        rope_parameters=dict(rope_type='default', rope_theta=10000000,
                             mrope_section=[1, 1, 0], partial_rotary_factor=.25))
    config._attn_implementation = backend
    torch.manual_seed(719)
    model = Qwen3_5ForCausalLM(config)
    if backend == 'sdpa':
        architecture.apply_architecture(model, s0=True, esc=deep, block_attnres=deep, gated_residual=deep)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if 'kai_' in name:
                    parameter.normal_(std=.04)
    varlen.attach(model)
    return model


def _compare(rank, backend, kv, policy, *, deep=False, single=False, mode='full'):
    from collections import Counter
    from copy import deepcopy
    from contextlib import nullcontext
    import torch
    import torch.distributed as dist
    from transformers.models.qwen3_5 import modeling_qwen3_5 as ops
    from kai_model import projection
    from training import activations, full, train
    from training.distributed import Group

    group = Group(rank, 2, rank, 'gloo')
    device = torch.device('cpu')
    model = _model(backend, kv, deep)
    reference = deepcopy(model)
    if policy:
        projection.attach(model, policy)
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={'use_reentrant': False})
    activations.configure(model, SimpleNamespace(activation_checkpointing=mode), {})
    before = tuple(model.state_dict())
    layout = cp.attach(model)
    assert tuple(model.state_dict()) == before
    assert model.lm_head.weight is model.model.embed_tokens.weight
    wrapper = group.wrap(model, device, batched_grad_copy=mode == 'mixer')
    width = 513 if single else 9 if deep else 129
    rows = [train.Example([1], [(i * 13 + 4) % 79 for i in range(width)])]
    if not single:
        rows.append(train.Example([5], [2, 3, 6, 7]))
    batches = [rows] if single else [rows, [train.Example([6], [7])]]
    denominator = train.token_count(batches)
    assert sum(group.numbers(cp.local_token_count(batches, rank, 2), device)) == denominator
    prepared = activations.collate(rows, 0, device)
    inputs, labels, _ = cp.shard(prepared, 0, rank, 2)
    local = (width + 1) // 2
    global_width = local * 2
    start = rank * local

    # Inspect actual operator inputs. The MLP sees only a sequence shard.
    # Each DeltaNet invocation sees every token and the local K and V heads.
    with torch.no_grad():
        dense_logits = reference(**prepared.inputs).logits
        with (patch.object(ops, 'torch_chunk_gated_delta_rule', wraps=ops.torch_chunk_gated_delta_rule) as delta,
              patch.object(ops, 'causal_conv1d_fn', wraps=ops.causal_conv1d_fn) as conv,
              patch.object(dist, 'all_to_all_single', wraps=dist.all_to_all_single) as exchange,
              patch.object(torch.nn.functional, 'scaled_dot_product_attention',
                           wraps=torch.nn.functional.scaled_dot_product_attention) as sdpa):
            widths = []
            handle = model.model.layers[0].mlp.register_forward_pre_hook(
                lambda _, args: widths.append(args[0].size(1)))
            actual = model(**inputs).logits
            handle.remove()
            assert widths == [local]
            assert exchange.call_count == 2 * len(model.model.layers)
            q, k, v = delta.call_args.args[:3]
            assert q.shape == k.shape == (len(rows), global_width, 1, 8)
            assert v.shape == (len(rows), global_width, 2, 8)
            assert conv.call_args.args[0].shape == (len(rows), 32, global_width)
            if backend == 'sdpa':
                q, k, v = sdpa.call_args.args[:3]
                assert q.shape == (len(rows), layout['query_heads_per_rank'], global_width, 16)
                assert k.shape == v.shape == (len(rows), layout['kv_heads_per_rank'], global_width, 16)
                assert sdpa.call_args.kwargs['is_causal']
        valid = labels.ne(-100)
        expected = torch.nn.functional.pad(dense_logits, (0, 0, 0, global_width - width))[:, start:start + local]
        torch.testing.assert_close(actual[valid], expected[valid], atol=2e-5, rtol=3e-5)

    # Compare true DDP averaging, accumulation with no_sync and one all-ignored
    # shard against full, unsharded, tied-head CE and every parameter gradient.
    reference.train()
    wrapper.train()
    expected = sum(train.loss_sum(reference, batch, 0, device) for batch in batches) / denominator
    expected.backward()
    total = torch.zeros(())
    replays = Counter()
    for kind, projection_layer in [('gdn', model.model.layers[0].linear_attn.in_proj_qkv),
                                   ('attention', model.model.layers[-1].self_attn.q_proj),
                                   ('mlp', model.model.layers[0].mlp.gate_proj)]:
        projection_layer.register_forward_pre_hook(lambda *_, key=kind: replays.update([key]))
    for i, batch in enumerate(batches):
        with wrapper.no_sync() if i + 1 < len(batches) else nullcontext():
            value = cp.loss_sum(wrapper, activations.collate(batch, 0, device), 0)
            if rank == 1 and i == 1:
                assert value.item() == 0
            total += value.detach()
            (value * (group.size / denominator)).backward()
    for key in ('gdn', 'attention', 'mlp'):
        replay = mode in ('full', 'mlp' if key == 'mlp' else 'mixer')
        assert replays[key] == len(batches) * (2 if replay else 1), (mode, replays)
    dist.all_reduce(total)
    torch.testing.assert_close(total / denominator, expected.detach(), atol=2e-5, rtol=3e-5)
    for (name, p), (expected_name, target) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        assert name == expected_name and p.grad is not None and target.grad is not None, name
        torch.testing.assert_close(p.grad, target.grad, atol=2e-5, rtol=3e-5,
                                   msg=lambda text: f'{backend} rank {rank} {name}: {text}')

    # Evaluation on a single replica must never enter context collectives.
    if rank == 0:
        with torch.no_grad():
            ordinary = model.eval()(**prepared.inputs).logits
            torch.testing.assert_close(ordinary, dense_logits, atol=2e-5, rtol=3e-5)
    dist.barrier()
    for replica in (model, reference):
        optimizer = full.optimizer(replica, 2e-5, 'adamw')
        torch.nn.utils.clip_grad_norm_(replica.parameters(), 1., foreach=False)
        optimizer.step()
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), atol=3e-6, rtol=3e-5)


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group('gloo', rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=60))
    try:
        _compare(rank, 'sdpa', 2, dict(backend='chunked', chunk_size=17))
        _compare(rank, 'eager', 1, None, mode='off')
        _compare(rank, 'sdpa', 1, dict(backend='streamed', chunk_size=3), deep=True, mode='mlp')
        _compare(rank, 'sdpa', 2, dict(backend='standard'), single=True, mode='mixer')
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers')), 'requires training dependencies')
class ContextParallelTests(unittest.TestCase):
    def test_shift_positions_and_target_masks(self):
        import torch
        from training import activations, train

        rows = [train.Example([1], [2, 3, 4, 5, 6]), train.Example([7], [8])]
        batch = activations.collate(rows, 0, torch.device('cpu'))
        inputs, labels, lengths = cp.shard(batch, 0, 1, 2)
        self.assertEqual(inputs['input_ids'].tolist(), [[4, 5, 0], [0, 0, 0]])
        self.assertEqual(inputs['position_ids'].tolist(), [[3, 4, 5], [3, 4, 5]])
        self.assertEqual(inputs['logits_to_keep'].tolist(), [[0, 1, 0], [0, 0, 0]])
        self.assertEqual(labels.tolist(), [[5, 6, -100], [-100, -100, -100]])
        self.assertEqual(lengths, (2, 0))
        batch.inputs['attention_mask'][0, 1] = 0
        with self.assertRaisesRegex(ValueError, 'right-padded'):
            cp.shard(batch, 0, 0, 2)
        batch.packed = True
        with self.assertRaisesRegex(ValueError, 'unpacked'):
            cp.shard(batch, 0, 0, 2)

    def test_two_rank_gloo_forward_and_replicated_gradients(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if not dist.is_gloo_available():
            self.skipTest('Gloo unavailable')
        with TemporaryDirectory() as folder:
            rendezvous = (Path(folder).resolve() / 'store').as_uri()
            mp.spawn(_worker, args=(rendezvous,), nprocs=2, join=True)
