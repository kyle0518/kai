"""CPU regressions for padding-free, sample-isolated Qwen3.5 execution."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import train
from training.variable import VariableLengthBatch, VariableLengthExample, packed_collate, padded_collate


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers')), 'install training dependencies')
class VarlenExecutionTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.temp = TemporaryDirectory(prefix='kai varlen ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.snapshot = self.root / 'tiny'
        from .test_sft import tiny_model

        tiny_model(self.snapshot)
        self.device = torch.device('cpu')
        self.pad = 0

    def load(self, *, s0=False, mtp_depth=None, architecture='dense', ple=False):
        import torch
        from kai_model import mtp, varlen
        from training import qwen

        source = self.snapshot
        if ple or architecture != 'dense':
            source = self.root / 'tiny-deep'
            if not source.exists():
                from .test_sft import tiny_model

                tiny_model(source, (('linear_attention',) * 3 + ('full_attention',)) * 6)
        if mtp_depth is not None:
            from safetensors.torch import load_file, save_file

            config_path = source / 'config.json'
            config = json.loads(config_path.read_text())
            config['text_config'].update(mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False)
            config_path.write_text(json.dumps(config))
            native = mtp.Predictor(qwen.load_model(str(source), dtype=torch.float32).config)
            tensors = {f'mtp.{key}': value.contiguous() for key, value in native.state_dict().items()}
            shard = next(source.glob('*.safetensors'))
            save_file({**load_file(shard), **tensors}, shard, metadata={'format': 'pt'})
        model = qwen.load_model(str(source), dtype=torch.float32)
        if architecture != 'dense':
            from kai_model.architecture import apply_architecture

            apply_architecture(model, architecture)
        if s0:
            from kai_model.architecture import apply_architecture

            apply_architecture(model, s0=True)
            for name, parameter in model.named_parameters():
                if name.endswith('.kai_s0'):
                    parameter.data.normal_(std=.1)
        if ple:
            from kai_model import ple, ple_config

            def key(*ids):
                value = 0
                for token in ids:
                    value = (value << ple_config.TOKEN_BITS) | token
                return value

            ple.attach(model, dict(
                version=1, groups=[1, 2], excluded=[0],
                bigram=[key(1, 2), key(2, 3), key(3, 4), key(4, 5)],
                trigram=[key(1, 2, 3), key(2, 3, 4), key(3, 4, 5)]))
            with torch.no_grad():
                for reader in model.model.kai_ple.readers.values():
                    reader.gate.weight.normal_(std=.05)
                    reader.writeback.weight.normal_(std=.05)
        if mtp_depth is not None:
            mtp.enable(model, str(source), None, .3, depth=mtp_depth)
        varlen.attach(model)
        model.train()
        for module in model.modules():
            if hasattr(module, 'attention_dropout'):
                module.attention_dropout = 0.0
        return model

    def examples(self):
        return [
            train.Example([1, 2, 3], [4, 5]),
            train.Example([6], [7, 8, 9]),
            train.Example([10, 11], [12]),
        ]

    def samples(self, examples=None):
        return [VariableLengthExample.from_example(example, sample_id=f'sample-{index}',
                                                    document_id=f'document-{index}',
                                                    sample_index=index, document_index=index)
                for index, example in enumerate(self.examples() if examples is None else examples)]

    def assert_parameter_gradients_close(self, left, right, *, atol=2e-5, rtol=2e-5):
        torch = self.torch
        left_params = dict(left.named_parameters())
        right_params = dict(right.named_parameters())
        self.assertEqual(left_params.keys(), right_params.keys())
        for name in left_params:
            left_grad = left_params[name].grad
            right_grad = right_params[name].grad
            self.assertIsNotNone(left_grad, name)
            self.assertIsNotNone(right_grad, name)
            torch.testing.assert_close(left_grad, right_grad, atol=atol, rtol=rtol, msg=name)

    def assert_packed_matches_isolated(self, model, examples=None, *, mtp_depth=None):
        torch = self.torch
        examples = self.examples() if examples is None else examples
        batch = VariableLengthBatch.from_examples(self.samples(examples))
        packed = train.loss_sum(model, batch, self.pad, self.device, mtp_depth=mtp_depth)
        packed.backward()
        packed_grads = {name: parameter.grad.detach().clone()
                        for name, parameter in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        isolated = sum(train.loss_sum(model, [example], self.pad, self.device, mtp_depth=mtp_depth)
                       for example in examples)
        isolated.backward()
        torch.testing.assert_close(packed.detach(), isolated.detach(), atol=3e-5, rtol=3e-5)
        self.assert_parameter_gradients_close(model, model, atol=3e-5, rtol=3e-5)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(packed_grads[name], parameter.grad, atol=3e-5, rtol=3e-5, msg=name)

    def test_padded_collate_is_directly_executable_and_matches_legacy(self):
        torch = self.torch
        model = self.load()
        examples = self.examples()
        samples = self.samples(examples)
        inputs, labels = padded_collate(samples, self.pad, self.device)
        legacy_inputs, legacy_labels = train.collate(examples, self.pad, self.device)
        torch.testing.assert_close(labels, legacy_labels)
        with torch.no_grad():
            actual = model(**inputs).logits
            expected = model(**legacy_inputs).logits
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    def test_packed_loss_and_gradients_match_isolated_samples(self):
        torch = self.torch
        model = self.load()
        examples = self.examples()
        batch = VariableLengthBatch.from_examples(self.samples(examples))
        packed = train.loss_sum(model, batch, self.pad, self.device)
        packed.backward()
        packed_grads = {name: parameter.grad.detach().clone()
                        for name, parameter in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        isolated = sum(train.loss_sum(model, [example], self.pad, self.device) for example in examples)
        isolated.backward()
        torch.testing.assert_close(packed.detach(), isolated.detach(), atol=2e-5, rtol=2e-5)
        self.assert_parameter_gradients_close(model, model)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(packed_grads[name], parameter.grad, atol=2e-5, rtol=2e-5, msg=name)

    def test_explicit_ranges_avoid_per_layer_boundary_synchronization(self):
        from kai_model import varlen

        class Boundaries:
            ndim = 1

            def numel(self):
                return 3

            def tolist(self):
                raise AssertionError('explicit Python ranges must not synchronize CUDA boundaries')

        ranges = ((0, 2), (2, 5))
        self.assertEqual(varlen._ranges(Boundaries(), 3, ranges, 5), ranges)
        with self.assertRaisesRegex(ValueError, 'cover the physical row'):
            varlen._ranges(Boundaries(), 3, ((0, 2), (2, 4)), 5)

    def test_segmented_attention_uses_sample_lengths_without_dense_mask(self):
        torch = self.torch
        from kai_model import varlen

        model = self.load()
        batch = VariableLengthBatch.from_examples(self.samples())
        original = torch.nn.functional.scaled_dot_product_attention
        with patch.object(varlen.F, 'scaled_dot_product_attention', wraps=original) as attention:
            train.loss_sum(model, batch, self.pad, self.device)
        lengths = [call.args[0].size(-2) for call in attention.call_args_list]
        self.assertEqual(lengths, [sample.num_tokens for sample in batch.samples])

    def test_hugging_face_boundary_aliases_and_seq_idx_match_canonical_packing(self):
        torch = self.torch
        from kai_model import varlen

        model = self.load()
        batch = VariableLengthBatch.from_examples(self.samples())
        inputs, _ = packed_collate(batch, self.pad, self.device)
        with torch.no_grad():
            expected = model(**inputs).logits
            aliases = dict(inputs)
            cu = aliases.pop('cu_seqlens')
            maximum = aliases.pop('max_seqlen')
            seq_idx = torch.repeat_interleave(
                torch.arange(batch.num_samples, dtype=torch.int32),
                torch.tensor([item.stop - item.start for item in batch.sample_slices], dtype=torch.int32))
            aliases.update(cu_seq_lens_q=cu, cu_seq_lens_k=cu,
                           max_length_q=maximum, max_length_k=maximum, seq_idx=seq_idx)
            actual = model(**aliases).logits
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            index_only = dict(inputs)
            index_only.pop('cu_seqlens')
            index_only.pop('max_seqlen')
            index_only['seq_idx'] = seq_idx
            actual = model(**index_only).logits
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        self.assertTrue(varlen.supports(model))
        self.assertGreater(model._kai_varlen_modules, 0)

    def test_s0_uses_current_class_after_varlen_attach_and_matches_isolated_samples(self):
        torch = self.torch
        from kai_model import varlen

        model = self.load(s0=True)
        examples = self.examples()
        batch = VariableLengthBatch.from_examples(self.samples(examples))
        packed = train.loss_sum(model, batch, self.pad, self.device)
        packed.backward()
        starts = [parameter for name, parameter in model.named_parameters() if name.endswith('.kai_s0')]
        self.assertTrue(starts)
        for parameter in starts:
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.abs().sum().item(), 0.)
        packed_grads = {name: parameter.grad.detach().clone()
                        for name, parameter in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        isolated = sum(train.loss_sum(model, [example], self.pad, self.device) for example in examples)
        isolated.backward()
        torch.testing.assert_close(packed.detach(), isolated.detach(), atol=2e-5, rtol=2e-5)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(packed_grads[name], parameter.grad, atol=2e-5, rtol=2e-5, msg=name)
        self.assertTrue(varlen.supports(model))

    def test_packed_ple_lookup_resets_at_each_sample_boundary(self):
        model = self.load(ple=True)
        self.assert_packed_matches_isolated(model)

    def test_packed_dual_loop_preserves_isolated_visits_and_gradients(self):
        model = self.load(architecture='dualloop')
        with self.torch.no_grad():
            for gate in model.model.loop_gates:
                gate.bias.fill_(.2)
                gate.gain.fill_(.15)
        self.assert_packed_matches_isolated(model)

    def test_packed_standard_ce_compacts_only_supervised_positions(self):
        from kai_model import projection

        model = self.load()
        projection.attach(model, dict(backend='standard'))
        self.assert_packed_matches_isolated(model)

    def test_packed_full_logit_validation_matches_selective_loss(self):
        from kai_model import projection

        model = self.load()
        projection.attach(model, dict(backend='standard'))
        model.eval()
        batch = VariableLengthBatch.from_examples(self.samples())
        with self.torch.no_grad():
            selective = train.loss_sum(model, batch, self.pad, self.device, selective_logits=True)
            full = train.loss_sum(model, batch, self.pad, self.device, selective_logits=False)
        self.torch.testing.assert_close(full, selective, atol=2e-5, rtol=2e-5)

    def test_padded_full_logit_validation_matches_selective_loss(self):
        from kai_model import projection

        model = self.load()
        projection.attach(model, dict(backend='standard'))
        model.eval()
        examples = self.examples()
        with self.torch.no_grad():
            selective = train.loss_sum(model, examples, self.pad, self.device, selective_logits=True)
            full = train.loss_sum(model, examples, self.pad, self.device, selective_logits=False)
        self.torch.testing.assert_close(full, selective, atol=2e-5, rtol=2e-5)

    def test_packed_moe_ce_backends_match_isolated_samples(self):
        from transformers import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

        snapshot = self.root / 'tiny-moe'
        config = Qwen3_5MoeConfig(
            text_config=dict(vocab_size=320, hidden_size=32, moe_intermediate_size=16,
                             shared_expert_intermediate_size=16, num_experts=2, num_experts_per_tok=1,
                             num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
                             head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                             linear_num_key_heads=2, linear_num_value_heads=2,
                             layer_types=['linear_attention', 'full_attention'] * 2,
                             rope_parameters=dict(rope_type='default', rope_theta=10000000,
                                                  mrope_section=[1, 1, 0], partial_rotary_factor=.25)),
            vision_config=dict(hidden_size=32, intermediate_size=64, depth=1, num_heads=2,
                               out_hidden_size=32, num_position_embeddings=16))
        Qwen3_5MoeForConditionalGeneration(config).save_pretrained(snapshot)
        from training import qwen

        model = qwen.load_model(str(snapshot), dtype=self.torch.float32)
        model.train()
        for module in model.modules():
            if hasattr(module, 'attention_dropout'):
                module.attention_dropout = 0.0
        self.assert_packed_matches_isolated(model)
        from kai_model import projection

        for backend in ('standard', 'chunked'):
            with self.subTest(backend=backend):
                model.zero_grad(set_to_none=True)
                projection.attach(model, dict(backend=backend, chunk_size=4))
                self.assert_packed_matches_isolated(model)

    def test_packed_mtp_loss_and_gradients_match_isolated_samples(self):
        torch = self.torch
        model = self.load(mtp_depth=2)
        examples = self.examples()
        batch = VariableLengthBatch.from_examples(self.samples(examples))
        packed = train.loss_sum(model, batch, self.pad, self.device, mtp_depth=2)
        packed.backward()
        packed_grads = {name: parameter.grad.detach().clone()
                        for name, parameter in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        isolated = sum(train.loss_sum(model, [example], self.pad, self.device, mtp_depth=2)
                       for example in examples)
        isolated.backward()
        torch.testing.assert_close(packed.detach(), isolated.detach(), atol=3e-5, rtol=3e-5)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(packed_grads[name], parameter.grad, atol=3e-5, rtol=3e-5, msg=name)

    def test_packed_mtp_all_short_samples_keep_zero_gradient_parameters_connected(self):
        torch = self.torch
        model = self.load(mtp_depth=2)
        examples = [train.Example([1], [2]), train.Example([3], [4])]
        batch = VariableLengthBatch.from_examples(self.samples(examples))
        loss = train.loss_sum(model, batch, self.pad, self.device, mtp_depth=2)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for name, parameter in model.mtp.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertEqual(parameter.grad.abs().sum().item(), 0., name)


if __name__ == '__main__':
    unittest.main()
