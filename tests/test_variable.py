"""Variable-length format, deterministic BFD packing, and collation tests."""
from dataclasses import replace
from importlib.util import find_spec
import unittest

from training import train
from training.variable import (
    IGNORE_INDEX,
    VariableLengthBatch,
    VariableLengthExample,
    batch_order,
    batch_sampler,
    pack,
    packed_collate,
    padded_collate,
)


def cpt_sample(sample_id, tokens, *, document_id=None, sample_index=0, document_index=0):
    """Make an all-supervised CPT-style sample with ``tokens`` decoder inputs."""
    return VariableLengthExample.from_example(
        train.Example([9000 + sample_index], list(tokens)),
        sample_id=sample_id,
        document_id=sample_id if document_id is None else document_id,
        sample_index=sample_index,
        document_index=document_index,
    )


def sample_signature(batch):
    return batch.sample_ids, batch.cu_seqlens, batch.input_ids, batch.labels


class VariableLengthExampleTests(unittest.TestCase):
    def test_sft_conversion_aligns_labels_with_decoder_positions(self):
        example = train.Example([10, 11, 12], [20, 21])
        sample = VariableLengthExample.from_example(
            example,
            sample_id='sft-1',
            document_id='conversation-1',
            sample_index=4,
            document_index=7,
        )
        self.assertEqual(sample.input_ids, (10, 11, 12, 20, 21))
        self.assertEqual(sample.labels, (IGNORE_INDEX, IGNORE_INDEX, 20, 21))
        self.assertEqual(sample.position_ids, (0, 1, 2, 3))
        self.assertEqual(sample.loss_mask, (False, False, True, True))
        self.assertEqual(sample.source_length, 5)
        self.assertEqual(sample.num_tokens, 4)
        self.assertEqual((sample.sample_id, sample.document_id), ('sft-1', 'conversation-1'))
        self.assertEqual((sample.sample_index, sample.document_index), (4, 7))
        self.assertIs(sample.validate(), sample)

    def test_cpt_conversion_supervises_every_document_token(self):
        sample = VariableLengthExample.from_example(
            train.Example([99], [1, 2, 3]), sample_id='cpt-1')
        self.assertEqual(sample.input_ids, (99, 1, 2, 3))
        self.assertEqual(sample.labels, (1, 2, 3))
        self.assertEqual(sample.position_ids, (0, 1, 2))
        self.assertEqual(sample.loss_mask, (True, True, True))
        self.assertEqual(sample.num_tokens, 3)
        sample.validate()

    def test_validation_rejects_misaligned_or_inconsistent_fields(self):
        sample = cpt_sample('ok', [1, 2, 3])
        bad = [
            replace(sample, labels=(1, 2)),
            replace(sample, position_ids=(0, 1)),
            replace(sample, position_ids=(5, 6, 7)),
            replace(sample, loss_mask=(True, True)),
            replace(sample, loss_mask=(True, 1, True)),
            replace(sample, labels=(IGNORE_INDEX, 2, 3)),
            replace(sample, labels=(1, 99, 3)),
            replace(sample, labels=(1, 2, IGNORE_INDEX), loss_mask=(True, True, False)),
            replace(sample, input_ids=(99, -1, 2, 3)),
            replace(sample, source_length=3),
            replace(sample, sample_index=-1),
        ]
        for item in bad:
            with self.subTest(item=item), self.assertRaises(ValueError):
                item.validate()

    def test_from_example_rejects_empty_prompt_or_target(self):
        for example in (train.Example([], [1]), train.Example([1], [])):
            with self.subTest(example=example), self.assertRaises(ValueError):
                VariableLengthExample.from_example(example)


class PackingTests(unittest.TestCase):
    def test_bfd_respects_budget_without_loss_or_duplication(self):
        costs = [8, 7, 6, 5, 4, 3, 2, 2]
        samples = [cpt_sample(f's{i}', range(100, 100 + cost), sample_index=i)
                   for i, cost in enumerate(costs)]
        batches = pack(samples, token_budget=10)
        self.assertTrue(batches)
        flattened = [sample for batch in batches for sample in batch.samples]
        self.assertCountEqual(flattened, samples)
        self.assertEqual(len({sample.sample_id for sample in flattened}), len(samples))
        self.assertEqual(sum(batch.num_tokens for batch in batches), sum(costs))
        for batch in batches:
            batch.validate()
            self.assertLessEqual(batch.num_tokens, 10)
            self.assertEqual(batch.num_tokens, len(batch.input_ids))
            self.assertEqual(batch.num_tokens, len(batch.labels))
            self.assertEqual(batch.padding_ratio, 0.0)

    def test_best_fit_uses_the_tightest_bin(self):
        samples = [
            cpt_sample('six', range(6)),
            cpt_sample('five', range(5)),
            cpt_sample('four', range(4)),
        ]
        batches = pack(samples, token_budget=10)
        self.assertEqual(len(batches), 2)
        self.assertIn(('six', 'four'), [batch.sample_ids for batch in batches])
        self.assertIn(('five',), [batch.sample_ids for batch in batches])

    def test_over_budget_sample_is_a_complete_singleton_bin(self):
        long_sample = cpt_sample('long', range(11))
        samples = [cpt_sample('four', range(4)), long_sample, cpt_sample('three', range(3))]
        batches = pack(samples, token_budget=10)
        long_batches = [batch for batch in batches if long_sample.sample_id in batch.sample_ids]
        self.assertEqual(len(long_batches), 1)
        batch = long_batches[0]
        self.assertEqual(batch.sample_ids, ('long',))
        self.assertEqual(batch.num_tokens, 11)
        self.assertEqual(batch.input_ids, long_sample.input_ids[:-1])
        self.assertEqual(batch.labels, long_sample.labels)
        self.assertTrue(all(batch.num_tokens <= 10 or batch.num_samples == 1 for batch in batches))

    def test_equal_length_ties_use_stable_sample_identity(self):
        samples = [cpt_sample(name, range(4), sample_index=index)
                   for index, name in enumerate(('b', 'a', 'c'))]
        forward = pack(samples, token_budget=20)
        backward = pack(reversed(samples), token_budget=20)
        self.assertEqual(forward, backward)
        self.assertEqual(forward[0].sample_ids, ('a', 'b', 'c'))

        same_id = [
            cpt_sample('same', range(4), sample_index=2),
            cpt_sample('same', range(4), sample_index=1),
        ]
        self.assertEqual(pack(same_id, token_budget=20)[0].sample_ids, ('same', 'same'))
        self.assertEqual(tuple(sample.sample_index for sample in pack(same_id, 20)[0].samples), (1, 2))

    def test_packing_and_bin_shuffle_are_reproducible(self):
        samples = [cpt_sample(f's{i}', range(cost), sample_index=i)
                   for i, cost in enumerate((9, 8, 7, 6, 5, 4))]
        base = pack(samples, 10)
        self.assertEqual(pack(samples, 10), base)
        self.assertEqual(pack(reversed(samples), 10), base)
        self.assertEqual(pack(samples, 10, seed=7, shuffle=True), base)

        equal = [cpt_sample(name, range(3)) for name in ('a', 'b', 'c', 'd', 'e')]
        shuffled_once = pack(equal, 20, seed=1, shuffle=True)
        self.assertEqual(shuffled_once, pack(equal, 20, seed=1, shuffle=True))
        self.assertNotEqual(shuffled_once[0].sample_ids,
                            pack(equal, 20, seed=2, shuffle=True)[0].sample_ids)

        shuffled_a = pack(samples, 10, seed=7, shuffle_bins=True)
        shuffled_b = pack(samples, 10, seed=7, shuffle_bins=True)
        self.assertEqual(shuffled_a, shuffled_b)
        self.assertNotEqual(tuple(map(sample_signature, shuffled_a)),
                            tuple(map(sample_signature, base)))
        self.assertCountEqual(tuple(map(sample_signature, shuffled_a)),
                              tuple(map(sample_signature, base)))

    def test_empty_input_and_invalid_budgets(self):
        self.assertEqual(pack([], 10), ())
        for budget in (0, -1, True, 1.5):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                pack([], budget)

    def test_legacy_examples_are_coerced_with_stable_ids(self):
        batches = pack([train.Example([1], [2, 3])], token_budget=2)
        self.assertEqual(batches[0].sample_ids, ('sample-0',))
        self.assertEqual(batches[0].input_ids, (1, 2))


class VariableLengthBatchTests(unittest.TestCase):
    def test_sample_and_document_boundaries_are_exact(self):
        samples = [
            cpt_sample('a1', range(2), document_id='a', sample_index=0),
            cpt_sample('a2', range(3), document_id='a', sample_index=1),
            cpt_sample('b1', range(4), document_id='b', sample_index=2),
            cpt_sample('a3', range(1), document_id='a', sample_index=3),
        ]
        batch = VariableLengthBatch.from_examples(samples)
        self.assertIs(batch.validate(), batch)
        self.assertEqual(batch.num_samples, 4)
        self.assertEqual(batch.num_tokens, 10)
        self.assertEqual(batch.supervised_tokens, 10)
        self.assertEqual(batch.cu_seqlens, (0, 2, 5, 9, 10))
        self.assertEqual(batch.sample_slices, (
            slice(0, 2), slice(2, 5), slice(5, 9), slice(9, 10)))
        self.assertEqual(batch.document_slices, (
            slice(0, 5), slice(5, 9), slice(9, 10)))
        self.assertEqual(tuple(document_id for document_id, _ in batch.document_runs), ('a', 'b', 'a'))
        for sample, item in zip(samples, batch.sample_slices, strict=True):
            self.assertEqual(batch.input_ids[item], sample.input_ids[:-1])
            self.assertEqual(batch.labels[item], sample.labels)
            self.assertEqual(batch.position_ids[item], sample.position_ids)
            self.assertEqual(batch.loss_mask[item], sample.loss_mask)

    def test_batch_validation_detects_corrupted_boundaries(self):
        batch = VariableLengthBatch.from_examples([
            cpt_sample('a', range(2)), cpt_sample('b', range(3))])
        bad = [
            replace(batch, cu_seqlens=(0, 2, 4)),
            replace(batch, input_ids=(1,) + batch.input_ids[1:]),
            replace(batch, sample_ids=('a', 'wrong')),
            replace(batch, document_slices=(slice(0, 5),)),
            replace(batch, max_seqlen=99),
        ]
        for item in bad:
            with self.subTest(item=item), self.assertRaises(ValueError):
                item.validate()


class BatchSamplerTests(unittest.TestCase):
    def test_batch_order_is_epoch_and_seed_reproducible(self):
        order = batch_order(12, epoch=3, seed=11)
        self.assertEqual(order, batch_order(12, epoch=3, seed=11))
        self.assertEqual(tuple(sorted(order)), tuple(range(12)))
        self.assertNotEqual(order, batch_order(12, epoch=4, seed=11))
        self.assertNotEqual(order, batch_order(12, epoch=3, seed=12))

    def test_batch_sampler_reorders_without_mutating_batches(self):
        batches = pack([cpt_sample(f's{i}', range(i + 1), sample_index=i) for i in range(6)], 4)
        original = tuple(batches)
        first = batch_sampler(batches, epoch=2, seed=5)
        second = batch_sampler(batches, epoch=2, seed=5)
        self.assertEqual(first, second)
        self.assertEqual(tuple(batches), original)
        order = batch_order(batches, epoch=2, seed=5)
        self.assertEqual(first, tuple(batches[index] for index in order))
        self.assertEqual(batch_sampler(len(batches), epoch=2, seed=5), order)


@unittest.skipUnless(find_spec('torch'), 'needs torch for tensor collation')
class CollateTests(unittest.TestCase):
    def test_padded_collate_matches_legacy_train_collate(self):
        import torch

        examples = [
            train.Example([10, 11], [20, 21]),
            train.Example([30], [40]),
        ]
        samples = [VariableLengthExample.from_example(example) for example in examples]
        device = torch.device('cpu')
        legacy_inputs, legacy_labels = train.collate(examples, 99, device)
        inputs, labels = padded_collate(samples, 99, device)
        for key in ('input_ids', 'attention_mask', 'logits_to_keep'):
            self.assertTrue(torch.equal(inputs[key], legacy_inputs[key]), key)
        self.assertTrue(torch.equal(labels, legacy_labels))
        self.assertEqual(inputs['input_ids'].shape, legacy_inputs['input_ids'].shape)
        self.assertEqual(labels.shape, legacy_labels.shape)
        self.assertEqual(inputs['position_ids'].shape, inputs['input_ids'].shape)
        self.assertNotIn('cu_seqlens', inputs)
        self.assertNotIn('max_seqlen', inputs)
        self.assertEqual(inputs['position_ids'].tolist(), [[0, 1, 2], [0, 0, 0]])

    def test_packed_collate_is_padding_free_with_global_logit_positions(self):
        import torch

        sft = VariableLengthExample.from_example(
            train.Example([10, 11], [20, 21]),
            sample_id='sft', document_id='doc-a', sample_index=0, document_index=0)
        # The second sample restarts RoPE positions at zero, deliberately
        # differing from its global packed offsets.
        cpt = cpt_sample('cpt', [30, 31, 32, 33], document_id='doc-b', sample_index=1)
        batch = VariableLengthBatch.from_examples([cpt, sft])
        inputs, labels = packed_collate(batch, pad=9999, device=torch.device('cpu'))

        total = batch.num_tokens
        self.assertEqual(inputs['input_ids'].shape, (1, total))
        self.assertEqual(labels.shape, (total,))
        self.assertEqual(inputs['logits_to_keep'].shape, (total,))
        self.assertEqual(inputs['position_ids'].shape, (1, total))
        self.assertEqual(inputs['cu_seqlens'].shape, (3,))
        self.assertEqual(inputs['loss_mask'].shape, (total,))
        self.assertEqual(inputs['loss_mask'].dtype, torch.bool)
        self.assertEqual(inputs['input_ids'].tolist(), [list(batch.input_ids)])
        self.assertEqual(labels.tolist(), list(batch.labels))
        self.assertEqual(inputs['position_ids'].tolist(), [list(batch.position_ids)])
        self.assertEqual(inputs['cu_seqlens'].tolist(), list(batch.cu_seqlens))
        self.assertEqual(inputs['max_seqlen'], batch.max_seqlen)
        self.assertEqual(inputs['kai_seq_ranges'],
                         tuple((item.start, item.stop) for item in batch.sample_slices))
        self.assertEqual(inputs['sample_ids'], ('cpt', 'sft'))
        self.assertEqual(inputs['document_ids'], ('doc-b', 'doc-a'))
        self.assertNotIn(9999, inputs['input_ids'].tolist()[0])
        self.assertEqual(inputs['logits_to_keep'].tolist(), list(range(total)))
        for item in batch.sample_slices:
            self.assertEqual(inputs['logits_to_keep'][item].tolist(),
                             list(range(item.start, item.stop)))

    def test_collates_reject_empty_inputs(self):
        import torch

        with self.assertRaises(ValueError):
            padded_collate([], 0, torch.device('cpu'))
        with self.assertRaises(ValueError):
            VariableLengthBatch.from_examples([])


if __name__ == '__main__':
    unittest.main()
