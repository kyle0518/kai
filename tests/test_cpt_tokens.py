"""Golden-window parity, source checksums, and portable CPT CLI integration."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import cpt, cpt_tokens, data_cache, prepare_stage, qwen, validation_sampling


@unittest.skipUnless(find_spec('tokenizers') and find_spec('transformers'), 'needs the pinned tokenizer packages')
class DocumentTokenTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.model = self.root / 'tokenizer'
        self.data = self.root / 'split'
        self.src = self.root / 'documents.jsonl'
        prose = '清晨的市場飄著豆漿香，大家都在準備當季蔬果。'
        self.src.write_text(''.join(json.dumps(dict(doc_id=f'book-{i}', text=f'篇名{i}：'+prose*i),
                                               ensure_ascii=False)+'\n' for i in range(1, 9)), encoding='utf-8')
        self.save_tokenizer(self.model)

    @staticmethod
    def save_tokenizer(folder, alternate=False):
        from tokenizers.pre_tokenizers import ByteLevel
        from transformers import Qwen3_5Tokenizer

        pieces = sorted(ByteLevel.alphabet(), reverse=alternate)
        pieces = ['<|endoftext|>', '<|im_start|>', '<|im_end|>'] + pieces
        tokenizer = Qwen3_5Tokenizer(vocab={p: i for i, p in enumerate(pieces)}, merges=[],
                                     eos_token='<|im_end|>', pad_token='<|endoftext|>',
                                     extra_special_tokens=['<|im_start|>'])
        tokenizer.chat_template = '{{ messages }}'
        tokenizer.save_pretrained(folder)

    def create(self):
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as progress:
            prepare_stage.main(['cpt', '--input', str(self.src), '--output', str(self.data),
                                '--tokenizer', str(self.model), '--validation-fraction', '0.5'])
        self.assertIn('CPT | Tokenizing train', progress.getvalue())
        self.assertIn('CPT | Tokenizing validation', progress.getvalue())
        return json.loads(out.getvalue())

    def test_full_document_ids_reuse_and_exact_window_parity(self):
        summary = self.create()
        paths = cpt_tokens.locations(self.data)
        hashes = {name: path.read_bytes() for name, path in paths.items()}
        tok = qwen.load_tokenizer(str(self.model))
        for split in cpt_tokens.SPLITS:
            docs = [json.loads(r)['text'] for r in (self.data / f'{split}.jsonl').read_text().splitlines()]
            raw = sum(len(tok.encode(t, add_special_tokens=False)) for t in docs)
            stats = summary['tokenization']['splits'][split]
            self.assertEqual(stats, dict(documents=len(docs), tokens=raw))
        for limit, cap in ((2, 29), (17, 2), (100, 5), (256, 2000)):
            with self.subTest(limit=limit, cap=cap), ExitStack() as stack:
                args = SimpleNamespace(max_length=limit)
                with patch.object(data_cache, 'ids', side_effect=AssertionError('retokenized documents')):
                    _, train, valid = cpt_tokens.load(args, stack, self.data, tok, cap=cap)
                for name, got in [('train', train), ('validation', valid)]:
                    expected = cpt.Corpus(self.data / f'{name}.jsonl', tok, limit,
                                          cap=cap if name == 'validation' else None)
                    stack.callback(expected.close)
                    self.assertEqual(len(got), len(expected))
                    self.assertEqual((got.supervised, got.longest), (expected.supervised, expected.longest))
                    self.assertEqual(got[:], expected[:])
        self.assertEqual(hashes, {name: path.read_bytes() for name, path in paths.items()})

    def test_attach_and_replay_flat_tokens_without_touching_manifest(self):
        prepare_stage.prepare('cpt', self.data, [self.src])
        manifest = (self.data / 'manifest.json').read_bytes()
        data_first = {f'{s}.jsonl': (self.data / f'{s}.jsonl').read_bytes() for s in cpt_tokens.SPLITS}
        with redirect_stdout(StringIO()):
            prepare_stage.main(['cpt', '--tokenize-existing', '--output', str(self.data),
                                '--tokenizer', str(self.model)])
        self.assertEqual(manifest, (self.data / 'manifest.json').read_bytes())
        self.assertTrue(all((self.data / name).read_bytes() == content for name, content in data_first.items()))
        with patch.object(data_cache, 'ids', side_effect=AssertionError('retokenized existing prepared artifact')):
            cpt_tokens.build(self.data, str(self.model))
        staged = self.root / 'flat'
        staged.mkdir()
        for name in ('manifest.json', *data_first):
            copyfile(self.data / name, staged / name)
        for path, name in cpt_tokens.portable_files(self.data):
            copyfile(path, staged / name)
        self.assertEqual(len(list(staged.glob(cpt_tokens.PREFIX + '*'))), 5)
        with ExitStack() as stack, patch.object(data_cache, 'ids', side_effect=AssertionError('retokenized staged')):
            args = SimpleNamespace(max_length=32)
            tok = qwen.load_tokenizer(str(self.model))
            _, train, valid = cpt_tokens.load(args, stack, staged, tok, cap=4)
            expected = cpt.Corpus(staged / 'validation.jsonl', tok, 32)
            stack.callback(expected.close)
            self.assertGreater(train.supervised, 0)
            self.assertEqual(len(valid), len(expected))
            self.assertEqual(valid[:], expected[:])

    def test_balancing_uses_encoded_lengths_before_selecting_whole_books(self):
        tok = qwen.load_tokenizer(str(self.model))
        lengths = sorted(len(tok.encode(row['text'], add_special_tokens=False))
                         for row in map(json.loads, self.src.read_text().splitlines()))
        smallest_two = sum(lengths[:2])
        with self.assertRaisesRegex(ValueError, 'Cannot fit'):
            prepare_stage.prepare('cpt', self.data, [self.src], tokenizer=str(self.model),
                                  validation_families=2, budget=smallest_two - 1)
        self.assertFalse(self.data.exists())
        meta = prepare_stage.prepare('cpt', self.data, [self.src], tokenizer=str(self.model),
                                     validation_families=2, budget=smallest_two)
        self.assertEqual(meta['validation_tokens'], smallest_two)
        self.assertEqual(meta['train_tokens'], sum(lengths[2:]))
        self.assertEqual(sorted(meta['validation_family_tokens'].values()), lengths[:2])

    def test_overwriting_cpt_rebuilds_or_removes_the_previous_token_artifact(self):
        self.create()
        before = cpt_tokens.inspect(self.data)[1]['split_manifest_sha256']
        prepare_stage.prepare('cpt', self.data, [self.src], tokenizer=str(self.model),
                              seed=123, overwrite=True)
        after = cpt_tokens.inspect(self.data)[1]['split_manifest_sha256']
        self.assertNotEqual(before, after)
        prepare_stage.prepare('cpt', self.data, [self.src], overwrite=True)
        self.assertIsNone(cpt_tokens.inspect(self.data))
        self.assertEqual({p.name for p in self.data.iterdir()}, {'manifest.json', 'train.jsonl', 'validation.jsonl'})

    def test_wrong_tokenizer_or_same_size_corruption_errors(self):
        self.create()
        alternate = self.root / 'alternate'
        self.save_tokenizer(alternate, alternate=True)
        with ExitStack() as stack, self.assertRaisesRegex(ValueError, 'different tokenizer'):
            cpt_tokens.load(SimpleNamespace(max_length=64), stack, self.data, qwen.load_tokenizer(str(alternate)))
        broken = cpt_tokens.locations(self.data)['train.u32']
        payload = bytearray(broken.read_bytes())
        payload[0] ^= 1
        broken.write_bytes(payload)
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            cpt_tokens.inspect(self.data)

    @unittest.skipUnless(find_spec('torch'), 'uses the torch distributed interface')
    def test_non_leading_ranks_map_without_revalidating_or_tokenizing(self):
        from torch import distributed

        self.create()
        tok = qwen.load_tokenizer(str(self.model))
        args = SimpleNamespace(max_length=63)
        delivered = []

        def first(payload, src):
            self.assertEqual(src, 0)
            delivered.extend(payload)

        def other(payload, src):
            self.assertEqual(src, 0)
            payload[:] = delivered

        with ExitStack() as stack, patch.object(distributed, 'broadcast_object_list', first):
            _, train, val = cpt_tokens.load(args, stack, self.data, tok, group=SimpleNamespace(rank=0), cap=3)
            expected = train[:], val[:]
        with (ExitStack() as stack, patch.object(distributed, 'broadcast_object_list', other),
              patch.object(cpt_tokens, 'inspect', side_effect=AssertionError('peer audited the whole dataset')),
              patch.object(data_cache, 'ids', side_effect=AssertionError('peer encoded the whole dataset'))):
            _, train, val = cpt_tokens.load(args, stack, self.data, tok, group=SimpleNamespace(rank=1), cap=3)
            self.assertEqual((train[:], val[:]), expected)

    def test_public_train_dry_run_matches_reference_without_one_window_cache_per_length(self):
        self.create()
        cli = Path(__file__).resolve().parents[1] / 'kai'
        cache = self.root / 'unexpected-cache'
        for limit in (16, 113):
            result = subprocess.run([sys.executable, str(cli), 'train', 'cpt', '--dry-run', '--no-hf-upload', '--data',
                                     str(self.data), '--model', str(self.model), '--max-length', str(limit),
                                     '--validation-windows', '3', '--data-cache-dir', str(cache)],
                                    env={**os.environ, 'HF_HUB_OFFLINE': '1'}, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            stats = json.loads(result.stdout)
            tok = qwen.load_tokenizer(str(self.model))
            for split in cpt_tokens.SPLITS:
                corpus = cpt.Corpus(self.data / f'{split}.jsonl', tok, limit)
                try:
                    rows = (validation_sampling.select_validation(
                        corpus, cap=3, seed=42, kind='cpt') if split == 'validation' else corpus)
                    self.assertEqual((len(rows), rows.supervised, rows.longest),
                                     tuple(stats[split][k] for k in ('used_windows', 'supervised_tokens', 'max_tokens')))
                finally:
                    corpus.close()
        self.assertFalse(cache.exists())


if __name__ == '__main__':
    unittest.main()
