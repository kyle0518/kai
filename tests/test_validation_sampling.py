"""Reproducible validation sampling and complete-reader/cache regression tests."""
from array import array
from contextlib import ExitStack, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import cpt, cpt_tokens, data_cache, prepare_sft, prepare_stage, train
from training.validation_sampling import select_validation


def examples(lengths):
    return [SimpleNamespace(prompt=[99] * (length + 2), target=[1] * length,
                            length=length + 3) for length in lengths]


class FixtureTokenizer:
    model_max_length = 4096
    eos_token = '<|im_end|>'
    eos_token_id = 1
    pad_token_id = 0
    chat_template = 'raw-role-colon'
    special_tokens_map = {'eos_token': eos_token, 'pad_token': '<|endoftext|>'}
    backend_tokenizer = SimpleNamespace(to_str=lambda: '{"model":{"type":"fixture"}}')

    def __init__(self):
        self.calls = 0

    def convert_tokens_to_ids(self, _):
        return 0

    def convert_ids_to_tokens(self, _):
        return '<|endoftext|>'

    def encode(self, text, **_):
        return [byte + 2 for byte in text.encode()]

    def __call__(self, batch, **_):
        self.calls += 1
        return {'input_ids': [self.encode(text) for text in batch]}

    def apply_chat_template(self, turns, *, add_generation_prompt=False, **_):
        prefix = ''.join(turn['role'] + ':' + turn['content'] + self.eos_token for turn in turns)
        return prefix + ('assistant:' if add_generation_prompt else '')


class ValidationSelectionTests(unittest.TestCase):
    def test_deterministic_sha256_order_digest_and_sequence_protocol(self):
        rows = examples(range(1, 41))
        with patch('builtins.hash', side_effect=AssertionError('Python hash must not select rows')):
            first = select_validation(rows, cap=8, seed=123, kind='cpt')
            second = select_validation(rows, cap=8, seed=123, kind='cpt')
        self.assertEqual(first.indices, (5, 6, 10, 16, 23, 24, 30, 33))
        self.assertEqual(first.indices, second.indices)
        self.assertEqual(first.spec, second.spec)
        self.assertEqual(first.digest, sha256(b'[5,6,10,16,23,24,30,33]').hexdigest())
        self.assertEqual(list(first), [rows[index] for index in first.indices])
        self.assertEqual(first[::-1], list(first)[::-1])
        self.assertEqual(first[-1], rows[first.indices[-1]])
        with self.assertRaises(IndexError):
            _ = first[len(first)]
        with self.assertRaises(TypeError):
            _ = first['0']

    def test_hash_randomization_cannot_change_selection(self):
        program = """
import json
from types import SimpleNamespace
from training.validation_sampling import select_validation
rows = [SimpleNamespace(target=[0] * n, prompt=[0] * (n + 2), length=n + 3) for n in range(1, 41)]
view = select_validation(rows, cap=8, seed=123, kind='cpt')
print(json.dumps({'indices': view.indices, 'spec': view.spec}, sort_keys=True))
"""
        outputs = []
        for hash_seed in ('1', '987654'):
            result = subprocess.run([sys.executable, '-c', program], cwd=Path(__file__).parents[1],
                                    env={**os.environ, 'PYTHONHASHSEED': hash_seed},
                                    text=True, capture_output=True, check=True)
            outputs.append(result.stdout)
        self.assertEqual(outputs[0], outputs[1])

    def test_quartiles_are_proportional_and_include_later_documents(self):
        rows = examples(range(1, 41))
        view = select_validation(rows, cap=8, seed=123, kind='cpt')
        self.assertEqual(view.spec['strata_counts'], [10, 10, 10, 10])
        self.assertEqual(view.spec['strata_allocations'], [2, 2, 2, 2])
        selected_lengths = [len(rows[index].target) for index in view.indices]
        for stratum, (low, high) in enumerate(((1, 10), (11, 20), (21, 30), (31, 40))):
            represented = [length for length in selected_lengths if low <= length <= high]
            self.assertEqual(len(represented), view.spec['strata_allocations'][stratum])
        self.assertGreaterEqual(max(view.indices), 30)
        self.assertEqual(view.indices, tuple(sorted(view.indices)))
        self.assertEqual(view.supervised, sum(selected_lengths))
        self.assertEqual(view.longest, max(rows[index].length for index in view.indices))

    def test_largest_remainder_never_overallocates_a_stratum(self):
        rows = examples(range(1, 11))
        view = select_validation(rows, cap=6, seed=123, kind='cpt')
        counts = view.spec['strata_counts']
        allocation = view.spec['strata_allocations']
        floors = [6 * count // len(rows) for count in counts]
        self.assertEqual(counts, [3, 3, 2, 2])
        self.assertEqual(sum(allocation), 6)
        self.assertTrue(all(actual in (floor, floor + 1) for actual, floor in zip(allocation, floors)))
        self.assertEqual(sum(actual > floor for actual, floor in zip(allocation, floors)), 6 - sum(floors))
        for stratum, count in enumerate(counts):
            self.assertLessEqual(allocation[stratum], count)

    def test_cap_at_or_above_size_preserves_all_original_order(self):
        rows = examples([1, 9, 2, 7, 3])
        for cap in (len(rows), len(rows) + 10):
            with self.subTest(cap=cap):
                view = select_validation(rows, cap=cap, seed=4, kind='sft')
                self.assertEqual(view.indices, tuple(range(len(rows))))
                self.assertEqual(list(view), rows)
                self.assertEqual(view.spec['strata_allocations'], view.spec['strata_counts'])
                self.assertEqual(view.supervised, 22)
                self.assertEqual(view.longest, 12)
        empty = select_validation(rows, cap=0, seed=4, kind='sft')
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.indices, ())
        self.assertEqual(empty.digest, sha256(b'[]').hexdigest())
        self.assertEqual((empty.supervised, empty.longest), (0, 0))
        self.assertEqual(list(empty), [])

    def test_prefix_method_preserves_legacy_first_n_resume(self):
        rows = examples(range(1, 13))
        first = select_validation(rows, cap=5, seed=3, kind='cpt', method='prefix')
        second = select_validation(rows, cap=5, seed=999, kind='cpt', method='prefix')
        self.assertEqual(first.indices, tuple(range(5)))
        self.assertEqual(list(first), rows[:5])
        self.assertEqual(first.spec['method'], 'prefix')
        self.assertEqual(first.spec['algorithm'], 'prefix')
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.spec['strata_allocations'], [3, 2, 0, 0])
        with self.assertRaises(ValueError):
            select_validation(rows, cap=2, seed=3, kind='cpt', method='unknown')

    def test_sft_list_rows_and_spec_is_a_defensive_copy(self):
        rows = examples([2, 8, 3, 12, 5, 9])
        view = select_validation(rows, cap=4, seed=23, kind='sft')
        self.assertEqual(view.spec['kind'], 'sft')
        self.assertEqual(view.spec['selected_count'], 4)
        self.assertEqual(view.supervised, sum(len(rows[index].target) for index in view.indices))
        self.assertEqual(view.longest, max(rows[index].length for index in view.indices))
        spec = view.spec
        spec['strata_counts'][0] = 999
        self.assertNotEqual(view.spec['strata_counts'][0], 999)
        with self.assertRaises(ValueError):
            select_validation(rows, cap=-1, seed=1, kind='sft')
        with self.assertRaises(TypeError):
            select_validation(rows, cap=1.5, seed=1, kind='sft')

    def test_offset_style_accessors_avoid_row_payload_reads(self):
        class IndexedRows:
            def __len__(self):
                return 12

            def supervised_lengths(self):
                return tuple(range(1, 13))

            def example_lengths(self):
                return tuple(range(2, 14))

            def __getitem__(self, index):
                raise AssertionError('selection decoded a row payload')

        view = select_validation(IndexedRows(), cap=5, seed=8, kind='cpt')
        self.assertEqual(len(view), 5)
        self.assertGreater(view.supervised, 0)
        self.assertGreater(view.longest, 0)


class CPTReaderParityTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.tok = FixtureTokenizer()
        self.lengths = [2, 17, 4, 9, 31, 6, 13, 8, 25, 3]
        self.train = self.root / 'train.jsonl'
        self.valid = self.root / 'validation.jsonl'
        for path in (self.train, self.valid):
            path.write_text(''.join(json.dumps({'text': 'x' * length}) + '\n'
                                    for length in self.lengths), encoding='utf-8')

    def portable(self, stack):
        tokens = array('I')
        offsets = [0]
        for length in self.lengths:
            tokens.extend(self.tok.encode('x' * length))
            offsets.append(len(tokens))
        raw = self.root / 'validation.u32'
        index = self.root / 'validation.idx.u64'
        with raw.open('wb') as output:
            cpt_tokens._u32(tokens).tofile(output)
        with index.open('wb') as output:
            for offset in offsets:
                output.write(struct.pack('<Q', offset))
        return cpt_tokens.Windows(stack, raw, index, 8, 0, cap=1)

    def test_portable_load_ignores_validation_cap(self):
        with ExitStack() as stack:
            self.portable(stack)
            raw = self.root / 'validation.u32'
            index = self.root / 'validation.idx.u64'
            portable_bytes = raw.read_bytes(), index.read_bytes()
            paths = {f'{split}.{suffix}': path
                     for split in cpt_tokens.SPLITS
                     for suffix, path in (('u32', raw), ('idx.u64', index))}
            args = SimpleNamespace(max_length=8, no_data_cache=False)
            with (patch.object(cpt_tokens, 'locations', return_value=paths),
                  patch.object(cpt_tokens, 'inspect', return_value=({}, {})),
                  patch.object(cpt_tokens, 'fingerprint', return_value='fixture'),
                  patch.object(data_cache, 'ids', side_effect=AssertionError('re-tokenized portable rows'))):
                _, _, valid = cpt_tokens.load(args, stack, self.root, self.tok, cap=1)
            reference = cpt.Corpus(self.valid, self.tok, 8, cap=1)
            stack.callback(reference.close)
            self.assertEqual(len(valid), len(reference))
            self.assertEqual(valid[:], reference[:])
            self.assertEqual((raw.read_bytes(), index.read_bytes()), portable_bytes)
            self.assertEqual(cpt_tokens.SCHEMA, 'kai-cpt-doc-tokens-v1')

    def test_complete_corpus_portable_and_sqlite_readers_select_identically(self):
        limit = 8
        with ExitStack() as stack:
            corpus = cpt.Corpus(self.valid, self.tok, limit, cap=1)
            stack.callback(corpus.close)
            portable = self.portable(stack)
            target = self.root / 'cache.sqlite3'
            data_cache._build(target, 'fixture', [self.train, self.valid], 'cpt', self.tok,
                              limit, cap=1, budget=None, manifest_hash='fixture')
            opened = data_cache._open(target, 'fixture', 'cpt')
            self.assertIsNotNone(opened)
            db, splits = opened
            stack.callback(db.close)
            cached = splits[1]
            readers = (corpus, portable, cached)
            expected_windows = sum((length + 1 + limit - 2) // (limit - 1)
                                   for length in self.lengths)
            for reader in readers:
                self.assertEqual(len(reader), expected_windows)
                self.assertEqual(reader.supervised, sum(self.lengths) + len(self.lengths))
                self.assertEqual(reader.example_lengths(),
                                 tuple(row.length for row in reader))
                self.assertEqual(reader.supervised_lengths(),
                                 tuple(len(row.target) for row in reader))
            self.assertEqual(corpus[:], portable[:])
            self.assertEqual(corpus[:], cached[:])
            self.assertEqual((corpus.supervised, corpus.longest),
                             (portable.supervised, portable.longest))
            self.assertEqual((corpus.supervised, corpus.longest),
                             (cached.supervised, cached.longest))
            with (patch.object(cpt.Corpus, '__getitem__', side_effect=AssertionError('decoded corpus')),
                  patch.object(cpt_tokens.Windows, '__getitem__', side_effect=AssertionError('decoded mmap')),
                  patch.object(data_cache.CachedSplit, '__getitem__', side_effect=AssertionError('decoded cache'))):
                views = [select_validation(reader, cap=7, seed=19, kind='cpt') for reader in readers]
            self.assertEqual(views[0].indices, views[1].indices)
            self.assertEqual(views[0].indices, views[2].indices)
            self.assertEqual(views[0].spec, views[1].spec)
            self.assertEqual(views[0].spec, views[2].spec)
            self.assertEqual(list(views[0]), list(views[1]))
            self.assertEqual(list(views[0]), list(views[2]))


class ValidationCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / 'cpt'
        self.cache = self.root / 'cache'
        prepare_stage.prepare('cpt', self.data)

    def args(self, length=16):
        return SimpleNamespace(max_length=length, data_cache_dir=self.cache)

    def verify(self):
        return prepare_stage.verify(self.data, 'cpt')

    def test_validation_cache_is_complete_and_cap_does_not_retokenize(self):
        with ExitStack() as stack:
            tok = FixtureTokenizer()
            with patch.object(data_cache, '_build', wraps=data_cache._build) as build:
                datasets, target, key = data_cache._load(
                    self.args(), stack, self.data, 'cpt', tok, self.verify, cap=1)
            self.assertEqual(build.call_count, 1)
            reference = cpt.Corpus(self.data / 'validation.jsonl', tok, 16, cap=1)
            stack.callback(reference.close)
            self.assertGreater(len(reference), 1)
            self.assertEqual(len(datasets[2]), len(reference))
            self.assertEqual(datasets[2][:], reference[:])
            self.assertEqual(datasets[2].supervised, reference.supervised)
            expected_rows = datasets[2][:]
            self.assertGreater(tok.calls, 0)
        with ExitStack() as stack:
            replay_tokenizer = FixtureTokenizer()
            with (patch.object(data_cache, '_build', side_effect=AssertionError('rebuilt complete cache')),
                  patch.object(data_cache, 'fast_threads', side_effect=AssertionError('re-tokenized'))):
                replay, replay_target, replay_key = data_cache._load(
                    self.args(), stack, self.data, 'cpt', replay_tokenizer,
                    lambda: self.fail('warm cache repeated the full audit'), cap=999)
            self.assertEqual((replay_target, replay_key), (target, key))
            self.assertEqual(replay[2][:], expected_rows)
            self.assertEqual(replay_tokenizer.calls, 0)

    def test_legacy_prefix_cache_key_is_not_reused(self):
        self.cache.mkdir()
        tok = FixtureTokenizer()
        manifest_hash, _, _, _ = data_cache._inputs(self.data, 'cpt')
        legacy_key = prepare_sft.digest(dict(
            schema='kai-token-cache-v1', manifest=manifest_hash,
            tokenizer=data_cache.tokenizer_key(tok), kind='cpt', length=16,
            cap=1, budget=None, holdout=prepare_sft.Holdout().sha256,
            code=data_cache._validator_key('cpt')))
        legacy = self.cache / (legacy_key + '.sqlite3')
        stats = {name: [1, 1, 2] for name in data_cache.SPLITS}
        with sqlite3.connect(legacy) as db:
            db.execute('CREATE TABLE metadata (key TEXT, stats TEXT, manifest_sha256 TEXT, kind TEXT)')
            db.execute('INSERT INTO metadata VALUES (?,?,?,?)',
                       (legacy_key, json.dumps(stats), manifest_hash, 'cpt'))
            for name in data_cache.SPLITS:
                db.execute(f'CREATE TABLE {name} (id INTEGER PRIMARY KEY,prompt BLOB,target BLOB,answer TEXT,crc INTEGER)')
                prompt, target = data_cache._packed([0]), data_cache._packed([0])
                db.execute(f'INSERT INTO {name} VALUES (?,?,?,?,?)',
                           (0, prompt, target, '', data_cache._checksum(prompt, target, '')))
        with ExitStack() as stack:
            datasets, target, key = data_cache._load(
                self.args(), stack, self.data, 'cpt', tok, self.verify, cap=1)
            self.assertNotEqual(target, legacy)
            self.assertNotEqual(key, legacy_key)
            reference = cpt.Corpus(self.data / 'validation.jsonl', tok, 16)
            stack.callback(reference.close)
            self.assertEqual(len(datasets[2]), len(reference))
            self.assertEqual(datasets[2][:], reference[:])
        with sqlite3.connect(legacy) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM validation').fetchone()[0], 1)

    def test_sft_cached_and_list_rows_have_the_same_sampling_view(self):
        sft_data = self.root / 'sft'
        with redirect_stdout(StringIO()):
            prepare_sft.main(['--output', str(sft_data)])
        tok = FixtureTokenizer()
        args = SimpleNamespace(max_length=2048, data_cache_dir=self.cache)
        with ExitStack() as stack:
            _, _, cached = data_cache.load(args, stack, sft_data, 'sft', tok,
                                           lambda: prepare_sft.verify(sft_data))
            reference = train.read_split(sft_data / 'validation.jsonl', tok, 2048)
            with patch.object(data_cache, '_unpacked', side_effect=AssertionError('unpacked all SFT tokens')):
                cached_view = select_validation(cached, cap=3, seed=29, kind='sft')
            list_view = select_validation(reference, cap=3, seed=29, kind='sft')
            self.assertEqual(cached_view.indices, list_view.indices)
            self.assertEqual(cached_view.spec, list_view.spec)
            self.assertEqual(cached_view.digest, list_view.digest)
            self.assertEqual(list(cached_view), [reference[index] for index in list_view.indices])


if __name__ == '__main__':
    unittest.main()
