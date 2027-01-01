"""Determinism, portable cache replay, invalidation, and tokenizer parity."""

from .fixtures.profile_bridge import live_expected, before_profile_sources
from contextlib import ExitStack
from importlib.util import find_spec
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import clean_text, cpt, data_cache, prepare_sft, prepare_stage, qwen, rl, train


class Backend:
    def to_str(self):
        return '{"model":{"type":"fixture"}}'


class FastFixture:
    model_max_length = 4096
    eos_token = '<|im_end|>'
    eos_token_id = 1
    pad_token_id = 0
    chat_template = 'raw-role-colon'
    special_tokens_map = {'eos_token': eos_token, 'pad_token': '<|endoftext|>'}
    backend_tokenizer = Backend()

    def __init__(self):
        self.calls = 0

    def convert_tokens_to_ids(self, _):
        return 0

    def convert_ids_to_tokens(self, _):
        return '<|endoftext|>'

    def encode(self, text, **_):
        return [n + 2 for n in text.encode()]

    def __call__(self, batch, **kws):
        self.calls += 1
        return {'input_ids': [self.encode(text, **kws) for text in batch]}

    def apply_chat_template(self, turns, **kws):
        prefix = ''.join(t['role'] + ':' + t['content'] + self.eos_token for t in turns)
        return prefix + ('assistant:' if kws.get('add_generation_prompt') else '')


def concurrent_cache(folder, cache_dir, evidence):
    args = SimpleNamespace(max_length=16, data_cache_dir=cache_dir)
    tok = FastFixture()

    def verify():
        with evidence.open('a', encoding='utf-8') as receipt:
            receipt.write('verified\n')
        return prepare_stage.verify(folder, 'cpt')

    with ExitStack() as stack:
        manifest, rows, _ = data_cache.load(args, stack, folder, 'cpt', tok, verify)
        if not manifest or not rows[0].target:
            raise RuntimeError('cache result was empty')


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / 'tokens'
        self.data = self.root / 'data'

    def cpt_fixture(self):
        prepare_stage.prepare('cpt', self.data)

    def args(self, size=16):
        return SimpleNamespace(max_length=size, data_cache_dir=self.cache)

    def verify_cpt(self):
        return prepare_stage.verify(self.data, 'cpt')

    def test_cpt_full_window_parity_and_warm_replay(self):
        self.cpt_fixture()
        tok = FastFixture()
        self.assertEqual(list(data_cache._examples(self.data / 'train.jsonl', 'cpt', tok, 16))[0][0], [0])
        with ExitStack() as stack:
            manifest, train_rows, val_rows = data_cache.load(self.args(), stack, self.data, 'cpt', tok,
                                                             self.verify_cpt, cap=2)
            for split, found, cap in [('train', train_rows, None), ('validation', val_rows, 2)]:
                plain = cpt.Corpus(self.data / f'{split}.jsonl', tok, 16, cap=cap)
                stack.callback(plain.close)
                self.assertEqual(plain[:], found[:])
                self.assertEqual((plain.longest, plain.supervised), (found.longest, found.supervised))
            self.assertEqual(manifest, self.verify_cpt())
        with ExitStack() as stack:
            tok = FastFixture()
            with patch.object(data_cache, '_build', side_effect=AssertionError('unexpected retokenization')):
                _, replay, _ = data_cache.load(self.args(), stack, self.data, 'cpt', tok,
                                                lambda: self.fail('unexpected full audit'), cap=2)
                self.assertGreater(len(replay), 0)
                self.assertEqual(tok.calls, 0)

    def test_cache_key_invalidates_length_model_data_and_audit(self):
        self.cpt_fixture()
        with ExitStack() as stack:
            first = FastFixture()
            data_cache.load(self.args(), stack, self.data, 'cpt', first, self.verify_cpt)
            newer = FastFixture()
            data_cache.load(self.args(18), stack, self.data, 'cpt', newer, self.verify_cpt)
            self.assertGreater(newer.calls, 0)
            other = FastFixture()
            other.chat_template += ' modified'
            data_cache.load(self.args(), stack, self.data, 'cpt', other, self.verify_cpt)
            self.assertGreater(other.calls, 0)
        self.assertEqual(len(list(self.cache.glob('*.sqlite3'))), 3)
        with (self.data / 'train.jsonl').open('a') as raw:
            raw.write('changed\n')
        with ExitStack() as stack, self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
            data_cache.load(self.args(), stack, self.data, 'cpt', FastFixture(), self.verify_cpt)

    def test_partial_failed_build_and_corrupt_header_recover(self):
        self.cpt_fixture()
        with ExitStack() as stack:
            broken = FastFixture()
            with patch.object(broken, 'encode', side_effect=ValueError('fixture interruption')):
                with self.assertRaisesRegex(ValueError, 'fixture interruption'):
                    data_cache.load(self.args(), stack, self.data, 'cpt', broken, self.verify_cpt)
            self.assertFalse(list(self.cache.glob('*.sqlite3')))
            data_cache.load(self.args(), stack, self.data, 'cpt', FastFixture(), self.verify_cpt)
        db, = self.cache.glob('*.sqlite3')
        db.write_bytes(b'not a database')
        with ExitStack() as stack:
            data_cache.load(self.args(), stack, self.data, 'cpt', FastFixture(), self.verify_cpt)
        self.assertTrue(db.read_bytes().startswith(b'SQLite format 3'))

    def test_portable_cache_reuses_bytes_from_frozen_dataset(self):
        self.cpt_fixture()
        self.cache = self.data / 'token-cache'
        with ExitStack() as stack:
            data_cache.load(self.args(), stack, self.data, 'cpt', FastFixture(), self.verify_cpt)
        self.cache = self.root / 'missing'
        with ExitStack() as stack, patch.object(data_cache, '_build', side_effect=AssertionError):
            _, rows, _ = data_cache.load(self.args(), stack, self.data, 'cpt', FastFixture(), self.verify_cpt)
            self.assertGreater(len(rows), 0)
        self.assertFalse(self.cache.exists())

    def test_flat_cache_replays_only_matching_portable_files(self):
        from shutil import copyfile

        self.cpt_fixture()
        self.cache = self.data / 'token-cache'
        with ExitStack() as stack:
            data_cache.load(self.args(), stack, self.data, 'cpt', FastFixture(), self.verify_cpt)
        (self.cache / ('a' * 64 + '.sqlite3')).write_bytes(b'ignore unrelated file')
        output = self.root / 'flat'
        output.mkdir()
        for name in ('manifest.json', 'train.jsonl', 'validation.jsonl'):
            copyfile(self.data / name, output / name)
        for path, name in data_cache.portable_files(self.data, 'cpt'):
            copyfile(path, output / name)
        portable, = output.glob(data_cache.PORTABLE_PREFIX + '*.sqlite3')
        self.assertFalse(portable.name.endswith('a' * 64 + '.sqlite3'))
        self.cache = self.root / 'missing'
        with ExitStack() as stack, patch.object(data_cache, '_build', side_effect=AssertionError):
            _, rows, _ = data_cache.load(self.args(), stack, output, 'cpt', FastFixture(), self.verify_cpt)
            self.assertGreater(len(rows), 0)
        self.assertFalse(self.cache.exists())

    @unittest.skipUnless(find_spec('torch'), 'rank coordination test needs PyTorch')
    def test_rank_zero_builds_and_peer_reads_without_a_second_audit(self):
        from torch import distributed
        self.cpt_fixture()
        shared = []

        def broadcast_first(payload, src):
            self.assertEqual(src, 0)
            shared.extend(payload)

        def receive(payload, src):
            self.assertEqual(src, 0)
            payload[:] = shared

        with ExitStack() as stack, patch.object(distributed, 'broadcast_object_list', broadcast_first):
            _, first, second = data_cache.load(self.args(), stack, self.data, 'cpt', FastFixture(),
                                                self.verify_cpt, cap=2, group=SimpleNamespace(rank=0))
            reference = first[:], second[:]
        with (ExitStack() as stack, patch.object(distributed, 'broadcast_object_list', receive),
              patch.object(data_cache, '_load', side_effect=AssertionError('peer attempted another audit'))):
            _, first, second = data_cache.load(self.args(), stack, self.data, 'cpt', FastFixture(),
                                                self.verify_cpt, cap=2, group=SimpleNamespace(rank=1))
            self.assertEqual(reference, (first[:], second[:]))

    def test_two_launchers_only_build_once(self):
        self.cpt_fixture()
        note = self.root / 'builds.txt'
        ctx = multiprocessing.get_context('spawn')
        peers = [ctx.Process(target=concurrent_cache, args=(self.data, self.cache, note)) for _ in range(2)]
        for peer in peers:
            peer.start()
        try:
            for peer in peers:
                peer.join(30)
                self.assertEqual(peer.exitcode, 0)
        finally:
            for peer in peers:
                if peer.is_alive():
                    peer.terminate()
                    peer.join()
        self.assertEqual(note.read_text().splitlines(), ['verified'])

    def test_sft_and_rl_match_reference(self):
        from io import StringIO
        from contextlib import redirect_stdout

        with redirect_stdout(StringIO()):
            prepare_sft.main(['--output', str(self.data)])
        rl_data = self.root / 'rl'
        prepare_stage.prepare('rl', rl_data)
        tok = FastFixture()
        with ExitStack() as stack:
            _, sft_a, sft_b = data_cache.load(self.args(2048), stack, self.data, 'sft', tok,
                                              lambda: prepare_sft.verify(self.data))
            _, rl_a, rl_b = data_cache.load(self.args(512), stack, rl_data, 'rl', tok,
                                            lambda: prepare_stage.verify(rl_data, 'rl'), budget=32)
            for split, sft_rows, rl_rows in [('train', sft_a, rl_a), ('validation', sft_b, rl_b)]:
                ref = train.read_split(self.data / f'{split}.jsonl', tok, 2048)
                self.assertEqual(sft_rows[:], ref)
                self.assertEqual(sft_rows.supervised, train.token_count(ref))
                self.assertEqual(rl_rows[:], list(rl.tasks(rl_data / f'{split}.jsonl', tok, 512, 32)))

    @unittest.skipUnless(all(find_spec(n) for n in ('tokenizers', 'transformers')),
                         'real offline Qwen tokenizer parity needs the training environment')
    def test_real_qwen_fast_tokenizer_same_ids(self):
        from tokenizers.pre_tokenizers import ByteLevel
        from transformers import Qwen3_5Tokenizer

        pieces = ['<|endoftext|>', '<|im_start|>', '<|im_end|>'] + sorted(ByteLevel.alphabet())
        tok = Qwen3_5Tokenizer(vocab={p: i for i, p in enumerate(pieces)}, merges=[],
                               eos_token='<|im_end|>', pad_token='<|endoftext|>',
                               extra_special_tokens=['<|im_start|>'])
        tok.chat_template = (
            "{% for m in messages %}{{ '<|im_start|>' + m.role + ':' }}"
            "{% if m.role == 'assistant' and loop.last %}{{ '<think></think>' }}{% endif %}"
            "{{ m.content + '<|im_end|>' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant:<think></think>' }}{% endif %}")
        self.assertIsNotNone(data_cache.tokenizer_key(tok))
        self.cpt_fixture()
        with ExitStack() as stack:
            _, rows, _ = data_cache.load(self.args(512), stack, self.data, 'cpt', tok, self.verify_cpt)
            plain = cpt.Corpus(self.data / 'train.jsonl', tok, 512)
            stack.callback(plain.close)
            self.assertEqual(rows[:], plain[:])

    def test_one_cpu_and_process_pool_identical(self):
        raw = self.root / 'raw'
        raw.mkdir()
        text = '清晨到市場買菜的時候記得帶上一個空的購物籃。'
        for n in range(8):
            path = raw / f'book{n}.txt'
            path.write_text('\n'.join(f'{text} 第{n}種情境，第{i}條提醒。' for i in range(4)))
        runs = []
        for jobs in (1, 2):
            cleaned = self.root / f'corpus-{jobs}.jsonl'
            clean_text.build(raw, cleaned, jobs=jobs)
            summary = clean_text.verify(cleaned, jobs=jobs)
            prepared = self.root / f'prepared-{jobs}'
            prepare_stage.prepare('cpt', prepared, [cleaned], jobs=jobs)
            runs.append((cleaned.read_bytes(), summary, *[(prepared / f'{name}.jsonl').read_bytes()
                                                         for name in data_cache.SPLITS]))
        self.assertEqual(*runs)
        results = [prepare_sft.collect([prepare_sft.SEED], 23, 42, jobs=jobs)
                   for jobs in (1, 2)]
        self.assertEqual(*results)

    def test_legacy_resume_allowlist_only_changes_verified_cache_code(self):
        from training import data_cache_compat as compat

        for stage in ('cpt', 'sft', 'rl'):
            names = ['train.py', 'data_cache.py']
            if stage == 'rl':
                names.append('rl.py')
            if stage == 'cpt':
                names.append('cpt_tokens.py')
            post = {n: (compat.CPT_PREPARED[n] if n in compat.CPT_PREPARED else compat.TESTED[n]) for n in names}
            current = dict(stage=stage, data={'train': 'abc'}, source_sha256=dict(post, **{'cpt.py': 'unchanged'}))
            older_sources = {k: compat.TESTED.get(k, v) for k, v in current['source_sha256'].items()
                             if k != 'cpt_tokens.py'}
            recent = dict(current, source_sha256=older_sources)
            older = dict(current, source_sha256={k: compat.PRE_CACHE.get(k, v)
                                                 for k, v in recent['source_sha256'].items()
                                                 if k != 'data_cache.py'})
            for previous in (recent, older):
                with self.subTest(stage=stage, keys=list(previous['source_sha256'])):
                    self.assertTrue(compat.pre_cpt_tokens_match(previous, current))
                    self.assertFalse(compat.pre_cpt_tokens_match(dict(previous, data={'train': 'different'}), current))
                    for name in (*names, 'cpt.py'):
                        tampered = dict(current, source_sha256={**current['source_sha256'], name: 'unreviewed'})
                        self.assertFalse(compat.pre_cpt_tokens_match(previous, tampered))

    def test_periodic_validation_hash_bridge_is_exact(self):
        from training import data_cache_compat as compat

        old, new = compat.PERIODIC_VALIDATION['train.py']
        current = dict(stage='cpt', data={'train': 'abc'},
                       source_sha256={'train.py': new, 'full.py': 'same'})
        previous = dict(current, source_sha256={'train.py': old, 'full.py': 'same'})
        self.assertTrue(compat.pre_cpt_tokens_match(previous, current))
        self.assertFalse(compat.pre_cpt_tokens_match(dict(previous, data={'train': 'different'}), current))
        self.assertFalse(compat.pre_cpt_tokens_match(
            previous, dict(current, source_sha256={'train.py': new, 'full.py': 'different'})))

    def test_auto_validation_hash_bridge_is_exact_and_chains(self):
        from training import data_cache_compat as compat
        from training.prepare_sft import file_hash

        old, new = compat.AUTO_VALIDATION['train.py']
        root = Path(__file__).resolve().parents[1]
        prior, intermediate = compat.ESC_OFF['train.py']
        self.assertEqual(compat.CLI_CLEANUP['train.py'][0], intermediate)
        prior_lora, first_lora = compat.LOOP_LORA_OFF['train.py']
        self.assertEqual(compat.LOOP_LORA_V1['train.py'][0], first_lora)
        self.assertEqual(compat.BLOCK_ATTNRES_OFF['train.py'][0], compat.LOOP_LORA_V1['train.py'][1])
        self.assertEqual(compat.S0_OFF['train.py'][0], compat.BLOCK_ATTNRES_OFF['train.py'][1])
        self.assertEqual(compat.BEST_PLE_RESTORE['train.py'][0], compat.S0_OFF['train.py'][1])
        self.assertEqual(compat.LINEAR_CE['train.py'][0], compat.BEST_PLE_RESTORE['train.py'][1])
        self.assertEqual(compat.GDN_WARMUP['train.py'][0], compat.LINEAR_CE['train.py'][1])
        self.assertEqual(compat.UNIFIED_CE['train.py'][0], compat.GDN_WARMUP['train.py'][1])
        self.assertEqual(compat.VARIABLE_LENGTH_LEGACY['train.py'][0], compat.UNIFIED_CE['train.py'][1])
        self.assertEqual(compat.MULTI_DATASET_VALIDATION['train.py'][0],
                         compat.VARIABLE_LENGTH_LEGACY['train.py'][1])
        self.assertEqual(compat.PRE_EXECUTION['train.py'], compat.MULTI_DATASET_VALIDATION['train.py'][1])
        self.assertEqual(compat.NWAY_MP['train.py'][1], compat.LASTKV_OFF['train.py'][0])
        self.assertEqual(compat.LASTKV_OFF['train.py'][1], compat.CPT_EXECUTION['train.py'][0])
        self.assertEqual(compat.CPT_EXECUTION['train.py'][1], compat.CHECKPOINT_CONSISTENCY['train.py'][0])
        prior_hash, current_hash = compat.PACKED_PROJECTION_BATCH['train.py']
        self.assertEqual(prior_hash, compat.CHECKPOINT_CONSISTENCY['train.py'][1])
        self.assertEqual(compat.CLI_CLEANUP['train.py'][1], prior_lora)
        self.assertEqual(current_hash, compat.CHECKPOINT_STORAGE['train.py'][0])
        self.assertEqual(compat.CHECKPOINT_STORAGE['train.py'][1], compat.MODEL_RUNTIME_FIXES['train.py'][0])
        self.assertEqual(compat.MODEL_RUNTIME_FIXES['train.py'][1], compat.CPT_CONTINUATION_SOURCES['train.py'][0])
        self.assertEqual(compat.CPT_CONTINUATION_SOURCES['train.py'][1], compat.LR_TELEMETRY['train.py'][0])
        self.assertEqual(compat.MODEL_RUNTIME_FIXES['rl.py'][1], compat.LR_TELEMETRY['rl.py'][0])
        self.assertEqual(compat.LR_TELEMETRY['train.py'][1], compat.CPT_WANDB_CONTINUOUS['train.py'][0])
        self.assertEqual(compat.CPT_CONTINUATION_SOURCES['full.py'][1], compat.CPT_WANDB_CONTINUOUS['full.py'][0])
        self.assertEqual(compat.CPT_WANDB_CONTINUOUS['train.py'][1], compat.CHECKPOINT_TIMER['train.py'][0])
        self.assertEqual(compat.LR_TELEMETRY['rl.py'][1], compat.CHECKPOINT_TIMER['rl.py'][0])
        for name, (_, latest) in {**compat.LR_TELEMETRY, **compat.CPT_WANDB_CONTINUOUS, **compat.CHECKPOINT_TIMER}.items():
            self.assertEqual(live_expected(name, latest), file_hash(root / 'training' / name))
        self.assertEqual(compat.VALIDATION_SAMPLING['train.py'][1], prior)
        self.assertEqual(compat.TESTED['train.py'], prior)
        self.assertEqual(compat.VALIDATION_SAMPLING['train.py'][0], new)
        current = dict(stage='cpt', data={'train': 'abc'},
                       source_sha256={'train.py': new, 'full.py': 'same'})
        previous = dict(current, source_sha256={'train.py': old, 'full.py': 'same'})
        self.assertTrue(compat.pre_cpt_tokens_match(previous, current))
        legacy = dict(previous, source_sha256={
            'train.py': compat.PERIODIC_VALIDATION['train.py'][0], 'full.py': 'same'})
        self.assertTrue(compat.pre_cpt_tokens_match(legacy, current))
        self.assertFalse(compat.pre_cpt_tokens_match(dict(previous, data={'train': 'different'}), current))
        self.assertFalse(compat.pre_cpt_tokens_match(
            previous, dict(current, source_sha256={'train.py': new, 'full.py': 'different'})))

    def test_multi_dataset_validation_bridge_is_exact_and_chains(self):
        from training import data_cache_compat as compat

        current = dict(stage='cpt', data={'train': 'abc'}, source_sha256={
            'train.py': compat.MULTI_DATASET_VALIDATION['train.py'][1],
            'validation_sampling.py': compat.MULTI_DATASET_VALIDATION['validation_sampling.py'][1],
            'projection.py': compat.VARIABLE_LENGTH_LEGACY['projection.py'][1],
            'full.py': compat.VARIABLE_LENGTH_LEGACY['full.py'][1],
        })
        previous = dict(current, source_sha256={
            **current['source_sha256'],
            'train.py': compat.MULTI_DATASET_VALIDATION['train.py'][0],
            'validation_sampling.py': compat.MULTI_DATASET_VALIDATION['validation_sampling.py'][0],
        })
        self.assertTrue(compat.pre_cpt_tokens_match(previous, current))
        self.assertEqual(compat.MULTI_DATASET_VALIDATION['train.py'][0],
                         compat.VARIABLE_LENGTH_LEGACY['train.py'][1])
        older = dict(current, source_sha256={
            **current['source_sha256'],
            'train.py': compat.UNIFIED_CE['train.py'][1],
            'validation_sampling.py': compat.MULTI_DATASET_VALIDATION['validation_sampling.py'][0],
            'projection.py': compat.UNIFIED_CE['projection.py'][1],
            'full.py': compat.VARIABLE_LENGTH_LEGACY['full.py'][0],
        })
        self.assertTrue(compat.pre_cpt_tokens_match(older, current))
        self.assertFalse(compat.pre_cpt_tokens_match(
            dict(previous, data={'train': 'different'}), current))
        self.assertFalse(compat.pre_cpt_tokens_match(
            previous, dict(current, validation={'config': {}})))
        self.assertFalse(compat.pre_cpt_tokens_match(previous, dict(current, source_sha256={
            **current['source_sha256'], 'validation_sampling.py': 'unreviewed'})))

    def test_scalable_packing_bridge_is_exact_and_chains(self):
        from training import data_cache_compat as compat
        from training.prepare_sft import file_hash

        root = Path(__file__).resolve().parents[1]
        current_sources = {
            'train.py': compat.MULTI_DATASET_VALIDATION['train.py'][1],
            'validation_sampling.py': compat.MULTI_DATASET_VALIDATION['validation_sampling.py'][1],
            'variable.py': file_hash(root / 'training/variable.py'),
            'token_batching.py': compat.LENGTH_BUCKETS['token_batching.py'][0],  # pre-engine checkpoint
            'plan_storage.py': file_hash(root / 'training/plan_storage.py'),
            'varlen.py': file_hash(root / 'kai_model/varlen.py'),
        }
        self.assertEqual({name: current_sources[name] for name in compat.SCALABLE_PACKING},
                         {name: pair[1] for name, pair in compat.SCALABLE_PACKING.items()})
        self.assertEqual(current_sources['plan_storage.py'], compat.PLAN_STORAGE_SHA256)
        current = dict(stage='cpt', data={'train': 'abc'}, batching={'mode': 'packed'},
                       source_sha256=current_sources)
        legacy_sources = {
            **current_sources,
            'train.py': compat.MULTI_DATASET_VALIDATION['train.py'][0],
            'validation_sampling.py': compat.MULTI_DATASET_VALIDATION['validation_sampling.py'][0],
            **{name: pair[0] for name, pair in compat.SCALABLE_PACKING.items()},
        }
        legacy_sources.pop('plan_storage.py')
        legacy = dict(current, source_sha256=legacy_sources)
        self.assertTrue(compat.pre_cpt_tokens_match(legacy, current))

        # main@0eb7342 already used the new containers but predates the new pin.
        main_sources = dict(legacy_sources)
        main_sources.update({name: pair[1] for name, pair in compat.SCALABLE_PACKING.items()})
        main_previous = dict(current, source_sha256=main_sources)
        self.assertTrue(compat.pre_cpt_tokens_match(main_previous, current))

        # Checkpoints produced by the merged validation branch recorded the
        # intermediate trainer hash and either side of scalable packing.
        merged_sources = {**current_sources, 'train.py': compat.TRAINER_SIGNATURE_INTEGRATION[0]}
        merged_sources.pop('plan_storage.py')
        merged_previous = dict(current, source_sha256=merged_sources)
        self.assertTrue(compat.pre_cpt_tokens_match(merged_previous, current))
        pre_scalable_sources = {
            **merged_sources, **{name: pair[0] for name, pair in compat.SCALABLE_PACKING.items()}}
        self.assertTrue(compat.pre_cpt_tokens_match(
            dict(current, source_sha256=pre_scalable_sources), current))

        padded_sources = dict(current_sources)
        padded_sources.pop('varlen.py')
        padded = dict(current, batching={'mode': 'padded-tokens'}, source_sha256=padded_sources)
        padded_previous_sources = {**padded_sources, 'train.py': compat.TRAINER_SIGNATURE_INTEGRATION[0]}
        padded_previous_sources.pop('plan_storage.py')
        self.assertTrue(compat.pre_cpt_tokens_match(
            dict(padded, source_sha256=padded_previous_sources), padded))

        legacy_current = dict(stage='cpt', data={'train': 'abc'}, source_sha256={
            'train.py': compat.TRAINER_SIGNATURE_INTEGRATION[1],
            'validation_sampling.py': compat.MULTI_DATASET_VALIDATION['validation_sampling.py'][1],
        })
        legacy_previous = dict(legacy_current, source_sha256={
            **legacy_current['source_sha256'], 'train.py': compat.TRAINER_SIGNATURE_INTEGRATION[0]})
        self.assertTrue(compat.pre_cpt_tokens_match(legacy_previous, legacy_current))

        self.assertFalse(compat.pre_cpt_tokens_match(
            dict(legacy, data={'train': 'different'}), current))
        self.assertFalse(compat.pre_cpt_tokens_match(
            dict(legacy, batching={'mode': 'padded'}), current))
        self.assertFalse(compat.pre_cpt_tokens_match(legacy, dict(current, source_sha256={
            **current_sources, 'variable.py': 'unreviewed'})))
        self.assertFalse(compat.pre_cpt_tokens_match(
            dict(main_previous, source_sha256={**main_sources, 'plan_storage.py': 'unreviewed'}), current))
        tampered_current = dict(current, source_sha256={**current_sources, 'plan_storage.py': '0' * 64})
        deleted_current = dict(current, source_sha256={
            name: digest for name, digest in current_sources.items() if name != 'plan_storage.py'})
        self.assertIsNone(compat.before_scalable_packing(deleted_current))
        self.assertIsNone(compat.before_trainer_signature_integration(deleted_current, merged_previous))
        for previous in (legacy, main_previous, merged_previous):
            with self.subTest(previous=previous['source_sha256']['train.py']):
                self.assertFalse(compat.pre_cpt_tokens_match(previous, tampered_current))
                self.assertFalse(compat.pre_cpt_tokens_match(previous, deleted_current))
        self.assertFalse(compat.pre_cpt_tokens_match(
            dict(padded, source_sha256=padded_previous_sources),
            dict(padded, source_sha256={**padded_sources, 'plan_storage.py': '0' * 64})))
        deleted_padded = dict(padded, source_sha256={
            name: digest for name, digest in padded_sources.items() if name != 'plan_storage.py'})
        self.assertIsNone(compat.before_scalable_packing(deleted_padded))
        self.assertIsNone(compat.before_trainer_signature_integration(
            deleted_padded, dict(padded, source_sha256=padded_previous_sources)))
        self.assertFalse(compat.pre_cpt_tokens_match(
            dict(padded, source_sha256=padded_previous_sources), deleted_padded))

    def test_pre_merge_validation_branch_legacy_signature_bridges(self):
        from training import data_cache_compat as compat
        from training.prepare_sft import file_hash

        root = Path(__file__).resolve().parents[1]
        paths = {name: root / ('kai_model' if name in ('projection.py', 'forward.py', 'mtp.py') else 'training') / name
                 for name in compat.MULTI_DATASET_VALIDATION_PRE_MERGE}
        current_sources = before_profile_sources({name: file_hash(path) for name, path in paths.items()})
        for changes in (compat.CONTEXT_DEFAULT, compat.CHECKPOINT_TIMER, compat.CPT_WANDB_CONTINUOUS, compat.LR_TELEMETRY, compat.CPT_CONTINUATION_SOURCES, compat.MODEL_RUNTIME_FIXES,
                        compat.CHECKPOINT_STORAGE, compat.PACKED_PROJECTION_BATCH, compat.HYBRID_CE, compat.PACKING_RUNTIME,
                        compat.LASTKV_COMPILE_SEAM, compat.LIGER_OPS_COVERAGE,
                        compat.SHARED_CE, compat.INDEPENDENT_OFFLOAD, compat.PLAN_PREFETCH_DEFAULTS,
                        compat.LIGER_WORKSPACE, compat.MP_STREAM_OWNERSHIP,
                        compat.CHECKPOINT_CONSISTENCY, compat.CPT_EXECUTION,
                        compat.LASTKV_OFF, compat.FSDP_POLICIES, compat.NWAY_MP):
            for name in current_sources.keys() & changes.keys():
                old, new = changes[name]
                self.assertEqual(current_sources[name], new)
                current_sources[name] = old
        self.assertEqual(current_sources['train.py'], compat.ENGINE_SPLIT['train.py'])
        current_sources['train.py'] = compat.PRE_EXECUTION['train.py']
        self.assertEqual(current_sources,
                         {name: pair[1] for name, pair in compat.MULTI_DATASET_VALIDATION_PRE_MERGE.items()})
        current_sources['validation_sampling.py'] = file_hash(root / 'training/validation_sampling.py')
        current = dict(stage='cpt', data={'train': 'abc'}, source_sha256=current_sources)
        previous = dict(current, source_sha256={
            **current_sources,
            **{name: pair[0] for name, pair in compat.MULTI_DATASET_VALIDATION_PRE_MERGE.items()},
        })
        self.assertTrue(compat.pre_cpt_tokens_match(previous, current))
        self.assertFalse(compat.pre_cpt_tokens_match(
            dict(previous, data={'train': 'different'}), current))
        self.assertFalse(compat.pre_cpt_tokens_match(
            previous, dict(current, validation={'config': {}})))
        self.assertFalse(compat.pre_cpt_tokens_match(
            previous, dict(current, batching={'policy': {}})))
        self.assertFalse(compat.pre_cpt_tokens_match(previous, dict(current, source_sha256={
            **current_sources, 'projection.py': 'unreviewed'})))

    def test_fsdp_optimizer_addition_only_bridges_unchanged_updates(self):
        from training import data_cache_compat as compat

        for distribution, optimizer, names in (
            ('ddp', 'torch-muon-adamw-rms-fp32-v1', ('train.py', 'full.py', 'optimizers.py')),
            ('fsdp2', 'torch-adamw-fp32-v1', ('train.py', 'full.py')),
        ):
            with self.subTest(distribution=distribution, optimizer=optimizer):
                post = {n: compat.FSDP_OPTIMIZERS[n][1] for n in names}
                current = dict(stage='cpt', distribution=distribution, optimizer=optimizer,
                               world_size=2, data={'train': 'abc'}, source_sha256=post)
                prior = dict(current, source_sha256={n: compat.FSDP_OPTIMIZERS[n][0] for n in names})
                self.assertTrue(compat.pre_cpt_tokens_match(prior, current))
                self.assertFalse(compat.pre_cpt_tokens_match(dict(prior, world_size=1), current))
                self.assertFalse(compat.pre_cpt_tokens_match(dict(prior, optimizer='different'), current))
                for name in names:
                    changed = dict(current, source_sha256={**post, name: 'unreviewed'})
                    self.assertFalse(compat.pre_cpt_tokens_match(prior, changed))
        for optimizer in ('torch-adafactor-fp32-v1', 'torch-muon-adamw-rms-fp32-v1'):
            with self.subTest(new_fsdp_optimizer=optimizer):
                post = {n: compat.FSDP_OPTIMIZERS[n][1] for n in ('train.py', 'full.py')}
                current = dict(stage='cpt', distribution='fsdp2', optimizer=optimizer, source_sha256=post)
                prior = dict(current, source_sha256={n: compat.FSDP_OPTIMIZERS[n][0] for n in post})
                self.assertFalse(compat.pre_cpt_tokens_match(prior, current))
                self.assertFalse(compat.pre_cpt_tokens_match(
                    prior, dict(current, source_sha256={**post, 'fsdp_optimizers.py': 'new update'})))

    def test_pipeline_hash_bridge_is_limited_to_exact_serial_paths(self):
        from training import data_cache_compat as compat, mp_pipeline

        old, new = compat.PIPELINE_SERIAL
        current = dict(stage='cpt', optimizer='adafactor', source_sha256={'train.py': new, 'full.py': 'same'})
        previous = dict(current, source_sha256={'train.py': old, 'full.py': 'same'})
        self.assertTrue(compat.pre_cpt_tokens_match(previous, current))
        self.assertTrue(mp_pipeline.serial_resume(previous, current, lambda a,b: a == b))
        for changed in (
            dict(current, source_sha256={'train.py': 'unreviewed', 'full.py': 'same'}),
            dict(current, source_sha256={'train.py': new, 'full.py': 'different'}),
            dict(current, source_sha256={'train.py': new, 'full.py': 'same', 'mp_pipeline.py': 'hash'}),
            dict(current, mp_pipeline=mp_pipeline.VERSION),
        ):
            self.assertFalse(compat.pre_cpt_tokens_match(previous, changed))
            self.assertFalse(mp_pipeline.serial_resume(previous, changed, lambda a,b: a == b))
        self.assertFalse(compat.pre_cpt_tokens_match(dict(previous, mp_pipeline=mp_pipeline.VERSION), current))

    def test_unified_cli_keeps_exact_checkpoint_semantics(self):
        from training import data_cache_compat as compat

        fields = ('train.py', 'mp_pipeline.py')
        current = dict(stage='cpt', mp_pipeline='two-slot-decoder-shared-head-v1',
                       source_sha256={name: compat.PARALLELISM_CLI[name][1] for name in fields})
        previous = dict(current, source_sha256={name: compat.PARALLELISM_CLI[name][0] for name in fields})
        self.assertTrue(compat.pre_cpt_tokens_match(previous, current))
        self.assertFalse(compat.pre_cpt_tokens_match(previous, dict(current, optimizer='unrelated')))
        self.assertFalse(compat.pre_cpt_tokens_match(previous, dict(current, mp_pipeline='different')))
        self.assertFalse(compat.pre_cpt_tokens_match(previous, dict(current, source_sha256={'train.py': 'unreviewed'})))

    def test_mp_stream_migration_preserves_only_the_exact_pipeline_source_pair(self):
        from hashlib import sha256
        from training import data_cache_compat as compat, mp_pipeline

        old_hash, new_hash = compat.MP_STREAM_OWNERSHIP['mp_pipeline.py']
        self.assertEqual(sha256(Path(mp_pipeline.__file__).read_bytes()).hexdigest(), live_expected('mp_pipeline.py', new_hash))
        for version in (mp_pipeline.VERSION, 'lastkv-two-slot-v1', 'dualloop-two-slot-stage-v1',
                        'multi-stage-tied-head-v1'):
            current = dict(stage='cpt', mp_pipeline=version, optimizer='adafactor',
                           source_sha256={'mp_pipeline.py': new_hash, 'train.py': 'exact'})
            previous = dict(current, source_sha256={'mp_pipeline.py': old_hash, 'train.py': 'exact'})
            self.assertTrue(compat.pre_cpt_tokens_match(previous, current))
            self.assertFalse(compat.pre_cpt_tokens_match(previous, dict(current, optimizer='different')))
            self.assertFalse(compat.pre_cpt_tokens_match(previous, dict(current, mp_pipeline='different')))
            self.assertFalse(compat.pre_cpt_tokens_match(previous, dict(current,
                source_sha256={'mp_pipeline.py': 'unreviewed', 'train.py': 'exact'})))
            self.assertFalse(compat.pre_cpt_tokens_match(dict(previous,
                source_sha256={'mp_pipeline.py': old_hash, 'train.py': 'other'}), current))

    def test_precision_flags_do_not_silently_change_checkpoint_math(self):
        from training import data_cache_compat as compat

        names = ('train.py', 'rl.py')
        post = {name: compat.PRECISION_DEFAULTS[name][1] for name in names}
        current = dict(stage='rl', dtype='torch.bfloat16', source_sha256=post)
        legacy = dict(current, source_sha256={name: compat.PRECISION_DEFAULTS[name][0] for name in names})
        self.assertTrue(compat.pre_cpt_tokens_match(legacy, current))
        self.assertFalse(compat.pre_cpt_tokens_match(legacy, dict(current, dtype='torch.float16')))
        self.assertFalse(compat.pre_cpt_tokens_match(legacy, dict(current, tf32={'matmul': False})))
        self.assertFalse(compat.pre_cpt_tokens_match(
            legacy, dict(current, source_sha256={**post, 'precision.py': 'explicit policy'})))

    def test_recurrent_mtp_migration_only_matches_the_unmodified_text_loss(self):
        from training import data_cache_compat as compat

        names = ('train.py', 'full.py')
        post = {n: compat.RECURRENT_MTP_OFF[n][1] for n in names}
        current = dict(stage='cpt', optimizer='optimizer', source_sha256=post)
        previous = dict(current, source_sha256={n: compat.RECURRENT_MTP_OFF[n][0] for n in names})
        self.assertTrue(compat.pre_cpt_tokens_match(previous, current))
        self.assertFalse(compat.pre_cpt_tokens_match(previous, dict(current, mtp={'depth': 2})))
        self.assertFalse(compat.pre_cpt_tokens_match(dict(previous, mtp={'depth': 1}), current))
        self.assertFalse(compat.pre_cpt_tokens_match(
            previous, dict(current, source_sha256={**post, 'full.py': 'unknown'})))

    def test_clean_cache_is_reused_by_identical_content_and_scoped_to_rules(self):
        raw = self.root / 'raw'
        raw.mkdir()
        path = raw / 'one.txt'
        path.write_text('請把舊書依照書背顏色排好。\n帶著購物籃在市場買菜。\n站在門口等朋友。')
        cache = self.cache
        clean_text.build(raw, self.root / 'first.jsonl', cache=cache)
        path.rename(raw / 'two.txt')
        with patch.object(clean_text, 'clean_document', side_effect=AssertionError('repeat cleaning')):
            clean_text.build(raw, self.root / 'second.jsonl', cache=cache)
        clean_text.build(raw, self.root / 'third.jsonl', cache=cache, min_ratio=.9)
        self.assertEqual(len(list(cache.glob('*.json'))), 2)


if __name__ == '__main__':
    unittest.main()
