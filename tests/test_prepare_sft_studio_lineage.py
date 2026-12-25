"""Focused checks for preserving SFT Studio export lineage during preparation."""
from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training import prepare_sft as prep


PRIVATE_TEXT = 'do-not-copy-test@example.org'


def studio_row(index, **metadata_overrides):
    metadata = {
        'session_id': f'session-{index}',
        'scenario_id': f'scenario-{index}',
        'family_id': f'studio-family-{index}',
        'run_id': f'run-{index}',
        'run_key': f'run-key-{index}',
        'root_run_key': f'root-run-key-{index}',
        'pipeline_version': 2,
        'prompt_version': 2,
        'normalization_version': 1,
        'config_fingerprint': f'{index + 1:064x}',
        'scenario_sha256': f'{index + 11:064x}',
        'source_sha256': f'{index + 21:064x}',
        'source_format': 'SillyTavern V3',
        'card_schema': 'kai_character_v1',
        'card_fingerprint': f'{index + 31:064x}',
        'import_report_sha256': f'{index + 41:064x}',
        'reviewer': 'alice' if index % 2 == 0 else 'bob',
        'reviewed_at': '2026-01-02T03:04:05+00:00',
        'generator': {'provider': 'openai', 'model': 'test-generator'},
        'user_simulator': {'provider': 'openai', 'model': 'test-simulator'},
        'quality': {
            'metrics': {'turns': 1, 'user_turns': 1, 'characters': 12, 'languages': ['han']},
            'flags': [],
            'score': 0.9,
        },
        'review_note': PRIVATE_TEXT,
        'unknown_metadata': PRIVATE_TEXT,
    }
    metadata.update(metadata_overrides)
    return {
        'family_id': f'input-family-{index}',
        'messages': [
            {'role': 'user', 'content': f'請看第{index}題。'},
            {'role': 'assistant', 'content': f'這是第{index}個答覆。'},
        ],
        'metadata': metadata,
        'untrusted_top_level': PRIVATE_TEXT,
    }


class StudioLineageTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def source(self, rows, name='studio-export.jsonl'):
        path = self.root / name
        path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
                        encoding='utf-8')
        return path

    def export_manifest(self, path):
        sidecar = path.with_name(path.name + '.manifest.json')
        sidecar.write_text(json.dumps({
            'schema': 'kai_sft_export_v2',
            'private_manifest_field': PRIVATE_TEXT,
        }), encoding='utf-8')
        return sidecar

    def v3_export_manifest(self, path, **overrides):
        sidecar = path.with_name(path.name + '.manifest.json')
        value = {
            'schema': 'kai_sft_export_v3',
            'sha256': prep.file_hash(path),
            'rows': len(path.read_text(encoding='utf-8').splitlines()),
            'mixed_provenance': False,
            'quality_gate': {'passed': True, 'issues': []},
            'reviewers': ['alice', 'bob'],
        }
        value.update(overrides)
        sidecar.write_text(json.dumps(value), encoding='utf-8')
        return sidecar

    def v3_rows(self, count=2):
        return [studio_row(index, family_id=f'input-family-{index}') for index in range(count)]

    def cli(self, name, *args):
        out = self.root / name
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            prep.main(['--output', str(out), *args])
        return out

    def records(self, folder):
        result = []
        for name in ('train', 'validation', 'candidates'):
            path = folder / (name + '.jsonl')
            if path.exists():
                result.extend(json.loads(line) for line in path.read_text(encoding='utf-8').splitlines())
        return result

    def expected_studio(self, row):
        metadata = row['metadata']
        result = {name: value for name, value in metadata.items()
                  if name in prep.STUDIO_FIELDS and name not in {'review_note', 'unknown_metadata'}}
        result['export_schema'] = 'kai_sft_export_v2'
        return result

    def test_studio_metadata_survives_splits_and_manifest_summary(self):
        source_rows = [studio_row(index) for index in range(3)]
        path = self.source(source_rows)
        sidecar = self.export_manifest(path)
        folder = self.cli('splits', '--input', str(path), '--reviewed')

        manifest = prep.verify(folder)
        records = self.records(folder)
        self.assertEqual(len(records), 3)
        for record in records:
            index = int(record['studio']['session_id'].rsplit('-', 1)[1])
            self.assertEqual(record['messages'], source_rows[index]['messages'])
            self.assertEqual(record['studio'], self.expected_studio(source_rows[index]))
            self.assertEqual(record['studio_sha256'], prep.digest(record['studio']))
            self.assertNotIn('untrusted_top_level', record)
            self.assertNotIn(PRIVATE_TEXT, json.dumps(record, ensure_ascii=False))

        source = manifest['sources'][0]
        self.assertEqual(source['path'], str(path.resolve()))
        self.assertEqual(source['sha256'], prep.file_hash(path))
        self.assertEqual(source['studio_export'], {
            'schema': 'kai_sft_export_v2',
            'manifest_sha256': prep.file_hash(sidecar),
        })
        self.assertEqual(manifest['studio']['rows'], 3)
        self.assertEqual(manifest['studio']['export_schemas'], ['kai_sft_export_v2'])
        self.assertEqual(manifest['studio']['run_ids'], ['run-0', 'run-1', 'run-2'])
        self.assertEqual(manifest['studio']['root_run_keys'],
                         [f'root-run-key-{index}' for index in range(3)])
        self.assertEqual(manifest['studio']['card_fingerprints'],
                         [f'{index + 31:064x}' for index in range(3)])
        self.assertEqual(manifest['studio']['reviewers'], ['alice', 'bob'])
        self.assertEqual(manifest['studio']['pipeline_versions'], [2])
        self.assertNotIn(PRIVATE_TEXT, json.dumps(manifest, ensure_ascii=False))

    def test_candidate_round_trip_preserves_studio_lineage(self):
        path = self.source([studio_row(index) for index in range(3)])
        self.export_manifest(path)
        candidates = self.cli('review', '--input', str(path))
        before = self.records(candidates)
        self.assertEqual(len(before), 3)
        self.assertTrue(all('studio_sha256' in row for row in before))

        splits = self.cli('splits', '--input', str(candidates / 'candidates.jsonl'), '--reviewed')
        after = self.records(splits)
        self.assertEqual({row['id']: row['studio'] for row in before},
                         {row['id']: row['studio'] for row in after})
        manifest = prep.verify(splits)
        self.assertEqual(manifest['studio']['export_schemas'], ['kai_sft_export_v2'])
        self.assertEqual(manifest['studio']['run_ids'], ['run-0', 'run-1', 'run-2'])

    def test_verify_dialogue_rejects_lineage_tampering(self):
        path = self.source([studio_row(0), studio_row(1)])
        rows, _ = prep.collect([path], None, 42, jobs=1)
        record = rows[0]
        reserved = prep.Holdout()

        tampered = copy.deepcopy(record)
        tampered['studio']['reviewer'] = 'mallory'
        with self.assertRaisesRegex(ValueError, 'Studio lineage checksum mismatch'):
            prep.verify_dialogue(reserved, json.dumps(tampered, ensure_ascii=False))

        tampered = copy.deepcopy(record)
        tampered['studio']['unexpected'] = PRIVATE_TEXT
        with self.assertRaisesRegex(ValueError, 'bad_studio_metadata'):
            prep.verify_dialogue(reserved, json.dumps(tampered, ensure_ascii=False))

        tampered = copy.deepcopy(record)
        del tampered['studio_sha256']
        with self.assertRaisesRegex(ValueError, 'bad_studio_metadata'):
            prep.verify_dialogue(reserved, json.dumps(tampered, ensure_ascii=False))

        folder = self.cli('review', '--input', str(path))
        candidates = folder / 'candidates.jsonl'
        lines = candidates.read_text(encoding='utf-8').splitlines()
        tampered = json.loads(lines[0])
        tampered['studio']['reviewer'] = 'mallory'
        lines[0] = json.dumps(tampered, ensure_ascii=False)
        candidates.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        manifest_path = folder / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['files']['candidates']['sha256'] = prep.file_hash(candidates)
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Studio lineage checksum mismatch'):
            prep.verify(folder)

    def test_invalid_studio_metadata_is_rejected_without_leaking_text(self):
        rows = [
            studio_row(0, reviewer=PRIVATE_TEXT),
            studio_row(1, scenario_id='x' * (prep.STUDIO_MAX_TEXT + 1)),
            studio_row(2),
            studio_row(3),
        ]
        path = self.source(rows)
        accepted, manifest = prep.collect([path], None, 42, jobs=1)
        self.assertEqual(len(accepted), 2)
        self.assertEqual(manifest['counts']['bad_studio_metadata'], 2)
        self.assertNotIn(PRIVATE_TEXT, json.dumps(manifest, ensure_ascii=False))

    def test_v3_manifest_binds_payload_and_release_gate(self):
        path = self.source(self.v3_rows())
        sidecar = self.v3_export_manifest(path)
        folder = self.cli('v3-splits', '--input', str(path), '--reviewed')
        manifest = prep.verify(folder)
        source = manifest['sources'][0]
        self.assertEqual(source['studio_export'], {
            'schema': 'kai_sft_export_v3',
            'manifest_sha256': prep.file_hash(sidecar),
            'payload_sha256': prep.file_hash(path),
            'rows': 2,
            'mixed_provenance': False,
            'quality_gate_passed': True,
        })
        self.assertEqual(manifest['studio']['export_schemas'], ['kai_sft_export_v3'])
        self.assertTrue(all(row['studio']['export_schema'] == 'kai_sft_export_v3'
                            for row in self.records(folder)))

    def test_v3_manifest_rejects_payload_tampering_and_row_count_mismatch(self):
        path = self.source(self.v3_rows(), name='tampered.jsonl')
        self.v3_export_manifest(path)
        with path.open('a', encoding='utf-8') as stream:
            stream.write('\n')
        with self.assertRaisesRegex(ValueError, 'payload checksum mismatch'):
            prep.collect([path], None, 42, jobs=1)

        path = self.source(self.v3_rows(), name='wrong-count.jsonl')
        self.v3_export_manifest(path, rows=3)
        with self.assertRaisesRegex(ValueError, 'row count does not match'):
            prep.collect([path], None, 42, jobs=1)

    def test_v3_manifest_rejects_mixed_or_unpassed_quality(self):
        for name, overrides, message in (
            ('mixed.jsonl', {'mixed_provenance': True}, 'Mixed Studio provenance'),
            ('quality.jsonl', {'quality_gate': {'passed': False}}, 'quality gate has not passed'),
        ):
            with self.subTest(name=name):
                path = self.source(self.v3_rows(), name=name)
                self.v3_export_manifest(path, **overrides)
                with self.assertRaisesRegex(ValueError, message):
                    prep.collect([path], None, 42, jobs=1)

    def test_v3_rows_require_complete_lineage_and_matching_family(self):
        rows = self.v3_rows(3)
        del rows[1]['metadata']['reviewer']
        rows[2]['family_id'] = 'different-top-level-family'
        path = self.source(rows, name='incomplete.jsonl')
        self.v3_export_manifest(path)
        accepted, manifest = prep.collect([path], None, 42, jobs=1)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(manifest['counts']['bad_studio_metadata'], 2)

    def test_non_studio_records_and_manifest_are_unchanged(self):
        rows = [
            {'instruction': '第一個問題', 'output': '這是第一個答覆。',
             'metadata': {'note': PRIVATE_TEXT}, 'untrusted_top_level': PRIVATE_TEXT},
            {'instruction': '第二個問題', 'output': '這是第二個答覆。'},
        ]
        path = self.source(rows, name='ordinary.jsonl')
        folder = self.cli('ordinary', '--input', str(path), '--reviewed')
        manifest = prep.verify(folder)
        self.assertNotIn('studio', manifest)
        self.assertEqual(set(manifest['sources'][0]), {'file', 'rows', 'sha256'})
        self.assertEqual(manifest['counts'], {'sampled': 2, 'accepted': 2})
        for record in self.records(folder):
            self.assertEqual(set(record), {'id', 'family_id', 'source', 'row', 'messages'})
            self.assertNotIn(PRIVATE_TEXT, json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    unittest.main()
