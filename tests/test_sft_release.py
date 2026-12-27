"""Offline canary/release provenance tests; no provider calls or model loading."""
from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation import sft
from sft_studio import PIPELINE_VERSION, PROMPT_VERSION
from sft_studio.config import fingerprint
from sft_studio.pipeline import export_approved, generate_session
from sft_studio.providers import create_provider
from sft_studio.quality import analyze, quality_gate
from sft_studio.store import Store
from tests.test_sft_eval import Engine, MockTorch
from tests.test_sft_studio import (
    FAKE_SECRETS, character, gemini_raw, openai_raw, test_config as studio_config,
)
from training import prepare_sft as prep
from training import release


CONFIG_FINGERPRINT = 'a' * 64


def row(index):
    family = f'family-{index}'
    metadata = {
        'session_id': f'session-{index}',
        'scenario_id': f'scenario-{index}',
        'family_id': family,
        'run_id': f'run-{index}',
        'run_key': f'run-key-{index}',
        'root_run_key': f'root-run-key-{index}',
        'pipeline_version': 3,
        'prompt_version': 3,
        'config_fingerprint': CONFIG_FINGERPRINT,
        'scenario_sha256': f'{index + 11:064x}',
        'card_fingerprint': f'{index + 31:064x}',
        'reviewer': 'alice' if index == 0 else 'bob',
        'reviewed_at': '2026-01-02T03:04:05+00:00',
        'generator': {'provider': 'mistral', 'model': 'mistral-large-4'},
        'user_simulator': {'provider': 'mistral', 'model': 'mistral-5-flash'},
    }
    return {
        'family_id': family,
        'messages': [
            {'role': 'user', 'content': f'請看第{index}題。'},
            {'role': 'assistant', 'content': f'這是第{index}個答覆。'},
        ],
        'metadata': metadata,
    }


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix='kai-release-')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.export = self.root / 'export.jsonl'
        rows = [row(i) for i in range(2)]
        self.export.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in rows),
                               encoding='utf-8')
        quality_sessions = [{
            'id': item['metadata']['session_id'],
            'family_id': item['family_id'],
            'scenario_id': item['metadata']['scenario_id'],
            'status': 'approved',
            'messages': item['messages'],
            'metadata': item['metadata'],
        } for item in rows]
        gate = quality_gate(analyze(quality_sessions, include_pairs=False),
                            min_families=2, max_family_share=0.5,
                            max_repeated_assistant_turns=0)
        self.manifest = self.export.with_name(self.export.name + '.manifest.json')
        self.manifest.write_text(json.dumps({
            'schema': 'kai_sft_export_v3',
            'pipeline_version': 3,
            'prompt_version': 3,
            'config_fingerprint': CONFIG_FINGERPRINT,
            'current_config_fingerprint': CONFIG_FINGERPRINT,
            'session_config_fingerprints': [CONFIG_FINGERPRINT],
            'sha256': prep.file_hash(self.export),
            'rows': 2,
            'mixed_provenance': False,
            'quality_gate': gate,
            'reviewers': ['alice', 'bob'],
            'runs': [{
                'run_id': f'run-{index}',
                'status': 'completed',
                'pipeline_version': 3,
                'prompt_version': 3,
                'config_fingerprint': CONFIG_FINGERPRINT,
                'code_sha256': f'{index + 51:064x}',
            } for index in range(2)],
        }), encoding='utf-8')
        self.prepared = self.root / 'prepared'
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            prep.main(['--input', str(self.export), '--output', str(self.prepared), '--reviewed'])
        self.prepared_info = release.prepared_info(self.prepared)
        self.training = self.root / 'training'
        self.training.mkdir()
        (self.training / 'checkpoint.pt').write_bytes(b'fixture-checkpoint')
        (self.training / 'run.json').write_text(json.dumps({
            'signature': {
                'method': 'full',
                'stage': 'sft',
                'data_lineage': release.public_prepared_info(self.prepared_info),
            },
        }), encoding='utf-8')
        (self.training / 'summary.json').write_text(json.dumps({
            'format': 'kai-full-text-v1',
            'training_complete': True,
            'step': 1,
            'checkpoint_sha256': prep.file_hash(self.training / 'checkpoint.pt'),
        }), encoding='utf-8')
        self.evaluation = self.root / 'evaluation'
        self.evaluation.mkdir()
        protocol = release.evaluation_protocol(max_new_tokens=96, profile=None)
        release.write_evaluation_seal(self.evaluation / 'seal.json', protocol)
        (self.evaluation / 'config.json').write_text(json.dumps({
            'engine': {'full_checkpoint': {
                'stage': 'sft',
                'step': 1,
                'checkpoint_sha256': prep.file_hash(self.training / 'checkpoint.pt'),
                'data_lineage': release.public_prepared_info(self.prepared_info),
            }},
            'prepared_data': release.public_prepared_info(self.prepared_info),
            'variants': ['base', 'full'],
            'benchmark_sha256': protocol['benchmark_sha256'],
            'max_new_tokens': 96,
            'profile': None,
            'seed': 42,
            'decoding': 'greedy',
            'enable_thinking': False,
            'evaluation_seal': {
                'sha256': prep.file_hash(self.evaluation / 'seal.json'),
                'protocol': protocol,
            },
        }), encoding='utf-8')
        for variant in ('base', 'full'):
            target = self.evaluation / variant / 'cases'
            target.mkdir(parents=True)
            for i, (question, _) in enumerate(sft.cases()):
                result = {
                    'id': question['id'],
                    'answers': ['測'] * len(question['turns']),
                    'calls': [{'stop': 'eos'} for _ in question['turns']],
                    'likelihood': None,
                }
                (target / f'{i:03}.json').write_text(
                    json.dumps(result, ensure_ascii=False), encoding='utf-8')
        config = json.loads((self.evaluation / 'config.json').read_text(encoding='utf-8'))
        records = sft.load_records(self.evaluation, config)
        review_rows = []
        for _, item in sft.review_items(records):
            item['labels'] = {side: item['choices'][0] for side in ('A', 'B')}
            review_rows.append(item)
        (self.evaluation / 'review.jsonl').write_text(
            ''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in review_rows),
            encoding='utf-8')
        reviewed = sft.checked_review(self.evaluation, records, require_labels=True)
        (self.evaluation / 'summary.json').write_text(json.dumps({
            'metrics': {name: sft.summarize(list(items.values())) for name, items in records.items()},
        }), encoding='utf-8')
        self.reviewed_rows = reviewed

    def chain(self):
        return release.verify_chain(self.export, self.prepared, self.training, self.evaluation)

    def test_verify_chain_binds_two_conversations(self):
        chain = self.chain()
        self.assertEqual(chain['export']['rows'], 2)
        self.assertEqual(chain['export']['family_ids'], ['family-0', 'family-1'])
        self.assertEqual(chain['prepared']['studio']['rows'], 2)
        self.assertEqual(chain['evaluation']['reviewed_rows'], self.reviewed_rows)

    def test_actual_trainer_manifest_key_is_bound_to_one_hash(self):
        path = self.training / 'run.json'
        run = json.loads(path.read_text())
        lineage = run['signature']['data_lineage']
        lineage['prepared_manifest_sha256'] = lineage.pop('manifest_sha256')
        path.write_text(json.dumps(run))
        config_path = self.evaluation / 'config.json'
        config = json.loads(config_path.read_text())
        config['engine']['full_checkpoint']['data_lineage'] = lineage
        config_path.write_text(json.dumps(config))
        self.assertEqual(release.verify_prepared_data(self.training, self.prepared), self.prepared_info)
        self.chain()
        for changes in (dict(prepared_manifest_sha256='0' * 64),
                        dict(manifest_sha256=lineage['prepared_manifest_sha256'])):
            run['signature']['data_lineage'] = dict(lineage, **changes)
            path.write_text(json.dumps(run))
            with self.assertRaisesRegex(ValueError, 'lineage'):
                release.verify_prepared_data(self.training, self.prepared)
            with self.assertRaisesRegex(ValueError, 'lineage'):
                self.chain()

    def test_real_studio_export_manifest_is_accepted(self):
        from sft_studio.config import DEFAULT_SCENARIOS

        config = studio_config()

        def transport(url, headers, payload, timeout):
            if 'openai.test' in url:
                turn = sum(message['role'] == 'assistant' for message in payload['messages']) + 1
                speaker = '星野' if '星野' in json.dumps(payload, ensure_ascii=False) else '阿嵐'
                return openai_raw(f'{speaker}給出第{turn}輪回覆。')
            prompt = payload['contents'][-1]['parts'][0]['text']
            turn = prompt.count('KAI：')
            allow_end = '如果目前已經自然告一段落' in prompt
            if allow_end and turn >= 2:
                return gemini_raw('[END]')
            return gemini_raw(f'使用者補充第{turn + 1}個新線索。')

        generator = create_provider(config.generator, config, FAKE_SECRETS, transport=transport)
        simulator = create_provider(config.user_simulator, config, FAKE_SECRETS, transport=transport)
        repo = self.root / 'repo'
        repo.mkdir()
        with Store(':memory:') as store:
            run_id = store.create_run(
                config=config.raw, character=character(), scenarios=DEFAULT_SCENARIOS[:2],
                selection={}, plan={}, pipeline_version=PIPELINE_VERSION,
                prompt_version=PROMPT_VERSION, config_fingerprint=fingerprint(config, character()),
                code_sha256={},
            )
            store.finish_run(run_id, 'completed', {})
            for index, item in enumerate(DEFAULT_SCENARIOS[:2]):
                result = generate_session(
                    config, character(), item, generator=generator, simulator=simulator,
                    store=store, secrets=FAKE_SECRETS, run_id=run_id,
                )
                self.assertEqual(result['status'], 'generated')
                store.set_review(result['session']['id'], 'approved', reviewer=f'reviewer-{index}')
            output = self.root / 'real-export.jsonl'
            export_approved(
                store, output, config=config, character=character(), repo_root=repo,
                secrets=FAKE_SECRETS, min_families=2, max_family_share=0.5,
                max_repeated_assistant_turns=0,
            )
        info = release.verify_canary_export(output)
        self.assertEqual(info['rows'], 2)
        self.assertEqual(len(info['family_ids']), 2)

    def test_cli_verify_approve_and_check(self):
        args = [
            '--export', str(self.export), '--prepared', str(self.prepared),
            '--training', str(self.training), '--evaluation', str(self.evaluation),
        ]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(release.main(['verify', *args]), 0)
        receipt = self.root / 'cli-release.json'
        with redirect_stdout(io.StringIO()):
            self.assertEqual(release.main([
                'approve', *args, '--output', str(receipt), '--reviewer', 'cli-human',
            ]), 0)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(release.main(['check', *args, '--receipt', str(receipt)]), 0)

    def test_receipt_is_exclusive_and_check_detects_tampering(self):
        chain = self.chain()
        receipt_path = self.root / 'release.json'
        receipt = release.write_receipt(receipt_path, chain, reviewer='release-human')
        self.assertEqual(receipt['decision'], 'approved')
        self.assertEqual(release.verify_receipt(receipt_path, chain), receipt)
        with self.assertRaises(FileExistsError):
            release.write_receipt(receipt_path, chain, reviewer='other-human')

        review_path = self.evaluation / 'review.jsonl'
        review_rows = [json.loads(line) for line in review_path.read_text(encoding='utf-8').splitlines()]
        review_rows[0]['labels']['A'] = None
        review_path.write_text(
            ''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in review_rows),
            encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'unreviewed labels'):
            self.chain()
        changed = copy.deepcopy(chain)
        changed['evaluation']['review_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'does not match'):
            release.verify_receipt(receipt_path, changed)

    def test_checkpoint_tampering_is_rejected(self):
        chain = self.chain()
        (self.training / 'checkpoint.pt').write_bytes(b'tampered-checkpoint')
        with self.assertRaisesRegex(ValueError, 'checkpoint checksum mismatch'):
            self.chain()
        self.assertNotEqual(chain['training']['checkpoint_sha256'],
                            prep.file_hash(self.training / 'checkpoint.pt'))

    def test_canary_rejects_mixed_failed_gate_and_payload_tampering(self):
        original = json.loads(self.manifest.read_text(encoding='utf-8'))
        for name, update, message in (
            ('mixed', {'mixed_provenance': True}, 'strict, unmixed'),
            ('gate', {'quality_gate': {'passed': False}}, 'quality gate has not passed'),
            ('policy', {'quality_gate': {'passed': True, 'issues': [], 'policy': {
                'min_families': 1, 'max_family_share': 1.0, 'max_repeated_assistant_turns': 0,
                'blocking_quality_flags': [],
            }}}, 'policy is too permissive'),
        ):
            with self.subTest(name=name):
                value = copy.deepcopy(original)
                value.update(update)
                self.manifest.write_text(json.dumps(value), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, message):
                    release.verify_canary_export(self.export)
        self.manifest.write_text(json.dumps(original), encoding='utf-8')
        with self.export.open('a', encoding='utf-8') as stream:
            stream.write('\n')
        with self.assertRaisesRegex(ValueError, 'payload checksum mismatch'):
            release.verify_canary_export(self.export)

    def test_canary_requires_two_independent_families(self):
        rows = [json.loads(line) for line in self.export.read_text(encoding='utf-8').splitlines()]
        rows[1]['family_id'] = rows[1]['metadata']['family_id'] = rows[0]['family_id']
        self.export.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in rows),
                               encoding='utf-8')
        manifest = json.loads(self.manifest.read_text(encoding='utf-8'))
        manifest['sha256'] = prep.file_hash(self.export)
        self.manifest.write_text(json.dumps(manifest), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'two independent families'):
            release.verify_canary_export(self.export)

    def test_canary_rejects_additional_prepared_sources(self):
        extra = self.root / 'extra.jsonl'
        extra.write_text(json.dumps({
            'family_id': 'extra-family',
            'messages': [
                {'role': 'user', 'content': '請解釋這段額外資料。'},
                {'role': 'assistant', 'content': '這是額外來源。'},
            ],
        }, ensure_ascii=False) + '\n', encoding='utf-8')
        mixed = self.root / 'mixed-prepared'
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            prep.main(['--input', str(self.export), str(extra), '--output', str(mixed), '--reviewed'])
        with self.assertRaisesRegex(ValueError, 'only the two exported conversations'):
            release.verify_prepared_canary(mixed, release.verify_canary_export(self.export))

    def test_canary_rejects_reviewer_and_quality_gate_mismatches(self):
        original = json.loads(self.manifest.read_text(encoding='utf-8'))
        for name, update, message in (
            ('reviewers', {'reviewers': ['alice']}, 'reviewers do not match'),
            ('gate', {'quality_gate': {'passed': True, 'issues': ['forged']}}, 'quality gate has not passed'),
        ):
            with self.subTest(name=name):
                value = copy.deepcopy(original)
                value.update(update)
                self.manifest.write_text(json.dumps(value), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, message):
                    release.verify_canary_export(self.export)
        self.manifest.write_text(json.dumps(original), encoding='utf-8')

    def test_evaluation_rejects_incomplete_labels_summary_and_case_tampering(self):
        review_path = self.evaluation / 'review.jsonl'
        original_review = review_path.read_text(encoding='utf-8')
        rows = [json.loads(line) for line in original_review.splitlines()]
        rows[0]['labels']['B'] = None
        review_path.write_text(
            ''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in rows), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'unreviewed labels'):
            self.chain()
        review_path.write_text(original_review, encoding='utf-8')

        summary_path = self.evaluation / 'summary.json'
        original_summary = summary_path.read_text(encoding='utf-8')
        summary = json.loads(original_summary)
        summary['metrics']['full']['exact'][0] += 1
        summary_path.write_text(json.dumps(summary), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'summary metrics do not match'):
            self.chain()
        summary_path.write_text(original_summary, encoding='utf-8')

        case_index = next(i for i, (_, grade) in enumerate(sft.cases()) if grade['kind'] != 'exact')
        case_path = self.evaluation / 'full' / 'cases' / f'{case_index:03}.json'
        original_case = case_path.read_text(encoding='utf-8')
        case = json.loads(original_case)
        case['answers'][-1] = '竄改'
        case_path.write_text(json.dumps(case, ensure_ascii=False), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Review questions or answers were modified'):
            self.chain()
        case_path.write_text(original_case, encoding='utf-8')

    def test_evaluation_seal_is_protocol_bound_and_immutable(self):
        path = self.root / 'protocol-seal.json'
        protocol = release.evaluation_protocol(max_new_tokens=96, profile=None)
        release.write_evaluation_seal(path, protocol)
        self.assertEqual(release.load_evaluation_seal(path, protocol)['protocol'], protocol)
        with self.assertRaises(FileExistsError):
            release.write_evaluation_seal(path, protocol)
        with self.assertRaisesRegex(ValueError, 'requested protocol'):
            release.load_evaluation_seal(
                path, release.evaluation_protocol(max_new_tokens=97, profile=None))

    def test_eval_write_seal_needs_no_torch_and_binds_resume(self):
        seal = self.root / 'eval-seal.json'
        output = self.root / 'eval-run'
        with redirect_stdout(io.StringIO()):
            sft.main(['--write-seal', str(seal), '--profile', 'quick'])
        self.assertTrue(seal.is_file())
        args = ['--output', str(output), '--full-run', 'fixture', '--seal', str(seal),
                '--profile', 'quick']
        with redirect_stdout(io.StringIO()), \
                patch.object(sft, 'HFEngine', side_effect=Engine), \
                patch.dict('sys.modules', {'torch': MockTorch()}):
            sft.main(args)
        config = json.loads((output / 'config.json').read_text(encoding='utf-8'))
        self.assertEqual(config['evaluation_seal']['protocol']['profile'], 'quick')
        self.assertEqual(config['evaluation_seal']['sha256'], prep.file_hash(output / 'seal.json'))


if __name__ == '__main__':
    unittest.main()
