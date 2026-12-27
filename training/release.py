"""Verify and approve the reviewed SFT Studio canary/release provenance chain.

The verifier is intentionally offline and uses only KAI's local modules plus the
Python standard library.  It checks artifact hashes and human-review records; it
does not reload model weights or replace the evaluation protocol.  An approved
receipt is written last as the release commit marker and is never overwritten.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys

from . import prepare_sft as prep

EXPORT_SCHEMA = 'kai_sft_export_v3'
RECEIPT_SCHEMA = 'kai_sft_release_receipt_v1'
EVAL_SEAL_SCHEMA = 'kai_sft_eval_seal_v1'
CANARY_ROWS = 2
MAX_JSON_BYTES = 1024 * 1024
MAX_PAYLOAD_BYTES = 20_000_000
SHA256 = re.compile(r'[a-f0-9]{64}')


def file_hash(path):
    return prep.file_hash(path)


def _regular_file(path, name):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'{name} must be a regular file: {path}')
    return path


def _read_json(path, name, *, limit=MAX_JSON_BYTES):
    path = _regular_file(path, name)
    if path.stat().st_size > limit:
        raise ValueError(f'{name} is too large')
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, RecursionError) as error:
        raise ValueError(f'Invalid {name}') from error


def _safe_label(value, name):
    if (not isinstance(value, str) or not value.strip() or len(value) > 200
            or prep.CONTROL.search(value) or prep.PRIVATE.search(value)):
        raise ValueError(f'Invalid {name}')
    return value


def _now():
    return datetime.now(timezone.utc).isoformat()


def evaluation_protocol(*, max_new_tokens, profile):
    from evaluation.benchmarks.sft import cases

    items = list(cases())
    return {
        'schema': EVAL_SEAL_SCHEMA,
        'benchmark_sha256': prep.digest(items),
        'case_ids': [request['id'] for request, _ in items],
        'seed': 42,
        'decoding': 'greedy',
        'enable_thinking': False,
        'max_new_tokens': max_new_tokens,
        'profile': profile,
    }


def write_evaluation_seal(path, protocol):
    """Write a new protocol seal without inference; existing seals are immutable."""
    if protocol.get('schema') != EVAL_SEAL_SCHEMA:
        raise ValueError('Invalid evaluation protocol')
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f'Evaluation seal already exists: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(protocol, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def load_evaluation_seal(path, protocol):
    seal = _read_json(path, 'evaluation seal')
    if seal != protocol:
        raise ValueError('Evaluation seal does not match the requested protocol')
    return {'sha256': file_hash(path), 'protocol': seal}


def verify_canary_export(path):
    """Validate the exact two-conversation reviewed export used for the canary."""
    path = _regular_file(path, 'Studio export')
    manifest_path = _regular_file(path.with_name(path.name + '.manifest.json'), 'Studio export manifest')
    manifest = _read_json(manifest_path, 'Studio export manifest')
    if not isinstance(manifest, dict) or manifest.get('schema') != EXPORT_SCHEMA:
        raise ValueError('Expected a kai_sft_export_v3 manifest')
    prompt_version = manifest.get('prompt_version')
    if manifest.get('pipeline_version') != 3 or type(prompt_version) is not int or prompt_version not in (3, 4):
        raise ValueError('Canary export must use pipeline 3 and a supported prompt version')
    if manifest.get('mixed_provenance') is not False:
        raise ValueError('Canary export must have strict, unmixed provenance')
    fingerprint = manifest.get('config_fingerprint')
    if (not isinstance(fingerprint, str) or SHA256.fullmatch(fingerprint) is None
            or manifest.get('current_config_fingerprint') != fingerprint
            or manifest.get('session_config_fingerprints') != [fingerprint]):
        raise ValueError('Canary export has inconsistent configuration provenance')
    gate = manifest.get('quality_gate')
    if not isinstance(gate, dict) or gate.get('passed') is not True or gate.get('issues') != []:
        raise ValueError('Canary export quality gate has not passed')
    policy = gate.get('policy')
    if (not isinstance(policy, dict)
            or isinstance(policy.get('min_families'), bool)
            or not isinstance(policy.get('min_families'), int)
            or policy.get('min_families', 0) < 2
            or isinstance(policy.get('max_family_share'), bool)
            or not isinstance(policy.get('max_family_share'), (int, float))
            or (isinstance(policy.get('max_family_share'), float)
                and not math.isfinite(policy['max_family_share']))
            or not 0.0 < policy.get('max_family_share') <= 0.5
            or isinstance(policy.get('max_repeated_assistant_turns'), bool)
            or not isinstance(policy.get('max_repeated_assistant_turns'), int)
            or policy.get('max_repeated_assistant_turns', 0) != 0):
        raise ValueError('Canary export quality policy is too permissive')
    if type(manifest.get('rows')) is not int or manifest['rows'] != CANARY_ROWS:
        raise ValueError(f'Canary export must contain exactly {CANARY_ROWS} rows')
    payload_sha256 = manifest.get('sha256')
    if not isinstance(payload_sha256, str) or SHA256.fullmatch(payload_sha256) is None:
        raise ValueError('Invalid canary export payload checksum')
    if file_hash(path) != payload_sha256:
        raise ValueError('Canary export payload checksum mismatch')
    reviewers = manifest.get('reviewers')
    if not isinstance(reviewers, list) or not reviewers:
        raise ValueError('Canary export has no reviewers')
    for reviewer in reviewers:
        _safe_label(reviewer, 'export reviewer')
    if len(reviewers) != len(set(reviewers)):
        raise ValueError('Canary export reviewers must be unique')

    if path.stat().st_size > MAX_PAYLOAD_BYTES:
        raise ValueError('Canary export is too large')
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except (OSError, UnicodeError) as error:
        raise ValueError('Invalid canary export payload') from error
    if len(lines) != CANARY_ROWS or any(not line.strip() for line in lines):
        raise ValueError('Canary export row count does not match manifest')
    session_ids, family_ids, run_ids = set(), set(), set()
    row_reviewers = set()
    family_counts = Counter()
    try:
        rows = [json.loads(line) for line in lines]
    except (ValueError, RecursionError) as error:
        raise ValueError('Invalid canary export row') from error
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('messages'), list):
            raise ValueError('Invalid canary export row')
        try:
            prep.messages(row)
        except ValueError as error:
            raise ValueError('Invalid canary export messages') from error
        if any(not isinstance(message, dict) or set(message) != {'role', 'content'}
               for message in row['messages']):
            raise ValueError('Canary messages must contain only role and content')
        metadata = row.get('metadata')
        if not isinstance(metadata, dict):
            raise ValueError('Canary row is missing Studio metadata')
        if any(metadata.get(name) in (None, '', {}, []) for name in prep.STUDIO_REQUIRED_V3):
            raise ValueError('Canary row has incomplete Studio lineage')
        if type(metadata.get('pipeline_version')) is not int or metadata['pipeline_version'] != 3 \
                or type(metadata.get('prompt_version')) is not int or metadata['prompt_version'] != prompt_version:
            raise ValueError('Canary row has inconsistent pipeline or prompt version')
        if metadata.get('config_fingerprint') != fingerprint:
            raise ValueError('Canary row configuration provenance does not match manifest')
        family_id = _safe_label(row.get('family_id'), 'canary family_id')
        if family_id != metadata.get('family_id'):
            raise ValueError('Canary family_id does not match row metadata')
        session_id = _safe_label(metadata.get('session_id'), 'canary session_id')
        run_id = _safe_label(metadata.get('run_id'), 'canary run_id')
        reviewer = _safe_label(metadata.get('reviewer'), 'canary reviewer')
        if session_id in session_ids:
            raise ValueError('Duplicate canary session_id')
        session_ids.add(session_id)
        family_ids.add(family_id)
        family_counts[family_id] += 1
        run_ids.add(run_id)
        row_reviewers.add(reviewer)
    if row_reviewers != set(reviewers):
        raise ValueError('Canary reviewers do not match the exported rows')
    if len(family_ids) < 2:
        raise ValueError('Canary requires at least two independent families')
    if max(family_counts.values()) / CANARY_ROWS > 0.5:
        raise ValueError('Canary family concentration is too high')

    runs = manifest.get('runs')
    if not isinstance(runs, list) or len(runs) != len(run_ids):
        raise ValueError('Canary export has incomplete run provenance')
    seen_runs = set()
    for run in runs:
        if not isinstance(run, dict):
            raise ValueError('Invalid canary run provenance')
        run_id = _safe_label(run.get('run_id'), 'canary run_id')
        if run_id in seen_runs or run_id not in run_ids:
            raise ValueError('Canary run provenance does not match exported rows')
        seen_runs.add(run_id)
        if run.get('status') != 'completed' or run.get('pipeline_version') != 3 \
                or type(run.get('prompt_version')) is not int or run.get('prompt_version') != prompt_version \
                or run.get('config_fingerprint') != fingerprint:
            raise ValueError('Canary run provenance is incomplete or incompatible')
        code_sha256 = run.get('code_sha256')
        if not isinstance(code_sha256, str) or SHA256.fullmatch(code_sha256) is None:
            raise ValueError('Invalid canary run code fingerprint')

    from sft_studio.quality import analyze, quality_gate
    sessions = [{
        'id': row['metadata']['session_id'],
        'family_id': row['family_id'],
        'scenario_id': row['metadata']['scenario_id'],
        'status': 'approved',
        'messages': row['messages'],
        'metadata': row['metadata'],
    } for row in rows]
    report = analyze(sessions, include_pairs=False)
    expected_gate = quality_gate(
        report, min_families=policy['min_families'],
        max_family_share=policy['max_family_share'],
        max_repeated_assistant_turns=policy['max_repeated_assistant_turns'],
    )
    if gate != expected_gate:
        raise ValueError('Canary quality gate does not match the exported payload')
    return {
        'payload_sha256': payload_sha256,
        'manifest_sha256': file_hash(manifest_path),
        'rows': CANARY_ROWS,
        'session_ids': sorted(session_ids),
        'family_ids': sorted(family_ids),
        'run_ids': sorted(run_ids),
        'reviewers': sorted(reviewers),
        'quality_gate': gate,
    }


def prepared_info(folder):
    """Verify reviewed prepared splits and return their portable lineage binding."""
    folder = Path(folder)
    try:
        manifest = prep.verify(folder, jobs=1)
    except (KeyError, TypeError, IndexError, json.JSONDecodeError) as error:
        raise ValueError('Invalid prepared SFT manifest') from error
    if not isinstance(manifest, dict) or manifest.get('review_required'):
        raise ValueError('Release requires reviewed train/validation splits')
    sources = manifest.get('sources')
    if not isinstance(sources, list):
        raise ValueError('Prepared data has no source lineage')
    studio = manifest.get('studio')
    exports = [source['studio_export'] for source in sources
               if isinstance(source, dict) and 'studio_export' in source]
    if not isinstance(studio, dict) or not exports:
        raise ValueError('Prepared data has no Studio lineage')
    return {
        'manifest_sha256': file_hash(folder / 'manifest.json'),
        'studio': studio,
        'studio_exports': exports,
        'accepted': manifest['counts']['accepted'],
        'source_count': len(sources),
    }


def public_prepared_info(info):
    return {key: info[key] for key in ('manifest_sha256', 'studio', 'studio_exports')}


def _matches_training_lineage(lineage, prepared):
    """Accept the trainer's key and the original public spelling, never both."""
    public = public_prepared_info(prepared)
    if lineage == public:
        return True
    public['prepared_manifest_sha256'] = public.pop('manifest_sha256')
    return lineage == public


def verify_prepared_data(full_run, prepared_data):
    """Bind an evaluation to the exact prepared manifest recorded by training."""
    info = prepared_info(prepared_data)
    run = _read_json(Path(full_run) / 'run.json', 'training run.json')
    if not isinstance(run, dict) or not isinstance(run.get('signature'), dict):
        raise ValueError('Invalid training run manifest')
    lineage = run['signature'].get('data_lineage')
    if run['signature'].get('method') != 'full' or run['signature'].get('stage') != 'sft':
        raise ValueError('Expected a full SFT training run')
    if not _matches_training_lineage(lineage, info):
        raise ValueError('Prepared data does not match the training run lineage')
    return info


def verify_prepared_canary(folder, export):
    info = prepared_info(folder)
    expected_export = {
        'schema': EXPORT_SCHEMA,
        'manifest_sha256': export['manifest_sha256'],
        'payload_sha256': export['payload_sha256'],
        'rows': export['rows'],
        'mixed_provenance': False,
        'quality_gate_passed': True,
    }
    if info['studio'].get('rows') != export['rows']:
        raise ValueError('Prepared row count does not match canary export')
    if info['accepted'] != export['rows'] or info['source_count'] != 1:
        raise ValueError('Canary prepared data must contain only the two exported conversations')
    if info['studio'].get('export_schemas') != [EXPORT_SCHEMA]:
        raise ValueError('Prepared data is not exclusively kai_sft_export_v3')
    if info['studio_exports'] != [expected_export]:
        raise ValueError('Prepared data does not match the canary export')
    return info


def verify_training(folder, prepared):
    folder = Path(folder)
    run = _read_json(folder / 'run.json', 'training run.json')
    summary = _read_json(folder / 'summary.json', 'training summary.json')
    if not isinstance(run, dict) or not isinstance(summary, dict):
        raise ValueError('Invalid training manifests')
    signature = run.get('signature')
    if not isinstance(signature, dict) or signature.get('method') != 'full' \
            or signature.get('stage') != 'sft':
        raise ValueError('Expected a completed full SFT run')
    if not _matches_training_lineage(signature.get('data_lineage'), prepared):
        raise ValueError('Training lineage does not match prepared data')
    if summary.get('format') != 'kai-full-text-v1' or summary.get('training_complete') is not True \
            or type(summary.get('step')) is not int or summary['step'] <= 0:
        raise ValueError('Training run is incomplete')
    checkpoint = _regular_file(folder / 'checkpoint.pt', 'training checkpoint')
    checkpoint_sha256 = summary.get('checkpoint_sha256')
    if checkpoint_sha256 != file_hash(checkpoint):
        raise ValueError('Training checkpoint checksum mismatch')
    return {
        'run_sha256': file_hash(folder / 'run.json'),
        'summary_sha256': file_hash(folder / 'summary.json'),
        'checkpoint_sha256': checkpoint_sha256,
        'step': summary['step'],
        'data_lineage': signature['data_lineage'],
    }


def _verify_evaluation_seal(folder, config):
    seal_path = _regular_file(Path(folder) / 'seal.json', 'evaluation seal')
    seal = _read_json(seal_path, 'evaluation seal')
    recorded = config.get('evaluation_seal')
    if not isinstance(recorded, dict) or recorded.get('sha256') != file_hash(seal_path):
        raise ValueError('Evaluation seal checksum mismatch')
    if seal.get('schema') != EVAL_SEAL_SCHEMA or recorded.get('protocol') != seal:
        raise ValueError('Evaluation seal does not match the run configuration')
    expected = evaluation_protocol(max_new_tokens=config.get('max_new_tokens'),
                                   profile=config.get('profile'))
    if type(config.get('max_new_tokens')) is not int or config['max_new_tokens'] <= 0:
        raise ValueError('Invalid evaluation token limit')
    if config.get('seed') != 42 or config.get('decoding') != 'greedy' \
            or config.get('enable_thinking') is not False:
        raise ValueError('Evaluation configuration does not match the sealed protocol')
    if seal != expected:
        raise ValueError('Evaluation protocol does not match the current benchmark')
    if config.get('benchmark_sha256') != expected['benchmark_sha256']:
        raise ValueError('Evaluation benchmark checksum mismatch')
    return {'sha256': recorded['sha256'], 'protocol': seal}


def verify_evaluation(folder, training, prepared):
    from evaluation import sft as eval_sft

    folder = Path(folder)
    config = _read_json(folder / 'config.json', 'evaluation config.json')
    summary = _read_json(folder / 'summary.json', 'evaluation summary.json')
    if not isinstance(config, dict) or not isinstance(summary, dict):
        raise ValueError('Invalid evaluation manifests')
    if config.get('variants') != ['base', 'full']:
        raise ValueError('Canary evaluation must contain paired base/full variants')
    engine = config.get('engine')
    full_checkpoint = engine.get('full_checkpoint') if isinstance(engine, dict) else None
    if not isinstance(full_checkpoint, dict) \
            or full_checkpoint.get('stage') != 'sft' \
            or full_checkpoint.get('step') != training['step'] \
            or full_checkpoint.get('checkpoint_sha256') != training['checkpoint_sha256'] \
            or full_checkpoint.get('data_lineage') != training['data_lineage']:
        raise ValueError('Evaluation checkpoint lineage does not match training')
    if config.get('prepared_data') != public_prepared_info(prepared):
        raise ValueError('Evaluation prepared-data lineage does not match')
    seal = _verify_evaluation_seal(folder, config)

    review_path = _regular_file(folder / 'review.jsonl', 'evaluation review.jsonl')
    if review_path.stat().st_size > MAX_PAYLOAD_BYTES:
        raise ValueError('Evaluation review is too large')
    try:
        records = eval_sft.load_records(folder, config)
        reviewed = eval_sft.checked_review(folder, records, require_labels=True)
        expected_metrics = {
            name: eval_sft.summarize(list(items.values())) for name, items in records.items()
        }
    except (KeyError, TypeError, IndexError, json.JSONDecodeError) as error:
        raise ValueError('Invalid evaluation artifacts') from error
    if not reviewed:
        raise ValueError('Evaluation review is empty')
    if summary.get('metrics') != expected_metrics:
        raise ValueError('Evaluation summary metrics do not match the reviewed cases')
    return {
        'config_sha256': file_hash(folder / 'config.json'),
        'summary_sha256': file_hash(folder / 'summary.json'),
        'review_sha256': file_hash(review_path),
        'reviewed_rows': reviewed,
        'evaluation_seal': seal,
    }


def verify_chain(export, prepared, training, evaluation):
    export_info = verify_canary_export(export)
    prepared = verify_prepared_canary(prepared, export_info)
    training_info = verify_training(training, prepared)
    evaluation_info = verify_evaluation(evaluation, training_info, prepared)
    return {
        'export': export_info,
        'prepared': public_prepared_info(prepared),
        'training': training_info,
        'evaluation': evaluation_info,
    }


def write_receipt(output, chain, *, reviewer):
    reviewer = _safe_label(reviewer, 'release reviewer')
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Release receipt already exists: {output}')
    receipt = {
        'schema': RECEIPT_SCHEMA,
        'created_at': _now(),
        'decision': 'approved',
        'reviewer': reviewer,
        'chain': chain,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode()
    descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return receipt


def verify_receipt(path, chain):
    receipt = _read_json(path, 'release receipt')
    if not isinstance(receipt, dict) or receipt.get('schema') != RECEIPT_SCHEMA:
        raise ValueError('Invalid release receipt schema')
    if receipt.get('decision') != 'approved':
        raise ValueError('Release receipt is not approved')
    _safe_label(receipt.get('reviewer'), 'release reviewer')
    created_at = receipt.get('created_at')
    if not isinstance(created_at, str):
        raise ValueError('Invalid release receipt timestamp')
    try:
        datetime.fromisoformat(created_at.replace('Z', '+00:00'))
    except ValueError as error:
        raise ValueError('Invalid release receipt timestamp') from error
    if receipt.get('chain') != chain:
        raise ValueError('Release receipt does not match the current artifact chain')
    return receipt


def _chain_args(parser):
    parser.add_argument('--export', type=Path, required=True, help='reviewed kai_sft_export_v3 JSONL')
    parser.add_argument('--prepared', type=Path, required=True, help='reviewed prepared SFT directory')
    parser.add_argument('--training', type=Path, required=True, help='completed full SFT run directory')
    parser.add_argument('--evaluation', type=Path, required=True, help='completed evaluation directory')


def main(argv=None):
    parser = argparse.ArgumentParser(prog='kai release', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    verify = commands.add_parser('verify', help='verify the chain without approving release')
    _chain_args(verify)
    approve = commands.add_parser('approve', help='write a new approved release receipt')
    _chain_args(approve)
    approve.add_argument('--output', type=Path, required=True, help='new release receipt JSON')
    approve.add_argument('--reviewer', required=True, help='human release reviewer label')
    check = commands.add_parser('check', help='require a valid approved receipt for this chain')
    _chain_args(check)
    check.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        chain = verify_chain(args.export, args.prepared, args.training, args.evaluation)
        if args.command == 'approve':
            receipt = write_receipt(args.output, chain, reviewer=args.reviewer)
        elif args.command == 'check':
            receipt = verify_receipt(args.receipt, chain)
        else:
            receipt = None
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(receipt or chain, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
