"""Read SillyTavern-style V2/V3 cards and convert them to KAI scenarios.

This is a data importer, not a SillyTavern code copy. Prompt-override fields are
intentionally excluded; KAI's fixed policy remains authoritative.
"""
from __future__ import annotations

import base64
import binascii
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import zlib

from .config import _scenario, digest, load_workspace
from .guards import assert_no_secrets
from .injection import (
    high_risk, scan_scenario, scenario_review_digest, summarize, validate_scenario_security,
)
from .secrets import ROOT, external_path

PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
CARD_KEYS = ('chara', 'ccv3')
CORE_FIELDS = (
    'name', 'description', 'personality', 'scenario', 'first_mes',
    'creator', 'character_version', 'tags',
)
SAFE_SOURCE_METADATA = ('creator_notes', 'creation_date', 'modification_date', 'nickname')
UNSUPPORTED_FIELDS = (
    'alternate_greetings', 'character_book', 'assets', 'lorebook', 'world_book',
)
OVERRIDE_FIELDS = (
    'system_prompt', 'post_history_instructions', 'extensions', 'tools',
    'tool_permissions', 'permissions', 'commands',
)
CARD_SCHEMA = 'kai_character_v1'
NORMALIZATION_VERSION = 1
MAX_CARD_BYTES = 20_000_000
MAX_PNG_TEXT_CHUNKS = 128
MAX_FIELD_CHARS = 50_000
UTF8_BOM = b'\xef\xbb\xbf'


def _clean_payload(raw):
    raw = raw.strip(b'\x00 \t\r\n')
    if raw.startswith(UTF8_BOM):
        raw = raw[len(UTF8_BOM):].lstrip()
    return raw


def _json_payload(text):
    raw = _clean_payload(text)
    if not raw:
        raise ValueError('Empty character card payload')
    if not raw.startswith(b'{'):
        compact = b''.join(raw.split())
        try:
            raw = _clean_payload(base64.b64decode(compact, validate=True))
        except (binascii.Error, ValueError) as error:
            raise ValueError('Character card payload is neither JSON nor valid base64') from error
    if len(raw) > MAX_CARD_BYTES:
        raise ValueError('Decoded character card is too large')
    try:
        value = json.loads(raw.decode('utf-8-sig'))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError('Character card contains invalid JSON') from error
    if not isinstance(value, dict):
        raise ValueError('Character card JSON must be an object')
    return value


def _bounded_decompress(data, limit=MAX_CARD_BYTES):
    """Decompress with a hard output cap; never use unbounded flush()."""
    engine = zlib.decompressobj()
    try:
        # max_length is a real output bound. flush(length) is not a bound and is
        # deliberately avoided here.
        result = engine.decompress(data, int(limit) + 1)
    except zlib.error as error:
        raise ValueError(f'Invalid compressed character card: {error}') from error
    if len(result) > limit or engine.unconsumed_tail:
        raise ValueError('Decompressed character card exceeds the size limit')
    if not engine.eof or engine.unused_data:
        raise ValueError('Compressed character card is truncated or has trailing data')
    return result


def _png_chunks(blob):
    if not blob.startswith(PNG_SIGNATURE):
        raise ValueError('Not a PNG character card')
    offset = len(PNG_SIGNATURE)
    while offset + 12 <= len(blob):
        length = int.from_bytes(blob[offset:offset + 4], 'big')
        kind = blob[offset + 4:offset + 8]
        end = offset + 12 + length
        if end > len(blob):
            raise ValueError('Truncated PNG character card')
        data = blob[offset + 8:offset + 8 + length]
        expected = int.from_bytes(blob[offset + 8 + length:end], 'big')
        if (zlib.crc32(kind + data) & 0xffffffff) != expected:
            raise ValueError('PNG character card CRC mismatch')
        yield kind, data
        offset = end
        if kind == b'IEND':
            return
    raise ValueError('PNG character card has no IEND chunk')


def _png_text(kind, data, *, decompress_limit=MAX_CARD_BYTES):
    """Return (keyword, text bytes) for common PNG textual chunk encodings."""
    if kind == b'tEXt':
        keyword, separator, text = data.partition(b'\0')
        if not separator:
            raise ValueError('Invalid PNG tEXt chunk')
        return keyword.decode('latin-1'), text
    if kind == b'zTXt':
        keyword, separator, rest = data.partition(b'\0')
        if not separator or not rest or rest[0] != 0:
            raise ValueError('Unsupported PNG zTXt chunk')
        return keyword.decode('latin-1'), _bounded_decompress(rest[1:], decompress_limit)
    if kind == b'iTXt':
        keyword, separator, rest = data.partition(b'\0')
        if not separator or len(rest) < 2:
            raise ValueError('Invalid PNG iTXt chunk')
        compressed, method = rest[0], rest[1]
        rest = rest[2:]
        _language, separator, rest = rest.partition(b'\0')
        _translated, separator2, text = rest.partition(b'\0')
        if not separator or not separator2 or compressed not in (0, 1) or method != 0:
            raise ValueError('Unsupported PNG iTXt chunk')
        if compressed:
            text = _bounded_decompress(text, decompress_limit)
        return keyword.decode('latin-1'), text
    return None, None


def _from_png(blob):
    payloads = {}
    decompressed_total = 0
    text_chunks = 0
    try:
        for kind, data in _png_chunks(blob):
            if kind not in (b'tEXt', b'zTXt', b'iTXt'):
                continue
            text_chunks += 1
            if text_chunks > MAX_PNG_TEXT_CHUNKS:
                raise ValueError('PNG contains too many textual chunks')
            remaining = MAX_CARD_BYTES - decompressed_total
            if remaining <= 0:
                raise ValueError('PNG textual data exceeds the cumulative size limit')
            keyword, text = _png_text(kind, data, decompress_limit=remaining)
            decompressed_total += len(text)
            if decompressed_total > MAX_CARD_BYTES:
                raise ValueError('PNG textual data exceeds the cumulative size limit')
            if keyword in CARD_KEYS:
                payloads[keyword] = text
    except (ValueError, zlib.error) as error:
        raise ValueError(f'Invalid PNG character card: {error}') from error
    errors = []
    # Modern exports may contain both; prefer the native V3 payload.
    for keyword in ('ccv3', 'chara'):
        if keyword not in payloads:
            continue
        try:
            raw = _json_payload(payloads[keyword])
            return raw, ('v3' if keyword == 'ccv3' else 'v2')
        except ValueError as error:
            errors.append(str(error))
    raise ValueError('PNG has no readable chara/ccv3 card' + (': ' + '; '.join(errors) if errors else ''))


def read_card(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f'Character card is not a file: {path}')
    if path.stat().st_size > MAX_CARD_BYTES:
        raise ValueError('Character card is too large')
    blob = path.read_bytes()
    if blob.startswith(PNG_SIGNATURE):
        raw, version = _from_png(blob)
    else:
        raw = _json_payload(blob)
        spec = str(raw.get('spec', '')).casefold()
        version = 'v3' if 'v3' in spec or str(raw.get('spec_version', '')).startswith('3') else 'v2'
    data = raw.get('data') if isinstance(raw.get('data'), dict) else raw
    if not isinstance(data, dict) or not str(data.get('name', '')).strip():
        raise ValueError('Character card data.name is required')
    return {
        'raw': raw, 'data': data, 'version': version,
        'source_sha256': hashlib.sha256(blob).hexdigest(),
        'source_bytes': blob, 'source_name': path.name,
    }


def _field(data, name):
    value = data.get(name)
    if value is None or value == '':
        return None
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)
    if not isinstance(value, str):
        value = str(value)
    value = value.strip()
    if len(value) > MAX_FIELD_CHARS:
        raise ValueError(f'Character card field {name} is too large')
    if '\x00' in value:
        raise ValueError(f'Character card field {name} contains a null byte')
    return value or None


def _slug(name):
    value = re.sub(r'[^a-z0-9]+', '-', name.casefold()).strip('-')
    if value:
        return value[:48].strip('-')
    return 'character-' + hashlib.sha256(name.encode()).hexdigest()[:10]


def _empty(value):
    return value is None or value == '' or value == [] or value == {}


def _dropped_field(field):
    if field in OVERRIDE_FIELDS:
        return {'field': field, 'reason': 'prompt_or_tool_override', 'severity': 'high'}
    if field in UNSUPPORTED_FIELDS:
        return {'field': field, 'reason': 'unsupported_feature', 'severity': 'medium'}
    return {'field': field, 'reason': 'not_in_allowlist', 'severity': 'medium'}


def normalize_card(card, *, scenario_id=None, opening=None, user_goal=None,
                   include_examples=False, allow_unsupported=False,
                   allow_injection_risk=False, secrets=None):
    """Return a normalized scenario and a non-sensitive import report.

    Unsupported non-empty fields are never silently discarded. Callers must opt
    in explicitly, and the decision is preserved in both scenario and report.
    """
    data = card['data']
    name = _field(data, 'name')
    kept = []
    card_fields = {}
    for field in CORE_FIELDS:
        value = _field(data, field)
        if value is not None:
            card_fields[field] = value
            kept.append(field)
    if include_examples:
        examples = _field(data, 'mes_example')
        if examples:
            card_fields['mes_example'] = examples
            kept.append('mes_example')
    source_metadata = {}
    for field in SAFE_SOURCE_METADATA:
        value = _field(data, field)
        if value is not None:
            source_metadata[field] = value

    dropped = []
    for field in sorted(data):
        if field in kept or field in SAFE_SOURCE_METADATA:
            continue
        if field == 'mes_example' and not include_examples and not _empty(data.get(field)):
            dropped.append({'field': field, 'reason': 'examples_not_requested', 'severity': 'low'})
        elif not _empty(data.get(field)):
            dropped.append(_dropped_field(field))
    if dropped and not allow_unsupported:
        fields = ', '.join(item['field'] for item in dropped)
        raise ValueError(
            f'Character card has unsupported or disabled fields: {fields}. '
            'Review them and re-run with --allow-unsupported to explicitly drop them; '
            'the import report will preserve the decision.')

    card_fields['source_format'] = 'SillyTavern ' + card['version'].upper()
    if source_metadata:
        card_fields['source_metadata'] = source_metadata
    slug = _slug(name)
    setting = _field(data, 'scenario') or _field(data, 'description') or f'與{name}的互動場景。'
    result = {
        'id': scenario_id or slug + '-01',
        'family_id': slug,
        'character_card': card_fields,
        'setting': setting,
        'user_goal': (user_goal or '使用者與角色自然互動，並逐漸推進場景。').strip(),
        # first_mes belongs to the character; never mislabel it as the user's opening.
        'opening': (opening or '你好，我想和你聊聊。').strip(),
        'card_schema': CARD_SCHEMA,
        'normalization_version': NORMALIZATION_VERSION,
        'source_sha256': card['source_sha256'],
        'source_format': 'SillyTavern ' + card['version'].upper(),
        'card_fingerprint': card_fingerprint(card),
    }
    # Do not forward obvious credentials/private data from an untrusted card.
    from .guards import content_errors
    texts = list(card_fields.items()) + [
        ('setting', result['setting']), ('opening', result['opening']),
        ('user_goal', result['user_goal']),
    ]
    for label, value in texts:
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, sort_keys=True)
        reasons = content_errors(value)
        if reasons:
            raise ValueError(f'Character card field {label}: {", ".join(reasons)}')
    findings = scan_scenario(result)
    if high_risk(findings) and not allow_injection_risk:
        labels = summarize(findings)
        raise ValueError(
            'Character card contains high-risk prompt-injection indicators '
            f'({", ".join(item["rule"] for item in labels)}); review it and re-run with '
            '--allow-injection-risk only for an explicit adversarial test')
    result['security'] = {
        'prompt_injection_reviewed': bool(allow_injection_risk),
        'prompt_injection_reviewed_sha256': (
            scenario_review_digest(result) if allow_injection_risk else ''),
    }
    result['security'] = validate_scenario_security(result)
    findings = result['security']['prompt_injection_findings']
    report = {
        'schema': 'kai_card_import_v1',
        'normalization_version': NORMALIZATION_VERSION,
        'source_format': result['source_format'],
        'source_sha256': card['source_sha256'],
        'card_fingerprint': result['card_fingerprint'],
        'scenario_id': result['id'],
        'kept_fields': kept,
        'source_metadata_fields': sorted(source_metadata),
        'dropped_fields': dropped,
        'unsupported_fields_allowed': bool(allow_unsupported and dropped),
        'prompt_injection_findings': findings,
        'prompt_injection_summary': summarize(findings),
        'prompt_injection_reviewed': bool(allow_injection_risk),
        'created_at': datetime.now(timezone.utc).isoformat(),
    }
    result['import_report_sha256'] = digest(report)
    assert_no_secrets(result, secrets, 'character card import')
    return result, report


def card_to_scenario(card, *, scenario_id=None, opening=None, user_goal=None,
                     include_examples=False, allow_unsupported=False,
                     allow_injection_risk=False, secrets=None):
    scenario, _ = normalize_card(
        card, scenario_id=scenario_id, opening=opening, user_goal=user_goal,
        include_examples=include_examples, allow_unsupported=allow_unsupported,
        allow_injection_risk=allow_injection_risk, secrets=secrets,
    )
    return scenario


@contextmanager
def _workspace_lock(root):
    """Serialize importers across processes as well as threads on Linux."""
    path = root / '.import.lock'
    flags = os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0)
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, 'r+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_replace(path, content):
    with NamedTemporaryFile(dir=path.parent, prefix='.card-import-', delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        temporary.chmod(0o600)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _ensure_file(path, content):
    """Create a mode-0600 file once, or verify identical existing content."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Card artifact must be a regular file: {path}')
        if path.read_bytes() != content:
            raise ValueError(f'Card artifact already exists with different content: {path}')
        path.chmod(0o600)
        return False
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    _fsync_directory(path.parent)
    return True


def import_card(workspace, path, *, scenario_id=None, opening=None, user_goal=None,
                include_examples=False, allow_unsupported=False,
                allow_injection_risk=False, repo_root=ROOT, secrets=None):
    root = external_path(workspace, 'Workspace', repo_root=repo_root)
    card = read_card(path)
    assert_no_secrets(card['raw'], secrets, 'character card source')
    with _workspace_lock(root):
        _, _, scenarios = load_workspace(root)
        if any(row.get('source_sha256') == card['source_sha256'] for row in scenarios):
            raise ValueError('This character card has already been imported')
        scenario, report = normalize_card(
            card, scenario_id=scenario_id, opening=opening, user_goal=user_goal,
            include_examples=include_examples, allow_unsupported=allow_unsupported,
            allow_injection_risk=allow_injection_risk, secrets=secrets,
        )
        ids = {row['id'] for row in scenarios}
        if scenario['id'] in ids:
            base = scenario['id']
            index = 2
            while f'{base}-{index:02d}' in ids:
                index += 1
            scenario['id'] = f'{base}-{index:02d}'
        report['scenario_id'] = scenario['id']
        scenario['import_report_sha256'] = digest(report)
        scenario = _scenario(scenario, len(scenarios))
        candidate = [*scenarios, scenario]
        assert_no_secrets(candidate, secrets, 'card import candidate')
        # Validate the complete candidate and uniqueness before replacing the file.
        for index, row in enumerate(candidate):
            _scenario(row, index)
        if len({row['id'] for row in candidate}) != len(candidate):
            raise ValueError('Scenario IDs must be unique')

        suffix = 'png' if card['source_bytes'].startswith(PNG_SIGNATURE) else 'json'
        archive = root / 'card-archive' / f"{card['source_sha256']}.{suffix}"
        report_sha256 = digest(report)
        report_path = root / 'card-imports' / f"{card['source_sha256']}-{report_sha256}.json"

        destination = root / 'scenarios.jsonl'
        backup = root / '.scenarios.jsonl.rollback'
        if backup.exists():
            raise ValueError(f'Previous card import needs manual recovery; backup retained: {backup}')
        original = destination.read_bytes()
        separator = b'' if not original or original.endswith(b'\n') else b'\n'
        updated = original + separator + (json.dumps(scenario, ensure_ascii=False) + '\n').encode()
        report_bytes = (json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode()
        replaced = False
        created_artifacts = []
        try:
            _atomic_replace(backup, original)
            _fsync_directory(destination.parent)
            if backup.read_bytes() != original:
                raise ValueError('Card import backup verification failed')
            if _ensure_file(archive, card['source_bytes']):
                created_artifacts.append(archive)
            if _ensure_file(report_path, report_bytes):
                created_artifacts.append(report_path)
            _atomic_replace(destination, updated)
            replaced = True
            _fsync_directory(destination.parent)
            load_workspace(root)
            if destination.read_bytes() != updated:
                raise ValueError('Card import post-write verification failed')
        except BaseException as original_error:
            try:
                changed = replaced or destination.read_bytes() != original
            except BaseException as inspect_error:
                raise RuntimeError(
                    'Card import failed and the destination could not be inspected; '
                    'manual recovery required'
                ) from inspect_error
            try:
                if changed:
                    recovery = backup.read_bytes() if backup.exists() else original
                    _atomic_replace(destination, recovery)
                    _fsync_directory(destination.parent)
                    if destination.read_bytes() != recovery:
                        raise ValueError('Card import rollback verification failed')
                for artifact in reversed(created_artifacts):
                    artifact.unlink(missing_ok=True)
                    _fsync_directory(artifact.parent)
                backup.unlink(missing_ok=True)
                _fsync_directory(destination.parent)
            except BaseException as rollback_error:
                raise RuntimeError(
                    f'Card import {type(original_error).__name__} and rollback '
                    f'{type(rollback_error).__name__} failed; manual recovery required'
                ) from rollback_error
            raise
        else:
            backup.unlink(missing_ok=True)
            _fsync_directory(destination.parent)
        return {
            'scenario': scenario, 'version': card['version'], 'report': report,
            'report_path': report_path, 'archive_path': archive,
        }


def card_fingerprint(card):
    return digest({'source_sha256': card['source_sha256'], 'version': card['version']})
