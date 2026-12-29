"""Single-commit checkpoint generations for private Hub backup and restore."""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re

from .prepare_sft import file_hash

FORMAT = 'kai-hub-generation-v1'
PRIMARY = 'checkpoint.pt'
BEST = 'checkpoint.best.pt'
SIDECAR = 'checkpoint.best.json'
MANIFEST = 'checkpoint.backup.json'
ABSOLUTE_REVISION = re.compile(r'[0-9a-fA-F]{40}')
SHA256 = re.compile(r'[0-9a-f]{64}')


def remote_files(latest):
    folder = PurePosixPath(latest).parent
    return {PRIMARY: latest, **{name: str(folder / name) for name in (BEST, SIDECAR, MANIFEST)}}


def pin(revision, repo):
    if not isinstance(revision, str) or not ABSOLUTE_REVISION.fullmatch(revision):
        raise ValueError(f'Cannot pin the latest commit in private Hub repo {repo}')
    return revision


def load_checkpoint(path, stage):
    import torch

    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    signature = state.get('signature') if isinstance(state, dict) else None
    if (not isinstance(signature, dict) or signature.get('stage') != stage
            or signature.get('method') != 'full'):
        raise ValueError(f'Expected a full-parameter KAI {stage} checkpoint')
    if type(state.get('step')) is not int or state['step'] < 0:
        raise ValueError('Invalid KAI checkpoint step')
    return state


def best_reference(state):
    """Read the authoritative engine state (or the older per-run best cursor)."""
    extra = state.get('extra') or {}
    if not isinstance(extra, dict):
        raise ValueError('Invalid checkpoint resume cursor')
    engine = extra.get('validation')
    if engine is not None and not isinstance(engine, dict):
        raise ValueError('Invalid checkpoint validation state')
    cursor = engine if engine is not None else extra
    step = cursor.get('best_step')
    if step is None:
        return None
    if type(step) is not int or not 0 <= step <= state['step']:
        raise ValueError('Invalid checkpoint best step')
    score = cursor.get('best_score')
    if engine is not None:
        from .validation.metrics import ValidationResult

        result = ValidationResult.from_dict(engine['best_result'])
        if result.step != step or result.level != 'full' or result.target is None:
            raise ValueError('Best result does not match checkpoint validation state')
        loss = result.target.loss
    else:
        loss = extra.get('best_validation_loss')
    for name, value in (('loss', loss), ('score', score)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'Invalid checkpoint best {name}')
    return dict(step=step, loss=loss, score=score, signature=state['signature'])


def _checkpoint_file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Expected a regular local checkpoint file: {path}')


def _identity(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _record(source, destination, *, digest=None):
    if isinstance(source, bytes):
        return {'path': destination, 'bytes': len(source),
                'sha256': hashlib.sha256(source).hexdigest()}
    _checkpoint_file(source)
    return {'path': destination, 'bytes': source.stat().st_size,
            'sha256': digest or file_hash(source)}


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + '\n').encode('utf-8')


def prepare(checkpoint, latest, stage):
    """Select exactly the files referenced by the ordinary checkpoint, never a newer unrelated best."""
    _checkpoint_file(checkpoint)
    primary_identity = _identity(checkpoint)
    state = load_checkpoint(checkpoint, stage)
    reference = best_reference(state)
    remote = remote_files(latest)
    sources = {PRIMARY: checkpoint}
    records = {PRIMARY: _record(checkpoint, remote[PRIMARY])}
    if _identity(checkpoint) != primary_identity:
        raise RuntimeError('Ordinary checkpoint changed during Hub backup preparation')
    if reference is not None:
        from .engine.checkpoints import (resolve_best_for_resume, best_metadata_path, previous_checkpoint,
                                         _best_recovery_path, BEST_CHECKPOINT_FORMAT, _validate_best_metadata)

        best_file = checkpoint.with_name(BEST)
        identities = {}
        for candidate in (best_file, previous_checkpoint(best_file), _best_recovery_path(best_file)):
            if candidate.is_symlink() or best_metadata_path(candidate).is_symlink():
                raise ValueError(f'Best backup must use regular local files: {candidate}')
            if candidate.is_file():
                identities[candidate] = _identity(candidate)
        path, best, digest = resolve_best_for_resume(best_file, **reference)
        if _identity(path) != identities.get(path):
            raise RuntimeError('Best checkpoint changed during Hub backup preparation')
        sources[BEST] = path
        records[BEST] = _record(path, remote[BEST], digest=digest)
        sidecar = best_metadata_path(path)
        if sidecar.exists() or sidecar.is_symlink():
            _checkpoint_file(sidecar)
            # The resolver checks the existing sidecar against the selected best.
            data = sidecar.read_bytes()
            metadata = _validate_best_metadata(json.loads(data))
            if (metadata['step'] != reference['step'] or metadata['loss'] != reference['loss']
                    or metadata.get('score') not in (None, reference['score'])
                    or metadata['phase'] != (best.get('extra') or {}).get('phase')
                    or metadata['sha256'] != digest or metadata['bytes'] != records[BEST]['bytes']):
                raise ValueError('Best sidecar changed during Hub backup preparation')
            sources[SIDECAR] = data
        else:
            # A genuinely old best checkpoint may predate sidecars. Reconstruct
            # metadata only from the verified matching state and its actual bytes.
            metadata = _validate_best_metadata(dict(
                format=BEST_CHECKPOINT_FORMAT, sha256=digest, bytes=records[BEST]['bytes'],
                step=reference['step'], loss=reference['loss'], score=reference['score'],
                phase=(best.get('extra') or {}).get('phase')))
            sources[SIDECAR] = _json_bytes(metadata)
        records[SIDECAR] = _record(sources[SIDECAR], remote[SIDECAR])
    manifest = dict(format=FORMAT, stage=stage, step=state['step'],
                    best_step=reference['step'] if reference else None, files=records)
    sources[MANIFEST] = _json_bytes(manifest)
    return sources, manifest


def parse_manifest(path, latest, stage):
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise ValueError('Unreadable Hub checkpoint generation manifest') from error
    if not isinstance(value, dict) or value.get('format') != FORMAT or value.get('stage') != stage:
        raise ValueError('Invalid Hub checkpoint generation format or stage')
    step, best = value.get('step'), value.get('best_step')
    if ('best_step' not in value or type(step) is not int or step < 0 or
            (best is not None and (type(best) is not int or not 0 <= best <= step))):
        raise ValueError('Invalid Hub checkpoint generation step')
    remote = remote_files(latest)
    files = value.get('files')
    required = {PRIMARY, BEST, SIDECAR} if best is not None else {PRIMARY}
    if not isinstance(files, dict) or set(files) != required:
        raise ValueError('Incomplete Hub checkpoint generation files')
    for name, record in files.items():
        if (not isinstance(record, dict) or record.get('path') != remote[name]
                or type(record.get('bytes')) is not int or record['bytes'] <= 0
                or not isinstance(record.get('sha256'), str)
                or not SHA256.fullmatch(record['sha256'])):
            raise ValueError(f'Invalid Hub checkpoint manifest record: {name}')
    return value


def check_file(path, record):
    if not path.is_file() or path.stat().st_size != record['bytes'] or file_hash(path) != record['sha256']:
        raise OSError(f'Downloaded checkpoint generation checksum or size mismatch: {record["path"]}')


def verify_restored(paths, manifest, stage):
    records = manifest['files']
    primary = paths[PRIMARY]
    check_file(primary, records[PRIMARY])
    state = load_checkpoint(primary, stage)
    reference = best_reference(state)
    if state['step'] != manifest['step'] or (reference['step'] if reference else None) != manifest['best_step']:
        raise ValueError('Checkpoint does not match its Hub generation manifest')
    if reference is not None:
        from .engine.checkpoints import resolve_best_for_resume

        # hf_hub_download provides revision-specific snapshot paths. The trainer
        # looks for the canonical best names beside the ordinary checkpoint.
        if paths[BEST] != primary.with_name(BEST) or paths[SIDECAR] != primary.with_name(SIDECAR):
            raise ValueError('Hub cache did not place the best checkpoint beside its resume checkpoint')
        check_file(paths[SIDECAR], records[SIDECAR])
        best_path, _, digest = resolve_best_for_resume(paths[BEST], **reference)
        if (best_path != paths[BEST] or best_path.stat().st_size != records[BEST]['bytes']
                or digest != records[BEST]['sha256']):
            raise OSError('Downloaded best checkpoint does not match its Hub generation manifest')
