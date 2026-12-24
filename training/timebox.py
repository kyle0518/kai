"""Opt-in private Hub backup of a resumable checkpoint, with an optional training timer."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from time import monotonic

ORIGIN = 'KAI_SCRIPT_START_MONOTONIC'
REPO_ENV = 'HF_CHECKPOINT_REPO'
CHECKPOINT_STAGES = ('cpt', 'sft', 'rl', 'qat')
REPO = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}')


def seconds(raw):
    match = re.fullmatch(r'(\d+(?:\.\d+)?)([smh]?)', raw)
    if match:
        value = float(match[1]) * {'': 1, 's': 1, 'm': 60, 'h': 3600}[match[2]]
    elif match := re.fullmatch(r'(\d+):([0-5]\d):([0-5]\d)', raw):
        value = int(match[1]) * 3600 + int(match[2]) * 60 + int(match[3])
    else:
        raise argparse.ArgumentTypeError('expected seconds, 20m, 4h or H:MM:SS')
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('duration must be positive and finite')
    return value


def add_options(p):
    p.add_argument('--time-limit', type=seconds, metavar='4h',
                   help='wall time from command startup; terminal validation/publication may finish; '
                        'requires a private Hub repo')
    p.add_argument('--upload-buffer', type=seconds, metavar='15m', help='reserve for saving and uploading (default: min(15m, 20%% of limit))')
    p.add_argument('--hf-repo', metavar='OWNER/PRIVATE_MODEL_REPO',
                   help='back up to this private Hugging Face model repo (overrides HF_CHECKPOINT_REPO)')
    p.add_argument('--no-hf-upload', action='store_true',
                   help='ignore HF_CHECKPOINT_REPO and do not back up this run')


def configure(p, args, started):
    if getattr(args, 'finalize_only', False) and not getattr(args, 'resume', None):
        p.error('--finalize-only requires --resume')
    if getattr(args, 'finalize_only', False) and args.dry_run:
        p.error('--finalize-only cannot be combined with --dry-run')
    if args.hf_repo is not None and args.no_hf_upload:
        p.error('--hf-repo and --no-hf-upload are mutually exclusive')
    if args.dry_run and any(v is not None for v in (args.time_limit, args.upload_buffer, args.hf_repo)):
        p.error('Hub backup and time limits require an actual training run, not --dry-run')
    repo = None
    if not args.no_hf_upload and not args.dry_run:
        repo = args.hf_repo if args.hf_repo is not None else (os.environ.get(REPO_ENV) or None)
    if repo is not None and not REPO.fullmatch(repo):
        p.error('expected OWNER/PRIVATE_MODEL_REPO in --hf-repo or HF_CHECKPOINT_REPO')
    if args.time_limit is None:
        if args.upload_buffer is not None:
            p.error('--upload-buffer requires --time-limit')
        return repo, None
    if not repo:
        p.error('--time-limit needs --hf-repo OWNER/PRIVATE_MODEL_REPO or HF_CHECKPOINT_REPO')
    reserve = args.upload_buffer if args.upload_buffer is not None else min(900., args.time_limit * .2)
    if reserve >= args.time_limit:
        p.error('--upload-buffer must be shorter than --time-limit')
    return repo, Budget(started, args.time_limit, reserve, repo)


def private_api(repo, *, with_info=False):
    from huggingface_hub import HfApi
    api = HfApi(endpoint='https://huggingface.co', token=True)
    info = api.repo_info(repo, repo_type='model', timeout=15)
    if info.private is not True:
        raise ValueError('Hub backup requires an existing PRIVATE model repository. No file uploaded.')
    return (api, info) if with_info else api


def _fsync_directory(path):
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def atomic_json(path, obj, *, allow_nan=True):
    payload = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=allow_nan) + '\n'
    tmp = path.with_suffix('.json.tmp')
    with tmp.open('w', encoding='utf-8') as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)
    _fsync_directory(path.parent)


def upload(checkpoint, repo, path_in_repo):
    if checkpoint.is_symlink() or not checkpoint.is_file() or checkpoint.name != 'checkpoint.pt':
        raise ValueError('Select a local KAI checkpoint.pt, not a directory or symlink')
    api = private_api(repo)  # Recheck access/visibility at delivery, not only at startup.
    commit = api.upload_file(path_or_fileobj=checkpoint, path_in_repo=path_in_repo, repo_id=repo,
                             repo_type='model', commit_message='Save resumable KAI training checkpoint')
    files = api.get_paths_info(repo, [path_in_repo], revision=commit.oid, repo_type='model')
    if len(files) != 1 or files[0].path != path_in_repo or files[0].size != checkpoint.stat().st_size:
        raise RuntimeError('Hub did not verify the committed checkpoint path and file size')
    return {'repo': repo, 'path': path_in_repo, 'revision': commit.oid, 'bytes': files[0].size}


def remote_path(stage):
    if stage not in CHECKPOINT_STAGES:
        raise ValueError(f'Unknown checkpoint stage: {stage}')
    return f'kai-checkpoints/{stage}/latest/{stage}-checkpoint.pt'


def _resolve_stage(out, explicit=None):
    try:
        original = json.loads((out / 'run.json').read_text(encoding='utf-8'))['signature']['stage']
    except FileNotFoundError:
        original = None
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError('cannot read the training stage from the adjacent run.json') from error
    if original is not None and original not in CHECKPOINT_STAGES:
        raise ValueError('adjacent run.json has an invalid training stage')
    if original is not None and explicit is not None and original != explicit:
        raise ValueError('--stage does not match the adjacent run.json')
    stage = original or explicit
    if stage is None:
        raise ValueError('no adjacent run.json; specify --stage for this checkpoint')
    return stage


def _publish(out, repo, receipt_name, result, *, stage, uploaded_status, elapsed=None):
    stage = _resolve_stage(out, stage)
    path = out / 'checkpoint.pt'
    if not path.is_file():
        raise RuntimeError('Cannot upload a missing checkpoint')
    receipt = out / receipt_name
    result.update(status='saved_locally', stage=stage, checkpoint=path.name, remote_path=remote_path(stage))

    def record(**fields):
        result.update(fields)
        if elapsed is not None:
            result['elapsed_seconds'] = elapsed()
        atomic_json(receipt, result)

    record()
    try:
        remote = upload(path, repo, result['remote_path'])
    except Exception:
        record(status='upload_unverified')
        print(f'Hub backup not confirmed. Keep {path}; retry with kai upload-checkpoint.', flush=True)
        raise
    record(status=uploaded_status, remote=remote)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def complete(out, repo, step, *, stage=None):
    """Back up a completed run without changing its local summary or resume state."""
    return _publish(out, repo, 'backup.json', dict(step=step, hf_repo=repo),
                    stage=stage, uploaded_status='completed_uploaded')


@dataclass
class Budget:
    started: float
    limit: float
    reserve: float
    repo: str

    def elapsed(self):
        return max(0., monotonic() - self.started)

    def due(self, estimate=0.):
        return self.elapsed() + max(0., estimate) >= self.limit - self.reserve

    def info(self):
        return {'time_limit_seconds': self.limit, 'upload_buffer_seconds': self.reserve, 'hf_repo': self.repo}

    def requested(self, group, device, *, estimate=0.):
        stop = self.due(estimate) if group is None or group.rank == 0 else False
        if group is None:
            return stop
        # All workers stop at the same completed update boundary.
        import torch
        import torch.distributed as dist
        flag = torch.tensor([int(stop)], dtype=torch.uint8, device=device)
        dist.broadcast(flag, src=0)
        return bool(flag.item())

    def pause(self, out, start, step, save, *, stage=None, already_saved=False):
        if not already_saved:
            save(out / 'checkpoint.pt')
        return _publish(out, self.repo, 'pause.json', dict(start_step=start, step=step, **self.info()),
                        stage=stage, uploaded_status='paused_uploaded', elapsed=self.elapsed)


def finalization_mode(args, cursor, at_stop):
    """Classify a terminal resume without risking duplicate publication or new updates.

    Phases are ``train``, ``finalize``, ``publish`` and ``no_updates``. Legacy
    checkpoints have no phase and require an explicit choice because a Hub download
    does not include the local pause/summary receipts that could disambiguate them.
    """
    requested = getattr(args, 'finalize_only', False)
    resume = getattr(args, 'resume', None)
    if resume is None:
        if requested:
            raise ValueError('--finalize-only requires --resume')
        return False
    if not at_stop:
        if requested:
            raise ValueError('--finalize-only requires a checkpoint at the current epoch/step limit')
        return False

    source = Path(resume).parent
    if (source / 'summary.json').is_file():
        raise ValueError('Nothing to resume: the source run already has summary.json; '
                         'increase --epochs or --max-steps to continue training')
    phase = cursor.get('phase')
    if phase not in (None, 'train', 'finalize', 'publish', 'no_updates'):
        raise ValueError(f'Invalid checkpoint finalization phase: {phase!r}')
    if phase == 'train':
        raise ValueError('Checkpoint is not terminal; increase --epochs or --max-steps to continue training')
    if phase == 'no_updates':
        raise ValueError('Checkpoint has no successful optimizer updates to publish; '
                         'fix the data or increase --epochs or --max-steps')
    if requested or phase == 'finalize':
        return True
    if phase == 'publish':
        raise ValueError('Checkpoint is ready for publication but its source summary is missing; '
                         'use --finalize-only only to repair that crash window without new updates')
    raise ValueError('Nothing to resume: increase --epochs or --max-steps, or use --finalize-only '
                     'to finish a terminal paused run without new updates')


def retry(argv):
    p = argparse.ArgumentParser(prog='kai upload-checkpoint', description='Retry one private Hub checkpoint backup.')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--hf-repo', required=True)
    p.add_argument('--stage', choices=CHECKPOINT_STAGES,
                   help='checkpoint stage; required if run.json is not beside the checkpoint')
    args = p.parse_args(argv)
    if not REPO.fullmatch(args.hf_repo):
        p.error('expected OWNER/PRIVATE_MODEL_REPO')
    try:
        stage = _resolve_stage(args.checkpoint.parent, args.stage)
    except ValueError as error:
        p.error(str(error))
    remote = {'stage': stage, **upload(args.checkpoint, args.hf_repo, remote_path(stage))}
    atomic_json(args.checkpoint.with_name('checkpoint-upload.json'), remote)
    print(json.dumps(remote), flush=True)


def origin(fallback):
    # Monotonic clocks are shared across our single-node torchrun processes.
    return float(os.environ.get(ORIGIN, fallback))
