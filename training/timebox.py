"""Opt-in wall-clock training budget and private Hub backup of one resumable checkpoint."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from time import monotonic
from uuid import uuid4

ORIGIN = 'KAI_SCRIPT_START_MONOTONIC'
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
    p.add_argument('--time-limit', type=seconds, metavar='4h', help='wall time from command startup; requires --hf-repo')
    p.add_argument('--upload-buffer', type=seconds, metavar='15m', help='reserve for saving and uploading (default: min(15m, 20%% of limit))')
    p.add_argument('--hf-repo', metavar='OWNER/PRIVATE_MODEL_REPO', help='existing private Hugging Face model repository for timed backups')


def configure(p, args, started):
    if args.time_limit is None:
        if args.upload_buffer is not None or args.hf_repo is not None:
            p.error('--hf-repo and --upload-buffer require --time-limit')
        return None
    if args.dry_run or not args.hf_repo or not REPO.fullmatch(args.hf_repo):
        p.error('--time-limit needs a training run and --hf-repo OWNER/PRIVATE_MODEL_REPO')
    reserve = args.upload_buffer if args.upload_buffer is not None else min(900., args.time_limit * .2)
    if reserve >= args.time_limit:
        p.error('--upload-buffer must be shorter than --time-limit')
    return Budget(started, args.time_limit, reserve, args.hf_repo)


def private_api(repo):
    from huggingface_hub import HfApi
    api = HfApi(endpoint='https://huggingface.co', token=True)
    info = api.repo_info(repo, repo_type='model', timeout=15)
    if info.private is not True:
        raise ValueError('Timed backup requires an existing PRIVATE model repository. No file uploaded.')
    return api


def atomic_json(path, obj):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def upload(checkpoint, repo, path_in_repo):
    if checkpoint.is_symlink() or not checkpoint.is_file() or checkpoint.name != 'checkpoint.pt':
        raise ValueError('Select a local Kai checkpoint.pt, not a directory or symlink')
    api = private_api(repo)  # Recheck access/visibility at delivery, not only at startup.
    commit = api.upload_file(path_or_fileobj=checkpoint, path_in_repo=path_in_repo, repo_id=repo,
                             repo_type='model', commit_message='Save resumable Kai training checkpoint')
    files = api.get_paths_info(repo, [path_in_repo], revision=commit.oid, repo_type='model')
    if len(files) != 1 or files[0].path != path_in_repo or files[0].size != checkpoint.stat().st_size:
        raise RuntimeError('Hub did not verify the committed checkpoint path and file size')
    return {'repo': repo, 'path': path_in_repo, 'revision': commit.oid, 'bytes': files[0].size}


def remote_path():
    return f'kai-checkpoints/{uuid4().hex}/checkpoint.pt'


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

    def pause(self, out, start, step, save, *, already_saved=False):
        path = out/'checkpoint.pt'
        if not already_saved:
            save(path)
        if not path.is_file():
            raise RuntimeError('Cannot upload a missing checkpoint')
        receipt = out/'pause.json'
        result = dict(status='saved_locally', start_step=start, step=step, elapsed_seconds=self.elapsed(),
                      checkpoint='checkpoint.pt', remote_path=remote_path(), **self.info())
        atomic_json(receipt, result)
        try:
            remote = upload(path, self.repo, result['remote_path'])
        except Exception:
            result.update(status='upload_unverified', elapsed_seconds=self.elapsed())
            atomic_json(receipt, result)
            print(f'Hub backup not confirmed. Keep {path}; retry with kai upload-checkpoint.', flush=True)
            raise
        result.update(status='paused_uploaded', elapsed_seconds=self.elapsed(), remote=remote)
        atomic_json(receipt, result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return result


def retry(argv):
    p = argparse.ArgumentParser(prog='kai upload-checkpoint', description='Retry one private Hub checkpoint backup.')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--hf-repo', required=True)
    args = p.parse_args(argv)
    if not REPO.fullmatch(args.hf_repo):
        p.error('expected OWNER/PRIVATE_MODEL_REPO')
    remote = upload(args.checkpoint, args.hf_repo, remote_path())
    atomic_json(args.checkpoint.with_name('checkpoint-upload.json'), remote)
    print(json.dumps(remote), flush=True)


def origin(fallback):
    # Monotonic clocks are shared across our single-node torchrun processes.
    return float(os.environ.get(ORIGIN, fallback))
