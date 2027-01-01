"""Opt-in private Hub backup of a resumable checkpoint, with an optional training timer."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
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
    timers = p.add_mutually_exclusive_group()
    timers.add_argument('--checkpoint-after', '--time-limit', dest='time_limit', type=seconds, metavar='4h',
                        help='one insurance checkpoint after wall time from command startup; '
                             'upload if a private Hub repo is configured, then keep training')
    timers.add_argument('--stop-after', type=seconds, metavar='4h',
                        help='safely pause training before a wall-time deadline; requires a private Hub repo')
    p.add_argument('--upload-buffer', type=seconds, metavar='15m',
                   help='only with --stop-after: reserve for saving and uploading (default: min(15m, 20%% of limit))')
    p.add_argument('--hf-repo', metavar='OWNER/PRIVATE_MODEL_REPO',
                   help='back up to this private Hugging Face model repo (overrides HF_CHECKPOINT_REPO)')
    p.add_argument('--hf-upload-every', type=int, metavar='N',
                   help='upload every N scheduled local checkpoints (default 1 with a private repo; '
                        '0 uploads only at completion, an insurance checkpoint or a timed pause)')
    p.add_argument('--no-hf-upload', action='store_true',
                   help='ignore HF_CHECKPOINT_REPO and do not back up this run')


def configure(p, args, started):
    if getattr(args, 'finalize_only', False) and not getattr(args, 'resume', None):
        p.error('--finalize-only requires --resume')
    if getattr(args, 'finalize_only', False) and args.dry_run:
        p.error('--finalize-only cannot be combined with --dry-run')
    if args.hf_repo is not None and args.no_hf_upload:
        p.error('--hf-repo and --no-hf-upload are mutually exclusive')
    stop_after = getattr(args, 'stop_after', None)
    args.checkpoint_timer = None
    if args.upload_buffer is not None and stop_after is None:
        p.error('--upload-buffer now requires --stop-after; --time-limit / --checkpoint-after saves once and continues')
    if args.dry_run and any(v is not None for v in (args.time_limit, stop_after, args.upload_buffer, args.hf_repo)):
        p.error('Hub backup and checkpoint/stop timers require an actual training run, not --dry-run')
    repo = None
    if not args.no_hf_upload and not args.dry_run:
        repo = args.hf_repo if args.hf_repo is not None else (os.environ.get(REPO_ENV) or None)
    if repo is not None and not REPO.fullmatch(repo):
        p.error('expected OWNER/PRIVATE_MODEL_REPO in --hf-repo or HF_CHECKPOINT_REPO')
    cadence = getattr(args, 'hf_upload_every', None)
    if cadence is not None:
        if cadence < 0:
            p.error('--hf-upload-every must be nonnegative')
        if cadence > 0 and not repo:
            p.error('--hf-upload-every requires an enabled private Hub backup repo')
    if args.time_limit is not None:
        args.checkpoint_timer = CheckpointTimer(started, args.time_limit)
        return repo, None
    if stop_after is None:
        return repo, None
    if not repo:
        p.error('--stop-after needs --hf-repo OWNER/PRIVATE_MODEL_REPO or HF_CHECKPOINT_REPO')
    reserve = args.upload_buffer if args.upload_buffer is not None else min(900., stop_after * .2)
    if reserve >= stop_after:
        p.error('--upload-buffer must be shorter than --stop-after')
    return repo, Budget(started, stop_after, reserve, repo)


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
    from . import hub_generation as gen
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    if checkpoint.is_symlink() or not checkpoint.is_file() or checkpoint.name != gen.PRIMARY:
        raise ValueError('Select a local KAI checkpoint.pt, not a directory or symlink')
    api, info = private_api(repo, with_info=True)  # Recheck visibility at delivery.
    parent = gen.pin(info.sha, repo)
    stage = next((stage for stage in CHECKPOINT_STAGES if remote_path(stage) == path_in_repo), None)
    if stage is None:
        raise ValueError('Unknown stage checkpoint backup path')
    sources, manifest = gen.prepare(checkpoint, path_in_repo, stage)
    paths = gen.remote_files(path_in_repo, completed=True)
    operations = []
    for name, source in sources.items():
        operation = CommitOperationAdd(path_in_repo=paths[name], path_or_fileobj=source)
        expected = manifest['files'].get(name)
        if expected and (operation.upload_info.size != expected['bytes']
                         or operation.upload_info.sha256.hex() != expected['sha256']):
            raise RuntimeError(f'Local checkpoint changed while preparing its Hub backup: {name}')
        operations.append(operation)
    stale = [paths[name] for name in (gen.BEST, gen.SIDECAR, gen.RUN, gen.SUMMARY) if name not in sources]
    if stale:
        existing = api.get_paths_info(repo, stale, revision=parent, repo_type='model')
        operations.extend(CommitOperationDelete(path_in_repo=item.path, is_folder=False)
                          for item in existing if item.path in stale)
    # One commit publishes the ordinary checkpoint, its exact best pair (if
    # referenced), and the manifest. A concurrent latest movement is a conflict,
    # not permission to combine checkpoint files from different generations.
    commit = api.create_commit(repo_id=repo, repo_type='model', operations=operations,
                               parent_commit=parent,
                               commit_message='Save resumable KAI checkpoint generation')
    revision = gen.pin(commit.oid, repo)
    expected = {paths[name]: (record['bytes'], record['sha256'])
                for name, record in manifest['files'].items()}
    manifest_bytes = sources[gen.MANIFEST]
    expected[paths[gen.MANIFEST]] = (len(manifest_bytes), hashlib.sha256(manifest_bytes).hexdigest())
    files = api.get_paths_info(repo, [*expected, *stale], revision=revision, repo_type='model')
    actual = {item.path: item for item in files}
    if set(actual) != set(expected) or any(actual[path].size != size for path, (size, _) in expected.items()):
        raise RuntimeError('Hub did not verify all committed checkpoint generation paths and sizes')
    for path, (_, digest) in expected.items():
        # Large checkpoint files are LFS/Xet-backed. Compare the server's content
        # digest when reported, in addition to the manifest's restore-time check.
        lfs = getattr(actual[path], 'lfs', None)
        if lfs is not None and getattr(lfs, 'sha256', None) != digest:
            raise RuntimeError(f'Hub checkpoint checksum mismatch: {path}')
        # The small JSON files normally use ordinary Git blobs instead of LFS.
        source = next(sources[name] for name in sources if paths[name] == path)
        blob_id = getattr(actual[path], 'blob_id', None)
        if lfs is None and isinstance(source, bytes) and blob_id is not None:
            git_digest = hashlib.sha1(f'blob {len(source)}\0'.encode() + source).hexdigest()
            if blob_id != git_digest:
                raise RuntimeError(f'Hub checkpoint metadata checksum mismatch: {path}')
    return {'repo': repo, 'path': path_in_repo, 'revision': revision,
            'bytes': expected[path_in_repo][0], 'manifest': paths[gen.MANIFEST],
            'files': manifest['files'],
            **({'cpt_lineage': manifest['cpt_lineage']} if 'cpt_lineage' in manifest else {})}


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
class PeriodicBackup:
    """Upload only published snapshots, with no extra model-sized disk copy.

    While rank zero reads the checkpoint, no rank starts its next update (or
    rotates a best checkpoint). The same hash-checked, pinned atomic generation
    used for terminal backups is the remote recovery point.
    """

    repo: str
    every: int
    completed: int = 0
    failed: int = 0
    seconds: float = 0.
    last_duration: float = 0.
    last_success_step: int | None = None

    @classmethod
    def configured(cls, args, repo):
        every = getattr(args, 'hf_upload_every', None)
        every = 1 if every is None else every
        return cls(repo, every) if repo and every > 0 else None

    def due(self, step, save_every, *, budget=None, group=None, device=None):
        if step <= 0 or step % (save_every * self.every) != 0:
            return False
        # Never spend the reserved final upload window on an optional
        # intermediate upload. Use at least the configured upload reserve as
        # its estimate until actual upload times are known.
        if budget and budget.requested(
                group, device, estimate=max(budget.reserve, self.last_duration)):
            return False
        return True

    def publish(self, out, step, *, group=None, stage=None):
        """All ranks call only after the ordinary snapshot is fully durable.

        Periodic upload errors are recoverable: keep the local checkpoint and
        warn that the remote point may be older. Retry on the next due save.
        The final and timed-pause upload paths retain their strict semantics.
        """
        outcome = None
        if group is None or group.rank == 0:
            started = monotonic()
            try:
                from . import hub_generation as gen

                # Guard against a staging bug uploading a prior snapshot while
                # its receipt claims a later optimizer update.
                resolved = _resolve_stage(out, stage)
                state = gen.load_checkpoint(out / gen.PRIMARY, resolved)
                if state['step'] != step or (state.get('extra') or {}).get('phase') != 'train':
                    raise RuntimeError('Periodic backup requires the durable checkpoint for this update')
                del state
                receipt = _publish(out, self.repo, 'backup.periodic-attempt.json',
                                   dict(step=step, hf_repo=self.repo), stage=resolved,
                                   uploaded_status='periodic_uploaded')
                # Separately retain the most recent confirmed receipt, so an
                # unverified subsequent attempt does not erase its revision.
                atomic_json(out / 'backup.periodic.json', receipt)
                outcome = True
            except Exception as error:
                outcome = False
                print(f'Warning: periodic Hub backup at step {step} was not confirmed '
                      f'({type(error).__name__}). Kept the local checkpoint; '
                      'training continues and will retry at the next due save. '
                      'Any previously verified Hub revision remains a recovery point.',
                      flush=True)
            outcome = (outcome, max(0., monotonic() - started))
        if group is not None:
            import torch.distributed as dist

            # This runs exclusively after successful checkpoint publication;
            # there is no possibility of entering a mismatched FSDP gather here.
            shared = [outcome]
            dist.broadcast_object_list(shared, src=0)
            outcome = shared[0]
        success, duration = outcome
        self.seconds += duration
        self.last_duration = max(self.last_duration, duration)
        if success:
            self.completed += 1
            self.last_success_step = step
        else:
            self.failed += 1
        return dict(step=step, status='periodic_uploaded' if success else 'upload_unverified',
                    seconds=duration)

    def report(self):
        return dict(every=self.every, completed=self.completed, failed=self.failed,
                    seconds=self.seconds, last_success_step=self.last_success_step)


_PAUSE_FAILURE_WAIT_SECONDS = 5.
_PAUSE_FAILURE_PEER_MARKERS = (
    'connection closed by peer', 'socket closed', 'connection reset',
    'broken pipe', 'connection refused', 'collective operation',
    'process group has been destroyed',
)


def _pause_failure_path(out, start, step, rank):
    return out / f'pause-failure-{start}-{step}-rank-{rank}.json'


def _record_pause_failure(out, start, step, rank, error):
    try:
        atomic_json(_pause_failure_path(out, start, step, rank),
                    dict(rank=rank, error=f'{type(error).__name__}: {error}'))
    except Exception:
        # Diagnostics must never prevent the process-group teardown that unblocks peers.
        pass


def _read_pause_failures(out, start, step, size):
    """Collect rank-local failure reports from the shared single-node filesystem."""
    deadline = time.monotonic() + _PAUSE_FAILURE_WAIT_SECONDS
    failures = {}
    while True:
        for rank in range(size):
            if rank in failures:
                continue
            try:
                report = json.loads(_pause_failure_path(out, start, step, rank).read_text(encoding='utf-8'))
            except (FileNotFoundError, OSError, ValueError, TypeError):
                continue
            if isinstance(report, dict) and report.get('rank') == rank and isinstance(report.get('error'), str):
                failures[rank] = report['error']
        if len(failures) == size or time.monotonic() >= deadline:
            return failures
        time.sleep(.02)


def _pause_failure_message(rank, local_error, failures):
    local_text = f'{type(local_error).__name__}: {local_error}'
    if not failures:
        return f'Checkpoint pause failed on rank {rank}: {local_text}'
    peer_failures = {
        source: message for source, message in failures.items()
        if not any(marker in message.lower() for marker in _PAUSE_FAILURE_PEER_MARKERS)
    }
    source, message = min((peer_failures or failures).items())
    reports = '; '.join(f'rank {source}: {message}' for source, message in sorted(failures.items()))
    return (f'Checkpoint pause failed on rank {rank}: {local_text}; '
            f'originating rank {source}: {message}; rank reports: {reports}')


@dataclass
class CheckpointTimer:
    """One insurance snapshot at the first safe boundary at/after the timer.

    It establishes a durable recovery point, not a training stop or a new
    optimizer schedule. A resumed command starts its own one-shot timer.
    """
    started: float
    limit: float
    event: dict | None = None
    triggered_elapsed: float | None = None

    def elapsed(self):
        return max(0., monotonic() - self.started)

    def info(self):
        return dict(checkpoint_after_seconds=self.limit, mode='one_shot_continue')

    def report(self):
        return {**self.info(), **(self.event or {'status': 'not_triggered'})}

    def requested(self, group=None, device=None):
        if self.event is not None:
            return False
        due = False
        if group is None or group.rank == 0:
            elapsed = self.elapsed()
            due = elapsed >= self.limit
            if due and self.triggered_elapsed is None:
                self.triggered_elapsed = elapsed
        if group is None:
            return due
        import torch
        import torch.distributed as dist
        flag = torch.tensor([int(due)], dtype=torch.uint8, device=device)
        dist.broadcast(flag, src=0)
        return bool(flag.item())

    def publish(self, out, repo, step, attempt, phase, *, group=None, prior_upload=None):
        """Use the already-durable ordinary snapshot; synchronize all ranks.

        Upload failures retain the local snapshot and do not stop training.
        A local checkpoint that cannot be verified is a hard error instead.
        """
        outcome = None
        receipt_path = out / 'backup.timer.json'
        if group is None or group.rank == 0:
            try:
                from . import hub_generation as gen

                stage = _resolve_stage(out)
                state = gen.load_checkpoint(out / gen.PRIMARY, stage)
                extra = state.get('extra') or {}
                attempt_key = 'attempts' if stage == 'rl' else 'attempt'
                if (state['step'], extra.get(attempt_key), extra.get('phase')) != (step, attempt, phase):
                    raise RuntimeError('Insurance timer requires the exact durable checkpoint for this update')
                del state
                result = dict(step=step, attempt=attempt, phase=phase, checkpoint='checkpoint.pt',
                              checkpoint_after_seconds=self.limit,
                              triggered_elapsed_seconds=(self.triggered_elapsed
                                                         if self.triggered_elapsed is not None else self.elapsed()),
                              saved_elapsed_seconds=self.elapsed(), elapsed_seconds=self.elapsed(),
                              status='saved_locally', stage=stage)
                previous = None
                if repo and prior_upload and prior_upload.get('status') == 'periodic_uploaded':
                    try:
                        saved = json.loads((out / 'backup.periodic.json').read_text(encoding='utf-8'))
                        if (saved.get('step') == step and saved.get('status') == 'periodic_uploaded'
                                and saved['remote'].get('repo') == repo):
                            previous = saved['remote']
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
                try:
                    if previous is not None:
                        result.update(status='timer_uploaded', remote=previous, coalesced_periodic=True)
                        atomic_json(receipt_path, result)
                    elif repo:
                        result['hf_repo'] = repo
                        _publish(out, repo, receipt_path.name, result, stage=stage,
                                 uploaded_status='timer_uploaded', elapsed=self.elapsed)
                    else:
                        atomic_json(receipt_path, result)
                except Exception as error:
                    if repo and previous is None:
                        result.update(status='upload_unverified', elapsed_seconds=self.elapsed())
                    print(f'Warning: insurance checkpoint at step {step} is saved locally; '
                          f'backup/receipt not confirmed ({type(error).__name__}). Training continues.',
                          flush=True)
                print(json.dumps({'checkpoint_timer': result}, ensure_ascii=False), flush=True)
                outcome = (result, None)
            except Exception as error:
                outcome = (None, f'{type(error).__name__}: {error}')
        if group is not None:
            import torch.distributed as dist
            message = [outcome]
            dist.broadcast_object_list(message, src=0)
            outcome = message[0]
        result, failure = outcome
        if failure:
            raise RuntimeError(f'Insurance checkpoint failed: {failure}')
        self.event = result
        return result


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

    def pause(self, out, start, step, save, *, stage=None, already_saved=False, group=None):
        if group is None:
            if not already_saved:
                save(out / 'checkpoint.pt')
            return _publish(out, self.repo, 'pause.json', dict(start_step=start, step=step, **self.info()),
                            stage=stage, uploaded_status='paused_uploaded', elapsed=self.elapsed)

        # FSDP2 state is sharded, so every rank must enter the checkpoint state
        # collectives. Rank 0 alone writes and uploads, but the other ranks must
        # stay alive until it has finished and the result is broadcast back.
        import torch.distributed as dist

        def error_text(error):
            return f'{type(error).__name__}: {error}'

        def fail(error):
            # A rank can fail before or inside portable_state()'s collectives.
            # Entering another collective then would mismatch the peers' sequence
            # and can hang until the process-group timeout. Closing the group
            # unblocks those peers with a collective error instead. Rank-local
            # reports share the single-node output directory so every worker can
            # include the originating exception rather than only "connection closed".
            _record_pause_failure(out, start, step, group.rank, error)
            try:
                dist.destroy_process_group()
            except Exception:
                pass
            failures = _read_pause_failures(out, start, step, group.size)
            raise RuntimeError(_pause_failure_message(group.rank, error, failures)) from error

        if not already_saved:
            try:
                save(out / 'checkpoint.pt')
            except Exception as error:
                fail(error)
        try:
            # Only reached after every rank has exited the checkpoint gather.
            # This keeps rank 0 from publishing while a peer is still saving.
            dist.barrier()
        except Exception as error:
            fail(error)

        result = None
        failure = None
        if group.rank == 0:
            try:
                result = _publish(out, self.repo, 'pause.json',
                                  dict(start_step=start, step=step, **self.info()),
                                  stage=stage, uploaded_status='paused_uploaded', elapsed=self.elapsed)
            except Exception as error:
                failure = error
        published = [None if failure is None else error_text(failure)]
        try:
            dist.broadcast_object_list(published, src=0)
        except Exception as error:
            fail(error)
        if published[0] is not None:
            raise RuntimeError(f'Checkpoint pause upload failed: {published[0]}')
        return result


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
