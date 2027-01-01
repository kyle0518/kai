"""Optional online metrics; keep the W&B run identity outside the training signature."""
import os
import re
import sys
from uuid import uuid4

from .optimizer_mix import ROLES as MIX_ROLES


_FIELDS = ('project', 'entity', 'id')
_CPT_SEGMENT_FIELDS = ('dataset_number', 'train_sha256', 'parent_checkpoint_sha256')
_CPT_OFFSETS = ('optimizer_step_offset', 'attempt_offset')


class CPTTrackingConflict(ValueError):
    """The run already belongs to a different CPT segment; never splice it."""

# Keep the familiar names so an existing run's main loss/throughput history
# remains continuous. Do not send every numeric field from metrics.jsonl:
# calibration, raw counts, epoch/cursors and timings are useful diagnostics,
# but they do not each need a W&B chart.
_TRAIN_CURVES = ('loss', 'ntp_loss', 'mtp_loss', 'validation_loss',
                 'learning_rate', 'grad_norm', 'supervised_tokens_per_second')
_RL_CURVES = ('policy_loss', 'exact', 'ended', 'validation_exact', 'validation_ended',
              'learning_rate', 'grad_norm')
_MEMORY_CURVES = ('peak_vram_gib', 'peak_tpu_gib')
_LR_GROUP_PREFIX = 'learning_rate_group/'
_HIDDEN_TRAIN = ('optimizer_step', 'skipped', 'skipped_batches_total', 'mtp_depth')
# Recognize old cursor metrics when resuming; don't emit them as new history.
_LEGACY_CURSORS = ('epoch', 'attempt', 'attempts', 'train_row', 'sampled_at_step')


def _numeric(row, keys):
    return {key: row[key] for key in keys if type(row.get(key)) in (int, float)}


def _group_rates(row):
    groups = row.get('learning_rate_groups')
    if not isinstance(groups, dict):
        return {}
    return {_LR_GROUP_PREFIX + role: value for role, value in _numeric(groups, MIX_ROLES).items()}


def _memory(row):
    # An FSDP2 or MP rank-0 peak alone can hide the real memory bottleneck.
    # Report one curve, in GiB, using the highest peak across devices.
    peaks = row.get('peak_allocated_per_gpu')
    if isinstance(peaks, (list, tuple)) and peaks:
        if all(type(value) in (int, float) for value in peaks):
            return {'peak_vram_gib': max(peaks) / 2**30}
    if type(row.get('peak_allocated_bytes')) in (int, float):
        return {'peak_vram_gib': row['peak_allocated_bytes'] / 2**30}
    if type(row.get('peak_allocated_tpu_bytes')) in (int, float):
        return {'peak_tpu_gib': row['peak_allocated_tpu_bytes'] / 2**30}
    return {}


def _define_curves(run, stage):
    # The SDK supports hidden axes/counters: keep their history without
    # asking the workspace to auto-create separate panels.
    for name in _LEGACY_CURSORS:
        run.define_metric(name, hidden=True)
    if stage in ('cpt', 'sft', 'qat'):
        for name in _HIDDEN_TRAIN:
            run.define_metric(name, hidden=True)
        if stage == 'cpt':
            for name in ('cpt_dataset_number', 'cpt_dataset_sha256',
                         'cpt_local_optimizer_step', 'cpt_local_attempt'):
                run.define_metric(name, hidden=True)
        for name in (*_TRAIN_CURVES, *_MEMORY_CURVES):
            run.define_metric(name, step_metric='optimizer_step', hidden=False)
        # Scalar per-role histories can be selected together in one line plot;
        # do not auto-create a separate chart for every optimizer group.
        for role in MIX_ROLES:
            run.define_metric(_LR_GROUP_PREFIX + role, step_metric='optimizer_step', hidden=True)
    else:
        for name in (*_RL_CURVES, *_MEMORY_CURVES):
            run.define_metric(name, hidden=False)



def add_options(parser):
    parser.add_argument('--wandb-project', help='log metrics to this W&B project (or WANDB_PROJECT)')
    parser.add_argument('--wandb-entity', help='W&B team or user (or WANDB_ENTITY)')
    parser.add_argument('--no-wandb', action='store_true',
                        help='pause tracking for this invocation without discarding a checkpoint run ID')


def _target(args, saved, cpt_history=None):
    # Stored coordinates are authoritative; inherited runs do not follow a different shell default.
    explicit = (getattr(args, 'wandb_project', None), getattr(args, 'wandb_entity', None))
    if saved is not None:
        if not isinstance(saved, dict) or any(not isinstance(saved.get(k), str) or not saved[k]
                                              for k in _FIELDS):
            raise ValueError('Invalid W&B run identity in checkpoint')
        for key, value in zip(_FIELDS, explicit):
            if value is not None and saved[key] != value:
                raise ValueError(f'--wandb-{key} conflicts with the checkpoint W&B {key}')
        return saved['project'], saved['entity'], saved['id']
    if getattr(args, 'no_wandb', False):
        return None, None, None
    def env(key):
        name = 'WANDB_' + key.upper()
        return os.environ.get(name) or None

    parent = (cpt_history[-1].get('wandb') or {}) if cpt_history else {}
    project = explicit[0] or env('project') or parent.get('project')
    if explicit[1] and not project:
        raise ValueError('--wandb-entity requires a W&B project')
    # An ambient team setting alone is not a request to start monitoring.
    entity = (explicit[1] or env('entity') or (parent.get('entity') if parent.get('project') == project else None)) if project else None
    if any(value is not None and not re.fullmatch(r'[A-Za-z0-9_.-]+', value) for value in (project, entity)):
        raise ValueError('W&B project and entity must be a name, not a URL or entity/project pair')
    return project, entity, uuid4().hex if project else None


def _cpt_segment(history, dataset):
    return dict(dataset_number=len(history) + 1, train_sha256=dataset,
                parent_checkpoint_sha256=history[-1]['checkpoint_sha256'] if history else None)


def _counter(value):
    return type(value) is int and value >= 0


def _validate_segment(segment, expected=None):
    if (not isinstance(segment, dict) or set(segment) != set(_CPT_SEGMENT_FIELDS + _CPT_OFFSETS)
            or not _counter(segment['dataset_number']) or segment['dataset_number'] < 1
            or not isinstance(segment['train_sha256'], str)
            or not re.fullmatch('[0-9a-f]{64}', segment['train_sha256'])
            or not all(_counter(segment[k]) for k in _CPT_OFFSETS)
            or segment['attempt_offset'] < segment['optimizer_step_offset']):
        raise CPTTrackingConflict('Invalid CPT W&B segment metadata')
    parent = segment['parent_checkpoint_sha256']
    if ((segment['dataset_number'] == 1 and parent is not None)
            or (segment['dataset_number'] > 1 and
                (not isinstance(parent, str) or not re.fullmatch('[0-9a-f]{64}', parent)))):
        raise CPTTrackingConflict('Invalid CPT W&B parent checkpoint')
    if expected is not None and any(segment[k] != expected[k] for k in _CPT_SEGMENT_FIELDS):
        raise CPTTrackingConflict('W&B run belongs to a different CPT dataset or parent checkpoint')
    return dict(segment)


def _cpt_identity(saved, history, dataset, parent_tracking):
    """Resolve this dataset's tracking independently of the training signature."""
    expected = _cpt_segment(history, dataset)
    initial = dict(expected, optimizer_step_offset=0, attempt_offset=0)
    if saved is not None:
        if not isinstance(saved, dict):
            raise CPTTrackingConflict('Invalid W&B run identity in checkpoint')
        # Older CPT run IDs may already be distinct. Resume that actual run,
        # rather than replacing its identity with that of an earlier dataset.
        segment = _validate_segment(saved['cpt'], expected) if 'cpt' in saved else initial
        return dict(saved, cpt=segment), segment, False
    if not history or not parent_tracking or parent_tracking.get('wandb') is None:
        return None, initial, False
    parent = parent_tracking['wandb']
    if (not isinstance(parent, dict) or parent_tracking.get('step') != history[-1]['step']
            or not _counter(parent_tracking.get('attempt'))
            or parent_tracking['attempt'] < parent_tracking['step']
            or history[-1].get('wandb') != {k: parent.get(k) for k in _FIELDS}):
        raise CPTTrackingConflict('Invalid W&B identity or cursor in the CPT parent checkpoint')
    previous = _cpt_segment(history[:-1], history[-1]['train_sha256'])
    base = (_validate_segment(parent['cpt'], previous) if 'cpt' in parent
            else dict(previous, optimizer_step_offset=0, attempt_offset=0))
    segment = dict(initial, optimizer_step_offset=base['optimizer_step_offset'] + parent_tracking['step'],
                   attempt_offset=base['attempt_offset'] + parent_tracking['attempt'])
    return {**{k: parent[k] for k in _FIELDS}, 'cpt': segment}, segment, True


def _remote_counter(value):
    # JSON summaries may round-trip an integer as a floating-point number.
    if _counter(value):
        return value
    if type(value) is float and 0 <= value <= 2**53 and value.is_integer():
        return int(value)
    return None


def _reconcile_segment(run, segment, history, *, opening_new, has_saved_segment):
    """Keep the history cursor monotonic even if the server is ahead of disk.

    A same-segment replay keeps its offsets and skips already-uploaded points.
    A new segment appends after the remote cursor rather than losing its early
    updates. A different or later dataset is a conflict, not history to reuse.
    """
    summary = run.summary
    remote = summary.get('cpt_tracking')
    number = summary.get('cpt_dataset_number')
    if remote is not None:
        if not isinstance(remote, dict):
            raise CPTTrackingConflict('Invalid remote CPT W&B segment')
        remote = _validate_segment(dict(remote, **{
            key: _remote_counter(remote.get(key)) for key in ('dataset_number', *_CPT_OFFSETS)}))
        number = remote['dataset_number']
    if number is not None:
        number = _remote_counter(number)
        if number is None or number < 1:
            raise CPTTrackingConflict('Invalid remote CPT W&B dataset number')
    if number is not None and number > segment['dataset_number']:
        raise CPTTrackingConflict('W&B already contains a later CPT dataset; do not resume an earlier segment in this run')
    if number == segment['dataset_number']:
        if remote is not None:
            remote = _validate_segment(remote, segment)
            if any(remote[k] < segment[k] for k in _CPT_OFFSETS):
                raise CPTTrackingConflict('Remote CPT W&B offsets are older than the checkpoint offsets')
            return remote
        # Legacy run metadata has no offsets. Its metric history is local to
        # this dataset, and must not be retroactively reindexed.
        if (summary.get('cpt_dataset_sha256') not in (None, segment['train_sha256'])
                or summary.get('cpt_parent_checkpoint_sha256') not in (None, segment['parent_checkpoint_sha256'])):
            raise CPTTrackingConflict('W&B already contains another CPT dataset at this position')
        return segment
    if number is not None:
        # Even a remote segment earlier than the requested dataset must be
        # an ancestor of its checkpoint, not another branch at that position.
        ancestor = history[number - 1]
        expected = _cpt_segment(history[:number - 1], ancestor['train_sha256'])
        if remote is not None:
            _validate_segment(remote, expected)
        elif (summary.get('cpt_dataset_sha256') not in (None, expected['train_sha256'])
              or summary.get('cpt_parent_checkpoint_sha256') not in (None, expected['parent_checkpoint_sha256'])):
            raise CPTTrackingConflict('W&B history contains a different CPT ancestor')
        prior = ancestor.get('wandb')
        if prior is not None and (prior.get('project'), prior.get('entity'), prior.get('id')) != (
                run.project, run.entity, run.id):
            raise CPTTrackingConflict('W&B history belongs to a different ancestral run')
    if opening_new or number is not None or (has_saved_segment and segment['dataset_number'] > 1
                                              and segment['attempt_offset'] > 0):
        # On a new dataset, reserve SDK history indices after any already
        # uploaded attempts. The optimizer-step axis is independent: only
        # an observed remote optimizer step can advance the reference floor.
        remote_optimizer = _remote_counter(summary.get('optimizer_step'))
        if remote_optimizer is None and run.starting_step - 1 > segment['attempt_offset']:
            raise CPTTrackingConflict('W&B history is ahead but has no recorded optimizer step; cannot safely append a new dataset')
        opt = max(segment['optimizer_step_offset'], remote_optimizer or 0)
        attempt = max(segment['attempt_offset'], run.starting_step - 1, opt)
        return dict(segment, optimizer_step_offset=opt, attempt_offset=attempt)
    return segment


def _warn(error):
    # Never print raw SDK exception text: it may contain credentials or response payloads.
    print(f'W&B monitoring unavailable ({type(error).__name__}); local training and checkpoints continue.',
          file=sys.stderr, flush=True)


class Monitor:
    def __init__(self, run=None, identity=None, stage='cpt'):
        self.run, self.identity, self.stage = run, identity, stage
        self.next_step = 0

    def log(self, row):
        if self.run is None:
            return
        # CPT/SFT/QAT use absolute data attempts as the monotonic history cursor:
        # a skipped attempt has no optimizer step of its own. RL keeps its existing schema.
        attempt = row.get('attempt')
        segment = (self.identity or {}).get('cpt') if self.stage == 'cpt' else None
        step = attempt if type(attempt) is int else row['step']
        if segment is not None:
            step += segment['attempt_offset']
        # A hard shutdown may leave the remote history ahead of the saved weights.
        # Do not rewind or overwrite history; append only when reaching a new step.
        if step < self.next_step:
            return
        try:
            if type(attempt) is int:
                skipped = row.get('skipped') is True
                metrics = dict(optimizer_step=row['step'], skipped=int(skipped))
                if segment is not None:
                    metrics.update(optimizer_step=segment['optimizer_step_offset'] + row['step'],
                                   cpt_dataset_number=segment['dataset_number'],
                                   cpt_dataset_sha256=segment['train_sha256'],
                                   cpt_local_optimizer_step=row['step'], cpt_local_attempt=attempt)
                metrics.update(_numeric(row, ('skipped_batches_total',)))
                if not skipped:
                    metrics.update(_numeric(row, (*_TRAIN_CURVES, 'mtp_depth')))
                    metrics.update(_group_rates(row))
                    metrics.update(_memory(row))
                # Failed attempts still advance the remote history cursor, but
                # do not add misleading loss/LR/token points. Their full detail
                # is already retained in the local metrics.jsonl.
            else:
                metrics = _numeric(row, _RL_CURVES if self.stage == 'rl' else _TRAIN_CURVES)
                metrics.update(_memory(row))
            self.run.log(metrics, step=step, commit=True)
            self.next_step = step + 1
        except Exception as exc:
            _warn(exc)
            self.finish()

    def mark(self, **metrics):
        if self.run is not None:
            try:
                segment = (self.identity or {}).get('cpt') if self.stage == 'cpt' else None
                if segment is not None:
                    for key, offset in (('optimizer_step', 'optimizer_step_offset'), ('attempt', 'attempt_offset')):
                        if _counter(metrics.get(key)):
                            global_value = metrics[key] + segment[offset]
                            prior = _remote_counter(self.run.summary.get(key))
                            metrics[key] = max(global_value, prior) if prior is not None else global_value
                self.run.summary.update(metrics)
            except Exception as exc:
                _warn(exc)

    def finish(self):
        if self.run is not None:
            run, self.run = self.run, None
            try:
                run.finish()
            except Exception as exc:
                _warn(exc)


def start(args, out, stage, saved, stack, *, cpt_history=None, dataset=None, parent_tracking=None):
    """Return a metadata-only monitor if disabled or unavailable; never create a replacement on resume."""
    segment, opening_new = None, False
    has_saved_segment = isinstance(saved, dict) and 'cpt' in saved
    if stage == 'cpt' and dataset is not None:
        saved, segment, opening_new = _cpt_identity(saved, cpt_history or [], dataset, parent_tracking)
    project, entity, run_id = _target(args, saved, cpt_history)
    monitor = Monitor(identity=saved, stage=stage)
    if not project or getattr(args, 'no_wandb', False):
        return monitor
    try:
        import wandb
    except ImportError:
        print('W&B is not installed; use uv pip install -r training/requirements-wandb.txt '
              'and wandb login. Local training continues.', file=sys.stderr, flush=True)
        return monitor

    try:
        options = dict(console='off', disable_git=True, disable_job_creation=True,
                       x_disable_meta=True, x_disable_stats=True, x_save_requirements=False,
                       init_timeout=15, finish_timeout=15)
        settings = wandb.Settings(**options) if hasattr(wandb, 'Settings') else options
        continuation = {}
        if cpt_history and not saved:
            continuation = dict(group='cpt-' + cpt_history[0]['checkpoint_sha256'][:12],
                                name=f'cpt-data-{len(cpt_history) + 1}-{run_id[:8]}')
        run = wandb.init(project=project, entity=entity, id=run_id,
                         resume='must' if saved else 'never', mode='online',
                         dir=str(out), job_type=stage, save_code=False, settings=settings, **continuation)
        monitor.run = run
        actual = dict(project=run.project, entity=run.entity, id=run.id)
        if (actual['project'] != project or not actual['entity']
                or (entity is not None and actual['entity'] != entity) or actual['id'] != run_id):
            raise RuntimeError('W&B returned a different run identity')
        if not _counter(run.starting_step):
            raise RuntimeError('W&B returned an invalid history cursor')
        if segment is not None:
            segment = _reconcile_segment(run, segment, cpt_history or [], opening_new=opening_new,
                                         has_saved_segment=has_saved_segment)
            actual['cpt'] = segment
        monitor.identity = actual
        _define_curves(run, stage)
        if segment is not None:
            context = dict(cpt_dataset_number=segment['dataset_number'],
                           cpt_dataset_sha256=segment['train_sha256'],
                           cpt_parent_checkpoint_sha256=segment['parent_checkpoint_sha256'],
                           cpt_tracking=segment, **{f"cpt_segment_{segment['dataset_number']}": segment})
            if cpt_history:
                context['cpt_root_checkpoint_sha256'] = cpt_history[0]['checkpoint_sha256']
                prior = cpt_history[-1].get('wandb') or {}
                if (prior.get('project'), prior.get('entity')) == (actual['project'], actual['entity']):
                    context['cpt_parent_wandb_run_id'] = prior['id']
            # Publish the exact segment mapping before any points. If this
            # fails, monitoring remains offline rather than mixing segments.
            run.summary.update(context)
        # The SDK's .step is a synchronous RPC; read starting_step once instead.
        monitor.next_step = run.starting_step
        stack.callback(monitor.finish)
        print(f"W&B run: {run.url}", flush=True)
    except CPTTrackingConflict:
        monitor.finish()
        raise
    except Exception as exc:
        _warn(exc)
        monitor.finish()
    return monitor
