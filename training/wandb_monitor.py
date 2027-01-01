"""Optional online metrics; keep the W&B run identity outside the training signature."""
import os
import re
import sys
from uuid import uuid4

from .optimizer_mix import ROLES as MIX_ROLES


_FIELDS = ('project', 'entity', 'id')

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
        step = attempt if type(attempt) is int else row['step']
        # A hard shutdown may leave the remote history ahead of the saved weights.
        # Do not rewind or overwrite history; append only when reaching a new step.
        if step < self.next_step:
            return
        try:
            if type(attempt) is int:
                skipped = row.get('skipped') is True
                metrics = dict(optimizer_step=row['step'], skipped=int(skipped))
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


def start(args, out, stage, saved, stack, *, cpt_history=None, dataset=None):
    """Return a metadata-only monitor if disabled or unavailable; never create a replacement on resume."""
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
        monitor.identity = actual
        _define_curves(run, stage)
        if cpt_history:
            old = cpt_history[-1]
            context = dict(cpt_dataset_number=len(cpt_history) + 1, cpt_dataset_sha256=dataset,
                           cpt_parent_checkpoint_sha256=old['checkpoint_sha256'],
                           cpt_root_checkpoint_sha256=cpt_history[0]['checkpoint_sha256'])
            # Only identify a prior W&B run inside the same project/team.
            prior = old.get('wandb') or {}
            if (prior.get('project'), prior.get('entity')) == (actual['project'], actual['entity']):
                context['cpt_parent_wandb_run_id'] = prior['id']
            monitor.mark(**context)
        # The SDK's .step is a synchronous RPC; read starting_step once instead.
        monitor.next_step = run.starting_step
        stack.callback(monitor.finish)
        print(f"W&B run: {run.url}", flush=True)
    except Exception as exc:
        _warn(exc)
        monitor.finish()
    return monitor
