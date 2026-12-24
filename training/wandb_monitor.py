"""Optional online metrics; keep the W&B run identity outside the training signature."""
import os
import re
import sys
from uuid import uuid4


_FIELDS = ('project', 'entity', 'id')


def add_options(parser):
    parser.add_argument('--wandb-project', help='log metrics to this W&B project (or WANDB_PROJECT)')
    parser.add_argument('--wandb-entity', help='W&B team or user (or WANDB_ENTITY)')
    parser.add_argument('--no-wandb', action='store_true',
                        help='pause tracking for this invocation without discarding a checkpoint run ID')


def _target(args, saved):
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

    project = explicit[0] or env('project')
    if explicit[1] and not project:
        raise ValueError('--wandb-entity requires a W&B project')
    # An ambient team setting alone is not a request to start monitoring.
    entity = (explicit[1] or env('entity')) if project else None
    if any(value is not None and not re.fullmatch(r'[A-Za-z0-9_.-]+', value) for value in (project, entity)):
        raise ValueError('W&B project and entity must be a name, not a URL or entity/project pair')
    return project, entity, uuid4().hex if project else None


def _warn(error):
    # Never print raw SDK exception text: it may contain credentials or response payloads.
    print(f'W&B monitoring unavailable ({type(error).__name__}); local training and checkpoints continue.',
          file=sys.stderr, flush=True)


class Monitor:
    def __init__(self, run=None, identity=None):
        self.run, self.identity = run, identity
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
            metrics = {k: v for k, v in row.items() if type(v) in (int, float) and k != 'step'}
            if type(attempt) is int:
                skipped = row.get('skipped') is True
                metrics.update(optimizer_step=row['step'], skipped=int(skipped))
                if skipped:
                    # A skipped attempt has no successful LR/MTP/token measurement;
                    # do not plot its planned values against the previous optimizer step.
                    for key in ('learning_rate', 'mtp_depth', 'supervised_tokens'):
                        if key in metrics:
                            metrics['attempt_'+key] = metrics.pop(key)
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


def start(args, out, stage, saved, stack):
    """Return a metadata-only monitor if disabled or unavailable; never create a replacement on resume."""
    project, entity, run_id = _target(args, saved)
    monitor = Monitor(identity=saved)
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
        run = wandb.init(project=project, entity=entity, id=run_id,
                         resume='must' if saved else 'never', mode='online',
                         dir=str(out), job_type=stage, save_code=False, settings=settings)
        monitor.run = run
        actual = dict(project=run.project, entity=run.entity, id=run.id)
        if (actual['project'] != project or not actual['entity']
                or (entity is not None and actual['entity'] != entity) or actual['id'] != run_id):
            raise RuntimeError('W&B returned a different run identity')
        monitor.identity = actual
        if stage in ('cpt', 'sft', 'qat'):
            # W&B's history index follows attempts, but training objective curves
            # still use actual optimizer updates. Skip counters retain the attempt axis.
            run.define_metric('optimizer_step')
            for metric in ('loss', 'ntp_loss', 'mtp_loss', 'grad_norm', 'learning_rate', 'supervised_tokens_per_second'):
                run.define_metric(metric, step_metric='optimizer_step')
        # The SDK's .step is a synchronous RPC; read starting_step once instead.
        monitor.next_step = run.starting_step
        stack.callback(monitor.finish)
        print(f"W&B run: {run.url}", flush=True)
    except Exception as exc:
        _warn(exc)
        monitor.finish()
    return monitor
