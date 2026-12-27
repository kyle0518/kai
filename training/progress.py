"""Console presentation for KAI training; never writes metrics or checkpoint state."""
from contextlib import contextmanager, redirect_stdout
import json
import math
import os
from pathlib import Path
from shutil import get_terminal_size
import sys
from time import monotonic

from .progress_style import NotebookLine, ProgressStyle, notebook_events, notebook_shell, notebook_view, progress_update


def option(flags, name):
    value = None
    for index, flag in enumerate(flags):
        if flag.startswith(name + '='):
            value = flag.partition('=')[2]
        elif flag == name and index + 1 < len(flags):
            value = flags[index + 1]
    return value


def add_options(parser):
    parser.add_argument('--log-format', choices=('text', 'json'),
                        help='console output (default: text; JSONL files are unchanged)')


def duration(seconds):
    total = max(0, round(seconds))
    hours, tail = divmod(total, 3600)
    minutes, secs = divmod(tail, 60)
    return f'{hours}h {minutes:02}m' if hours else f'{minutes:02}:{secs:02}'


def numeric(value):
    return type(value) in (float, int) and math.isfinite(value)


def number(value, format_spec=','):
    return format(value, format_spec) if numeric(value) else 'n/a'


def clean(value):
    """Keep paths and model IDs on one line without adding terminal control bytes."""
    return ''.join(c if c.isprintable() else ' ' for c in str(value))


class TerminalProgress:
    def __init__(self, stream, stage, output=None, *, live=None):
        self.stream = stream
        self.stage = stage.upper()
        self.label = f'{self.stage} | Training'
        self.output = Path(output) if output else None
        self.run = {}
        self.buffer = ''
        self.live = False
        self.view = None if notebook_events() else notebook_view(stream)
        self.notebook = self.view is not None or notebook_events()
        self.notebook_child = not self.notebook and notebook_shell()
        self.notebook_row = (NotebookLine(stream)
                             if self.notebook_child and getattr(stream, 'isatty', lambda: False)()
                             else None)
        self.notebook_live = self.notebook or self.notebook_row is not None
        self.last_snapshot = None
        self.animated = not (self.notebook or self.notebook_child) and (
            bool(getattr(stream, 'isatty', lambda: False)()) if live is None else live)
        self.mean_seconds = None
        self.last_progress = None
        self.style = ProgressStyle(stream, color=self.animated)
        self.separator, self.arrow = self.style.separator, self.style.arrow

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, text):
        self.buffer += text
        while '\n' in self.buffer:
            line, self.buffer = self.buffer.split('\n', 1)
            self.line(line)
        return len(text)

    def flush(self):
        if self.buffer:
            self.end_line()
            self.stream.write(self.buffer)
            self.buffer = ''
        self.stream.flush()

    def end_line(self):
        if self.notebook_row is not None:
            self.notebook_row.commit()
        if self.live:
            self.stream.write('\n')
            self.live = False

    def clear(self):
        if self.live:
            self.stream.write('\r\x1b[2K')
            self.live = False

    def close(self):
        self.end_line()
        self.flush()

    def static(self, line):
        if self.notebook_row is not None:
            self.notebook_row.clear()
        self.end_line()
        self.stream.write(line + '\n')

    def section(self, title, text):
        tag = f'{title:<10}'
        tag = self.style.accent(tag)
        self.static(f'  {tag}  {text}')

    def show_notebook(self, line, *, fresh=False):
        if self.notebook_row is not None:
            self.notebook_row.show(line, fresh=fresh)
        else:
            progress_update(self.stream, self.view, 'training', line)

    def phase(self, label, step=None):
        if self.notebook_live:
            limit = self.bounds() if type(step) is int else None
            if limit:
                ratio = min(1., max(0., step / limit))
                line, _ = self.style.meter(self.label, ratio, f'{step:,}', f'{limit:,}', 'updates')
            else:
                line = self.label
            self.show_notebook(line + self.separator + label, fresh=step is None)
        else:
            self.section('Status', label)
            self.stream.flush()

    def metadata(self):
        if not self.run and self.output:
            try:
                value = json.loads((self.output / 'run.json').read_text(encoding='utf-8'))
                if isinstance(value, dict):
                    self.run = value
            except (ValueError, OSError):
                pass
        return self.run

    def bounds(self):
        run = self.metadata()
        limit = run.get('stop_step', run.get('max_steps'))
        return limit if type(limit) is int and limit > 0 else None

    def dataset(self, row):
        if 'train_prompts' in row:
            self.section('Data', f'Train {number(row.get("train_prompts"))} prompts  |  '
                                  f'Validation {number(row.get("validation_prompts"))} prompts')
            if 'max_sampled_tokens' in row:
                self.section('Rollout', f'{clean(row.get("verifier"))}  |  {number(row.get("group_size"))} answers '
                             f'per prompt, batch {number(row.get("rollout_batch_size"))}  |  '
                             f'up to {number(row.get("max_groups"))} groups, {number(row["max_sampled_tokens"])} '
                             f'generated tokens, {number(row.get("max_optimizer_steps"))} updates')
            return
        cells = []
        for name, title in (('train', 'Train'), ('validation', 'Validation')):
            data = row[name]
            size = data.get('used_windows')
            units = 'windows' if type(size) is int else 'examples'
            count = number(data.get('rows') if units == 'examples' else size)
            tokens = number(data.get('supervised_tokens'))
            cells.append(f'{title} {count} {units}, {tokens} supervised tokens')
        self.section('Data', '  |  '.join(cells))
        self.linear_ce(row)

    def linear_ce(self, row):
        if policy := row.get('linear_ce'):
            from kai_model.loss_config import describe
            self.section('Linear CE', describe(policy))

    def runtime(self, hardware, *, before_validation=True):
        run = self.metadata()
        sig = run.get('signature') or {}
        devices = hardware.get('devices') or []
        configured = [clean(x.get('name') if isinstance(x, dict) else x) for x in devices]
        device = clean(hardware.get('name') or hardware.get('device', 'device'))
        world = hardware.get('world_size')
        if type(world) is int and world > 1:
            kind = 'FSDP2' if hardware.get('distribution', sig.get('distribution')) == 'fsdp2' else 'DDP'
            device += f' / {kind} x{world}'
        if configured:
            device += ' / ' + ', '.join(configured)
        dtype = hardware.get('dtype') or sig.get('dtype')
        memory = []
        if numeric(hardware.get('free_bytes')) and numeric(hardware.get('total_bytes')):
            memory.append(f'{hardware["free_bytes"] / 2**30:.1f}/{hardware["total_bytes"] / 2**30:.1f} GiB free')
        self.section('Runtime', '  |  '.join([device] +
            [clean(x) for x in (dtype, hardware.get('attention_backend')) if x] + memory))
        self.linear_ce(hardware)
        architecture = sig.get('architecture') or {}
        arch = architecture.get('architecture') if isinstance(architecture, dict) else architecture
        from kai_model.architecture_config import public_architecture

        model = [sig.get('model'), public_architecture(arch), sig.get('method'), hardware.get('optimizer') or sig.get('optimizer')]
        if any(model):
            lr = sig.get('lr')
            lr_note = [f'{("LR cap" if "adafactor" in str(model[-1]).lower() else "LR")} {lr:g}'] if numeric(lr) else []
            warmup_budget = sig.get('warmup_plan_updates')
            if isinstance(schedule := sig.get('lr_schedule'), dict):
                lr_note.append(self.schedule_note(schedule))
            elif type(warmup_budget) is int:
                steps = sig['warmup_steps']
                ratio = steps / warmup_budget if warmup_budget else 0
                lr_note.append(f'Auto LR warmup {steps:,}/{warmup_budget:,} updates ({ratio:.1%})')
            elif sig.get('warmup_steps'):
                lr_note.append(f'LR warmup {sig["warmup_steps"]:,} updates')
            self.section('Model', '  |  '.join([clean(x) for x in model if x] + lr_note))

        policy = run.get('bad_batch_policy') or {}
        if policy.get('enabled'):
            self.section('Bad batch', f'Skip enabled | stop on {policy["max_consecutive"]} consecutive failures'
                         f' | cumulative limit {policy["max_ratio"]:.1%} (grace denominator {policy["ratio_grace_attempts"]})')
        if before_validation and type(run.get('start_step')) is int:
            self.phase('Initial validation', run['start_step'])

    @staticmethod
    def schedule_note(schedule):
        counts = [number(schedule[k]) for k in ('warmup_steps', 'stable_steps', 'decay_steps')]
        return f'Auto WSD: warmup {counts[0]} / stable {counts[1]} / decay {counts[2]} updates'

    def validation(self, row, step):
        if isinstance(row.get('validation'), dict):
            hardware = self.metadata().get('hardware')
            if isinstance(hardware, dict) and hardware:
                self.runtime(hardware, before_validation=False)
            exact = number(row['validation'].get('exact'), '.1%')
            self.section('Validate', f'initial exact match {exact}  |  starting at step {step:,}')
        else:
            loss = number(row['validation_loss'], '.4f')
            metric = 'NTP loss' if self.metadata().get('signature', {}).get('mtp') else 'loss'
            timing = ''
            if numeric(row.get('validation_seconds')):
                timing = f'  |  {row["validation_seconds"]:.2f}s'
                if numeric(row.get('validation_tokens')):
                    timing += f'  |  {row["validation_tokens"]:,} supervised tokens'
            self.section('Validate', f'initial validation {metric} {loss}{timing}  |  starting at step {step:,}')

        if self.notebook_live:
            self.phase('Training', step)

    def rollout_summary(self, row):
        stats = row['rollouts']
        label = {'probe': 'Probe', 'no_signal': 'No signal'}.get(row.get('status'), 'Rollout')
        self.section(label, f'{number(stats.get("mixed"))}/{number(stats.get("groups"))} mixed groups  |  '
                     f'{number(stats.get("all_correct"))} all correct  |  {number(stats.get("all_wrong"))} all wrong  |  '
                     f'{number(stats.get("equal_reward_tokens"))}/{number(stats.get("sampled_tokens"))} '
                     'tokens in equal-reward groups')
        if stats.get('outcomes'):
            self.section('Answers', '  |  '.join(f'{clean(k)} {number(v)}' for k, v in stats['outcomes'].items()))

    def summary(self, row, step):
        if self.notebook_live and self.last_progress is not None:
            old = self.separator + 'saving and validating'
            if old in self.last_progress:
                self.show_notebook(self.last_progress.replace(old, self.separator + 'complete', 1))
                self.end_line()
        cells = [f'{self.stage} finished at step {step:,}']
        if isinstance(row.get('validation_after'), dict):
            before = number((row.get('validation_before') or {}).get('exact'), '.1%')
            after = number(row['validation_after'].get('exact'), '.1%')
            cells.append(f'validation exact {before} {self.arrow} {after}')
        elif 'validation_loss_after' in row:
            before = number(row.get('validation_loss_before'), '.4f')
            after = number(row['validation_loss_after'], '.4f')
            metric = 'NTP loss' if self.metadata().get('signature', {}).get('mtp') else 'loss'
            cells.append(f'validation {metric} {before} {self.arrow} {after}')
        if numeric(row.get('validation_seconds_total')):
            cells.append(f'validation {row["validation_seconds_total"]:.1f}s '
                         f'({number(row.get("validation_overhead_fraction"), ".1%")} overhead)')
        if numeric(row.get('checkpoint_seconds_total')):
            cells.append(f'checkpoints {row["checkpoint_seconds_total"]:.1f}s')
        if numeric(row.get('validation_deferred_total')) and row['validation_deferred_total']:
            cells.append(f'{row["validation_deferred_total"]:,} validations deferred')
        if row.get('best_checkpoint_deferred'):
            cells.append('best checkpoint deferred')
        if numeric(row.get('best_step')):
            cells.append(f'best step {row["best_step"]:,} / loss {number(row.get("best_validation_loss"), ".4f")}')
        tokens = row.get('supervised_tokens_this_run', row.get('policy_tokens_this_run'))
        if numeric(tokens):
            cells.append(f'{tokens:,} tokens this run')
        if numeric(row.get('skipped_this_run')):
            cells.append(f'{row["skipped_this_run"]:,} skipped groups')
        if numeric(row.get('skipped_batches_this_run')) and row['skipped_batches_this_run']:
            cells.append(f'{row["skipped_batches_this_run"]:,} skipped updates this run')
            if numeric(row.get('attempt')):
                cells.append(f'{row["attempt"]:,} attempts total')
            if row.get('stop_reason') == 'epoch_limit' and self.bounds() and step < self.bounds():
                cells.append('data exhausted before planned successful updates')
        if isinstance(row.get('rollouts'), dict) and row['rollouts'].get('groups'):
            self.rollout_summary(row)
        self.section('Complete', '  |  '.join(cells))
        if self.output:
            self.section('Files', f'{clean(self.output)}/  (metrics.jsonl, summary.json, checkpoint.pt)')

    def backup(self, row, step):
        remote = row['remote']
        paused = row['status'] == 'paused_uploaded'
        revision = clean(remote.get('revision', ''))[:12]
        where = f'{clean(remote.get("repo", ""))}/{clean(remote.get("path", ""))}'
        detail = f'Private Hub checkpoint verified  |  step {step:,}  |  {where}'
        if revision:
            detail += f' @ {revision}'
        self.section('Paused' if paused else 'Backup', detail)
        if paused and self.output:
            self.section('Resume', f'checkpoint and receipt: {clean(self.output)}/')

    def line(self, line):
        if not line.startswith('{'):
            self.static(line)
            return
        try:
            row = json.loads(line)
        except ValueError:
            self.static(line)
            return
        if not isinstance(row, dict):
            self.static(line)
            return
        step = row.get('step')
        if (all(isinstance(row.get(k), dict) for k in ('train', 'validation'))
                and all('supervised_tokens' in row[k] for k in ('train', 'validation'))) or (
                'train_prompts' in row and 'validation_prompts' in row):
            self.dataset(row)
            if isinstance(schedule := row.get('lr_schedule'), dict):
                self.section('WSD', self.schedule_note(schedule))
            elif isinstance(warmup := row.get('warmup'), dict):
                self.section('Warmup', f'Auto LR warmup {number(warmup["steps"])}/'
                             f'{number(warmup["planned_updates"])} updates ({number(warmup["ratio"], ".1%")})')
        elif row.get('status') in ('probe', 'no_signal') and isinstance(row.get('rollouts'), dict):
            self.rollout_summary(row)
            if self.output:
                self.section('Files', f'{clean(self.output)}/  (metrics.jsonl, summary.json)')
        elif type(row.get('probe_group')) is int:
            self.section('Probe', f'Group {number(row["probe_group"])}  |  {clean(row.get("outcome"))}  |  '
                         f'correct {number(row.get("exact"), ".1%")}  |  {number(row.get("sampled_tokens"))} tokens')
        elif isinstance(row.get('files'), dict) and isinstance(row.get('counts'), dict) and (
                all(isinstance(row['files'].get(k), dict) for k in ('train', 'validation'))):
            train = number(row['files']['train'].get('rows'))
            valid = number(row['files']['validation'].get('rows'))
            self.section('Prepared', f'{train} training examples  |  {valid} validation examples')
        elif ('name' in row or 'device' in row) and any(k in row for k in ('dtype', 'attention_backend', 'devices')):
            self.runtime(row)
        elif type(step) is int and numeric(row.get('seconds')) and (
                'loss' in row or 'attempts' in row or row.get('skipped') is True):
            if row.get('skipped') is True:
                self.section('Skipped', f'Attempt {number(row.get("attempt"))}: {clean(row.get("reason", "non-finite"))}'
                             f'  |  optimizer step {step:,} unchanged')
            self.draw(row, step)
        elif type(step) is int and (
                'validation_loss_after' in row or isinstance(row.get('validation_after'), dict)):
            self.summary(row, step)
        elif type(step) is int and ('validation_loss' in row or isinstance(row.get('validation'), dict)):
            self.validation(row, step)
        elif (type(step) is int and row.get('status') in ('paused_uploaded', 'completed_uploaded')
              and isinstance(row.get('remote'), dict)):
            self.backup(row, step)
        else:
            self.static(line)

    def draw(self, row, step):
        limit = self.bounds()
        count, unit = step, 'updates'
        attempt, attempt_limit = row.get('attempt'), self.metadata().get('attempt_limit')
        # Training ends at either the successful-step cap or exhaustion of data attempts.
        # Use whichever is nearer, without labeling skipped work as an optimizer update.
        if (type(attempt) is int and type(attempt_limit) is int and attempt_limit > 0
                and (limit is None or attempt / attempt_limit > step / limit)):
            count, limit, unit = attempt, attempt_limit, 'attempts'
        width = max(26, get_terminal_size(fallback=(100, 24)).columns - 1) if self.animated else None
        ratio = min(1., max(0., count / limit)) if limit else 0.
        if limit:
            plain, rendered = self.style.meter(self.label, ratio, f'{count:,}', f'{limit:,}', unit,
                                               columns=width)
            if width is not None and len(plain) > width:
                plain, rendered = self.style.meter(self.stage, ratio, f'{count:,}', f'{limit:,}', unit,
                                                   columns=width)
                if len(plain) > width:
                    counter = self.style.counter(ratio, f'{count:,}', f'{limit:,}')
                    plain = rendered = f'{self.stage}  {counter}'
        else:
            plain = rendered = f'{self.label}  step {step:,}'
        extras = []
        if type(attempt) is int and attempt != step:
            if unit == 'attempts':
                extras.append(f'{step:,} successful updates')
            else:
                extras.append(f'attempt {attempt:,}')
            if numeric(row.get('skipped_batches_total')):
                extras.append(f'{row["skipped_batches_total"]:,} skipped')
        loss = row.get('loss', row.get('policy_loss'))
        ntp, mtp = row.get('ntp_loss'), row.get('mtp_loss')
        split = numeric(ntp) and numeric(mtp)
        if split:
            pair = self.separator.join((f'NTP loss {ntp:.4f}', f'MTP loss {mtp:.4f}'))
            if width is not None and len(plain + self.separator + pair) > width:
                counter = self.style.counter(ratio, f'{count:,}', f'{limit:,}') if limit else f'step {step:,}'
                plain = rendered = f'{self.stage}  {counter}'
                if len(plain + self.separator + pair) > width:
                    pair = f'NTP {ntp:.4f} MTP {mtp:.4f}'
                if len(plain + self.separator + pair) > width:
                    plain = rendered = ''
            item = (self.separator if plain else '') + pair
            plain += item
            rendered += item
        if numeric(row.get('mtp_depth')):
            extras.append(f'MTP depth {row["mtp_depth"]}')
        if numeric(row.get('learning_rate')):
            phase = row.get('lr_phase')
            tag = f' ({phase})' if phase in ('warmup', 'stable', 'decay') else ''
            extras.append(f'LR {row["learning_rate"]:.4g}{tag}')
        if numeric(loss):
            extras.append(f'{"total loss" if split else "loss"} {loss:.4f}')
        if row.get('validation_kind') == 'periodic' and numeric(row.get('validation_loss')):
            extras.append(f'val loss {row["validation_loss"]:.4f}')
            if numeric(row.get('validation_seconds')):
                extras.append(f'val {row["validation_seconds"]:.2f}s')
            if numeric(row.get('validation_overhead_fraction')):
                extras.append(f'val overhead {row["validation_overhead_fraction"]:.1%}')
        elif row.get('validation_kind') == 'periodic' and numeric(row.get('validation_exact')):
            extras.append(f'val exact {row["validation_exact"]:.1%}')
        elif row.get('validation_kind') == 'periodic_incomplete':
            extras.append('val incomplete')
        elif row.get('validation_kind') == 'periodic_deferred':
            extras.append('val deferred')
        if numeric(row.get('checkpoint_seconds')) and row['checkpoint_seconds'] > 0:
            extras.append(f'ckpt {row["checkpoint_seconds"]:.2f}s')
        if row.get('best_checkpoint_deferred') is True:
            extras.append('best ckpt deferred')
        if numeric(row.get('supervised_tokens_per_second')):
            extras.append(f'{row["supervised_tokens_per_second"]:,.0f} tok/s')
        if numeric(row.get('attempts')):
            extras.append(f'attempt {row["attempts"]:,}')
            if numeric(row.get('exact')):
                extras.append(f'exact {row["exact"]:.0%}')
            if row.get('skipped') == 'equal_rewards':
                extras.append('no update: equal rewards')
        elif limit and count < limit:
            seconds = row.get('wall_seconds', row['seconds'])
            if not numeric(seconds) or seconds <= 0:
                seconds = row['seconds']
            self.mean_seconds = seconds if self.mean_seconds is None else (.2 * seconds + .8 * self.mean_seconds)
            extras.append(f'ETA {duration((limit - count) * self.mean_seconds)}')
        peak = row.get('peak_allocated_per_gpu') or [row.get('peak_allocated_bytes')]
        sizes = [size for size in peak if numeric(size)] if isinstance(peak, (list, tuple)) else []
        if sizes:
            extras.append(f'VRAM {max(sizes) / 2**30:.1f} GiB')
        if numeric(row.get('peak_allocated_tpu_bytes')):
            extras.append(f'TPU {row["peak_allocated_tpu_bytes"] / 2**30:.1f} GiB')
        if numeric(row.get('epoch')):
            extras.append(f'epoch {row["epoch"]:,}')
        if limit and count >= limit:
            extras.insert(0, 'saving and validating')
        for value in extras:
            item = self.separator + value
            if width is None or len(plain) + len(item) <= width:
                plain += item
                rendered += item
        if self.notebook_live:
            if self.notebook_row is not None:
                now = monotonic()
                if (self.last_snapshot is not None and now - self.last_snapshot < .15
                        and (not limit or count < limit)):
                    return
                self.last_snapshot = now
            self.last_progress = rendered
            self.show_notebook(rendered)
        elif self.animated:
            self.clear()
            self.stream.write(rendered)
            self.live = True
            self.stream.flush()
        else:
            # A redirected notebook stream cannot be rewritten. Keep
            # occasional readable snapshots without cursor controls.
            if self.notebook_child:
                now = monotonic()
                if (self.last_snapshot is not None and now - self.last_snapshot < 2.
                        and (not limit or count < limit)):
                    return
                self.last_snapshot = now
            self.static(rendered)
            self.stream.flush()


@contextmanager
def training_display(stage, flags, *, preflight=False):
    """Render training output only; progress rows and artifacts remain untouched."""
    output = option(flags, '--output')
    mode = option(flags, '--log-format') or os.environ.get('KAI_LOG_FORMAT', 'text')
    rank = os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0'))
    parallelism = option(flags, '--parallelism')
    worker = 'LOCAL_RANK' in os.environ
    distributed = '--ddp' in flags or '--fsdp2' in flags or worker
    launcher = option(flags, '--nproc') is not None or (parallelism in ('ddp', 'fsdp2') and not worker)
    preview = preflight or ('--dry-run' in flags and ('--warmup' in flags or '--wsd' in flags))
    if (mode == 'json' or (not output and not preview) or '--help' in flags or '-h' in flags
            or ('--dry-run' in flags and not preview) or launcher
            or (distributed and rank != '0') or isinstance(sys.stdout, TerminalProgress)):
        yield
        return
    # The launcher and non-leading ranks were excluded above. The one
    # visible worker uses the same terminal rules as single-device training.
    live = (os.environ.get('TERM', '') != 'dumb' and bool(getattr(sys.stdout, 'isatty', lambda: False)()))
    display = TerminalProgress(sys.stdout, stage, output, live=live)
    if display.notebook_live and '--dry-run' not in flags:
        display.phase('Preparing data and model')
    else:
        display.section(stage.upper(), 'checking data before training' if '--dry-run' in flags
                        else 'preparing data and model')
    with redirect_stdout(display):
        try:
            yield
        finally:
            display.close()


def main(argv=None):
    """Hosted launcher for the same trainer entry points; forwards all training options."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in ('cpt', 'sft', 'rl', 'qat'):
        raise SystemExit('Usage: python -m training.progress {cpt,sft,rl,qat} [training options]')
    stage, *flags = args
    from . import rl, train
    if stage != 'rl':
        if option(flags, '--stage') not in (None, stage):
            raise SystemExit('Hosted console stage does not match --stage')
        if option(flags, '--stage') is None:
            flags.extend(('--stage', stage))
    with training_display(stage, flags, preflight=True):
        return rl.main(flags) if stage == 'rl' else train.main(flags)


if __name__ == '__main__':
    main()
