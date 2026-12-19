"""Interactive, display-only training progress; redirected stdout stays JSON."""
from contextlib import contextmanager, redirect_stdout
import json
import math
import os
from pathlib import Path
from shutil import get_terminal_size
import sys


def option(flags, name):
    for index, flag in enumerate(flags):
        if flag.startswith(name + '='):
            return flag.partition('=')[2]
        if flag == name and index + 1 < len(flags):
            return flags[index + 1]


def duration(seconds):
    total = max(0, round(seconds))
    hours, tail = divmod(total, 3600)
    minutes, secs = divmod(tail, 60)
    return f'{hours}h {minutes:02}m' if hours else f'{minutes:02}:{secs:02}'


def numeric(value):
    return type(value) in (float, int) and math.isfinite(value)


class TerminalProgress:
    def __init__(self, stream, stage, output):
        self.stream = stream
        self.stage = stage.upper()
        self.output = Path(output)
        self.run = {}
        self.buffer = ''
        self.live = False
        self.mean_seconds = None
        self.color = 'NO_COLOR' not in os.environ
        try:
            '━─│→'.encode(getattr(stream, 'encoding', None) or 'utf-8')
            self.blocks, self.separator, self.arrow = '━─', '  │  ', '→'
        except UnicodeEncodeError:
            self.blocks, self.separator, self.arrow = '#-', '  |  ', '->'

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
            self.clear()
            self.stream.write(self.buffer)
            self.buffer = ''
        self.stream.flush()

    def clear(self):
        if self.live:
            self.stream.write('\r\x1b[2K')
            self.live = False

    def close(self):
        if self.live:
            self.stream.write('\n')
            self.live = False
        self.flush()

    def static(self, line):
        if self.live:
            self.stream.write('\n')
            self.live = False
        self.stream.write(line + '\n')

    def bounds(self):
        if not self.run:
            try:
                value = json.loads((self.output / 'run.json').read_text(encoding='utf-8'))
                if isinstance(value, dict):
                    self.run = value
            except (ValueError, OSError):
                pass
        limit = self.run.get('stop_step', self.run.get('max_steps'))
        return limit if type(limit) is int and limit > 0 else None

    def line(self, line):
        if not line.startswith('{'):
            self.static(line)
            return
        try:
            row = json.loads(line)
        except ValueError:
            self.static(line)
            return
        step = row.get('step')
        if type(step) is not int:
            self.static(line)
        elif numeric(row.get('seconds')) and ('loss' in row or 'attempts' in row):
            self.draw(row, step)
        elif numeric(row.get('validation_loss_after')) and numeric(row.get('validation_loss_before')):
            self.static(f'  {self.stage} finished | step {step:,} | validation loss '
                        f'{row["validation_loss_before"]:.4f} {self.arrow} {row["validation_loss_after"]:.4f}')
        elif numeric(row.get('validation_loss')):
            self.static(f'  {self.stage} | initial validation loss {row["validation_loss"]:.4f} '
                        f'| starting at step {step:,}')
        else:
            self.static(line)

    def draw(self, row, step):
        limit = self.bounds()
        width = max(30, get_terminal_size(fallback=(100, 24)).columns - 1)
        ratio = min(1., step / limit) if limit else 0.
        bar_width = 20 if width >= 95 else 12 if width >= 70 else 6
        filled = round(bar_width * ratio)
        bar = self.blocks[0] * filled + self.blocks[1] * (bar_width - filled)
        colored = f'\x1b[36m{bar}\x1b[0m' if self.color else bar
        counter = f'{step:,}/{limit:,}  {ratio:>3.0%}' if limit else f'step {step:,}'
        plain = f'  {self.stage} [{bar}] {counter}' if limit else f'  {self.stage} {counter}'
        rendered = f'  {self.stage} [{colored}] {counter}' if limit else plain
        extras = []
        loss = row.get('loss', row.get('policy_loss'))
        if numeric(loss):
            extras.append(f'loss {loss:.4f}')
        if numeric(row.get('supervised_tokens_per_second')):
            extras.append(f'{row["supervised_tokens_per_second"]:,.0f} tok/s')
        if 'attempts' in row:
            extras.append(f'attempts {row["attempts"]:,}')
            if numeric(row.get('exact')):
                extras.append(f'exact {row["exact"]:.0%}')
        elif limit and step < limit:
            seconds = row['seconds']
            self.mean_seconds = seconds if self.mean_seconds is None else (.2 * seconds + .8 * self.mean_seconds)
            extras.append(f'ETA {duration((limit - step) * self.mean_seconds)}')
        peak = row.get('peak_allocated_per_gpu') or [row.get('peak_allocated_bytes')]
        sizes = [size for size in peak if numeric(size)]
        if sizes:
            extras.append(f'VRAM {max(sizes) / 2**30:.1f} GiB')
        if limit and step >= limit:
            extras.insert(0, 'finalizing')
        for value in extras:
            item = self.separator + value
            if len(plain) + len(item) <= width:
                plain += item
                rendered += item
        self.clear()
        self.stream.write(rendered)
        self.live = True


@contextmanager
def training_display(stage, flags):
    """Draw aggregation only for interactive local runs; never touch metrics or checkpoint state."""
    output = option(flags, '--output')
    if (not sys.stdout.isatty() or os.environ.get('TERM', '') == 'dumb' or not output
            or '-h' in flags or '--help' in flags or '--dry-run' in flags
            or '--ddp' in flags or option(flags, '--nproc') is not None or 'LOCAL_RANK' in os.environ):
        yield
        return
    display = TerminalProgress(sys.stdout, stage, output)
    display.static(f'  {stage.upper()} | preparing data and model')
    with redirect_stdout(display):
        try:
            yield
        finally:
            display.close()
