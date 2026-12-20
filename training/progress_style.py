"""Shared visual and notebook transport for data and training progress."""
import json
import os
import sys

NOTEBOOK_PREFIX = 'LAI_NOTEBOOK_PROGRESS_V1\t'


def notebook_events():
    # Explicit handshake: never emit private transport records in ordinary pipes or shells.
    return os.environ.get('LAI_NOTEBOOK_PROGRESS') == 'events'


def event(stream, channel, line):
    stream.write(NOTEBOOK_PREFIX + json.dumps({'channel': channel, 'line': line}, ensure_ascii=False) + '\n')
    stream.flush()


class ProgressStyle:
    def __init__(self, stream, *, color=False):
        self.color = color and 'NO_COLOR' not in os.environ
        try:
            '━─│→'.encode(getattr(stream, 'encoding', None) or 'utf-8')
            self.blocks, self.separator, self.arrow = '━─', '  │  ', '→'
        except UnicodeEncodeError:
            self.blocks, self.separator, self.arrow = '#-', '  |  ', '->'

    def accent(self, text):
        return f'\x1b[36m{text}\x1b[0m' if self.color else text

    def bar(self, ratio, columns=None):
        width = 16 if columns is None or columns >= 95 else 10 if columns >= 70 else 5
        filled = round(width * min(1., max(0., ratio)))
        plain = self.blocks[0] * filled + self.blocks[1] * (width - filled)
        return plain, self.accent(plain)

    @staticmethod
    def counter(ratio, done, total, units=''):
        label = f' {units}' if units else ''
        return f'{done}/{total}{label}  {ratio:>3.0%}'


class CommandProgress:
    """A single live terminal row, with plain milestones when redirected."""

    def __init__(self, command, stages, *, enabled=True, stream=None):
        self.stream = sys.stderr if stream is None else stream
        self.enabled = enabled
        self.live = enabled and self.stream.isatty() and os.environ.get('TERM') != 'dumb'
        self.style = ProgressStyle(self.stream, color=self.live)
        self.command = command
        self.stages = stages
        self.label = self.short_label = command
        self.active = False

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.clear()

    def clear(self):
        if self.active:
            self.stream.write('\r\x1b[2K')
            self.stream.flush()
            self.active = False

    def stage(self, number, name, detail):
        self._stage(number, name)
        self.update(detail)

    def update(self, detail, *, count=None, tty_only=False):
        if not self.enabled or (tty_only and not self.live):
            return
        columns = self._columns()
        line = self._line(detail, count, columns)
        if self.live:
            if len(line) >= columns:
                line = self._line(detail, count, columns, compact=True)
            if len(line) >= columns:
                line = line[:max(0, columns - 4)] + '...'
            self.stream.write('\r\x1b[2K' + self.style.accent(line))
            self.stream.flush()
            self.active = True
        else:
            print(line, file=self.stream, flush=True)

    def finish(self, detail, *, status='OK', count=None, stage=None):
        if stage is not None:
            self._stage(*stage)
        if self.enabled:
            self.clear()
            print(self._line(f'{self.style.accent(f"[{status}]")} {detail}', count, self._columns()),
                  file=self.stream, flush=True)

    def _stage(self, number, name):
        self.short_label = f'{self.command} [{number}/{self.stages}]'
        self.label = f'{self.short_label} {name}'

    def _line(self, detail, count, columns, *, compact=False):
        parts = [self.short_label if compact else self.label]
        if count is not None:
            done, total, units = count
            if total > 0:
                graphic, _ = self.style.bar(done / total, 50 if compact else columns)
                parts.append(f'[{graphic}] {done}/{total} {units}')
        parts.append(detail)
        return ' | '.join(parts)

    def _columns(self):
        if self.live:
            try:
                return os.get_terminal_size(self.stream.fileno()).columns or 80
            except (AttributeError, OSError, ValueError):
                pass
        return 80
