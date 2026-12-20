"""Rate-limited preparation progress on stderr; artifacts and stdout stay unchanged."""
import os
from shutil import get_terminal_size
import sys
from time import monotonic

from .progress_style import ProgressStyle, notebook_events, notebook_shell, notebook_view, progress_update


def add_progress_option(parser):
    parser.add_argument('--no-progress', action='store_true',
                        help='hide preparation progress on stderr')


def amount(value, unit):
    if unit == 'bytes':
        scaled = float(value)
        for suffix in ('B', 'KiB', 'MiB', 'GiB'):
            if scaled < 1024 or suffix == 'GiB':
                return f'{scaled:.1f} {suffix}' if suffix != 'B' else f'{value:,} B'
            scaled /= 1024
    return f'{value:,}'


class DataProgress:
    def __init__(self, label, total=None, *, unit='rows', enabled=False, stream=None, clock=monotonic):
        self.label, self.unit, self.enabled = label, unit, enabled
        self.total = total if type(total) is int and total >= 0 else None
        self.stream = sys.stderr if stream is None else stream
        self.clock = clock
        self.current = 0
        self.last_update = None
        self.view = notebook_view(self.stream) if enabled and not notebook_events() else None
        self.notebook = self.view is not None or notebook_events()
        self.live = (enabled and not self.notebook and not notebook_shell() and os.environ.get('TERM', '') != 'dumb'
                     and bool(getattr(self.stream, 'isatty', lambda: False)()))
        self.style = ProgressStyle(self.stream, color=self.live)

    def __enter__(self):
        self.render()
        return self

    def __exit__(self, error_type, *_):
        if error_type is None:
            self.render(final=True)
        elif self.live:
            self.emit('\n')

    def advance(self, count=1):
        if not self.enabled:
            return
        self.current += count
        if self.total is not None and self.current >= self.total:
            return  # Show 100% only once the phase has actually finished.
        self.render()

    def steps(self, items):
        if not self.enabled:
            yield from items
            return
        for item in items:
            yield item
            self.advance()

    def render(self, *, final=False):
        if not self.enabled:
            return
        now = self.clock()
        if not final and self.last_update is not None and now - self.last_update < (.15 if self.live else 2.):
            return
        self.last_update = now
        done = amount(self.current, self.unit)
        if self.total:
            ratio = min(self.current / self.total, 1.0 if final else .99)
            columns = get_terminal_size((100, 24)).columns if self.live else None
            _, bar = self.style.bar(ratio, columns)
            units = '' if self.unit == 'bytes' else self.unit
            detail = self.style.counter(ratio, done, amount(self.total, self.unit), units)
            line = f'{self.label} [{bar}] {detail}'
        else:
            line = f'{self.label}  {done}' + (f' {self.unit}' if self.unit != 'bytes' else '')
            if final:
                line += '  done'
        if self.notebook:
            try:
                progress_update(self.stream, self.view, 'prepare', line)
            except (OSError, ValueError):
                self.enabled = False
        else:
            self.emit(('\r\x1b[2K' if self.live else '') + line + ('\n' if final or not self.live else ''))

    def emit(self, text):
        try:
            self.stream.write(text)
            self.stream.flush()
        except (OSError, ValueError):
            self.enabled = self.live = False  # A closed stderr should not stop preparation.
