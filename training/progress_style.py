"""Shared visual and notebook transport for data and training progress."""
import json
import os
import signal
import subprocess
import sys

NOTEBOOK_PREFIX = 'LAI_NOTEBOOK_PROGRESS_V1\t'


def notebook_events():
    # Explicit handshake: never emit private transport records in ordinary pipes or shells.
    return os.environ.get('LAI_NOTEBOOK_PROGRESS') == 'events'


def event(stream, channel, line):
    stream.write(NOTEBOOK_PREFIX + json.dumps({'channel': channel, 'line': line}, ensure_ascii=False) + '\n')
    stream.flush()


def notebook_shell():
    """Notebook subprocesses may look like a TTY but aren't full terminals."""
    return any(os.environ.get(key) for key in ('JPY_PARENT_PID', 'JPY_SESSION_NAME',
                                               'KAGGLE_KERNEL_RUN_TYPE', 'COLAB_RELEASE_TAG'))


def notebook_view(stream):
    """IPython MIME output is only available inside the live kernel."""
    ipython = sys.modules.get('IPython')
    get_ipython = getattr(ipython, 'get_ipython', None)
    if get_ipython is None or getattr(get_ipython(), 'kernel', None) is None:
        return None
    try:
        from IPython.display import Pretty, display
    except ImportError:
        return None
    return NotebookView(stream, Pretty, display)


class NotebookView:
    def __init__(self, stream, pretty, display):
        self.stream, self.pretty, self.display = stream, pretty, display
        self.handles = {}

    def update(self, channel, line):
        if self.display is not None:
            try:
                value = self.pretty(line)
                if channel in self.handles:
                    self.handles[channel].update(value)
                else:
                    handle = self.display(value, display_id=True)
                    if handle is None:
                        raise RuntimeError('Notebook does not support display updates')
                    self.handles[channel] = handle
                return
            except Exception:
                # Display errors must not stop a running job.
                self.display = None
        # A plain-text fallback cannot remove a printed plan progress line.
        # Keep the final report and errors readable even without a display.
        if channel != 'plan':
            print(line, file=self.stream, flush=True)

    def relay(self, raw):
        if raw.startswith(NOTEBOOK_PREFIX):
            try:
                data = json.loads(raw[len(NOTEBOOK_PREFIX):])
                channel, line = data['channel'], data['line']
                if channel not in ('prepare', 'training', 'plan', 'doctor') or not isinstance(line, str) or len(line) > 4096:
                    raise ValueError('Invalid progress record')
            except (ValueError, KeyError, TypeError):
                pass
            else:
                self.update(channel, line)
                return
        print(raw, end='' if raw.endswith('\n') else '\n', file=self.stream, flush=True)


def progress_update(stream, view, channel, line):
    if view is None:
        event(stream, channel, line)
    else:
        view.update(channel, line)


def relay_notebook(argv, view):
    """Stream complete child records and return its exit status, even on error."""
    env = dict(os.environ, LAI_NOTEBOOK_PROGRESS='events', PYTHONUNBUFFERED='1')
    session = os.name == 'posix'
    with subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding='utf-8', errors='replace', bufsize=1, start_new_session=session) as child:
        try:
            for line in child.stdout:
                view.relay(line)
            return child.wait()
        except BaseException:
            def stop(sig):
                try:
                    if session:
                        os.killpg(child.pid, sig)
                    elif child.poll() is None:
                        child.terminate() if sig == signal.SIGTERM else child.kill()
                except ProcessLookupError:
                    pass
            stop(signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                stop(signal.SIGKILL if session else signal.SIGTERM)
                if not session and child.poll() is None:
                    child.kill()
                child.wait()
            raise


def run_in_notebook(argv):
    """Run a CLI (including a separate .venv) from a Python notebook cell."""
    view = notebook_view(sys.stdout)
    code = relay_notebook(argv, view) if view is not None else subprocess.run(argv, check=False).returncode
    if code:
        raise subprocess.CalledProcessError(code, argv)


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
    """A single live row; transient commands retain plain milestones only on failure."""

    def __init__(self, command, stages, *, enabled=True, stream=None, transient=False):
        self.stream = sys.stderr if stream is None else stream
        self.enabled = enabled
        self.view = notebook_view(self.stream) if enabled and not notebook_events() else None
        self.notebook = enabled and (self.view is not None or notebook_events())
        shell = enabled and not self.notebook and notebook_shell()
        # Notebook ! commands use a pseudo-terminal. Write the transient row
        # to stdout, where the final report will overwrite it. A plain pipe
        # should not receive cursor-control characters, even in a notebook.
        shell_stream = sys.stdout if stream is None else stream
        self.notebook_row = (transient and shell and getattr(shell_stream, 'isatty', lambda: False)())
        if self.notebook_row:
            self.stream = shell_stream
        self.live = (enabled and not self.notebook and not shell
                     and self.stream.isatty() and os.environ.get('TERM') != 'dumb')
        self.animated = self.live or self.notebook or self.notebook_row
        self.style = ProgressStyle(self.stream, color=self.live)
        self.command = command
        self.stages = stages
        self.label = self.short_label = command
        self.active = False
        self.row_width = 0
        self.transient = enabled and transient
        self.milestones = [] if self.transient and not self.notebook else None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.clear()
        if self.milestones:
            print('\n'.join(self.milestones), file=self.stream, flush=True)

    def dismiss(self):
        """Remove this command's progress, without clearing other terminal/cell output."""
        self.clear()
        if self.milestones is not None:
            self.milestones.clear()
        if self.transient and self.notebook:
            # Reuse our display ID to blank only the progress output. The empty
            # text is also compatible with existing notebook relay clients.
            progress_update(self.stream, self.view, self.command.lower(), '')

    def clear(self):
        if self.active:
            if self.notebook_row:
                self.stream.write('\r' + ' ' * self.row_width + '\r')
                self.row_width = 0
            else:
                self.stream.write('\r\x1b[2K')
            self.stream.flush()
            self.active = False

    def stage(self, number, name, detail):
        self._stage(number, name)
        self.update(detail)

    def update(self, detail, *, count=None, tty_only=False):
        if not self.enabled or (tty_only and not self.animated):
            return
        columns = self._columns()
        line = self._line(detail, count, columns)
        if self.notebook:
            progress_update(self.stream, self.view, self.command.lower(), line)
        elif self.live or self.notebook_row:
            if len(line) >= columns:
                line = self._line(detail, count, columns, compact=True)
            if len(line) >= columns:
                line = line[:max(0, columns - 4)] + '...'
            if self.notebook_row:
                # Carriage returns and padding work in notebook stream output
                # without ANSI cursor escapes. Start on our own line so an
                # earlier print without a newline cannot be overwritten.
                self.row_width = max(self.row_width, len(line))
                self.stream.write(('\r' if self.active else '\n') + line.ljust(self.row_width))
            else:
                self.stream.write('\r\x1b[2K' + self.style.accent(line))
            self.stream.flush()
            self.active = True
        elif not self.transient:
            print(line, file=self.stream, flush=True)

    def finish(self, detail, *, status='OK', count=None, stage=None):
        if stage is not None:
            self._stage(*stage)
        if self.transient:
            detail = f'[{status}] {detail}'
            if self.milestones is not None:
                self.milestones.append(self._line(detail, count, self._columns()))
            self.update(detail, count=count)
        elif self.enabled:
            self.clear()
            line = self._line(f'{self.style.accent(f"[{status}]")} {detail}', count, self._columns())
            if self.notebook:
                progress_update(self.stream, self.view, self.command.lower(), line)
            else:
                print(line, file=self.stream, flush=True)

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
