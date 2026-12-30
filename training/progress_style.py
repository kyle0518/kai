"""Shared visual and notebook transport for data and training progress."""
import json
import os
import signal
import subprocess
import sys
import textwrap

NOTEBOOK_PREFIX = 'KAI_NOTEBOOK_PROGRESS_V1\t'
SUMMARY_CHANNEL = 'final-report'
SUMMARY_LIMIT = 1024 * 1024


def notebook_events():
    # Explicit handshake: never emit private transport records in ordinary pipes or shells.
    return os.environ.get('KAI_NOTEBOOK_PROGRESS') == 'events'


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
    # Clearing the cell requires its live kernel, not a child process's ANSI
    # terminal. Preserve progress rendering if clear_output isn't available.
    try:
        from IPython.display import clear_output
    except ImportError:
        clear_output = None
    return NotebookView(stream, Pretty, display, clear_output=clear_output)


class NotebookView:
    def __init__(self, stream, pretty, display, *, clear_output=None):
        self.stream, self.pretty, self.display = stream, pretty, display
        self.clear_output = clear_output
        self.handles = {}
        self.training_line = None
        self.request_summary = False
        self.summary = None

    def finish_report(self, text):
        """Replace cell output only after a completed command; otherwise retain the logs."""
        if self.clear_output is None:
            return
        try:
            self.stream.flush()
            self.clear_output(wait=True)
        except Exception:
            # If the frontend rejects clearing, do not try terminal escapes.
            print('Could not clear notebook output; diagnostics retained.', file=self.stream, flush=True)
        self.handles.clear()
        self.training_line = None
        print(text, end='' if text.endswith('\n') else '\n', file=self.stream, flush=True)

    def finish_relay(self, code):
        if not self.request_summary:
            return
        if code:
            print(f'KAI command failed (exit {code}); diagnostic logs retained above.',
                  file=self.stream, flush=True)
        elif self.summary is not None:
            self.finish_report(self.summary)

    def _take_training_slot(self, line):
        """Commit text in the live training slot without leaving an empty output."""
        # display_id updates replace an output in place; they do not move it.
        # Reuse that output for the new diagnostic, then append a fresh footer.
        handle = self.handles['training']
        handle.update(self.pretty(line))
        return self.handles.pop('training')

    def _training_at_tail(self):
        return self.display is not None and self.training_line and 'training' in self.handles

    def update(self, channel, line):
        if self.display is not None:
            try:
                value = self.pretty(line)
                if channel in self.handles:
                    self.handles[channel].update(value)
                elif channel != 'training' and self._training_at_tail():
                    # A new preparation/status channel must not bury the
                    # training row either. Its future updates can stay in place.
                    self.handles[channel] = self._take_training_slot(line)
                    self.update('training', self.training_line)
                else:
                    self.stream.flush()
                    handle = self.display(value, display_id=True)
                    if handle is None:
                        raise RuntimeError('Notebook does not support display updates')
                    self.handles[channel] = handle
                if channel == 'training':
                    self.training_line = line
                return
            except Exception:
                # Display errors must not stop a running job.
                self.display = None
        # A plain-text fallback cannot remove a printed plan progress line.
        # Keep the final report and errors readable even without a display.
        if channel != 'plan':
            print(line, file=self.stream, flush=True)

    def _relay_log(self, raw):
        if self._training_at_tail():
            try:
                self._take_training_slot(raw.removesuffix('\n'))
            except Exception:
                self.display = None
            else:
                # The diagnostic is already committed. If publishing a new
                # footer fails, update() falls back to a plain progress line.
                self.update('training', self.training_line)
                return
        print(raw, end='' if raw.endswith('\n') else '\n', file=self.stream, flush=True)

    def relay(self, raw):
        if raw.startswith(NOTEBOOK_PREFIX):
            try:
                data = json.loads(raw[len(NOTEBOOK_PREFIX):])
                channel, line = data['channel'], data['line']
                if (channel == SUMMARY_CHANNEL and self.request_summary and isinstance(line, str)
                        and 0 < len(line) <= SUMMARY_LIMIT):
                    self.summary = line
                    return
                if channel not in ('prepare', 'training', 'plan', 'doctor') or not isinstance(line, str) or len(line) > 4096:
                    raise ValueError('Invalid progress record')
            except (ValueError, KeyError, TypeError):
                pass
            else:
                self.update(channel, line)
                return
        self._relay_log(raw)


def progress_update(stream, view, channel, line):
    if view is None:
        event(stream, channel, line)
    else:
        view.update(channel, line)


def relay_notebook(argv, view, *, summarize=False):
    """Stream complete child records and return its exit status, even on error."""
    env = dict(os.environ, KAI_NOTEBOOK_PROGRESS='events', PYTHONUNBUFFERED='1')
    # Only a live-kernel caller that owns this cell may erase output. Ordinary
    # process relays (including distributed train) retain their existing behavior.
    view.request_summary = summarize and callable(view.clear_output)
    view.summary = None
    env.pop('KAI_NOTEBOOK_SUMMARY', None)
    if view.request_summary:
        env['KAI_NOTEBOOK_SUMMARY'] = 'enabled'
    session = os.name == 'posix'
    with subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding='utf-8', errors='replace', bufsize=1, start_new_session=session) as child:
        try:
            for line in child.stdout:
                view.relay(line)
            code = child.wait()
            view.finish_relay(code)
            return code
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
    """Run a CLI in a dedicated Python cell; successful experiments replace their logs."""
    view = notebook_view(sys.stdout)
    code = relay_notebook(argv, view, summarize=True) if view is not None else subprocess.run(argv, check=False).returncode
    if code:
        raise subprocess.CalledProcessError(code, argv)


class NotebookLine:
    """One rewriteable stream line for the pseudo-terminal behind a notebook bang command."""

    def __init__(self, stream):
        self.stream = stream
        self.width = 0

    def show(self, line, *, fresh=False):
        # A carriage return moves to the start; spaces erase the tail of a
        # shorter update. Unlike ANSI escapes this works in notebook streams.
        start = '\r' if self.width else '\n' if fresh else ''
        self.width = max(self.width, len(line))
        self.stream.write(start + line.ljust(self.width))
        self.stream.flush()

    def clear(self):
        if self.width:
            self.stream.write('\r' + ' ' * self.width + '\r')
            self.stream.flush()
            self.width = 0

    def commit(self):
        if self.width:
            self.stream.write('\n')
            self.stream.flush()
            self.width = 0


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

    def meter(self, label, ratio, done, total, units='', *, columns=None):
        plain, colored = self.bar(ratio, columns)
        counter = self.counter(ratio, done, total, units)
        return f'{label} [{plain}] {counter}', f'{label} [{colored}] {counter}'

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
        self.notebook_row = (NotebookLine(shell_stream)
                             if transient and shell and getattr(shell_stream, 'isatty', lambda: False)()
                             else None)
        if self.notebook_row is not None:
            self.stream = shell_stream
        self.live = (enabled and not self.notebook and not shell
                     and self.stream.isatty() and os.environ.get('TERM') != 'dumb')
        self.animated = self.live or self.notebook or self.notebook_row is not None
        self.style = ProgressStyle(self.stream, color=self.live)
        self.command = command
        self.stages = stages
        self.label = self.short_label = command
        self.active = False
        self.active_lines = 0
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
        if self.notebook_row is not None:
            self.notebook_row.clear()
        elif self.active:
            self.stream.write('\r\x1b[2K' + '\x1b[1A\r\x1b[2K' * (self.active_lines - 1))
            self.stream.flush()
            self.active = False
            self.active_lines = 0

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
        elif self.notebook_row is not None:
            # A notebook bang cell can reliably overwrite one stream row,
            # not a multi-line dashboard. The %kai kernel relay supports both.
            self.notebook_row.show(line.replace('\n', ' | '), fresh=True)
        elif self.live:
            if '\n' in line:
                # Wrap explicitly rather than leave a hidden physical line when
                # a candidate exceeds the terminal width. Only dashboards use
                # this branch; ordinary command progress remains one row.
                lines = [part for row in line.splitlines() for part in
                         textwrap.wrap(row, width=max(1, columns - 1)) or ['']]
                self.clear()
                self.stream.write('\r\x1b[2K' + self.style.accent('\n'.join(lines)))
                self.stream.flush()
                self.active = True
                self.active_lines = len(lines)
                return
            if self.active_lines > 1:
                self.clear()
            if len(line) >= columns:
                line = self._line(detail, count, columns, compact=True)
            if len(line) >= columns:
                line = line[:max(0, columns - 4)] + '...'
            self.stream.write('\r\x1b[2K' + self.style.accent(line))
            self.stream.flush()
            self.active = True
            self.active_lines = 1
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
        label = self.short_label if compact else self.label
        if count is not None:
            done, total, units = count
            if total > 0:
                label, _ = self.style.meter(label, done / total, done, total, units, columns=50 if compact else columns)
        return f'{label} | {detail}'

    def _columns(self):
        if self.live:
            try:
                return os.get_terminal_size(self.stream.fileno()).columns or 80
            except (AttributeError, OSError, ValueError):
                pass
        return None if self.notebook or self.notebook_row is not None else 100
