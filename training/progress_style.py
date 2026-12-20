"""Shared visual and notebook transport for data and training progress."""
import json
import os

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
