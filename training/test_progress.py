"""Exercise terminal progress without a device, model download, or changes to the JSON log."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import cli, progress


class FakeTerminal(io.StringIO):
    def isatty(self):
        return True


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.run = Path(self.enterContext(TemporaryDirectory(prefix='lai progress ')))
        (self.run / 'run.json').write_text('{"start_step":50,"stop_step":100}', encoding='utf-8')
        self.flags = ['train', 'cpt', '--output', str(self.run)]
        self.metrics = dict(step=60, epoch=1, loss=2.5, seconds=3., supervised_tokens_per_second=500.,
                            peak_allocated_bytes=2 * 2**30)
        self.summary = dict(step=100, validation_loss_before=3.0, validation_loss_after=2.0)

    def training(self, flags, *, stage, prog):
        self.assertEqual(flags, self.flags[2:])
        for item in (dict(step=50, validation_loss=3.0), self.metrics,
                     {**self.metrics, 'step': 100}, self.summary):
            print(json.dumps(item), flush=True)
        (self.run / 'metrics.jsonl').write_text(json.dumps(self.metrics) + '\n', encoding='utf-8')
        return self.summary

    def dispatch(self, stream):
        def runner(name):
            self.assertEqual(name, 'training.train')
            return SimpleNamespace(main=self.training)
        env = {**os.environ, 'TERM': 'xterm-256color'}
        env.pop('LOCAL_RANK', None)
        with (redirect_stdout(stream), patch.dict(os.environ, env, clear=True),
              patch.object(cli, 'import_module', side_effect=runner),
              patch.object(progress, 'get_terminal_size', return_value=os.terminal_size((120, 24)))):
            self.assertEqual(cli.main(self.flags), self.summary)
        self.assertEqual(json.loads((self.run / 'metrics.jsonl').read_text()), self.metrics)
        return stream.getvalue()

    def test_public_cli_uses_live_progress_in_a_terminal(self):
        out = self.dispatch(FakeTerminal())
        for expected in ('CPT', '60/100', '60%', '500 tok/s', 'loss 2.5000',
                         'ETA 02:00', 'VRAM 2.0 GiB', 'finalizing', 'validation loss 3.0000'):
            self.assertIn(expected, out)
        self.assertIn('\r\x1b[2K', out)
        self.assertNotIn('"supervised_tokens_per_second"', out)

    def test_redirect_keeps_the_exact_machine_readable_rows(self):
        lines = [json.loads(row) for row in self.dispatch(io.StringIO()).splitlines()]
        self.assertEqual(lines, [dict(step=50, validation_loss=3.0), self.metrics,
                                 {**self.metrics, 'step': 100}, self.summary])

    def test_miscellaneous_stdout_chunks_pass_through_in_order(self):
        out = FakeTerminal()
        display = progress.TerminalProgress(out, 'sft', self.run)
        display.write('first\nsecond\n')
        display.write('partial prompt:')
        display.flush()
        self.assertEqual(out.getvalue(), 'first\nsecond\npartial prompt:')
