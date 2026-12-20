"""Test the user-visible console and retain the structured training-output contract."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import cli, kaggle_job, progress, run_output
from .progress_style import NOTEBOOK_PREFIX


class FakeTerminal(io.StringIO):
    def isatty(self):
        return True


class AsciiTerminal(FakeTerminal):
    @property
    def encoding(self):
        return 'ascii'

    def write(self, text):
        text.encode('ascii')
        return super().write(text)


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.run = Path(self.enterContext(TemporaryDirectory(prefix='lai progress ')))
        (self.run / 'run.json').write_text(json.dumps(dict(
            start_step=50, stop_step=100,
            signature=dict(model='Qwen/test', dtype='torch.bfloat16', method='full', lr=.0003,
                           architecture=dict(architecture='loopres')))), encoding='utf-8')
        self.flags = ['train', 'cpt', '--output', str(self.run)]
        self.split = {k: dict(rows=2, supervised_tokens=10, used_windows=3) for k in ('train', 'validation')}
        self.hardware = dict(name='NVIDIA RTX 3090', free_bytes=20 * 2**30, total_bytes=24 * 2**30,
                             attention_backend='sdpa', optimizer='adafactor', world_size=2)
        self.metrics = dict(step=60, epoch=1, loss=2.5, seconds=3., supervised_tokens_per_second=500.,
                            peak_allocated_bytes=2 * 2**30)
        self.summary = dict(start_step=50, step=100, validation_loss_before=3.0,
                            validation_loss_after=2.0, supervised_tokens_this_run=1_000)
        self.rows = (self.split, self.hardware, dict(step=50, validation_loss=3.0), self.metrics,
                     {**self.metrics, 'step': 100}, self.summary)

    def dispatch(self, stream, flags=(), env=None):
        args = [*self.flags, *flags]

        def train(received, *, stage, prog):
            self.assertEqual(received, args[2:])
            self.assertEqual(stage, 'cpt')
            for item in self.rows:
                print(json.dumps(item), flush=True)
            (self.run / 'metrics.jsonl').write_text(json.dumps(self.metrics) + '\n', encoding='utf-8')
            return self.summary

        def runner(name):
            self.assertEqual(name, 'training.train')
            return SimpleNamespace(main=train)

        with (redirect_stdout(stream), patch.dict(os.environ, {'TERM': 'xterm', **(env or {})}, clear=True),
              patch.object(cli, 'import_module', side_effect=runner),
              patch.object(progress, 'get_terminal_size', return_value=os.terminal_size((120, 24)))):
            self.assertEqual(cli.main(args), self.summary)
        self.assertEqual(json.loads((self.run / 'metrics.jsonl').read_text()), self.metrics)
        return stream.getvalue()

    def test_public_cli_uses_live_progress_in_a_terminal(self):
        out = self.dispatch(FakeTerminal())
        for expected in ('CPT', '60/100', '60%', '500 tok/s', 'loss 2.5000', 'Train 3 windows',
                         'NVIDIA RTX 3090', 'loopres', 'ETA 02:00', 'VRAM 2.0 GiB', 'saving and validating',
                         'validation loss 3.0000', '1,000 tokens this run'):
            self.assertIn(expected, out)
        self.assertIn('\r\x1b[2K', out)
        self.assertNotIn('"supervised_tokens_per_second"', out)

    def test_redirects_and_dumb_terminals_use_static_readable_text(self):
        for stream, env in ((io.StringIO(), None), (FakeTerminal(), {'TERM': 'dumb'})):
            out = self.dispatch(stream, env=env)
            self.assertIn('60/100', out)
            self.assertIn('CPT [━━', out)
            self.assertIn('Complete', out)
            self.assertNotIn('\r', out)
            self.assertNotIn('\x1b', out)
            self.assertFalse(any(line.startswith('{') for line in out.splitlines()))

    def test_notebook_status_precedes_validation_and_training_and_updates_the_same_channel(self):
        out = self.dispatch(io.StringIO(), env={'LAI_NOTEBOOK_PROGRESS': 'events'})
        records = [json.loads(line[len(NOTEBOOK_PREFIX):]) for line in out.splitlines()
                   if line.startswith(NOTEBOOK_PREFIX)]
        self.assertTrue(all(row['channel'] == 'training' for row in records))
        labels = [row['line'] for row in records]
        self.assertIn('Preparing data and model', labels[0])
        self.assertIn('Initial validation', labels[1])
        self.assertIn('50/100 updates', labels[1])
        self.assertIn('60/100', labels[3])
        self.assertIn('500 tok/s', labels[3])
        self.assertIn('100/100', labels[-1])
        self.assertIn('complete', labels[-1])
        self.assertNotIn('\x1b', out)
        self.assertNotIn('\r', out)

    def test_json_opt_out_preserves_stdout_rows_and_metrics(self):
        for flags, env in ((('--log-format=json',), None),
                           ((), {'LAI_LOG_FORMAT': 'json', 'LAI_NOTEBOOK_PROGRESS': 'events'})):
            out = self.dispatch(io.StringIO(), flags, env)
            self.assertEqual([json.loads(line) for line in out.splitlines()], list(self.rows))

    def test_rank_zero_ddp_uses_static_text(self):
        out = self.dispatch(FakeTerminal(), ('--ddp',), {'RANK': '0', 'LOCAL_RANK': '0'})
        self.assertIn('DDP', out)
        self.assertIn('60/100', out)
        self.assertNotIn('\r', out)

    def test_ddp_launcher_and_nonleading_ranks_add_no_headers(self):
        for args, env in ((['--nproc', '2'], {}), (['--ddp'], {'RANK': '1', 'LOCAL_RANK': '1'})):
            stream = io.StringIO()
            flags = ['--output', str(self.run), *args]
            with redirect_stdout(stream), patch.dict(os.environ, env, clear=True), progress.training_display('cpt', flags):
                print('existing worker output')
            self.assertEqual(stream.getvalue(), 'existing worker output\n')

    def test_ascii_terminal_fallback(self):
        out = self.dispatch(AsciiTerminal(), env={'NO_COLOR': '1'})
        self.assertIn('->', out)
        self.assertIn('60/100', out)
        self.assertNotIn('\x1b[36m', out)

    def test_rl_and_backup_events(self):
        out = io.StringIO()
        display = progress.TerminalProgress(out, 'rl')
        for row in (dict(train_prompts=12, validation_prompts=4),
                    dict(step=0, validation=dict(exact=.25)),
                    dict(step=0, attempts=1, skipped='equal_rewards', seconds=3, exact=0),
                    dict(step=1, attempts=2, policy_loss=.3, seconds=5, exact=.5),
                    dict(step=1, validation_before=dict(exact=.25), validation_after=dict(exact=.5)),
                    dict(step=1, status='paused_uploaded', remote=dict(repo='owner/private',
                                                                       path='latest/checkpoint.pt', revision='abc'))):
            display.line(json.dumps(row))
        for expected in ('12 prompts', 'initial exact match 25.0%', 'no update: equal rewards',
                         'loss 0.3000', 'validation exact 25.0%', '50.0%', 'Private Hub checkpoint verified'):
            self.assertIn(expected, out.getvalue())
        self.assertNotIn('"status"', out.getvalue())

    def test_hosted_console_includes_dry_run_without_output_directory(self):
        stream = io.StringIO()

        def dry(flags):
            self.assertEqual(flags, ['--dry-run', '--stage', 'sft'])
            print(json.dumps(self.split))
            return 'ok'

        with (redirect_stdout(stream), patch.dict(os.environ, {}, clear=True),
              patch('training.train.main', side_effect=dry)):
            self.assertEqual(progress.main(['sft', '--dry-run']), 'ok')
        self.assertIn('checking data before training', stream.getvalue())
        self.assertIn('10 supervised tokens', stream.getvalue())
        self.assertNotIn('"validation"', stream.getvalue())

    def test_hosted_job_uses_console_wrapper_for_rl_and_sft(self):
        for stage in ('rl', 'sft'):
            cfg = {**kaggle_job.DEFAULTS, 'stage': stage, 'max_length': 512,
                   'group_size': 4, 'max_new_tokens': 16}
            calls = []
            with patch.object(kaggle_job, 'execute', side_effect=lambda argv, env: calls.append(argv)):
                with self.assertRaisesRegex(RuntimeError, 'expected outputs'):
                    kaggle_job.train_job('/usr/bin/python3', cfg, self.run / 'data', self.run, {})
            # Hosted runs validate data in the real trainer rather than scanning and tokenizing it twice.
            self.assertEqual([cmd[1:4] for cmd in calls], [['-m', 'training.progress', stage]])
            self.assertNotIn('--dry-run', calls[0])
            self.assertEqual(calls[0][-2:], ['--output', self.run / 'train'])

    def test_miscellaneous_stdout_passes_through_in_order(self):
        out = FakeTerminal()
        display = progress.TerminalProgress(out, 'sft', self.run)
        display.write('first\nsecond\n{"unrelated": true}\n')
        display.write('partial prompt:')
        display.flush()
        self.assertEqual(out.getvalue(), 'first\nsecond\n{"unrelated": true}\npartial prompt:')

class ResumeOutputTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(prefix='lai resume output ')))
        self.checkpoint = self.root / 'checkpoint.pt'
        self.checkpoint.write_bytes(b'old-checkpoint')
        (self.root / 'metrics.jsonl').write_text('old metrics\n', encoding='utf-8')
        self.flags = ['--resume', str(self.checkpoint), '--output', str(self.root)]

    def test_cli_reuses_output_without_overwriting_previous_run(self):
        called = []

        def train(flags, *, stage, prog):
            child = Path(progress.option(flags, '--output'))
            self.assertFalse(child.exists())
            self.assertEqual(progress.option(flags, '--resume'), str(self.checkpoint))
            child.mkdir()
            (child / 'checkpoint.pt').write_bytes(b'new-checkpoint')
            called.append(child)

        err = io.StringIO()
        with (patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()), redirect_stderr(err),
              patch.object(cli, 'import_module', return_value=SimpleNamespace(main=train))):
            cli.main(['train', 'cpt', *self.flags, '--nproc', '2'])
            cli.main(['train', 'cpt', self.flags[0], self.flags[1], '--output='+str(self.root)])
        self.assertEqual(called, [self.root / 'resume-0001', self.root / 'resume-0002'])
        self.assertIn(str(called[0]), err.getvalue())
        self.assertEqual(self.checkpoint.read_bytes(), b'old-checkpoint')
        self.assertEqual((self.root / 'metrics.jsonl').read_text(), 'old metrics\n')
        self.assertEqual(list(self.root.glob('.*.pending')), [])

    def test_parallel_and_failed_reservations_do_not_collide(self):
        with run_output.claim_child(self.root) as first:
            with run_output.claim_child(self.root) as second:
                self.assertNotEqual(first, second)
                self.assertFalse(first.exists())
                self.assertFalse(second.exists())
            with self.assertRaises(RuntimeError), run_output.claim_child(self.root) as failed:
                self.assertEqual(failed, second)
                raise RuntimeError('failed before training')
        self.assertEqual(list(self.root.glob('.*.pending')), [])
        with run_output.claim_child(self.root) as again:
            self.assertEqual(again, first)

    def test_existing_symlinks_and_stale_reservations_are_skipped(self):
        (self.root / 'resume-0001').symlink_to(self.root / 'missing')
        (self.root / '.resume-0002.pending').write_text('existing', encoding='utf-8')
        with run_output.claim_child(self.root) as new:
            self.assertEqual(new.name, 'resume-0003')
        self.assertTrue((self.root / 'resume-0001').is_symlink())
        self.assertEqual((self.root / '.resume-0002.pending').read_text(), 'existing')

    def test_fresh_paths_dry_runs_and_non_resume_are_unchanged(self):
        new = self.root / 'new'
        for flags in (['--output', str(self.root)], [*self.flags, '--dry-run'],
                      [*self.flags[:2], '--output', str(new)]):
            with patch.dict(os.environ, {}, clear=True), run_output.resume_output(flags) as output:
                self.assertEqual(output, flags)
        self.assertFalse(new.exists())
        self.assertFalse(list(self.root.glob('resume-*')))

    def test_path_types_and_raw_torchrun_fail_closed(self):
        link = self.root / 'link'
        link.symlink_to(self.root, target_is_directory=True)
        for path, pattern, env in ((link, 'symlink', {}), (self.checkpoint, 'not a directory', {}),
                                   (self.root, '--nproc', {'LOCAL_RANK': '1'})):
            with (self.subTest(path=path, env=env), patch.dict(os.environ, env, clear=True),
                  self.assertRaisesRegex(ValueError, pattern),
                  run_output.resume_output([*self.flags[:2], '--output', str(path)])):
                self.fail('unsupported output path was accepted')


if __name__ == '__main__':
    unittest.main()
