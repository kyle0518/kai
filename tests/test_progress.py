"""Test the user-visible console and retain the structured training-output contract."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from training import cli, distributed, progress, progress_style, run_output
from training.progress_style import NOTEBOOK_PREFIX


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
        self.run = Path(self.enterContext(TemporaryDirectory(prefix='kai progress ')))
        self.run_info = json.dumps(dict(
            start_step=50, stop_step=100,
            signature=dict(model='Qwen/test', dtype='torch.bfloat16', method='full', lr=.0003,
                           architecture=dict(architecture='dualloop'))))
        (self.run / 'run.json').write_text(self.run_info, encoding='utf-8')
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
        parent = Path(self.enterContext(TemporaryDirectory(dir=self.run)))
        output = parent / 'run'
        args = ['train', 'cpt', '--output', str(output), *flags]

        def train(received, *, stage, prog):
            self.assertEqual(received, args[2:])
            self.assertEqual(stage, 'cpt')
            output.mkdir()
            (output / 'run.json').write_text(self.run_info, encoding='utf-8')
            for item in self.rows:
                print(json.dumps(item), flush=True)
            (output / 'metrics.jsonl').write_text(json.dumps(self.metrics) + '\n', encoding='utf-8')
            return self.summary

        def runner(name):
            self.assertEqual(name, 'training.train')
            return SimpleNamespace(main=train)

        with (redirect_stdout(stream), patch.dict(os.environ, {'TERM': 'xterm', **(env or {})}, clear=True),
              patch.object(cli, 'import_module', side_effect=runner),
              patch.object(progress, 'get_terminal_size', return_value=os.terminal_size((120, 24)))):
            self.assertEqual(cli.main(args), self.summary)
        self.assertEqual(json.loads((output / 'metrics.jsonl').read_text()), self.metrics)
        return stream.getvalue()

    def test_bad_batch_attempt_progress_completes_at_data_limit(self):
        stream = io.StringIO()
        display = progress.TerminalProgress(stream, 'cpt', live=False)
        display.run = {'stop_step': 3, 'attempt_limit': 3}
        rows = [dict(step=1, attempt=1, loss=1., seconds=1.),
                dict(step=1, attempt=2, seconds=1., skipped=True, skipped_batches_total=1,
                     reason='Non-finite gradient norm'),
                dict(step=2, attempt=3, seconds=1., loss=1., skipped_batches_total=1),
                dict(step=2, attempt=3, validation_loss_before=2., validation_loss_after=1.,
                     skipped_batches_this_run=1, stop_reason='epoch_limit')]
        for row in rows:
            display.line(json.dumps(row))
        output = stream.getvalue()
        for expected in ('Attempt 2', 'optimizer step 1 unchanged', '3/3 attempts', '100%',
                         '1 skipped updates this run', 'data exhausted'):
            self.assertIn(expected, output)
        self.assertNotIn('"skipped": true', output)

    def test_public_cli_uses_live_progress_in_a_terminal(self):
        out = self.dispatch(FakeTerminal())
        for expected in ('CPT', '60/100', '60%', '500 tok/s', 'loss 2.5000', 'Train 3 windows',
                         'NVIDIA RTX 3090', 'loop', 'ETA 02:00', 'VRAM 2.0 GiB', 'saving and validating',
                         'validation loss 3.0000', '1,000 tokens this run'):
            self.assertIn(expected, out)
        self.assertIn('\r\x1b[2K', out)
        self.assertNotIn('"supervised_tokens_per_second"', out)

    def test_periodic_validation_loss_is_visible_on_the_training_row(self):
        stream = io.StringIO()
        display = progress.TerminalProgress(stream, 'cpt', live=False)
        display.run = {'stop_step': 100, 'attempt_limit': 100}
        display.draw({**self.metrics, 'validation_kind': 'periodic', 'validation_loss': 2.25}, 60)
        self.assertIn('val loss 2.2500', stream.getvalue())

    def test_periodic_validation_time_and_checkpoint_overhead_are_visible(self):
        stream = io.StringIO()
        display = progress.TerminalProgress(stream, 'cpt', live=False)
        display.run = {'stop_step': 100, 'attempt_limit': 100}
        display.draw({**self.metrics, 'validation_kind': 'periodic', 'validation_loss': 2.25,
                      'validation_seconds': 1.5, 'validation_overhead_fraction': .1,
                      'checkpoint_seconds': .2}, 60)
        output = stream.getvalue()
        self.assertIn('val 1.50s', output)
        self.assertIn('val overhead 10.0%', output)
        self.assertIn('ckpt 0.20s', output)

    def test_deferred_validation_and_best_write_are_visible(self):
        stream = io.StringIO()
        display = progress.TerminalProgress(stream, 'cpt', live=False)
        display.run = {'stop_step': 100, 'attempt_limit': 100}
        display.draw({**self.metrics, 'validation_kind': 'periodic_deferred'}, 60)
        display.draw({**self.metrics, 'validation_kind': 'periodic', 'validation_loss': 2.,
                      'best_checkpoint_deferred': True}, 61)
        output = stream.getvalue()
        self.assertIn('val deferred', output)
        self.assertIn('best ckpt deferred', output)

    def test_summary_shows_best_checkpoint_and_deferrals(self):
        stream = io.StringIO()
        display = progress.TerminalProgress(stream, 'cpt', live=False)
        display.summary({**self.summary, 'validation_deferred_total': 2,
                         'best_checkpoint_deferred': True, 'best_step': 7,
                         'best_validation_loss': 1.25}, 100)
        output = stream.getvalue()
        self.assertIn('2 validations deferred', output)
        self.assertIn('best checkpoint deferred', output)
        self.assertIn('best step 7 / loss 1.2500', output)

    def test_eta_uses_wall_time_including_validation_and_checkpoints(self):
        stream = io.StringIO()
        display = progress.TerminalProgress(stream, 'cpt', live=False)
        display.run = {'stop_step': 100, 'attempt_limit': 100}
        display.draw({**self.metrics, 'seconds': 3., 'wall_seconds': 12.}, 60)
        self.assertIn('ETA 08:00', stream.getvalue())

    def test_incomplete_periodic_validation_is_visible_on_the_training_row(self):
        stream = io.StringIO()
        display = progress.TerminalProgress(stream, 'cpt', live=False)
        display.run = {'stop_step': 100, 'attempt_limit': 100}
        display.draw({**self.metrics, 'validation_kind': 'periodic_incomplete'}, 60)
        self.assertIn('val incomplete', stream.getvalue())

    def test_split_mtp_losses_are_visible_in_narrow_terminal_and_notebook(self):
        self.metrics.update(ntp_loss=2.2, mtp_loss=1.0)
        config = json.loads(self.run_info)
        config['signature']['mtp'] = {'weight': .3}
        self.run_info = json.dumps(config)
        for stream, env in ((FakeTerminal(), None), (io.StringIO(), {'KAI_NOTEBOOK_PROGRESS': 'events'})):
            output = self.dispatch(stream, env=env)
            self.assertIn('NTP loss 2.2000', output)
            self.assertIn('MTP loss 1.0000', output)
            self.assertIn('total loss 2.5000', output)
            self.assertIn('validation NTP loss 3.0000', output)
        narrow = FakeTerminal()
        with (patch.dict(os.environ, {'TERM': 'xterm'}, clear=True),
              patch.object(progress, 'get_terminal_size', return_value=os.terminal_size((48, 24)))):
            progress.TerminalProgress(narrow, 'cpt', self.run).draw(self.metrics, 60)
        self.assertIn('NTP 2.2000', narrow.getvalue())
        self.assertIn('MTP 1.0000', narrow.getvalue())

    def test_redirects_and_dumb_terminals_use_static_readable_text(self):
        for stream, env in ((io.StringIO(), None), (FakeTerminal(), {'TERM': 'dumb'})):
            out = self.dispatch(stream, env=env)
            self.assertIn('60/100', out)
            self.assertIn('CPT | Training [━━', out)
            self.assertIn('Complete', out)
            self.assertNotIn('\r', out)
            self.assertNotIn('\x1b', out)
            self.assertFalse(any(line.startswith('{') for line in out.splitlines()))

    def test_notebook_status_precedes_validation_and_training_and_updates_the_same_channel(self):
        out = self.dispatch(io.StringIO(), env={'KAI_NOTEBOOK_PROGRESS': 'events'})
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
                           ((), {'KAI_LOG_FORMAT': 'json', 'KAI_NOTEBOOK_PROGRESS': 'events'})):
            out = self.dispatch(io.StringIO(), flags, env)
            self.assertEqual([json.loads(line) for line in out.splitlines()], list(self.rows))

    def test_rank_zero_ddp_uses_the_same_live_meter_as_single_gpu(self):
        env = {'RANK': '0', 'LOCAL_RANK': '0'}
        out = self.dispatch(FakeTerminal(), ('--ddp',), env)
        self.assertIn('DDP', out)
        self.assertIn('CPT | Training [━━━━━━━━━━──────] 60/100 updates  60%', out.replace('\x1b[36m','').replace('\x1b[0m',''))
        self.assertIn('\r\x1b[2K', out)
        piped = self.dispatch(io.StringIO(), ('--ddp',), env)
        self.assertIn('CPT | Training [━━━━━━━━━━──────] 60/100 updates  60%', piped)
        self.assertNotIn('\r', piped)
        self.assertNotIn('\x1b', piped)

    def test_ddp_launcher_and_nonleading_ranks_add_no_headers(self):
        for args, env in ((['--nproc', '2'], {}), (['--parallelism', 'fsdp2'], {'KAI_NOTEBOOK_PROGRESS': 'events'}),
                          (['--parallelism=ddp'], {'KAI_NOTEBOOK_PROGRESS': 'events'}),
                          (['--ddp'], {'RANK': '1', 'LOCAL_RANK': '1'})):
            stream = io.StringIO()
            flags = ['--output', str(self.run), *args]
            with redirect_stdout(stream), patch.dict(os.environ, env, clear=True), progress.training_display('cpt', flags):
                print('existing worker output')
            self.assertEqual(stream.getvalue(), 'existing worker output\n')

    def test_notebook_shell_detected_even_with_pseudo_tty_in_fsdp_rank_zero(self):
        self.hardware['distribution'] = 'fsdp2'
        out = self.dispatch(FakeTerminal(), ('--fsdp2',), {'RANK': '0', 'LOCAL_RANK': '0',
                                                           'KAGGLE_KERNEL_RUN_TYPE': 'Interactive'})
        self.assertIn('FSDP2 x2', out)
        self.assertNotIn('DDP x2', out)
        self.assertIn('60/100 updates', out)
        self.assertIn('100/100 updates', out)
        self.assertIn('\r', out)
        self.assertNotIn('\x1b', out)
        self.assertNotIn(NOTEBOOK_PREFIX, out)

        # Simulate a notebook replacing characters after each carriage return.
        visible = []
        for raw_line in out.split('\n'):
            line = ''
            for frame in raw_line.split('\r'):
                line = frame + line[len(frame):]
            visible.append(line.rstrip())
        meters = [line for line in visible if line.startswith('CPT | Training [')]
        self.assertEqual(len(meters), 1)
        self.assertIn('[━━━━━━━━━━━━━━━━] 100/100 updates  100%', meters[0])
        self.assertIn('complete', meters[0])
        self.assertIn('VRAM 2.0 GiB', meters[0])
        self.assertTrue(any('1,000 tokens this run' in line for line in visible))

    def test_redirected_notebook_limits_only_intermediate_updates(self):
        out = io.StringIO()
        with (patch.dict(os.environ, {'JPY_PARENT_PID': '123'}, clear=True),
              patch.object(progress, 'monotonic', side_effect=[0., .01, .02, 4.])):
            display = progress.TerminalProgress(out, 'cpt', self.run)
            for step in (51, 52, 53, 100):
                display.draw(self.metrics, step)
            display.close()
        self.assertIn('51/100', out.getvalue())
        self.assertNotIn('52/100', out.getvalue())
        self.assertNotIn('53/100', out.getvalue())
        self.assertIn('100/100', out.getvalue())

    def test_native_notebook_creates_one_display_and_updates_it(self):
        values = []

        def display(value, *, display_id):
            self.assertTrue(display_id)
            values.append(('start', value))
            return SimpleNamespace(update=lambda line: values.append(('update', line)))

        with patch.dict(sys.modules, {
                'IPython': SimpleNamespace(get_ipython=lambda: SimpleNamespace(kernel=object())),
                'IPython.display': SimpleNamespace(Pretty=str, display=display),
        }):
            out = self.dispatch(io.StringIO())
        self.assertEqual([kind for kind, _ in values].count('start'), 1)
        self.assertIn('Preparing data and model', values[0][1])
        self.assertTrue(any('60/100' in line for _, line in values))
        self.assertIn('100/100', values[-1][1])
        self.assertIn('complete', values[-1][1])
        self.assertIn('Complete', out)
        self.assertNotIn(NOTEBOOK_PREFIX, out)

    def test_notebook_parent_relay_uses_rank_zero_events_and_keeps_json_passthrough(self):
        output = io.StringIO()
        with (patch.dict(os.environ, {}, clear=True), redirect_stdout(output),
              redirect_stderr(io.StringIO()), patch.object(progress_style, 'notebook_view', return_value='view'),
              patch.object(progress_style, 'relay_notebook', return_value=0) as relay,
              patch.object(distributed.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as raw):
            distributed.launch('cpt', [], 2, 'cpu', fsdp2=True)
            self.assertIn('--fsdp2', relay.call_args.args[0])
            self.assertEqual(relay.call_args.args[1], 'view')
            raw.assert_not_called()
            relay.reset_mock()
            distributed.launch('cpt', ['--log-format', 'json'], 2, 'cpu', fsdp2=True)
            self.assertIn('--log-format', raw.call_args.args[0])
            relay.assert_not_called()
        record_env = {'KAI_NOTEBOOK_PROGRESS': 'events', 'RANK': '0', 'LOCAL_RANK': '0'}
        stream = io.StringIO()
        args = ['--output', str(self.run), '--fsdp2']
        for rank in ('0','1'):
            with (redirect_stdout(stream), patch.dict(os.environ, {**record_env, 'RANK': rank}, clear=True),
                  progress.training_display('cpt', args)):
                print(json.dumps(self.metrics), flush=True)
        events = [row for row in stream.getvalue().splitlines() if row.startswith(NOTEBOOK_PREFIX)]
        self.assertEqual(len(events), 2)  # rank zero start and one real metric; no rank one duplicate
        self.assertEqual(json.loads(events[1][len(NOTEBOOK_PREFIX):])['channel'], 'training')

    def test_notebook_launcher_preserves_reviewed_old_ddp_and_fsdp_checkpoints(self):
        from training import data_cache_compat as compat
        old, new = compat.NOTEBOOK_LAUNCHER
        self.assertEqual(compat.MODEL_FEATURE_DEFAULTS['distributed.py'][0], compat.MTP_LOSS_METRICS['distributed.py'][1])
        self.assertEqual(new, compat.MTP_LOSS_METRICS['distributed.py'][0])
        for mode in ('ddp', 'fsdp2'):
            with self.subTest(mode=mode):
                current = dict(stage='cpt', distribution=mode, world_size=2,
                               source_sha256={'distributed.py': new, 'train.py': compat.DUAL_LOOP_INTRO['train.py'][1]})
                before = dict(current, source_sha256={**current['source_sha256'], 'distributed.py': old})
                self.assertTrue(compat.pre_cpt_tokens_match(before, current))
                older = compat.before_dual_loop(before)
                self.assertIsNotNone(older)
                self.assertTrue(compat.pre_cpt_tokens_match(older, current))
                self.assertFalse(compat.pre_cpt_tokens_match(dict(before, world_size=4), current))
                unsafe = dict(current, source_sha256={**current['source_sha256'], 'distributed.py': 'unknown'})
                self.assertFalse(compat.pre_cpt_tokens_match(before, unsafe))

    def test_notebook_plan_and_doctor_use_events_without_ansi_or_marker_leak(self):
        out = FakeTerminal()
        values = []
        with patch.dict(os.environ, {'JPY_SESSION_NAME': 'notebook', 'TERM': 'xterm'}, clear=True):
            for label in ('Plan', 'Doctor'):
                with progress_style.CommandProgress(label, 1, stream=out) as view:
                    view.stage(1, 'Setup', 'before checking')
                    view.finish('passed', count=(2,2,'checks'))
        self.assertIn('Doctor [1/1] Setup', out.getvalue())
        self.assertIn('2/2 checks', out.getvalue())
        self.assertNotIn('\x1b', out.getvalue())
        self.assertNotIn('\r', out.getvalue())
        self.assertNotIn(NOTEBOOK_PREFIX, out.getvalue())

        def display(value, *, display_id):
            values.append(value)
            return SimpleNamespace(update=lambda x: values.append(x))

        relay = progress_style.NotebookView(out, str, display)
        for line in (NOTEBOOK_PREFIX + '{"channel":"plan","line":"first"}',
                     NOTEBOOK_PREFIX + '{"channel":"plan","line":"second"}',
                     NOTEBOOK_PREFIX + '{"channel":"doctor","line":"third"}',
                     'worker diagnostic'):
            relay.relay(line)
        self.assertEqual(values, ['first', 'second', 'third'])
        self.assertIn('worker diagnostic', out.getvalue())

    def test_relay_keeps_training_at_tail_during_diagnostics_and_other_progress(self):
        out = io.StringIO()
        slots = []

        def display(value, *, display_id):
            self.assertTrue(display_id)
            index = len(slots)
            slots.append(value)
            return SimpleNamespace(update=lambda value: slots.__setitem__(index, value))

        view = progress_style.NotebookView(out, str, display)

        def emit(channel, line):
            view.relay(NOTEBOOK_PREFIX + json.dumps(dict(channel=channel, line=line)) + '\n')

        view.relay('launcher diagnostic\n')
        emit('training', 'CPT 0/447')
        view.relay('rank 1 startup\n')
        self.assertEqual(slots, ['rank 1 startup', 'CPT 0/447'])
        emit('prepare', 'Prepare 3/10')
        self.assertEqual(slots, ['rank 1 startup', 'Prepare 3/10', 'CPT 0/447'])
        emit('prepare', 'Prepare 10/10')
        emit('training', 'CPT 72/447')
        view.relay('periodic validation\n')
        self.assertEqual(slots, ['rank 1 startup', 'Prepare 10/10',
                                 'periodic validation', 'CPT 72/447'])
        view.relay('checkpoint saved\n')
        emit('training', 'CPT 73/447')
        self.assertEqual(slots, ['rank 1 startup', 'Prepare 10/10', 'periodic validation',
                                 'checkpoint saved', 'CPT 73/447'])
        self.assertEqual(out.getvalue(), 'launcher diagnostic\n')
        # A dismissed footer must not be resurrected after later diagnostics.
        emit('training', '')
        view.relay('after dismissal\n')
        self.assertEqual(slots[-1], '')
        self.assertEqual(out.getvalue(), 'launcher diagnostic\nafter dismissal\n')

    def test_relay_keeps_log_when_creating_new_training_footer_fails(self):
        out = io.StringIO()
        slot = []

        def display(value, *, display_id):
            if slot:
                raise RuntimeError('display unavailable')
            slot.append(value)
            return SimpleNamespace(update=lambda value: slot.__setitem__(0, value))

        view = progress_style.NotebookView(out, str, display)
        view.update('training', 'CPT 72/447')
        view.relay('warning from rank 1\n')
        view.update('training', 'CPT 73/447')
        view.relay('final diagnostic\n')
        self.assertEqual(slot, ['warning from rank 1'])
        self.assertEqual(out.getvalue(), 'CPT 72/447\nCPT 73/447\nfinal diagnostic\n')

    def test_notebook_display_error_falls_back_without_stopping_work(self):
        out = io.StringIO()
        def error(*_a, **_kw):
            raise RuntimeError('display unavailable')
        view = progress_style.NotebookView(out, str, error)
        view.update('plan', 'progress that would persist as text')
        view.update('plan', '')
        view.update('training', 'still training')
        view.update('training', 'finished')
        self.assertEqual(out.getvalue(), 'still training\nfinished\n')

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

    def test_miscellaneous_stdout_passes_through_in_order(self):
        out = FakeTerminal()
        display = progress.TerminalProgress(out, 'sft', self.run)
        display.write('first\nsecond\n{"unrelated": true}\n')
        display.write('partial prompt:')
        display.flush()
        self.assertEqual(out.getvalue(), 'first\nsecond\n{"unrelated": true}\npartial prompt:')

class TrainingOutputTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(prefix='kai resume output ')))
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

    def test_fresh_and_read_only_paths_are_unchanged(self):
        new = self.root / 'new'
        for flags in (['--output', str(new)], [*self.flags, '--dry-run'],
                      ['--output', str(self.root), '--help'],
                      [*self.flags[:2], '--output', str(new)]):
            with patch.dict(os.environ, {}, clear=True), run_output.training_output(flags) as output:
                self.assertEqual(output, flags)
        self.assertFalse(new.exists())
        self.assertFalse(list(self.root.glob('resume-*')))
        self.assertFalse(list(self.root.glob('run-*')))

    def test_cli_reuses_existing_parent_for_fresh_runs_at_every_stage(self):
        chosen = []

        def train(flags, *, prog, stage='rl'):
            child = Path(progress.option(flags, '--output'))
            self.assertEqual(child.parent, self.root)
            self.assertFalse(child.exists())
            self.assertTrue((self.root / f'.{child.name}.pending').is_file())
            child.mkdir()
            chosen.append((stage, child.name))

        broken = self.root / 'run-0001'
        broken.symlink_to(self.root / 'missing')
        stale = self.root / '.run-0002.pending'
        stale.write_text('external reservation', encoding='utf-8')
        error = io.StringIO()
        with (patch.dict(os.environ, {'KAI_LOG_FORMAT': 'json'}, clear=True), redirect_stderr(error),
              patch.object(cli, 'import_module', return_value=SimpleNamespace(main=train))):
            for stage in ('cpt', 'sft', 'qat', 'rl'):
                cli.main(['train', stage, '--output', str(self.root)])
        self.assertEqual(chosen, [('cpt', 'run-0003'), ('sft', 'run-0004'),
                                  ('qat', 'run-0005'), ('rl', 'run-0006')])
        self.assertIn('KAI run output:', error.getvalue())
        self.assertEqual(self.checkpoint.read_bytes(), b'old-checkpoint')
        self.assertEqual((self.root / 'metrics.jsonl').read_text(), 'old metrics\n')
        self.assertEqual(stale.read_text(encoding='utf-8'), 'external reservation')
        self.assertEqual(list(self.root.glob('.run-*.pending')), [stale])
        self.assertTrue(broken.is_symlink())
        self.assertFalse(list(self.root.glob('resume-*')))

    def test_local_distributed_launcher_forwards_one_reserved_path(self):
        from training import train

        flags = ['train', 'cpt', '--data', 'unused', '--model', 'fixture',
                 '--parallelism', 'ddp', '--nproc', '2', '--device', 'cpu', '--output', str(self.root)]
        with (patch.dict(os.environ, {'KAI_LOG_FORMAT': 'json'}, clear=True), redirect_stderr(io.StringIO()),
              patch.object(train.lineage, 'training_model', return_value=('fixture', 'a' * 40)),
              patch.object(distributed, 'launch') as launch):
            cli.main(flags)
        stage, worker_flags, ranks, device = launch.call_args.args
        self.assertEqual((stage, ranks, device), ('cpt', 2, 'cpu'))
        self.assertEqual(progress.option(worker_flags, '--output'), str(self.root / 'run-0001'))
        self.assertFalse(list(self.root.glob('.*.pending')))

    def test_path_types_and_raw_torchrun_fail_closed(self):
        link = self.root / 'link'
        link.symlink_to(self.root, target_is_directory=True)
        for path, pattern, env in ((link, 'symlink', {}), (self.checkpoint, 'not a directory', {}),
                                   (self.root, '--nproc', {'LOCAL_RANK': '1'})):
            with (self.subTest(path=path, env=env), patch.dict(os.environ, env, clear=True),
                  self.assertRaisesRegex(ValueError, pattern),
                  run_output.training_output([*self.flags[:2], '--output', str(path)])):
                self.fail('unsupported output path was accepted')


class ExperimentReportTests(unittest.TestCase):
    def _view(self):
        output = io.StringIO()
        cleared = []

        def clear(*, wait):
            self.assertTrue(wait)
            cleared.append(output.getvalue())
            output.seek(0)
            output.truncate()

        return output, cleared, progress_style.NotebookView(output, str, None, clear_output=clear)

    def _verify(self):
        return dict(ok=True, focus='ce', model='fixture', elapsed_seconds=1.,
                    runs=[dict(name='chunked', status='passed', control='standard',
                               tokens_per_second=111., effective_tokens_per_second=222.,
                               measured_peak_bytes=[2**30], first_loss=3., first_grad_norm=2.,
                               comparison=dict(verdict='FASTER', speed_delta=.1, peak_saving=.2,
                                               loss_abs=0., gradient_rel_l2=0.))])

    def test_kernel_dispatch_reports_for_all_four_commands(self):
        from training import container_runtime, plan_training, verify
        from evaluation import training_speed
        doc = dict(gpus=[], recommendation='single', spare_bytes=2**30, stage='cpt',
                   recommended_usage='./kai train cpt --output fixture')
        doctor = dict(status='partial', duration_seconds=3., options=dict(gpu_tests=['ce']),
                      environment=dict(devices=['fixture GPU'], torch='fixture', cuda='fixture'),
                      checks=[dict(name='one', status='passed'),
                              dict(name='two', status='skipped', detail='kernel unavailable')])
        arm = dict(architecture='dense', linear_ce=dict(backend='standard'), parallelism='single',
                   median_ms=2., effective_tokens_per_second=100., supervised_tokens_per_second=99.,
                   peak_allocated_bytes_by_device={})
        bench = dict(model='fixture', baseline=arm, candidate=arm,
                     comparison_scope='training-cost-only', same_placement=True, same_gdn_backend=True,
                     same_execution_settings=True, peak_vram_saving_percent=None, step_time_delta_percent=0.,
                     effective_tps_delta_percent=0.)
        for command, module, name, result, expected in (
            ('doctor', container_runtime, 'doctor', doctor, 'kernel unavailable'),
            ('verify', verify, 'main', self._verify(), '111.0'),
            ('plan', plan_training, 'main', doc, 'Recommended usage'),
            ('bench-train', training_speed, 'main', bench, '99.0'),
        ):
            with self.subTest(command=command):
                output, cleared, view = self._view()

                def fixture(_argv):
                    print('live stdout', flush=True)
                    print('live stderr', file=sys.stderr, flush=True)
                    return result

                with (patch.dict(os.environ, {}, clear=True), redirect_stdout(output), redirect_stderr(output),
                      patch.object(progress_style, 'notebook_view', return_value=view),
                      patch.object(module, name, side_effect=fixture)):
                    self.assertEqual(cli.main([command]), result)
                self.assertEqual(len(cleared), 1)
                self.assertIn('live stdout', cleared[0])
                self.assertIn('live stderr', cleared[0])
                self.assertNotIn('live ', output.getvalue())
                self.assertIn('KAI | ', output.getvalue())
                self.assertIn(expected, output.getvalue())

    def test_verify_report_preserves_scoped_coverage_and_drift(self):
        from training.experiment_report import render
        doc = self._verify()
        doc['coverage'] = dict(status='scoped_complete', matched=1, drift_measured=1,
                               unavailable=1, deferred=1, pending=0, complete=True,
                               all_requested_tested=False, scope='fixture scope')
        doc['runs'].append(dict(name='float8', status='passed', control='standard',
                                cost_comparison=dict(verdict='FASTER', speed_delta=.1,
                                                     gradient_rel_l2=.1, loss_abs=.2)))
        doc['checks'] = [dict(name='native', status='unavailable', reason='missing wheel'),
                         dict(name='mp', status='deferred', reason='different layout',
                              retry='./kai verify cpt --focus mp')]
        text = render('verify', [], doc)
        for expected in ('SCOPED COMPLETE', 'Drift measured: 1', 'Deferred: 1',
                         'All requested tested: False', 'FP8 drift, not parity',
                         'missing wheel', './kai verify cpt --focus mp'):
            self.assertIn(expected, text)

    def test_notebook_subprocess_waits_for_success_before_replacement(self):
        from subprocess import CalledProcessError
        fixture = """
import sys
from unittest.mock import patch
from training import cli, verify
def run(_argv):
    print('child live stdout', flush=True)
    print('child live stderr', file=sys.stderr, flush=True)
    return %r
with patch.object(verify, 'main', side_effect=run):
    cli.main(['verify', 'cpt'])
print('child cleanup', flush=True)
sys.exit(int(sys.argv[1]))
""" % self._verify()
        for code in (0, 1):
            with self.subTest(code=code):
                output, cleared, view = self._view()
                with (patch.dict(os.environ, {}, clear=True),
                      patch.object(progress_style, 'notebook_view', return_value=view)):
                    argv = [sys.executable, '-c', fixture, str(code)]
                    if code:
                        with self.assertRaises(CalledProcessError) as error:
                            progress_style.run_in_notebook(argv)
                        self.assertEqual(error.exception.returncode, 1)
                    else:
                        progress_style.run_in_notebook(argv)
                if code:
                    self.assertFalse(cleared)
                    self.assertIn('child live stderr', output.getvalue())
                    self.assertIn('diagnostic logs retained', output.getvalue())
                else:
                    self.assertEqual(len(cleared), 1)
                    self.assertIn('child cleanup', cleared[0])
                    self.assertIn('child live stdout', cleared[0])
                    self.assertIn('child live stderr', cleared[0])
                    self.assertNotIn('child ', output.getvalue())
                    self.assertIn('Verification report', output.getvalue())
                self.assertNotIn(NOTEBOOK_PREFIX, output.getvalue())

    def test_plain_pipe_and_plan_json_and_no_recommendation_are_not_cleared(self):
        from training import experiment_report
        doc = dict(gpus=[], recommendation='single', spare_bytes=2**30, stage='cpt',
                   recommended_usage='./kai train cpt --output fixture')
        for flags, result, actual_kernel in (
            ([], doc, False), (['--json'], doc, True),
            ([], dict(gpus=[], recommendation=None, reason='no fitting layout'), True),
        ):
            with self.subTest(flags=flags, actual_kernel=actual_kernel):
                output, cleared, view = self._view()

                def run(_args):
                    print('raw output', flush=True)
                    return result

                with (patch.dict(os.environ, {'TERM': 'xterm'}, clear=True),
                      patch.object(progress_style, 'notebook_view', return_value=view if actual_kernel else None),
                      redirect_stdout(output), redirect_stderr(output)):
                    experiment_report.run_reported('plan', flags, run)
                self.assertFalse(cleared)
                self.assertEqual(output.getvalue(), 'raw output\n')

    def test_real_terminal_uses_one_screen_clear_not_scrollback(self):
        from training import experiment_report
        output = io.StringIO()
        with (patch.dict(os.environ, {'TERM': 'xterm'}, clear=True),
              patch.object(progress_style, 'notebook_view', return_value=None),
              patch.object(experiment_report, 'interactive_terminal', return_value=True),
              redirect_stdout(output), redirect_stderr(output)):
            def verify(_args):
                print('live result')
                return self._verify()
            experiment_report.run_reported('verify', [], verify)
        text = output.getvalue()
        self.assertEqual(text.count('\x1b[2J\x1b[H'), 1)
        self.assertNotIn('\x1b[3J', text)
        self.assertIn('live result', text.split('\x1b[2J\x1b[H')[0])
        self.assertIn('Verification report', text.split('\x1b[2J\x1b[H')[1])

    def test_tty_detection_rejects_notebook_and_mixed_or_redirected_streams(self):
        from training import experiment_report
        for env, tty_result, names, expected in (
            ({'TERM': 'xterm'}, [True, True], ['same', 'same'], True),
            ({'TERM': 'xterm'}, [True, True], ['one', 'two'], False),
            ({'TERM': 'xterm'}, [True, False], [], False),
            ({'TERM': 'dumb'}, [], [], False),
            ({'TERM': 'xterm', 'KAGGLE_KERNEL_RUN_TYPE': 'Interactive'}, [], [], False),
        ):
            with self.subTest(env=env, tty=tty_result, names=names):
                with (patch.dict(os.environ, env, clear=True),
                      patch.object(sys, 'stdout', io.StringIO()), patch.object(sys, 'stderr', io.StringIO()),
                      patch.object(sys.stdout, 'fileno', return_value=1),
                      patch.object(sys.stderr, 'fileno', return_value=2),
                      patch.object(os, 'isatty', side_effect=tty_result),
                      patch.object(os, 'ttyname', side_effect=names)):
                    self.assertEqual(experiment_report.interactive_terminal(), expected)


class NotebookMagicTests(unittest.TestCase):
    def test_magic_preserves_cli_arguments_and_prefers_checkout_venv(self):
        from training import notebook
        checkout = Path(self.enterContext(TemporaryDirectory(prefix='kai magic ')))
        line = 'verify cpt --kai --data "a b" --json=report.json'
        expected = ['verify', 'cpt', '--kai', '--data', 'a b', '--json=report.json']
        self.assertEqual(notebook._argv(line, checkout), [sys.executable, str(checkout / 'kai'), *expected])
        venv_python = checkout / '.venv' / 'bin' / 'python'
        venv_python.parent.mkdir(parents=True)
        venv_python.touch()
        (checkout / '.venv' / 'pyvenv.cfg').write_text('home = fixture', encoding='utf-8')
        self.assertEqual(notebook._argv(line, checkout), [str(venv_python), str(checkout / 'kai'), *expected])
        # Shell operators and quoted metacharacters are literal argv, not shell code.
        self.assertEqual(notebook._argv('verify --data "literal; name" --json "x y"', checkout)[2:],
                         ['verify', '--data', 'literal; name', '--json', 'x y'])

    def test_magic_registers_and_uses_only_existing_notebook_helper(self):
        from subprocess import CalledProcessError
        from training import notebook
        magics = {'line': {}}

        def register(func, *, magic_kind, magic_name):
            magics[magic_kind][magic_name] = func

        shell = SimpleNamespace(magics_manager=SimpleNamespace(magics=magics), register_magic_function=register)
        notebook.load_ipython_extension(shell)
        self.assertIn('kai', magics['line'])
        with patch.object(notebook, 'run_in_notebook') as relay:
            self.assertIsNone(magics['line']['kai']('verify cpt --kai'))
            argv = relay.call_args.args[0]
            self.assertEqual(argv[2:], ['verify', 'cpt', '--kai'])
            self.assertEqual(Path(argv[1]), Path(notebook.__file__).resolve().parents[1] / 'kai')
            relay.side_effect = CalledProcessError(2, argv)
            with self.assertRaises(CalledProcessError) as error:
                magics['line']['kai']('verify cpt --bad-option')
            self.assertEqual(error.exception.returncode, 2)
        notebook.unload_ipython_extension(shell)
        self.assertNotIn('kai', magics['line'])
        notebook.load_ipython_extension(shell)
        self.assertIs(magics['line']['kai'], notebook.kai)

    def test_extension_does_not_overwrite_another_magic(self):
        from training import notebook
        existing = lambda line: None
        magics = {'line': {'kai': existing}}
        shell = SimpleNamespace(magics_manager=SimpleNamespace(magics=magics))
        with self.assertRaisesRegex(RuntimeError, 'already registered'):
            notebook.load_ipython_extension(shell)
        notebook.unload_ipython_extension(shell)
        self.assertIs(magics['line']['kai'], existing)


if __name__ == '__main__':
    unittest.main()
