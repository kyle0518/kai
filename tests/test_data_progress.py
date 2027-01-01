"""Preparation progress is observable without changing datasets or machine output."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import prepare_stage
from training.data_progress import DataProgress
from training.progress_style import NOTEBOOK_PREFIX
from training.data_preview import excerpt

ENTRY = Path(__file__).resolve().parents[1] / 'kai'


class TTY(io.StringIO):
    def isatty(self):
        return True


class ProgressTests(unittest.TestCase):
    def test_tty_rewrites_the_line_without_claiming_an_unfinished_phase_is_done(self):
        out, clock = TTY(), [0.]
        with patch.dict(os.environ, TERM='xterm'):
            with DataProgress('Writing rows', 4, enabled=True, stream=out, clock=lambda: clock[0]) as meter:
                clock[0] = 1.
                meter.advance(2)
                self.assertNotIn('100%', out.getvalue())
                meter.advance(2)
                self.assertNotIn('100%', out.getvalue())
        text = out.getvalue()
        self.assertIn('\r\x1b[2K', text)
        self.assertIn('50%', text)
        self.assertEqual(text.count('100%'), 1)
        self.assertTrue(text.endswith('\n'))

    def test_piped_progress_is_throttled_and_exceptions_do_not_complete_the_bar(self):
        out, clock = io.StringIO(), [0.]
        with self.assertRaises(ValueError):
            with DataProgress('Read', 4, enabled=True, stream=out, clock=lambda: clock[0]) as meter:
                meter.advance()
                clock[0] = 3.
                meter.advance()
                raise ValueError('test failure')
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn('50%', lines[-1])
        self.assertNotIn('100%', out.getvalue())
        self.assertNotIn('\x1b', out.getvalue())

    def test_notebook_shell_rewrites_each_data_phase_in_place(self):
        out, clock = TTY(), [0.]
        with patch.dict(os.environ, {'KAGGLE_KERNEL_RUN_TYPE': 'Interactive'}, clear=True):
            for label, unit in (('Clean | TXT files', 'files'), ('CPT | Verifying train', 'rows')):
                with DataProgress(label, 4, unit=unit, enabled=True, stream=out, clock=lambda: clock[0]) as meter:
                    clock[0] += 1
                    meter.advance(2)
                    self.assertIn(f'\r{label} [━━━━━━━━────────] 2/4 {unit}  50%', out.getvalue())
                    meter.advance(2)
        frames = out.getvalue().split('\n')
        self.assertEqual(len(frames), 3)
        self.assertNotIn('\x1b', out.getvalue())
        self.assertTrue(all('  100%' in line.split('\r')[-1] for line in frames[:2]))

    def test_notebook_uses_the_same_visual_bar_without_control_characters(self):
        out, clock = io.StringIO(), [0.]
        with patch.dict(os.environ, KAI_NOTEBOOK_PROGRESS='events'):
            with DataProgress('Preparing CPT', 4, enabled=True, stream=out, clock=lambda: clock[0]) as meter:
                clock[0] = 3.
                meter.advance(2)
                clock[0] = 6.
                meter.advance(2)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(all(line.startswith(NOTEBOOK_PREFIX) for line in lines))
        records = [json.loads(line[len(NOTEBOOK_PREFIX):]) for line in lines]
        self.assertTrue(all(row['channel'] == 'prepare' for row in records))
        self.assertIn('[━━━━━━━━────────] 2/4 rows', records[1]['line'])
        self.assertIn('100%', records[-1]['line'])
        self.assertNotIn('\x1b', out.getvalue())



class PreviewTextTests(unittest.TestCase):
    def test_excerpt_limits_length_and_escapes_terminal_controls(self):
        self.assertEqual(excerpt('甲\x1b[2J乙\n丙更多內容', 9), '甲\\x1b[2J乙\n丙更…')


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory(prefix='kai-data-progress ')))

    def command(self, *args):
        return subprocess.run([sys.executable, str(ENTRY), *args], cwd=self.work,
                              text=True, capture_output=True, check=True, timeout=25)

    def test_cpt_progress_and_silence_produce_identical_artifacts(self):
        raw = b''.join(json.dumps(row, ensure_ascii=False).encode() + b'\r\n'
                       for row in prepare_stage.SEEDS['cpt'])
        (self.work / 'books.jsonl').write_bytes(raw)
        opts = ('prepare','cpt','--input','books.jsonl','--jobs','2')
        shown = self.command(*opts, '--output','shown')
        quiet = self.command(*opts, '--output','quiet','--no-progress')
        automatic = self.command('prepare','cpt','--input','books.jsonl','--output','automatic','--no-progress')
        self.assertEqual(shown.stdout, automatic.stdout)
        self.assertEqual(shown.stdout, quiet.stdout)
        self.assertIsInstance(json.loads(shown.stdout)['counts']['accepted'], int)
        for part in ('Reading input', 'Writing splits', 'Verifying train', 'Verifying validation'):
            self.assertIn(part, shown.stderr)
        self.assertIn('100%', shown.stderr)
        self.assertNotIn('\x1b', shown.stderr)
        self.assertEqual(quiet.stderr, '')
        for name in ('train.jsonl','validation.jsonl','manifest.json'):
            self.assertEqual((self.work/'shown'/name).read_bytes(), (self.work/'quiet'/name).read_bytes())
            self.assertEqual((self.work/'shown'/name).read_bytes(), (self.work/'automatic'/name).read_bytes())
        checked = self.command('prepare','cpt','--check','--output','shown')
        self.assertIn('Verifying validation', checked.stderr)
        self.assertEqual(checked.stdout, shown.stdout)
        previewed = self.command(*opts, '--output','previewed','--no-progress','--preview','1')
        self.assertEqual(previewed.stdout, shown.stdout)
        for part, label in (('train', 'Training samples'), ('validation', 'Validation samples (held out)')):
            records = (self.work/'shown'/f'{part}.jsonl').read_text().splitlines()
            first = json.loads(records[0])
            size = len(records)
            share = size / len(prepare_stage.SEEDS['cpt'])
            self.assertIn(f'{label} | {part}.jsonl: {size} rows ({share:.1%})', previewed.stderr)
            self.assertIn(f'Input: books.jsonl:{first["row"]} · family {first["family_id"][:12]}', previewed.stderr)
            self.assertIn(first['text'], previewed.stderr)
        self.assertIn('Prepare preview | split assignments', previewed.stderr)
        self.assertIn('Prepared document:', previewed.stderr)
        self.assertNotIn('Kept paragraphs:', previewed.stderr)
        self.assertEqual(previewed.stderr.count('  [1]'), 2)
        self.assertNotIn('  [2]', previewed.stderr)
        self.assertNotIn('Preview |', shown.stderr)
        for name in ('train.jsonl','validation.jsonl','manifest.json'):
            self.assertEqual((self.work/'shown'/name).read_bytes(), (self.work/'previewed'/name).read_bytes())

    def test_rl_sft_and_qat_show_prepare_progress(self):
        for stage in ('rl','sft','qat'):
            with self.subTest(stage=stage):
                opts = ('--smoke',) if stage == 'rl' else ()
                result = self.command('prepare',stage,'--output',stage,'--preview',*opts)
                self.assertIn('Writing', result.stderr)
                self.assertIn('Verifying', result.stderr)
                self.assertIn('files', json.loads(result.stdout))
                self.assertIn('Training samples | train.jsonl', result.stderr)
                self.assertIn('Validation samples (held out) | validation.jsonl', result.stderr)
                for label in (('Prompt:', 'Expected answer:') if stage == 'rl' else ('user:', 'assistant:')):
                    self.assertIn(label, result.stderr)

    def test_clean_progress_counts_files(self):
        raw = self.work / 'raw'
        raw.mkdir()
        prose = ('清晨的海風穿過窗邊，旅人慢慢走進市場。\n'
                 '遠處的漁船靠岸，碼頭上的人忙著整理貨物。\n'
                 '店家把新鮮水果排進木箱，等第一批客人來。\n')
        filtered = 'https://example.invalid/DO-NOT-SHOW'
        for name in ('甲.txt','乙.txt'):
            (raw / name).write_text(prose + '\n' + filtered + '\n', encoding='utf-8')
        result = self.command('clean','--input','raw','--output','corpus.jsonl')
        self.assertEqual(json.loads(result.stdout)['documents'], 2)
        self.assertIn('2/2 files', result.stderr)
        self.assertIn('100%', result.stderr)
        check = self.command('clean','--check','--output','corpus.jsonl','--no-progress')
        self.assertEqual(check.stderr, '')
        self.assertEqual(json.loads(check.stdout)['documents'], 2)
        previewed = self.command('clean','--input','raw','--output','previewed.jsonl','--no-progress','--preview','1')
        self.assertEqual(previewed.stdout, result.stdout)
        self.assertEqual((self.work/'corpus.jsonl').read_bytes(), (self.work/'previewed.jsonl').read_bytes())
        self.assertIn('Clean preview | previewed.jsonl', previewed.stderr)
        self.assertIn('5 input lines → 3 kept, 2 removed', previewed.stderr)
        self.assertIn('Removed by rule: blank: 1, link/contact: 1', previewed.stderr)
        self.assertNotIn(filtered, previewed.stderr)
        self.assertNotIn('split assignments', previewed.stderr)
        self.assertEqual(previewed.stderr.count('Kept paragraphs:'), 1)
        for name in ('甲.txt','乙.txt'):
            (raw / name).unlink()
        saved = self.command('clean','--check','--output','corpus.jsonl','--no-progress','--preview')
        self.assertEqual(saved.stdout, check.stdout)
        self.assertIn('Clean preview | corpus.jsonl', saved.stderr)
        self.assertIn('Source: 甲.txt', saved.stderr)
        self.assertIn('Source: 乙.txt', saved.stderr)
        self.assertIn(prose.splitlines()[0], saved.stderr)
        self.assertIn('Saved: 3 paragraphs', saved.stderr)
        self.assertNotIn('Removed by rule:', saved.stderr)
        self.assertNotIn('Clean preview |', result.stderr)

    def test_preview_sft_candidates_not_mislabeled_as_training_data(self):
        seed = ENTRY.parent / 'training' / 'sft_seed.json'
        prepared = self.command('prepare','sft','--input',str(seed),'--output','review','--preview','1')
        self.assertIn('Review candidates.jsonl', prepared.stdout)
        self.assertIn('Review candidates (not ready for training) | candidates.jsonl', prepared.stderr)
        self.assertIn('assistant:', prepared.stderr)
        self.assertNotIn('Training samples', prepared.stderr)
        checked = self.command('prepare','sft','--check','--output','review','--no-progress','--preview','1')
        self.assertIn('Review candidates (not ready for training) | candidates.jsonl', checked.stderr)
        self.assertEqual(json.loads(checked.stdout.splitlines()[0]), json.loads(prepared.stdout.splitlines()[0]))

    def test_preview_checks_count_before_reading_inputs(self):
        bad = subprocess.run([sys.executable, str(ENTRY), 'clean', '--preview', '11'],
                             cwd=self.work, text=True, capture_output=True, check=False, timeout=25)
        self.assertEqual(bad.returncode, 2)
        self.assertIn('expected a number from 1 to 10', bad.stderr)
