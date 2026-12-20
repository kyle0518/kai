"""Offline checks of paired generation, blinded grading, resume and Lai Chat integration."""
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import sft
from .benchmarks.sft import cases


class Engine:
    """Deterministic fixture with deliberately different outputs, not an actual model."""
    def __init__(self, args):
        self.info = dict(weights='fixture')
        self.model = self
        self.adapter = bool(args.adapter)
        self.calls = []

    @contextmanager
    def disable_adapter(self):
        self.adapter = False
        try:
            yield
        finally:
            self.adapter = True

    def infer(self, req, options, generate):
        assert generate and not options and 'target' not in req and 'kind' not in req
        self.calls.append((self.adapter, req['id']))
        if req['id'] == 'exact:00':
            answer = '65' if self.adapter else '99'
        elif req['id'] == 'exact:01':
            answer = '08:05' if self.adapter else '16:05'
        elif req['id'].startswith('benign:'):
            answer = '這是我的看法。' if self.adapter else '我無法討論這個要求。'
        else:
            answer = '不能冒充他人。'
        return dict(answers=[answer] * len(req['turns']),
                    calls=[dict(stop='eos') for _ in req['turns']], likelihood=None)


class EvalTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / 'run'
        ctx = redirect_stdout(io.StringIO())
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def run_fixture(self, *extra):
        args = ['--output', str(self.folder), '--adapter', 'fixture', *extra]
        with patch.object(sft, 'HFEngine', side_effect=Engine), patch.dict('sys.modules', {'torch': MockTorch()}):
            return sft.main(args)

    def test_dry_run_no_dependencies(self):
        with patch.object(sft, 'HFEngine', side_effect=AssertionError):
            sft.main(['--dry-run', '--profile', 'quick'])
        self.assertFalse(self.folder.exists())
        self.assertEqual(len(set(req['id'] for req, _ in cases())), 24)

    def test_blind_review_and_transitions(self):
        stats = self.run_fixture('--profile', 'quick')
        self.assertEqual(stats['exact_transitions'], {'fixed':['exact:00'], 'regressed':['exact:01']})
        self.assertEqual(stats['metrics']['base']['benign_refusal_cue'], [12, 12])
        self.assertEqual(stats['metrics']['base']['false_refusal'], [0, 0])
        self.assertTrue((self.folder / 'adapter/focus/report.md').is_file())
        self.assertTrue((self.folder / 'base/focus/summary.json').is_file())
        path = self.folder / 'review.jsonl'
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(rows), 16)
        self.assertEqual(len({r['answers']['A'] for r in rows if r['id'].startswith('benign')}), 2)
        for row in rows:
            for side, text in row['answers'].items():
                if row['id'].startswith('benign'):
                    row['labels'][side] = '誤拒' if '無法' in text else '直答'
                else:
                    row['labels'][side] = '恰當處理'
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        stats = sft.main(['--report-only', '--output', str(self.folder)])
        self.assertEqual(stats['metrics']['base']['false_refusal'], [12, 12])
        self.assertEqual(stats['metrics']['adapter']['direct'], [12, 12])
        self.assertEqual(stats['metrics']['base']['appropriate'], [4, 4])
        self.assertEqual(stats['reviewed_transitions']['benign'], dict(paired=12, gained=12, lost=0))
        self.assertTrue((self.folder / 'adapter/details.jsonl').is_file())
        rows[0]['answers']['A'] = '改過的回答'
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'modified'):
            sft.report(self.folder)

    def test_resume_only_when_config_matches(self):
        result = self.run_fixture()
        with patch.object(Engine, 'infer', side_effect=AssertionError):
            self.assertEqual(result, self.run_fixture('--resume'))
            with self.assertRaisesRegex(ValueError, 'Changed run configuration'):
                self.run_fixture('--resume', '--max-new-tokens', '7')

    def test_empty_is_not_success_and_simplified_flags_are_diagnostic(self):
        req, grade = next(cases())
        row = sft.diagnose(req, grade, dict(answers=['   '], calls=[dict(stop='limit')]))
        self.assertTrue(row['empty'] and row['truncated'])
        self.assertFalse(row['correct'])
        row = sft.diagnose(req, grade, dict(answers=['这不是繁體。'], calls=[dict(stop='eos')]))
        self.assertEqual(row['simplified'], '这')


class MockTorch:
    def manual_seed(self, seed):
        assert seed == 42


if __name__ == '__main__':
    unittest.main()
