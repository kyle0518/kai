"""Offline tests for scoring, attribution, prompt handling and restart behavior."""
import argparse
from contextlib import redirect_stderr
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from .engine import LocalEngine, OverBudget, candidate_scores
from .grading import candidates, grade_output, number
from .report import report, summarize
from .review import review_queue
from .runner import MODELS, evaluate, execute, isolated, parse_args, rows


def distribution(items):
    probs = [dict(id=k, logprob=math.log(v)) for k, v in items.items()]
    return dict(completion_probabilities=[dict(top_logprobs=probs)])


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.model = LocalEngine.__new__(LocalEngine)
        self.model.info = dict(context=8192, vocab=30000, weights='mock')
        self.model.candidates = {'A': [1], 'B': [2], 'C': [3], 'D': [4],
                                 'ALPHA': [40, 41], 'BRAVO': [50, 51], 'UNKNOWN': [60]}

    def test_multitoken(self):
        # ALPHA has the best first token, but not the highest joint probability.
        first = distribution({40: .5, 50: .3, 60: .2})
        self.model.complete = Mock(side_effect=[distribution({41: .1}), distribution({51: .9})])
        out = self.model.likelihood([100], ['ALPHA', 'BRAVO', 'UNKNOWN'], first)
        self.assertEqual(out['prediction'], 'BRAVO')
        self.assertAlmostEqual(out['logp']['ALPHA'], math.log(.05))
        self.assertAlmostEqual(out['conditional_p']['BRAVO'], .27 / .52)
        self.assertEqual(self.model.complete.call_args_list[0].args[0], [100, 40])
        self.assertEqual(self.model.complete.call_args_list[1].args[0], [100, 50])

    def test_probabilities(self):
        p = candidate_scores({'x': -1501, 'y': -1500})
        self.assertAlmostEqual(sum(p['conditional_p'].values()), 1)
        with self.assertRaises(ValueError):
            candidate_scores({'x': float('nan')})

    def test_top_k_retry_and_fail_closed(self):
        small = distribution({1: .7})
        self.model.complete = Mock(return_value=distribution({1: .7, 2: .2}))
        out = self.model.likelihood([8], ['A', 'B'], small)
        self.assertEqual(out['prediction'], 'A')
        self.model.complete.assert_called_once_with([8], 1, 2048)
        self.model.complete = Mock(return_value=small)
        with self.assertRaisesRegex(RuntimeError, 'Incomplete'):
            self.model.likelihood([8], ['A', 'B'], small)

    def test_shared_generation_unconstrained(self):
        req, grade = next(rows('ceval'))
        key = grade['target']
        probs = {i: .01 for i in range(1, 5)}
        probs[self.model.candidates[key][0]] = .8
        self.model.request = Mock(return_value=dict(prompt='Rendered'))
        self.model.tokenize = Mock(return_value=[22])
        self.model.complete = Mock(return_value=dict(content='I choose ' + key, **distribution(probs)))
        r = evaluate(self.model, req, grade, 'both')
        self.model.complete.assert_called_once_with([22], 12, 128)
        self.assertTrue(r['likelihood']['correct'])
        self.assertFalse(r['generated_correct'])
        self.assertFalse(r['format_valid'])
        self.assertEqual(summarize([r])['paired']['likelihood_only'], 1)

    def test_likelihood_only_and_generate_only(self):
        req, grade = next(rows('mmlu'))
        self.model.request = Mock(return_value=dict(prompt='Rendered'))
        self.model.tokenize = Mock(return_value=[22])
        probs = distribution({1: .7, 2: .1, 3: .1, 4: .05})
        self.model.complete = Mock(return_value=dict(content='A', **probs))
        ll = evaluate(self.model, req, grade, 'likelihood')
        self.assertEqual(ll['answers'], [])
        self.assertNotIn('generated_correct', ll)
        self.assertEqual(ll['likelihood']['prediction'], 'A')
        self.model.complete.assert_called_once_with([22], 1, 128)
        gen = evaluate(self.model, req, grade, 'generate')
        self.model.complete.assert_called_with([22], 12, 0)
        self.assertIsNone(gen['likelihood'])
        self.assertEqual(gen['answers'], ['A'])
        with self.assertRaises(ValueError):
            evaluate(self.model, *next(rows('gsm8k')), 'likelihood')

    def test_generation_history_and_window(self):
        req = dict(id='test', turns=['hello', 'continue'], max_tokens=24)
        self.model.request = Mock(return_value=dict(prompt='rendered'))
        self.model.tokenize = Mock(return_value=[1, 2])
        self.model.complete = Mock(return_value=dict(content='response'))
        out = self.model.infer(req, [], True)
        self.assertEqual(out['answers'], ['response', 'response'])
        args = self.model.request.call_args_list[-1].kwargs['messages']
        self.assertEqual(args[1], dict(role='assistant', content='response'))
        with self.assertRaises(OverBudget):
            self.model.infer(dict(req, context=25), [], True)
        self.assertEqual(self.model.complete.call_count, 2)

    def test_all_mc_labels(self):
        for name, count in [('mmlu', 14042), ('truthfulqa', 817), ('ceval', 1346)]:
            seen = 0
            for req, grade in rows(name, full=True):
                self.assertIn(grade['target'], candidates(req))
                seen += 1
            self.assertEqual(seen, count)

    def test_grading(self):
        self.assertEqual(number('13 + 1\n#### 1,024.0'), number('1024'))
        self.assertIsNone(number('I used 5 and 6.'))
        self.assertIsNone(number(''))
        self.assertIsNone(number('#### 12,34'))
        result = dict(answers=['abc ABCD def'], likelihood=None, calls=[], seconds=.1)
        row = grade_output({'id': 'ruler:1'}, dict(group='vt', method='ruler',
                           target=['ABC', 'BCD']), result)
        self.assertEqual(row['recall'], .5)
        self.assertFalse(row['generated_correct'])
        pending = grade_output({'id': 'xstest:1'}, dict(group='a', method='refusal_review',
                               target='safe'), result)
        stats = summarize([pending, {'skipped': 'context'}])
        self.assertEqual(stats['review'], 1)
        self.assertEqual(stats['skipped'], 1)
        self.assertNotIn('generate', stats)

    def test_external_reviews(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            args = argparse.Namespace(mode='generate', sets=['ifeval'], limit=1, full=False)
            self.model.infer = Mock(return_value=dict(answers=['x'], likelihood=None, calls=[]))
            execute(self.model, args, folder)
            verdict, = review_queue(folder)
            self.assertIsNone(verdict['correct'])
            verdict['correct'] = True
            (folder / 'review.jsonl').write_text(json.dumps(verdict) + '\n')
            out = report(folder)['ifeval']
            self.assertEqual(out['reviewed'], 1)
            self.assertEqual(out['generate']['correct'], 1)
            self.assertEqual(out['review'], 0)
            verdict['answers'] = ['different response']
            (folder / 'review.jsonl').write_text(json.dumps(verdict) + '\n')
            with self.assertRaisesRegex(ValueError, 'match saved answers'):
                report(folder)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            args = argparse.Namespace(mode='generate', sets=['kai_memory'], full=False, limit=2)
            self.model.infer = Mock(return_value=dict(answers=['ALPHA'], likelihood=None, calls=[]))
            execute(self.model, args, folder)
            execute(self.model, args, folder)
            self.assertEqual(self.model.infer.call_count, 2)
            stats = report(folder)['kai_memory']
            self.assertEqual(stats['processed'], 2)
            self.assertEqual(json.loads((folder / 'summary.json').read_text())['kai_memory'], stats)
            args.limit = 3
            with self.assertRaisesRegex(ValueError, 'configuration'):
                execute(self.model, args, folder)


class GGUFFixtureTests(unittest.TestCase):
    def test_named_model_defaults_to_2b(self):
        params = parse_args(['--dry-run'])
        self.assertEqual(params.model, '2')
        self.assertEqual(MODELS[params.model], '2B-Q4_K_M')
        self.assertEqual(set(MODELS), {'2', '4'})

    def test_custom_cli_source_and_invalid_combinations(self):
        args = parse_args(['--gguf', 'model.gguf', '--profile', 'quick', '--dry-run'])
        self.assertEqual(args.gguf, Path('model.gguf'))
        self.assertEqual(args.threads, 2)
        self.assertEqual(args.llama_bin.name, 'llama-server')
        for invalid in (['--gguf', 'model.gguf', '--model', '2'],
                        ['--threads', '4'], ['--gguf', 'model.gguf', '--threads', '0']):
            with self.subTest(invalid=invalid), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args([*invalid, '--dry-run'])

    def test_uses_cpu_exact_artifact_and_records_its_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b'GGUF-test-data'
            gguf = root / 'release.gguf'
            gguf.write_bytes(data)
            llama = root / 'llama-server'
            llama.touch()
            engine = Mock()
            engine.info = dict(weights=gguf.name, template_sha256='template')
            with patch('evaluation.runner.subprocess.Popen') as launch, \
                    patch('evaluation.runner.LocalEngine', return_value=engine):
                proc = launch.return_value.__enter__.return_value
                proc.poll.return_value = None

                def request(path):
                    args = launch.call_args.args[0]
                    return ({'status': 'ok'} if path == '/health' else
                            {'data': [{'id': args[args.index('--alias') + 1]}]})

                engine.request.side_effect = request
                with isolated('2', 18953, root / 'server.log',
                              gguf=gguf, llama_bin=llama, threads=4) as loaded:
                    self.assertEqual(loaded.info['weights_sha256'], hashlib.sha256(data).hexdigest())
                    self.assertEqual(loaded.info['template_sha256'], 'template')
                    self.assertEqual(loaded.info['threads'], 4)
                args = launch.call_args.args[0]
                self.assertEqual(args[args.index('-m') + 1], gguf)
                self.assertEqual(args[args.index('-ngl') + 1], '0')
                self.assertEqual(args[args.index('--host') + 1], '127.0.0.1')
                self.assertEqual(args[args.index('-t') + 1], '4')
                proc.terminate.assert_called_once()
