"""Offline comparisons, price accounting and strict multi-teacher data preparation."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sft_studio.config import init_workspace
from sft_studio.teachers import TEACHERS, cost_report, teacher_summary
from tests.test_sft_extensions import invoke
from tests.test_sft_studio import FAKE_SECRETS, openai_raw
from training import prepare_sft


class TeacherComparison(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ws = self.root / 'ws'
        env = self.root / 'env'
        init_workspace(self.ws, env)
        self.workspace = ['--workspace', self.ws]
        self.options = [*self.workspace, '--env-file', env]
        env.write_text('MISTRAL_API_KEY=' + FAKE_SECRETS['MISTRAL_API_KEY'])
        self.config = (self.ws / 'config.json').read_bytes()

    def rejected(self, *args):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as failure:
            invoke(*args)
        self.assertEqual(failure.exception.code, 2)

    def test_plan_separates_roles_and_handles_unverified_rates(self):
        args = ['estimate', *self.workspace, '--limit', 1, '--json']
        def plan(*extra):
            return json.loads(invoke(*args, *extra))
        old = plan()
        new = plan('--teacher', 'flash')
        self.assertLess(new['cost']['estimated_usd'], old['cost']['estimated_usd'])
        self.assertEqual([r['model'] for r in new['cost']['usage']], [TEACHERS['flash']] * 2)
        self.assertEqual([r['reasoning_effort'] for r in new['cost']['usage']], ['high', 'low'])
        for field in ('input_tokens', 'output_tokens'):
            self.assertEqual(sum(r[field] for r in new['cost']['usage']), new['scenarios'][0][field])
        self.assertIsNone(plan('--teacher', 'deepseek')['cost']['estimated_usd'])
        priced = plan('--teacher', 'deepseek', '--deepseek-rates', 1, 2)
        self.assertGreater(priced['cost']['estimated_usd'], 0)
        self.assertEqual(plan(), old)
        self.assertFalse((self.ws / 'sft-studio.db').exists())
        self.rejected(*args, '--teacher-effort', 'low')
        self.rejected(*args, '--teacher', 'large4', '--teacher-effort', 'max')
        self.rejected(*args, '--deepseek-rates', 'nan', 2)
        self.rejected('review', *self.options, '--blind', '--after', 'date|id')
        self.rejected('review', *self.options, '--run', 'missing')

    def test_unknown_usage_is_not_free(self):
        row = dict(role='generator', provider='mistral', model=TEACHERS['flash'],
                   input_tokens=1000000, output_tokens=1000000)
        self.assertEqual(cost_report([row], 2)['usd_per_approved'], .405)
        self.assertIsNone(cost_report([row], 0)['usd_per_approved'])
        self.assertIsNone(cost_report([row, dict(row, unknown_usage=1)], 2)['estimated_usd'])
        self.assertIsNone(cost_report([dict(row, provider='openai')], 2)['estimated_usd'])

    def test_shared_rate_excludes_unmatched_and_unfinished_tasks(self):
        def run(name, pending, approved, rejected):
            role = dict(model=TEACHERS[name], provider='mistral')
            return dict(id=name, config=dict(value=dict(generator=role)), character=dict(sha256='same'),
                        current_sessions=dict(pending=pending, approved=approved, rejected=rejected),
                        plan={}, pipeline_version=3, prompt_version=4, cost=dict(estimated_usd=.1))
        runs = [run('flash', 0, 2, 1), run('glm54', 1, 0, 1)]
        outcomes = {'flash': [('a', 'approved'), ('b', 'approved'), ('c', 'rejected')],
                    'glm54': [('a', 'rejected'), ('b', 'pending')]}
        report = teacher_summary(runs, outcomes)
        self.assertEqual(report['common_tasks'], 1)
        flash, glm = report['teachers']
        self.assertAlmostEqual(flash['approval_rate'], 2 / 3)
        self.assertEqual(flash['common_approval_rate'], 1)
        self.assertEqual(glm['common_approval_rate'], 0)
        self.assertIsNone(glm['usd_per_approved'])
        runs[1]['config']['value']['user_simulator'] = dict(model='different')
        self.assertEqual(teacher_summary(runs, outcomes)['common_tasks'], 0)

    @patch('sft_studio.cli.load_secrets', side_effect=AssertionError('unexpected secret access'))
    def test_compare_defaults_to_preview_and_checks_all_teachers_before_spending(self, credentials):
        args = ['compare', *self.options, '--pack', 'tw-dialogue']
        preview = invoke(*args)
        self.assertIn('Preview only', preview)
        self.assertEqual(preview.count('selected=2 pending=2'), 3)
        self.assertIn('Combined: calls=90 max_attempts=270 estimated_usd=n/a', preview)
        self.rejected(*args, '--execute', '--max-attempts', 269)
        self.rejected(*args, '--execute', '--max-estimated-usd', 10)
        self.rejected(*args, '--execute', '--max-estimated-usd', 'inf')
        self.rejected('generate', *self.options, '--teacher', 'flash', '--max-estimated-usd', .01)
        single = ['estimate', *self.workspace, '--pack', 'tw-dialogue', '--limit', 2, '--json']
        costs = [json.loads(invoke(*single, '--teacher', teacher))['cost'] for teacher in ('flash', 'glm54')]
        threshold = max(c['with_retries_usd'] for c in costs)
        self.assertGreater(threshold, sum(c['estimated_usd'] for c in costs))
        self.rejected(*args, '--teachers', 'flash', 'glm54', '--execute', '--max-estimated-usd', threshold)
        self.assertIn('Preview only', invoke(*args, '--teachers', 'flash', 'glm54', '--max-estimated-usd', 100))
        self.rejected(*args, '--execute', '--teachers', 'flash', 'large4', '--teacher-effort', 'max')
        self.rejected(*args, '--execute', '--teachers', 'flash', 'flash')
        self.rejected(*args, '--exec')
        self.assertFalse((self.ws / 'sft-studio.db').exists())
        credentials.assert_not_called()

    @patch('sft_studio.providers.post_json')
    def test_three_teachers_blind_review_cost_and_separate_exports(self, transport):
        card = self.root / 'card.json'
        card.write_text(json.dumps(dict(name='小禾', persona='喜歡跟人聊天。')))
        tasks = self.root / 'tasks.jsonl'
        glossary = Path(__file__).resolve().parents[1] / 'examples/tw-slang.json'
        invoke('expand', '--env-file', self.options[-1], '--card', card,
               '--slang-file', glossary, '--output', tasks)
        rows = [json.loads(line) for line in tasks.read_text().splitlines()]
        args = ['generate', *self.options, '--scenario-file', tasks, '--allow-slang', '--concurrency', 1,
                '--scenario', rows[0]['id'], '--scenario', rows[4]['id']]
        teachers = ['flash', 'deepseek', 'glm54']
        answers = [
            '可以提早回家陪我吃飯了嗎？', '好耶，我要那隻戴帽子的小企鵝。',
            '奶蛙笑得越大聲，我猜你們就越開心。', '等一下，我要先找一張朝你伸翅膀的。',
            '那就趁主管反悔前快溜吧。', '我當小企鵝，你的頭貼要記得往我這邊看喔。',
        ]
        transport.side_effect = [openai_raw(text) for text in answers]
        compared = ['compare', *args[1:], '--deepseek-rates', 1, 2, '--max-attempts', 18,
                    '--max-estimated-usd', 1, '--execute']
        summary = invoke(*compared)
        self.assertEqual(summary.count('--run '), 3)
        self.assertIn('Nothing pending', invoke(*compared))
        for name in teachers:
            self.assertIn('skipped: 2', invoke(*args, '--teacher', name, '--dry-run'))
        self.assertEqual((self.ws / 'config.json').read_bytes(), self.config)
        self.assertEqual([c.args[2]['model'] for c in transport.call_args_list],
                         [TEACHERS[name] for name in teachers for _ in range(2)])
        report = ['runs', *self.workspace, '--json']
        runs = json.loads(invoke(*report))
        self.assertEqual(len(runs), 3)
        self.assertTrue(all(r['cost']['usd_per_approved'] is None for r in runs))
        self.assertEqual(json.loads(invoke(*report, '--by-teacher'))['common_tasks'], 0)
        with patch('builtins.input', return_value='q'):
            limited = invoke('review', *self.options, '--blind', '--run', runs[0]['id'])
        self.assertIn(rows[0]['id'].split('-')[0], limited)
        with patch('builtins.input', side_effect=['a', ''] * 6):
            review = invoke('review', *self.options, '--blind')
        for name in teachers:
            self.assertNotIn(TEACHERS[name], review)
        self.assertIn('盲審 6/6', review)
        self.assertIn('角色卡　{', review)
        self.assertEqual(review.count('系統規則與上一筆相同。'), 5)
        self.assertIn('使用者　"' + rows[4]['opening'] + '"', review)
        order = [line.split(' | ')[1].split()[0] for line in review.splitlines() if line.startswith('=== ')]
        self.assertEqual(len(order), 6)
        self.assertEqual(len(set(order[:3])), 1)
        self.assertEqual(len(set(order[3:])), 1)
        self.assertNotEqual(order[0], order[-1])
        prices = {r['cost']['usage'][0]['model']: r['cost']['usd_per_approved']
                  for r in json.loads(invoke(*report))}
        self.assertEqual(prices[TEACHERS['deepseek']], .000025)
        self.assertAlmostEqual(prices[TEACHERS['flash']], .00000651)
        self.assertAlmostEqual(prices[TEACHERS['glm54']], .0000462)
        summary = json.loads(invoke(*report, '--by-teacher'))
        self.assertEqual(summary['common_tasks'], 2)
        self.assertEqual(len(summary['teachers']), 3)
        for teacher in summary['teachers']:
            self.assertEqual(teacher['common_approval_rate'], 1)
            self.assertEqual(teacher['usd_per_approved'], prices[teacher['model']])
        subset = invoke(*report, '--by-teacher', '--run', runs[0]['id'], '--run', runs[1]['id'])
        self.assertEqual(len(json.loads(subset)['teachers']), 2)
        self.assertNotIn('小禾', subset)
        exports = []
        for name in teachers:
            path = self.root / (name + '.jsonl')
            invoke('export', *self.options, '--teacher', name, '--output', path)
            data = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(data), 2)
            self.assertTrue(all(r['metadata']['generator']['model'] == TEACHERS[name] for r in data))
            exports.append(path)
        kept, _ = prepare_sft.collect(exports, None, 42, jobs=1)
        parts = prepare_sft.split(kept, 42, .1)
        self.assertEqual(sorted(map(len, parts.values())), [3, 3])
        self.assertTrue(all(len({r['family_id'] for r in rows}) == 1 for rows in parts.values()))
