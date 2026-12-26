"""Focused planner forwarding and Hub-resume tests for validation controls."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import hub_resume, plan_training as plan

HAS_TORCH = find_spec('torch') is not None


def planner_args(root, **overrides):
    values = dict(
        stage='cpt', architecture='dense', loop_layers=None, loop_lora=False,
        loop_lora_rank=None, model='fixture', optimizer='adafactor',
        max_length=128, batch_size=1, data='data/cpt', output=str(root / 'run'),
        validation_config=None, validation_tokens=None, eval_batch_size=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def recommended(root, **overrides):
    args = planner_args(root, **overrides)
    layout = plan.Layout('single', (SimpleNamespace(index=0),), ())
    return shlex.split(plan.command(args, None, layout, 1, '0'))


class ValidationPlannerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(prefix='kai validation planner ')))

    def test_command_forwards_validation_controls(self):
        config = self.root / 'validation config.yaml'
        command = recommended(self.root, validation_config=config,
                              validation_tokens=4096, eval_batch_size=3)
        self.assertEqual(command[command.index('--validation-config') + 1], str(config))
        self.assertEqual(command[command.index('--validation-tokens') + 1], '4096')
        self.assertEqual(command[command.index('--eval-batch-size') + 1], '3')

    def test_command_preserves_yaml_defaults_when_controls_are_omitted(self):
        command = recommended(self.root)
        for flag in ('--validation-config', '--validation-tokens', '--eval-batch-size'):
            self.assertNotIn(flag, command)

    def test_command_forwards_explicit_auto_batch_size(self):
        command = recommended(self.root, eval_batch_size='auto')
        self.assertEqual(command[command.index('--eval-batch-size') + 1], 'auto')

    @unittest.skipUnless(HAS_TORCH, 'install PyTorch')
    def test_public_planner_parses_validation_controls(self):
        config = self.root / 'validation.yaml'
        with patch.object(plan, 'report', return_value={}) as report, redirect_stdout(io.StringIO()):
            result = plan.main(['cpt', '--no-benchmark', '--json',
                                '--validation-config', str(config), '--validation-tokens', '2048',
                                '--eval-batch-size', '2'])
        self.assertEqual(result, {})
        args = report.call_args.args[0]
        self.assertEqual(args.validation_config, config)
        self.assertEqual(args.validation_tokens, 2048)
        self.assertEqual(args.eval_batch_size, 2)

    def test_validation_tokens_requires_validation_config_before_planning(self):
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as raised:
            plan.main(['cpt', '--validation-tokens', '2048'])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn('--validation-tokens requires --validation-config', stderr.getvalue())

    def test_invalid_planner_batch_sizes_are_rejected(self):
        for value in ('0', '-1', 'invalid'):
            with self.subTest(value=value), redirect_stderr(io.StringIO()) as stderr, \
                    self.assertRaises(SystemExit) as raised:
                plan.main(['cpt', '--eval-batch-size', value])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn('--eval-batch-size must be a positive integer or auto', stderr.getvalue())


@unittest.skipUnless(HAS_TORCH, 'install PyTorch')
class ValidationHubResumeTests(unittest.TestCase):
    def defaults(self, batch_size, argv=()):
        signature = {
            'stage': 'cpt', 'method': 'full',
            'architecture': {'architecture': 'dense', 'layers': [], 'repeats': 1, 'experts': 1},
            'validation': {'eval_batch_size': batch_size},
        }
        with patch('torch.load', return_value={'signature': signature}):
            return hub_resume._defaults(Path('checkpoint.pt'), 'cpt', list(argv))

    def test_explicit_batch_size_policy_survives_hub_resume(self):
        self.assertEqual(self.defaults(3), ['--eval-batch-size', '3'])
        self.assertEqual(self.defaults('auto'), ['--eval-batch-size', 'auto'])

    def test_unset_batch_size_policy_stays_unset(self):
        self.assertEqual(self.defaults(None), [])

    def test_explicit_user_batch_size_takes_precedence(self):
        self.assertEqual(self.defaults(3, ['--eval-batch-size=5']), [])
        self.assertEqual(self.defaults(3, ['--eval-batch-size', '5']), [])


if __name__ == '__main__':
    unittest.main()
