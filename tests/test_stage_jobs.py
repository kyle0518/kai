"""Kaggle stage handoff and upload boundaries. Never call a live Kaggle service."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .test_kaggle_cli import FakeProcess, execute_notebook
from training import kaggle_cli as cli, kaggle_job as job, prepare_stage


class StageJobTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_data_and_private_kernels(self):
        for stage in ('cpt', 'rl'):
            raw = self.root / ('raw-' + stage)
            out = self.root / ('data-' + stage)
            prepare_stage.prepare(stage, raw)
            (raw / 'do-not-upload.txt').write_text('not for Kaggle')
            cli.main(['stage-data', '--stage', stage, '--dataset', 'owner/kai-' + stage,
                      '--prepared', str(raw), '--output', str(out), '--license', 'other',
                      '--license-description', 'synthetic fixtures'])
            self.assertEqual({f.name for f in out.iterdir()}, set(cli.DATA_FILES) | {'dataset-metadata.json'})
            prepare_stage.verify(out, stage)
        for stage, previous in [('cpt', None), ('sft', 'cpt'), ('rl', 'sft'), ('qat', 'rl')]:
            out = self.root / stage
            args = ['build', '--stage', stage, '--kernel', 'owner/kai-' + stage,
                    '--mode', 'train', '--from-dataset', 'owner/data-' + stage, '--output', str(out)]
            if previous:
                args.extend(['--from-kernel', 'owner/kai-' + previous])
            else:
                args.extend(['--model', job.MODEL_ID])
            config = cli.main(args)
            self.assertEqual(config['is_private'], 'true')
            self.assertEqual(config['dataset_sources'], ['owner/data-' + stage])
            self.assertEqual(config['kernel_sources'], ['owner/kai-' + previous] if previous else [])
            plan = job.read_settings(out / 'kai-plan.json')
            self.assertEqual(plan['job']['stage'], stage)
            self.assertEqual(plan['job']['learning_rate'], job.STAGE_LR[stage])
            self.assertEqual(job.normalize_settings(plan['job']), plan['job'])
            nb = json.loads((out / cli.CODE_FILE).read_text())

            def fake_launch(command, cwd, env, **_options):
                self.assertEqual(job.read_settings(Path(command[-1])), plan['job'])
                for module in ('cpt', 'rl', 'qat', 'lineage', 'prepare_stage'):
                    self.assertTrue((cwd / f'training/{module}.py').is_file())
                return FakeProcess()
            with patch('subprocess.Popen', side_effect=fake_launch):
                execute_notebook(nb)

    def test_resolve_mounts_and_ambiguity(self):
        (self.root / 'input/datasets/owner/rl-data').mkdir(parents=True)
        (self.root / 'input/datasets/owner/rl-data/manifest.json').write_text('{}')
        parent = self.root / 'input/kai-sft/kai-sft/train'
        parent.mkdir(parents=True)
        (parent / 'checkpoint.pt').touch()
        cfg = job.normalize_settings(dict(stage='rl', mode='train',
                                         from_kernel='owner/kai-sft', from_dataset='owner/rl-data'), self.root)
        resolved = job.resolve_mounts(cfg, self.root)
        self.assertEqual(resolved['init_full'], str(parent))
        self.assertEqual(resolved['data'], str(self.root / 'input/datasets/owner/rl-data'))
        ambiguous = self.root / 'input/kai-sft/train'
        ambiguous.mkdir(parents=True)
        (ambiguous / 'checkpoint.pt').touch()
        with self.assertRaisesRegex(ValueError, 'one mount'):
            job.resolve_mounts(cfg, self.root)

    def test_invalid_stage_settings(self):
        for raw in (dict(stage='cpt', device='tpu', method='rslora'), dict(stage='rl'), dict(stage='qat'),
                    dict(stage='sft', group_size=2), dict(stage='cpt', from_kernel='user/kai-sft'),
                    dict(stage='sft', method='rslora', architecture='loopres', from_kernel='user/kai-cpt'),
                    dict(stage='rl', from_kernel='u/kai-sft', group_size=1),
                    dict(stage='rl', from_kernel='u/kai-sft', max_new_tokens=128, max_length=64),
                    dict(stage='sft', from_dataset='user/../escape'),
                    dict(stage='rl', init_adapter='/kaggle/input/sft/adapter'),
                    dict(stage='sft', method='lora', init_full='/kaggle/input/cpt/train'),
                    dict(stage='cpt', architecture='loop')):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                job.normalize_settings(raw)
