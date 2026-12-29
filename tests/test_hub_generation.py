"""Focused CPU regressions for pinned private Hub checkpoint generations."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import cli, hub_generation as gen, hub_resume, timebox, train
from .fake_hub import Hub
from .test_validation_resume import validation_result


@unittest.skipUnless(all(find_spec(name) for name in ('torch', 'huggingface_hub')),
                     'requires CPU PyTorch and Hugging Face dependencies')
class GenerationTests(unittest.TestCase):
    repo = 'org/private'
    stage = 'cpt'

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.hub = Hub()
        self.remote = gen.remote_files(timebox.remote_path(self.stage))
        self.enterContext(patch.object(timebox, 'private_api', side_effect=self.hub.private_api))
        self.enterContext(redirect_stdout(io.StringIO()))

    def checkpoint(self, run, step, *, best=None):
        import torch
        from training.engine.checkpoints import BEST_CHECKPOINT_FORMAT

        run.mkdir(exist_ok=True)
        signature = dict(stage=self.stage, method='full', model='fixture-model')
        extra = {}
        if best is not None:
            result = validation_result(step=best, loss=1.5).to_dict()
            extra = dict(validation=dict(best_step=best, best_score=1.5, best_result=result),
                         best_step=best, best_score=1.5, best_validation_loss=1.5, phase='train')
            path = run / gen.BEST
            torch.save(dict(signature=signature, step=best, extra=extra,
                            full={'w': torch.tensor([best])}, optimizer={}), path)
            metadata = dict(format=BEST_CHECKPOINT_FORMAT, sha256=gen.file_hash(path),
                            bytes=path.stat().st_size, step=best, loss=1.5, score=1.5, phase='train')
            (run / gen.SIDECAR).write_text(json.dumps(metadata), encoding='utf-8')
        path = run / gen.PRIMARY
        torch.save(dict(signature=signature, step=step, extra=extra,
                        full={'w': torch.tensor([step])}, optimizer={}), path)
        return path

    def download(self, **kwargs):
        return self.hub.download(self.root / 'cache', **kwargs)

    def publish(self, checkpoint):
        cli.main(['upload-checkpoint', '--checkpoint', str(checkpoint),
                  '--hf-repo', self.repo, '--stage', self.stage])
        return self.hub.heads[self.repo]

    def test_cli_pause_retry_restore_pins_all_files_even_as_latest_changes(self):
        original = self.checkpoint(self.root / 'original', 3, best=2)
        plain = self.checkpoint(self.root / 'plain', 4)
        budget = timebox.Budget(timebox.monotonic(), 100, 20, self.repo)
        receipt = budget.pause(original.parent, 0, 3, lambda _: self.fail('already saved'),
                               stage=self.stage, already_saved=True)
        first = receipt['remote']['revision']
        self.assertEqual(set(self.hub.revisions[(self.repo, first)]), set(self.remote.values()))
        self.assertEqual(len(self.hub.calls), 1)
        self.hub.fail_upload = True
        with self.assertRaises(ConnectionError):
            self.publish(plain)
        self.assertEqual(self.hub.heads[self.repo], first)
        self.hub.fail_upload = False

        revisions = []
        def moving_download(**kwargs):
            revisions.append(kwargs['revision'])
            path = self.download(**kwargs)
            if kwargs['filename'] == self.remote[gen.MANIFEST]:
                self.publish(plain)
            return path

        # Actual public train CLI through the repo-style resolver. The only
        # mocked boundary on training is launching the model itself.
        with (patch('huggingface_hub.hf_hub_download', side_effect=moving_download),
              patch.object(train, 'main') as training):
            cli.main(['train', 'cpt', '--resume', self.repo, '--data', 'unused',
                      '--output', str(self.root / 'resume'), '--no-hf-upload'])
        flags = training.call_args.args[0]
        path = Path(flags[flags.index('--resume')+1])
        self.assertEqual(path.read_bytes(), original.read_bytes())
        self.assertEqual(path.with_name(gen.BEST).read_bytes(), original.with_name(gen.BEST).read_bytes())
        self.assertEqual(path.with_name(gen.SIDECAR).read_bytes(), original.with_name(gen.SIDECAR).read_bytes())
        self.assertEqual(revisions, [first] * 4)
        second = self.hub.heads[self.repo]
        self.assertNotEqual(second, first)
        self.assertEqual(set(self.hub.revisions[(self.repo, second)]),
                         {self.remote[gen.PRIMARY], self.remote[gen.MANIFEST]})
        with patch('huggingface_hub.hf_hub_download', side_effect=self.download):
            self.assertEqual(hub_resume.fetch_latest(self.repo, self.stage).read_bytes(), plain.read_bytes())

    @unittest.skipUnless(all(find_spec(name) for name in ('transformers', 'tokenizers', 'yaml')),
                         'requires tiny CPU training dependencies')
    def test_real_cpt_timebox_best_resumes_from_hub_cache(self):
        import torch
        from .test_sft import tiny_model
        from training import prepare_stage
        from training.validation.engine import ValidationEngine

        model, data = self.root / 'tiny', self.root / 'data'
        tiny_model(model)
        prepare_stage.prepare('cpt', data)
        config = self.root / 'validation.yaml'
        config.write_text(
            f'datasets:\n  - name: target\n    path: {data / "validation.jsonl"}\n'
            '    role: target\n    kind: cpt\nquick:\n  max_rows: 1\n'
            'baseline_full: true\nfinal_full: true\nselection:\n  objective: target\n',
            encoding='utf-8')
        common = ['train', 'cpt', '--model', str(model), '--data', str(data),
                  '--device', 'cpu', '--batch-size', '1', '--gradient-accumulation', '1',
                  '--epochs', '20', '--max-steps', '3', '--save-every', '1',
                  '--validation-config', str(config), '--save-best', '--no-data-cache', '--no-wandb']
        source, local, remote = [self.root / name for name in ('paused', 'local-resume', 'remote-resume')]
        clock = [1000.]
        commit_best = ValidationEngine.commit_best

        def expire(self, result, score):
            commit_best(self, result, score)
            clock[0] = 1093.

        # Force a scheduled Full after the first actual optimizer update, and
        # expire the simulated allocation only after its real best is committed.
        with (patch.object(ValidationEngine, 'due', lambda self, level, **kw: level == 'full'),
              patch.object(ValidationEngine, 'commit_best', expire),
              patch.object(timebox, 'monotonic', side_effect=lambda: clock[0])):
            cli.main([*common, '--output', str(source), '--hf-repo', self.repo,
                      '--time-limit', '100s', '--upload-buffer', '10s'], started=1000.)
        receipt = json.loads((source / 'pause.json').read_text())
        self.assertEqual((receipt['status'], receipt['step']), ('paused_uploaded', 1))
        self.assertEqual(set(receipt['remote']['files']), {gen.PRIMARY, gen.BEST, gen.SIDECAR})
        cli.main([*common, '--output', str(local), '--resume', str(source / gen.PRIMARY),
                  '--no-hf-upload'])
        source.rename(self.root / 'old-machine')
        with patch('huggingface_hub.hf_hub_download', side_effect=self.download):
            summary = cli.main([*common, '--output', str(remote), '--resume', self.repo,
                                '--no-hf-upload'])
        self.assertEqual((summary['start_step'], summary['step']), (1, 3))
        a, b = (torch.load(run / gen.PRIMARY, map_location='cpu', weights_only=True)
                for run in (local, remote))
        self.assertEqual(a['signature'], b['signature'])
        self.assertEqual(a['extra']['validation']['best_step'], b['extra']['validation']['best_step'])
        for name in a['full']:
            torch.testing.assert_close(a['full'][name], b['full'][name], rtol=0, atol=0)

    def test_missing_best_or_corrupted_generation_never_reaches_training(self):
        checkpoint = self.checkpoint(self.root / 'source', 3, best=2)
        best = checkpoint.with_name(gen.BEST)
        original = best.read_bytes()
        best.unlink()
        with self.assertRaises((ValueError, OSError)):
            self.publish(checkpoint)
        self.assertFalse(self.hub.calls)
        # Simulate a crash where a newer best occupies the primary slot and
        # the referenced earlier best remains in the recovery slot.
        from training.engine.checkpoints import _best_recovery_path, best_metadata_path
        recovery = _best_recovery_path(best)
        recovery.write_bytes(original)
        best_metadata_path(best).rename(best_metadata_path(recovery))
        newer = self.checkpoint(self.root / 'newer', 4, best=4)
        best.write_bytes(newer.with_name(gen.BEST).read_bytes())
        best_metadata_path(best).write_bytes(newer.with_name(gen.SIDECAR).read_bytes())
        revision = self.publish(checkpoint)
        self.assertEqual(self.hub.revisions[(self.repo, revision)][self.remote[gen.BEST]], original)
        snapshot = self.hub.revisions[(self.repo, revision)]
        with patch('huggingface_hub.hf_hub_download', side_effect=self.download):
            for filename in (gen.PRIMARY, gen.BEST, gen.SIDECAR):
                with self.subTest(corrupt=filename):
                    path = self.remote[filename]
                    before = snapshot[path]
                    snapshot[path] = bytes([before[0] ^ 1]) + before[1:]
                    with self.assertRaises((ValueError, OSError)):
                        hub_resume.fetch_latest(self.repo, self.stage)
                    snapshot[path] = before
            sidecar = snapshot.pop(self.remote[gen.SIDECAR])
            with self.assertRaisesRegex(ValueError, 'Incomplete Hub checkpoint generation'):
                hub_resume.fetch_latest(self.repo, self.stage)
            snapshot[self.remote[gen.SIDECAR]] = sidecar
            # An old backup with a best reference must not find an unrelated
            # best by scanning latest, another cache, or another revision.
            snapshot.pop(self.remote[gen.MANIFEST])
            with self.assertRaisesRegex(ValueError, 'Legacy Hub backup records a validation best'):
                hub_resume.fetch_latest(self.repo, self.stage)
