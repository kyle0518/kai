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
                      '--stop-after', '100s', '--upload-buffer', '10s'], started=1000.)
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

    @unittest.skipUnless(all(find_spec(name) for name in ('transformers', 'tokenizers')),
                         'requires tiny CPU training dependencies')
    def test_real_cpt_periodic_backup_survives_interruption_and_upload_failure(self):
        import torch
        from .test_sft import tiny_model
        from training import prepare_stage

        model, data = self.root / 'periodic-model', self.root / 'periodic-data'
        tiny_model(model)
        prepare_stage.prepare('cpt', data)
        common = ['train', 'cpt', '--model', str(model), '--data', str(data),
                  '--device', 'cpu', '--batch-size', '1', '--gradient-accumulation', '1',
                  '--epochs', '20', '--max-steps', '3', '--save-every', '1',
                  '--eval-every', '0', '--async-checkpoint-mib', '32',
                  '--no-data-cache', '--no-wandb']
        source, recovered, clean = (self.root / name for name in ('interrupted', 'recovered', 'clean'))
        real_update = train.update
        updates, uploads = [0], [0]
        commit = self.hub.create_commit

        def interrupted(*args, **kwargs):
            updates[0] += 1
            if updates[0] == 3:
                raise RuntimeError('session lost')
            return real_update(*args, **kwargs)

        def fail_second(**kwargs):
            uploads[0] += 1
            if uploads[0] == 2:
                raise ConnectionError('offline')
            return commit(**kwargs)

        with (patch.object(train, 'update', side_effect=interrupted),
              patch.object(self.hub, 'create_commit', side_effect=fail_second),
              self.assertRaisesRegex(RuntimeError, 'session lost')):
            cli.main([*common, '--hf-repo', self.repo, '--output', str(source)])
        self.assertEqual((updates[0], uploads[0], len(self.hub.calls)), (3, 2, 1))
        self.assertEqual(torch.load(source / gen.PRIMARY, weights_only=True)['step'], 2)
        receipt = json.loads((source / 'backup.periodic.json').read_text())
        self.assertEqual((receipt['step'], receipt['status']), (1, 'periodic_uploaded'))
        self.assertEqual(receipt['remote']['revision'], self.hub.heads[self.repo])
        failed = json.loads((source / 'backup.periodic-attempt.json').read_text())
        self.assertEqual((failed['step'], failed['status']), (2, 'upload_unverified'))
        self.assertFalse((source / 'summary.json').exists())
        # The old machine is gone: only the exact remote generation survives.
        source.rename(self.root / 'lost-machine')
        with patch('huggingface_hub.hf_hub_download', side_effect=self.download):
            result = cli.main([*common, '--resume', self.repo, '--output', str(recovered),
                               '--no-hf-upload'])
        self.assertEqual((result['start_step'], result['step']), (1, 3))
        cli.main([*common, '--output', str(clean), '--no-hf-upload'])
        a, b = (torch.load(run / gen.PRIMARY, weights_only=True, map_location='cpu')
                for run in (recovered, clean))
        torch.testing.assert_close(a['full'], b['full'], rtol=0, atol=0)
        torch.testing.assert_close(a['optimizer'], b['optimizer'], rtol=0, atol=0)

    @unittest.skipUnless(all(find_spec(name) for name in ('transformers', 'tokenizers')),
                         'requires tiny CPU training dependencies')
    def test_real_cpt_periodic_cadence_and_terminal_only(self):
        from .test_sft import tiny_model
        from training import prepare_stage

        model, data = self.root / 'cadence-model', self.root / 'cadence-data'
        tiny_model(model)
        prepare_stage.prepare('cpt', data)
        common = ['train', 'cpt', '--model', str(model), '--data', str(data),
                  '--device', 'cpu', '--batch-size', '1', '--gradient-accumulation', '1',
                  '--epochs', '20', '--max-steps', '3', '--save-every', '1',
                  '--eval-every', '0', '--no-data-cache', '--no-wandb',
                  '--hf-repo', self.repo]
        for cadence, expected in ((2, [2, 3]), (0, [3])):
            with self.subTest(cadence=cadence):
                count = len(self.hub.calls)
                out = self.root / f'cadence-{cadence}'
                cli.main([*common, '--output', str(out), '--hf-upload-every', str(cadence)])
                actual = [json.loads(self.hub.revisions[(self.repo, item['revision'])][self.remote[gen.MANIFEST]])['step']
                          for item in self.hub.calls[count:]]
                self.assertEqual(actual, expected)
                self.assertEqual((out / 'backup.periodic.json').is_file(), bool(cadence))
                self.assertEqual(json.loads((out / 'backup.json').read_text())['status'], 'completed_uploaded')

    @unittest.skipUnless(all(find_spec(name) for name in ('transformers', 'tokenizers', 'yaml')),
                         'requires tiny CPU training dependencies')
    def test_periodic_generation_contains_matching_engine_best(self):
        from .test_sft import tiny_model
        from training import prepare_stage
        from training.validation.engine import ValidationEngine

        model, data = self.root / 'best-model', self.root / 'best-data'
        tiny_model(model)
        prepare_stage.prepare('cpt', data)
        config = self.root / 'periodic-validation.yaml'
        config.write_text(
            f'datasets:\n  - name: target\n    path: {data / "validation.jsonl"}\n'
            '    role: target\n    kind: cpt\nquick:\n  max_rows: 1\n'
            'baseline_full: true\nfinal_full: true\nselection:\n  objective: target\n',
            encoding='utf-8')
        out = self.root / 'best-periodic'
        with patch.object(ValidationEngine, 'due', lambda self, level, **kw: level == 'full'):
            cli.main(['train', 'cpt', '--model', str(model), '--data', str(data),
                      '--device', 'cpu', '--batch-size', '1', '--gradient-accumulation', '1',
                      '--epochs', '20', '--max-steps', '2', '--save-every', '1',
                      '--validation-config', str(config), '--save-best', '--no-data-cache',
                      '--no-wandb', '--hf-repo', self.repo, '--output', str(out)])
        self.assertEqual(len(self.hub.calls), 2)  # periodic, then final only
        receipt = json.loads((out / 'backup.periodic.json').read_text())
        snapshot = self.hub.revisions[(self.repo, receipt['remote']['revision'])]
        self.assertEqual(set(snapshot), set(self.remote.values()))
        manifest = json.loads(snapshot[self.remote[gen.MANIFEST]])
        self.assertEqual((manifest['step'], manifest['best_step']), (1, 1))
        with patch('huggingface_hub.hf_hub_download', side_effect=self.download):
            # The final generation can also be restored; matching metadata is
            # checked by the exact same resolver used for periodic generations.
            self.assertTrue(hub_resume.fetch_latest(self.repo, self.stage).is_file())

    def test_periodic_options_require_private_opt_in(self):
        from argparse import ArgumentParser
        from contextlib import redirect_stderr
        import os

        parser = ArgumentParser()
        timebox.add_options(parser)
        parser.add_argument('--dry-run', action='store_true')
        with patch.dict(os.environ, {}, clear=True), redirect_stderr(io.StringIO()):
            for flags in (['--hf-upload-every', '1'], ['--hf-upload-every', '-1'],
                          ['--hf-upload-every', '1', '--no-hf-upload']):
                with self.subTest(flags=flags), self.assertRaises(SystemExit):
                    timebox.configure(parser, parser.parse_args(flags), 0)
            args = parser.parse_args(['--hf-repo', self.repo])
            repo, _ = timebox.configure(parser, args, 0)
            self.assertEqual(timebox.PeriodicBackup.configured(args, repo).every, 1)
            final_only = parser.parse_args(['--hf-repo', self.repo, '--hf-upload-every', '0'])
            self.assertIsNone(timebox.PeriodicBackup.configured(
                final_only, timebox.configure(parser, final_only, 0)[0]))

    @unittest.skipUnless(__import__('os').environ.get('GITHUB_ACTIONS') == 'true',
                         'requires a runner allowing Gloo sockets')
    def test_real_distributed_periodic_and_failure_continue_in_sync(self):
        import os
        import sys
        import textwrap
        from .process_utils import run_command
        from .test_sft import tiny_model
        from training import prepare_stage

        model, data = self.root / 'ddp-model', self.root / 'ddp-data'
        tiny_model(model)
        prepare_stage.prepare('cpt', data)
        worker = self.root / 'worker.py'
        worker.write_text(textwrap.dedent("""
            import json, os, sys
            from pathlib import Path
            from tests.fake_hub import Hub
            from training import cli, timebox
            from training.hub_generation import MANIFEST, remote_files
            class RankHub(Hub):
                def create_commit(self, **kwargs):
                    assert os.environ['RANK'] == '0'
                    if len(self.calls) == 0 and not getattr(self, 'failed', False):
                        self.failed = True
                        raise ConnectionError('injected transient periodic upload failure')
                    result = super().create_commit(**kwargs)
                    rel = remote_files(timebox.remote_path('cpt'))[MANIFEST]
                    state = json.loads(self.revisions[(kwargs['repo_id'], result.oid)][rel])
                    with (self.source.parent / 'verified-remote-steps').open('a') as out:
                        out.write(str(state['step']) + '\\n')
                    return result
            timebox.private_api = RankHub().private_api
            cli.main(sys.argv[1:])
        """))
        for parallelism in ('ddp', 'fsdp2'):
            with self.subTest(parallelism=parallelism):
                out = self.root / parallelism
                proc = run_command([sys.executable, '-m', 'torch.distributed.run',
                    '--standalone', '--nproc-per-node=2', str(worker),
                    'train', 'cpt', '--parallelism', parallelism, '--device', 'cpu',
                    '--model', str(model), '--data', str(data), '--output', str(out),
                    '--max-steps', '3', '--save-every', '1', '--epochs', '20',
                    '--eval-every', '0', '--batch-size', '1',
                    '--gradient-accumulation', '1', '--async-checkpoint-mib', '32',
                    '--no-data-cache', '--no-wandb', '--hf-repo', self.repo],
                    cwd=self.root, capture_output=True, text=True, timeout=150,
                    env={**os.environ, 'HF_HUB_OFFLINE': '1', 'OMP_NUM_THREADS': '1',
                         'PYTHONPATH': os.pathsep.join(str(Path(item).resolve())
                                                      for item in sys.path if item)})
                self.assertEqual(proc.returncode, 0, (proc.stdout + proc.stderr)[-6000:])
                self.assertEqual((out / 'verified-remote-steps').read_text(), '2\n3\n')
                report = json.loads((out / 'summary.json').read_text())['periodic_hub_backup']
                self.assertEqual((report['failed'], report['completed']), (1, 1))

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
