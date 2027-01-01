"""Production-size memory sizing and the public train/restore stage handoff."""
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import io
import json
import os
import unittest
from unittest.mock import patch

from training import cli, host_memory, hub_generation as gen, hub_resume, timebox
from .fake_hub import Hub


class HostRecoveryTests(unittest.TestCase):
    def test_full_size_fsdp_model_is_rejected_before_replica_load(self):
        # Real official 4B configuration, allocation-free; no pretend GPU run.
        from training.planning import hardware
        from training import plan_training
        from training.planning.options import parse
        import torch

        _, args = parse(['cpt', '--model', 'Qwen/Qwen3.5-4B', '--optimizer', 'adamw',
                      '--parallelism', 'fsdp2', '--nproc', '2', '--no-benchmark',
                      '--max-length', '2048'])
        with patch.object(host_memory, 'available_bytes', return_value=8 << 30):
            _, budget = hardware.model_budget(args, torch)
        self.assertGreater(budget['parameters'], 3_000_000_000)
        cards = [hardware.GPU(i, 'large GPU', 80 << 30, 80 << 30, True) for i in range(2)]
        response = {}
        self.assertFalse(plan_training.compatible_model(args, budget, cards, response))
        self.assertIn('host RAM', response['reason'])
        self.assertFalse(list(plan_training.layouts(cards, budget, goal='fit', optimizer='adamw',
                                                    batch_size=1, max_length=2048, nccl=True,
                                                    parallelism='fsdp2', nproc=2)))
        # Trainer-side meta sizing checks the same real model before loading.
        args.architecture_config = budget['architecture']
        with (patch.object(host_memory, 'available_bytes', return_value=8 << 30),
              redirect_stdout(io.StringIO()), self.assertRaisesRegex(OSError, 'host RAM')):
            host_memory.check_training(args, 2)

    def test_hub_precision_replays_the_recorded_plan_flags(self):
        import torch
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'checkpoint.pt'
            state = dict(signature=dict(stage='cpt', method='full', dtype='torch.float32',
                                        tf32={'matmul': False, 'convolution': False},
                                        distribution='fsdp2', world_size=2))
            torch.save(state, path)
            flags = hub_resume._defaults(path, 'cpt', [])
            self.assertEqual(flags[flags.index('--mixed-precision')+1], 'off')
            self.assertEqual(flags[flags.index('--tf32')+1], 'off')
            self.assertNotIn('--mixed-precision', hub_resume._defaults(path, 'cpt', ['--mixed-precision', 'off']))
            state['signature'].pop('tf32')
            torch.save(state, path)
            self.assertNotIn('--tf32', hub_resume._defaults(path, 'cpt', []))

    def test_completed_cpt_hub_restore_initializes_sft_and_sft_resume_needs_no_parent(self):
        import torch
        from training import prepare_stage
        from .fixtures.qwen import tiny_model

        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), patch.dict(
                os.environ, HF_HUB_OFFLINE='1', KAI_LOG_FORMAT='json'):
            root = Path(folder)
            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)
            model, cpt_data, sft_data = root/'model', root/'cpt-data', root/'sft-data'
            tiny_model(model)
            prepare_stage.prepare('cpt', cpt_data)
            cli.main(['prepare', 'sft', '--output', str(sft_data)])
            hub = Hub()
            repo = 'test/private'
            common = ['--device', 'cpu', '--batch-size', '1', '--gradient-accumulation', '1',
                      '--epochs', '10', '--eval-every', '0', '--no-wandb', '--no-data-cache']
            cpt, restored = root/'cpt', root/'restored'
            sft, resumed, continuous = root/'sft', root/'resumed', root/'continuous'
            with (patch.object(timebox,'private_api', side_effect=hub.private_api),
                  patch('huggingface_hub.hf_hub_download', side_effect=lambda **kw: hub.download(root/'cache', **kw))):
                cli.main(['train', 'cpt', *common, '--model', str(model), '--data', str(cpt_data),
                          '--output', str(cpt), '--max-steps', '1', '--hf-repo', repo])
                receipt = json.loads((cpt/'backup.json').read_text())
                rev = receipt['remote']['revision']
                snapshot = hub.revisions[(repo,rev)]
                remote = gen.remote_files(timebox.remote_path('cpt'), completed=True)
                self.assertIn(remote[gen.RUN], snapshot)
                self.assertIn(remote[gen.SUMMARY], snapshot)
                # A restored manifest contains only the already-uploaded signature,
                # not the original complete input-data manifest.
                self.assertEqual(set(json.loads(snapshot[remote[gen.RUN]])), {'signature'})
                cpt.rename(root/'lost-cpt-session')
                cli.main(['restore-run', '--repo', repo, '--stage', 'cpt', '--output', str(restored),
                                         '--revision', rev])
                self.assertTrue((restored/'checkpoint.pt').is_file())
                self.assertTrue((restored/'run.json').is_file())
                self.assertTrue((restored/'summary.json').is_file())
                sft_common = ['train', 'sft', *common, '--data', str(sft_data)]
                cli.main([*sft_common, '--init-full', str(restored), '--output', str(sft),
                          '--max-steps', '1', '--hf-repo', repo])
                cli.main([*sft_common, '--init-full', str(restored), '--output', str(continuous),
                          '--max-steps', '2', '--no-hf-upload'])
                # The old session's both stage directories are unavailable.
                restored.rename(root/'lost-restored')
                sft.rename(root/'lost-sft')
                result = cli.main([*sft_common, '--output', str(resumed), '--max-steps', '2',
                                   '--resume', repo, '--no-hf-upload'])
                self.assertEqual((result['start_step'],result['step']), (1,2))
                a,b = [torch.load(x/'checkpoint.pt', map_location='cpu', weights_only=True)
                       for x in (continuous,resumed)]
                self.assertEqual(a['signature'],b['signature'])
                for name in a['full']:
                    torch.testing.assert_close(a['full'][name], b['full'][name], rtol=0, atol=0)
