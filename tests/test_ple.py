"""PLE placement, causal lookup, and training/resume on an offline tiny Qwen checkpoint."""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from training import qwen
from kai_model import ple, ple_config
from kai_model.architecture import apply_architecture


def key(*ids):
    value = 0
    for i in ids:
        value = (value << ple_config.TOKEN_BITS) | i
    return value


class PLETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from training import prepare_sft, prepare_stage
        from .test_sft import tiny_model

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.source = cls.root / 'tiny'
        tiny_model(cls.source, (('linear_attention',) * 3 + ('full_attention',)) * 6)
        with redirect_stdout(io.StringIO()):
            prepare_stage.prepare('cpt', cls.root / 'cpt')
            prepare_sft.main(['--output', str(cls.root / 'sft')])

    def index(self, version=ple_config.VERSION):
        return dict(version=version, groups=[1, 3, 5], excluded=[0],
                    bigram=[key(1, 2), key(2, 3), key(3, 4), key(4, 5)],
                    trigram=[key(1, 2, 3), key(2, 3, 4), key(3, 4, 5)])

    def test_real_weight_budget_and_boundaries(self):
        memory = ple.Memory(2048, self.index(), device='meta')
        self.assertEqual(memory.bigram.weight.shape, (262_144, 64))
        self.assertEqual(memory.trigram.weight.shape, (262_144, 64))
        self.assertEqual(sum(p.numel() for p in memory.parameters()), 35_127_296)
        legacy = ple.Memory(2048, self.index(version=1), device='meta')
        self.assertEqual(legacy.bigram.weight.shape, (65_536, 64))
        self.assertEqual(sum(p.numel() for p in legacy.parameters()), 9_961_472)
        memory = ple.Memory(16, self.index())
        with torch.no_grad():
            memory.bigram.weight.fill_(1)
            memory.trigram.weight.fill_(2)
        ids = torch.tensor([[1, 2, 3, 4, 5, 0, 1, 2, 3]])
        positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4, 5]])
        mask = ids != 0
        actual = memory(ids, mask, positions)[0]
        self.assertEqual(actual[:, 0].tolist(), [0, 1, 1, 0, 1, 0, 0, 1, 1])
        self.assertEqual(actual[:, 64].tolist(), [0, 0, 2, 0, 0, 0, 0, 0, 2])
        for i in range(ids.shape[1]):
            begin = max(0, i - 2)
            incremental = memory(ids[:, begin:i+1], mask[:, begin:i+1], positions[:, begin:i+1])[0, -1]
            torch.testing.assert_close(incremental, actual[i], atol=0, rtol=0)

    def test_inject_after_new_first_visits_or_legacy_loop_merge(self):
        for version, sites in ((ple_config.VERSION, (0, 8, 16)), (1, (3, 11, 19))):
            for variant in ('dense', 'dualloop'):
                with self.subTest(variant=variant, version=version):
                    model = qwen.load_model(str(self.source), dtype=torch.float32).eval()
                    apply_architecture(model, variant)
                    ids = torch.tensor([[1, 2, 3, 4, 5, 0, 1, 2]])
                    with torch.no_grad():
                        old = model(ids, use_cache=False).logits
                    ple.attach(model, self.index(version))
                    events = []

                    def hook(name):
                        return lambda *_: events.append(name)

                    with ExitStack() as lifetime, torch.no_grad():
                        for idx, reader in model.model.kai_ple.readers.items():
                            lifetime.enter_context(reader.register_forward_hook(hook('PLE' + idx)))
                        for idx in sites:
                            lifetime.enter_context(model.model.layers[idx].register_forward_hook(hook('L' + str(idx))))
                        if variant == 'dualloop':
                            lifetime.enter_context(model.model.loop_gates[0].register_forward_hook(hook('loop A')))
                        torch.testing.assert_close(model(ids, use_cache=False).logits, old, atol=0, rtol=0)
                    if variant == 'dense':
                        expected = [name for idx in sites for name in (f'L{idx}', f'PLE{idx}')]
                    elif version == 1:
                        expected = ['L3', 'PLE3', 'L11', 'L11', 'loop A', 'PLE11', 'L19', 'PLE19']
                    else:
                        expected = ['L0', 'PLE0', 'L8', 'PLE8', 'L8', 'loop A', 'L16', 'PLE16']
                    self.assertEqual(events, expected)
                    with self.assertRaisesRegex(ValueError, 'requires eval mode'):
                        model(ids, use_cache=True)

    def test_dense_defaults_and_wide_core_interior_readers(self):
        for depth, width, expected in ((24, 8, (0, 8, 16)), (32, 8, (0, 12, 20)),
                                       (64, 8, (0, 28, 36)), (32, 16, (0, 8, 24))):
            with self.subTest(depth=depth, width=width):
                self.assertEqual(ple_config.layers(ple_config.default_dense_groups(depth, width)), expected)
        # The no-width helper remains the legacy/MoE placement path.
        self.assertEqual(ple_config.layers(ple_config.default_groups(64)), (0, 20, 44))

        model = qwen.load_model(str(self.source), dtype=torch.float32).eval()
        apply_architecture(model, 'loop', loop_layers=12)
        index = dict(version=2, groups=[1, 2, 3, 4, 5], excluded=[0],
                     bigram=[key(1, 2)], trigram=[key(1, 2, 3)])
        ple.attach(model, index)
        events = []
        with torch.no_grad():
            for name, reader in model.model.kai_ple.readers.items():
                reader.register_forward_hook(lambda *_args, name=name: events.append('PLE' + name))
            model(torch.tensor([[1, 2, 3, 4]]), use_cache=False)
        self.assertEqual(events, ['PLE0', 'PLE4', 'PLE8', 'PLE12', 'PLE16'])

    def test_cached_ple_matches_nonzero_dense_and_loop_at_causal_boundaries(self):
        for variant in ('dense', 'dualloop'):
            with self.subTest(variant=variant), torch.no_grad():
                model = qwen.load_model(str(self.source), dtype=torch.float32).eval()
                apply_architecture(model, variant)
                ple.attach(model, self.index())
                for reader in model.model.kai_ple.readers.values():
                    reader.gate.weight.normal_(0, 0.05)
                    reader.writeback.weight.normal_(0, 0.05)
                ids = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 0, 1, 2, 3]])
                mask = (ids != 0).long()
                positions = mask.cumsum(-1) - 1
                uncached = model(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
                pre = model(ids[:, :3], attention_mask=mask[:, :3], position_ids=positions[:, :3], use_cache=True)
                mid = model(ids[:, 3:5], attention_mask=mask[:, :5], position_ids=positions[:, 3:5],
                            use_cache=True, cache=pre.cache)
                end = model(ids[:, 5:], attention_mask=mask, position_ids=positions[:, 5:],
                            use_cache=True, cache=mid.cache)
                # Fully masked padded queries have no defined prediction.
                valid = mask.bool()
                torch.testing.assert_close(torch.cat((pre.logits, mid.logits, end.logits), 1)[valid],
                                           uncached[valid], atol=4e-5, rtol=2e-4)
                self.assertEqual(end.cache.ple_tail[0].shape, (2, 2))
                torch.testing.assert_close(end.cache.ple_tail[0], ids[:, -2:])
                independent = model(ids[:, :3], attention_mask=mask[:, :3], position_ids=positions[:, :3],
                                    use_cache=True)
                torch.testing.assert_close(independent.logits, pre.logits)
                self.assertIsNot(independent.cache, end.cache)

    def invoke(self, *args):
        result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / 'kai'),
                                 *map(str, args)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_cli_cpt_resume_sft_and_generation(self):
        from evaluation.sft import HFEngine

        initial, resumed, sft = [self.root / name for name in ('initial', 'resumed', 'phase-sft')]
        flags = ['--device', 'cpu', '--gradient-accumulation', '1', '--no-hf-upload', '--no-data-cache']
        self.invoke('train', 'cpt', '--model', self.source, '--data', self.root / 'cpt', '--output', initial,
                    '--loop', '--ple', '--max-length', '32', '--max-steps', '1', *flags)
        self.invoke('train', 'cpt', '--data', self.root / 'cpt', '--output', resumed,
                    '--loop', '--ple', '--resume', initial / 'checkpoint.pt',
                    '--max-length', '32', '--max-steps', '2', *flags)
        self.invoke('train', 'sft', '--data', self.root / 'sft', '--output', sft,
                    '--init-full', resumed, '--loop', '--ple', '--max-length', '1024', '--max-steps', '1', *flags)
        a, b, c = (torch.load(path / 'checkpoint.pt', map_location='cpu', weights_only=True)
                   for path in (initial, resumed, sft))
        self.assertEqual(b['step'], a['step'] + 1)
        self.assertEqual(a['ple_index'], b['ple_index'])
        self.assertEqual(a['ple_index'], c['ple_index'])
        self.assertEqual(b['signature']['architecture']['architecture'], 'dualloop')
        self.assertEqual(b['signature']['ple']['layers'], [0, 8, 16])
        for site in (0, 8, 16):
            name = f'model.kai_ple.readers.{site}.writeback.weight'
            self.assertTrue(a['full'][name].abs().sum() > 0)
            self.assertFalse(torch.equal(a['full'][name], b['full'][name]))
        meta = json.loads((initial / 'run.json').read_text())
        self.assertEqual(meta['hardware']['ple']['added_parameters'], 33_554_432 + 3 * 2 * 32 * 128)
        self.assertEqual(a['signature']['ple']['rows_per_order'], 262_144)
        self.assertEqual(a['signature']['ple']['width_per_order'], 64)
        engine = HFEngine(SimpleNamespace(model=str(self.source), revision=None,
                                          full_run=sft, device='cpu'))
        engine.select_experiment_variant('full')
        self.assertTrue(engine.use_cache)
        with torch.inference_mode():
            ids = torch.tensor([[1, 5, 6, 7]])
            actual = engine.model.generate(ids, use_cache=True, max_new_tokens=2)
            torch.testing.assert_close(actual, engine.model.generate(ids, use_cache=False, max_new_tokens=2))
        self.assertEqual(actual.shape, (1, 6))

    def test_restore_best_keeps_cpt_keys_and_trained_rates_on_new_sft_data(self):
        from training import train
        from training.engine import checkpoints

        def run(stage, name, *options):
            with redirect_stdout(io.StringIO()):
                return train.main([
                    '--stage', stage, '--model', str(self.source), '--device', 'cpu',
                    '--data', str(self.root / stage), '--output', str(self.root / name),
                    '--ple', '--max-length', '1024', '--max-steps', '1',
                    '--gradient-accumulation', '1', '--no-hf-upload', '--no-wandb',
                    '--no-data-cache', *map(str, options)])

        # Keep the offline optimizer and checkpoint small. Real table sizes are
        # checked independently in test_real_weight_budget_and_boundaries.
        with patch.dict(ple_config.ROWS_BY_VERSION, {ple_config.VERSION: 4096}):
            run('cpt', 'best-source', '--save-best', '--ple-groups', '2,4')
            folder = self.root / 'best-source'
            path = folder / 'checkpoint.best.pt'
            original = torch.load(path, map_location='cpu', weights_only=True)
            with patch.object(ple_config, 'build', side_effect=AssertionError('unexpected new PLE keys')):
                with self.assertRaisesRegex(ValueError, 'Cannot change the trained PLE groups'):
                    run('sft', 'wrong-groups', '--restore-best', path, '--ple-groups', '1,3,5')
                with self.assertRaisesRegex(ValueError, 'same model architecture'):
                    run('sft', 'wrong-layout', '--restore-best', path, '--loop')
                reference = run('sft', 'from-final', '--init-full', folder, '--optimizer', 'mix')
                with patch.object(checkpoints, 'verify_best_checkpoint', wraps=checkpoints.verify_best_checkpoint) as verify:
                    restored = run('sft', 'from-best', '--restore-best', path, '--optimizer', 'mix')
                    verify.assert_called_once_with(path)
            self.assertEqual(restored['start_step'], 0)
            self.assertEqual(restored['validation_loss_before'], reference['validation_loss_before'])
            result = torch.load(self.root / 'from-best/checkpoint.pt', map_location='cpu', weights_only=True)
            control = torch.load(self.root / 'from-final/checkpoint.pt', map_location='cpu', weights_only=True)
            self.assertTrue(result['signature']['optimizer_mix_ple_pretrained'])
            self.assertEqual(result['ple_index'], original['ple_index'])
            self.assertEqual(result['signature']['ple'], original['signature']['ple'])
            torch.testing.assert_close(result['full'], control['full'], rtol=0, atol=0)

            # Rotation may leave only the backup if the job stops between renames.
            backup = train.previous_checkpoint(path)
            path.rename(backup)
            train.best_metadata_path(path).rename(train.best_metadata_path(backup))
            with patch.object(ple_config, 'build', side_effect=AssertionError('unexpected new PLE keys')):
                recovered = run('sft', 'from-backup', '--restore-best', path)
            info = json.loads((self.root / 'from-backup/run.json').read_text())
            receipt = json.loads(train.best_metadata_path(backup).read_text())
            self.assertEqual(info['restore_best'], str(backup))
            self.assertEqual(info['restore_best_sha256'], receipt['sha256'])
            self.assertEqual(info['restore_best_step'], original['step'])
            self.assertEqual(info['signature']['ple'], original['signature']['ple'])
            self.assertEqual(recovered['validation_loss_before'], reference['validation_loss_before'])

    def test_best_restore_change_preserves_exact_resume_only(self):
        from training.data_cache_compat import BEST_PLE_RESTORE, pre_cpt_tokens_match

        for enabled in (False, True):
            names = ('train.py', 'ple_config.py') if enabled else ('train.py',)
            old = dict(stage='cpt', source_sha256={k: BEST_PLE_RESTORE[k][0] for k in names})
            if enabled:
                old.update(ple=ple_config.metadata(self.index()), optimizer_mix_ple_pretrained=False)
            new = dict(old, source_sha256={k: BEST_PLE_RESTORE[k][1] for k in names})
            self.assertTrue(pre_cpt_tokens_match(old, new))
            self.assertFalse(pre_cpt_tokens_match(old, dict(new, optimizer_mix_ple_pretrained=True)))
            for name in names:
                changed = dict(new, source_sha256={**new['source_sha256'], name: 'unreviewed'})
                self.assertFalse(pre_cpt_tokens_match(old, changed))

    def test_planner_meta_shape_and_memory(self):
        from training import plan_training, plan_memory

        config = dict(model='Qwen/Qwen3.5-2B', revision=None, max_length=256, architecture='dualloop',
                      optimizer='adafactor', ple_groups=None)
        _, stock = plan_training.model_budget(SimpleNamespace(**config, ple=False), torch)
        _, added = plan_training.model_budget(SimpleNamespace(**config, ple=True), torch)
        self.assertEqual(added['parameters'] - stock['parameters'], 35_127_296)
        self.assertEqual(added['shape'].ple_layers, (0, 8, 16))
        self.assertGreater(sum(added['single']), sum(stock['single']))
        self.assertGreater(plan_memory.estimate(added['shape'], [added['single']], mode='single',
                                                cut=added['cut'], batch_size=1, max_length=256,
                                                mixed_precision='off')[0].required,
                           plan_memory.estimate(stock['shape'], [stock['single']], mode='single',
                                                cut=stock['cut'], batch_size=1, max_length=256,
                                                mixed_precision='off')[0].required)

    def test_non_ple_resume_fingerprint_and_ple_index_integrity(self):
        from training.data_cache_compat import PLE_OFF, pre_cpt_tokens_match

        prev = dict(source_sha256={key: pair[0] for key, pair in PLE_OFF.items()})
        cur = dict(source_sha256={key: pair[1] for key, pair in PLE_OFF.items()})
        self.assertTrue(pre_cpt_tokens_match(prev, cur))
        self.assertFalse(pre_cpt_tokens_match(prev, dict(cur, ple={'groups': [1, 3, 5]})))
        index = self.index()
        state = dict(signature={'ple': ple_config.metadata(index)}, ple_index=index)
        self.assertEqual(ple_config.from_checkpoint(state), index)
        state['ple_index'] = {**index, 'groups': [1, 5]}
        with self.assertRaisesRegex(ValueError, 'index and signature disagree'):
            ple_config.from_checkpoint(state)

    def test_legacy_checkpoint_shape_and_resume_fingerprint_are_preserved(self):
        from training import data_cache_compat as compat

        modules = ('train.py', 'ple.py', 'ple_config.py')
        pairs = compat.MODEL_FEATURE_DEFAULTS
        index = self.index(version=1)
        metadata = ple_config.metadata(index)
        self.assertEqual(metadata['rows_per_order'], 65_536)
        self.assertEqual(metadata['layers'], [3, 11, 19])
        prior = dict(stage='cpt', ple=metadata, source_sha256={k: pairs[k][0] for k in modules})
        current = dict(prior, source_sha256={k: pairs[k][1] for k in modules})
        self.assertEqual(ple_config.from_checkpoint(dict(signature=prior, ple_index=index)), index)
        self.assertTrue(compat.pre_cpt_tokens_match(prior, current))
        self.assertFalse(compat.pre_cpt_tokens_match(prior, dict(current, ple=ple_config.metadata(self.index()))))
        with self.assertRaisesRegex(ValueError, 'index and signature disagree'):
            ple_config.from_checkpoint(dict(signature=prior, ple_index=self.index()))
