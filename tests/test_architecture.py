"""Offline contracts and tiny Qwen3.5 round trips for structure experiments."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kai_model.architecture_config import (ARCHITECTURES, PUBLIC_ARCHITECTURES, architecture_settings,
                                           cores_from_layers, loop_cores)


class ArchitectureSettingsTests(unittest.TestCase):
    def test_supported_architectures_are_explicit(self):
        self.assertEqual(ARCHITECTURES, ('dense', 'dualloop'))
        self.assertEqual(PUBLIC_ARCHITECTURES, ('dense', 'loop'))
        self.assertEqual(architecture_settings()['layers'], [])
        self.assertEqual(architecture_settings('dualloop')['layers'], list(range(8, 16)))
        self.assertEqual(architecture_settings('loop'), architecture_settings('dualloop'))
        for retired in ('loopres', 'moe'):
            with self.subTest(architecture=retired), self.assertRaises(ValueError):
                architecture_settings(retired)
        with self.assertRaises(ValueError):
            architecture_settings('dualloop', repeats=3)
        with self.assertRaises(ValueError):
            architecture_settings('dense', [0])

    def test_configurable_width_and_structural_checkpoint_deserialization(self):
        for depth, start in ((24, 8), (32, 12), (64, 28)):
            with self.subTest(depth=depth):
                settings = architecture_settings('loop', depth=depth)
                self.assertEqual(settings['layers'], list(range(start, start + 8)))
                self.assertEqual(tuple(map(len, loop_cores(depth))), (4, 4))
        custom = architecture_settings('loop', depth=32, loop_layers=12)
        self.assertEqual(custom['layers'], list(range(8, 20)))
        self.assertEqual(cores_from_layers(custom['layers'], 32),
                         (tuple(range(8, 12)), tuple(range(12, 20))))
        # A saved interval is data, not a request to recenter it with new defaults.
        saved = architecture_settings('loop', layers=list(range(4, 12)), depth=32)
        self.assertEqual(cores_from_layers(saved['layers'], 32),
                         (tuple(range(4, 8)), tuple(range(8, 12))))
        self.assertEqual(architecture_settings('loop', layers=saved['layers'], depth=32), saved)
        for width in (4, 6, 10, 26):
            with self.subTest(width=width), self.assertRaises(ValueError):
                architecture_settings('loop', depth=24, loop_layers=width)
        with self.assertRaises(ValueError):
            architecture_settings('dense', loop_layers=8)


class PackageCompatibilityTests(unittest.TestCase):
    def test_current_source_fingerprints(self):
        # Keep current source pins separate from historical resume fixtures.
        from training.prepare_sft import file_hash

        root = Path(__file__).resolve().parents[1]
        expected = {
            'training/train.py': 'e4c8159ad189c1eaed7610a3d52d2e92da6c019981e344503ef58080ff3e254d',
            'training/data_cache.py': '1f027baeab25aa5fbf57a5a3eac08fdb74dd0bb00105c8876bd0505cde1ebd84',
            'training/validation_sampling.py': '9f8054058caecd87ed154ce798e412963634ee5b366007211280414d91170c7d',
            'training/rl.py': '012bc554cf0775d4ea67041230fd604454bba253cbcd32df351e29cd2a66ff70',
            'training/lr_schedule.py': 'd4a53930da32859b408f1f345d8df27521df30892025087bb37c7a45bb93c33d',
            'training/distributed.py': '41f6bb548a9bf976dfffadeb890b3f5efaa135153fb6746bbec5656985925d0d',
            'kai_model/mtp.py': 'b95d946d903cdaf5b65871a32ba46e17ba326f8355cacade457c05f96aee417d',
            'kai_model/ple.py': 'fd7003febabcd433880d14ee688c58852094bad654e1753900018194aed0e3e7',
            'kai_model/ple_config.py': '06d3a863cb0e9ee30b323096c3ad54d68bb6d0662720cff39221516f34e6dc2d',
            'training/full.py': 'ebf782ff2cacbfd8c1e9681a0973ee3e09c42b21452a75d5adac7add80971636',
            'kai_model/architecture.py': '8d10f5f5f66b0e9cebba709c3a4e5683473468f9b3011f70c26e26fc7b5d89e0',
            'kai_model/architecture_config.py': '9ccb0367d0eb361436759a4e062702035a8ccbe3f51ad9f8cef08d08ca2f1232',
            'kai_model/dual_loop.py': 'd8cf24e66ad8f93516f95c584534dad50b83899502030486468ec289e5830cc8',
            'training/qwen.py': '8196f291d193410ac8ac6bcb09be2dda105662b0ef11994b89495462e1ca74d9',
            'kai_model/gated_residual.py': 'd6b497134dfe8a59b9cc16c23fd1b30174027b928506108c5168773cc95a5af3',
        }
        for path, digest in expected.items():
            self.assertEqual(file_hash(root / path), digest, path)

    def test_bridge_is_exact_and_still_checks_the_whole_signature(self):
        from training.data_cache_compat import MODEL_PACKAGE, pre_cpt_tokens_match

        used = ('architecture.py', 'forward.py', 'full.py', 'train.py', 'dual_loop.py', 'ple.py')
        current = dict(stage='cpt', architecture=architecture_settings('loop'),
                       data='same-prepared-data', source_sha256={k: MODEL_PACKAGE[k][1] for k in used})
        previous = dict(current, source_sha256={
            k: MODEL_PACKAGE[k][0] for k in used if MODEL_PACKAGE[k][0] is not None})
        self.assertTrue(pre_cpt_tokens_match(previous, current))
        self.assertFalse(pre_cpt_tokens_match(dict(previous, data='different-data'), current))
        self.assertFalse(pre_cpt_tokens_match(previous, dict(current, source_sha256={
            **current['source_sha256'], 'forward.py': 'different-digest'})))

    def test_validation_sampling_bridge_is_exact_and_preserves_legacy_data(self):
        from training.data_cache_compat import VALIDATION_SAMPLING, pre_cpt_tokens_match

        current = dict(stage='cpt', seed=42,
                       data={'validation': {'used_windows': 2,
                                            'sampling': {'method': 'prefix', 'cap': 2}}},
                       source_sha256={name: pair[1] for name, pair in VALIDATION_SAMPLING.items()})
        previous = dict(current, data={'validation': {'used_windows': 2}},
                        source_sha256={name: pair[0] for name, pair in VALIDATION_SAMPLING.items()
                                        if pair[0] is not None})
        self.assertTrue(pre_cpt_tokens_match(previous, current))
        self.assertFalse(pre_cpt_tokens_match(
            dict(previous, data={'validation': {'used_windows': 3}}), current))
        self.assertFalse(pre_cpt_tokens_match(previous, dict(current, source_sha256={
            **current['source_sha256'], 'validation_sampling.py': 'unreviewed'})))
        self.assertFalse(pre_cpt_tokens_match(previous, dict(current, source_sha256={
            **current['source_sha256'], 'data_cache.py': 'unreviewed'})))
        self.assertFalse(pre_cpt_tokens_match(previous, dict(current, source_sha256={
            **current['source_sha256'], 'cpt.py': 'unreviewed'})))
        self.assertFalse(pre_cpt_tokens_match(previous, dict(current, source_sha256={
            **current['source_sha256'], 'cpt_tokens.py': 'unreviewed'})))

    def test_cpu_sync_optimization_bridge_is_exact(self):
        from training.data_cache_compat import CPU_SYNC_OPTIMIZATIONS, pre_cpt_tokens_match

        for distributed in (False, True):
            with self.subTest(distributed=distributed):
                names = ('train.py', 'distributed.py') if distributed else ('train.py',)
                current = dict(stage='sft', seed=42,
                               source_sha256={name: CPU_SYNC_OPTIMIZATIONS[name][1] for name in names})
                previous = dict(current, source_sha256={
                    name: CPU_SYNC_OPTIMIZATIONS[name][0] for name in names})
                self.assertTrue(pre_cpt_tokens_match(previous, current))
                changed = dict(current, source_sha256={
                    **current['source_sha256'], 'qwen.py': 'unexpected'})
                self.assertFalse(pre_cpt_tokens_match(previous, changed))

    def test_loop_width_bridge_never_normalizes_layout_or_ple(self):
        from training.data_cache_compat import LOOP_WIDTH, pre_cpt_tokens_match

        names = tuple(LOOP_WIDTH)
        current = dict(stage='cpt', architecture=architecture_settings('loop', depth=32, loop_layers=12),
                       ple=dict(version=2, groups=[1, 2, 5], layers=[0, 4, 16]),
                       data='same-prepared-data',
                       source_sha256={name: LOOP_WIDTH[name][1] for name in names})
        previous = dict(current, source_sha256={name: LOOP_WIDTH[name][0] for name in names})
        self.assertTrue(pre_cpt_tokens_match(previous, current))
        self.assertFalse(pre_cpt_tokens_match(
            dict(previous, architecture=architecture_settings('loop', depth=32)), current))
        self.assertFalse(pre_cpt_tokens_match(
            dict(previous, ple=dict(version=2, groups=[1, 3, 5], layers=[0, 8, 16])), current))
        self.assertFalse(pre_cpt_tokens_match(previous, dict(current, source_sha256={
            **current['source_sha256'], 'dual_loop.py': 'unreviewed'})))


    def test_scoped_base_bridge_covers_dense_config_prerequisites(self):
        from training.data_cache_compat import LOOP_WIDTH_BASE, pre_cpt_tokens_match

        names = tuple(LOOP_WIDTH_BASE)
        current = dict(stage='cpt', architecture=architecture_settings('loop', depth=32, loop_layers=12),
                       ple=dict(version=2, groups=[1, 2, 5], layers=[0, 4, 16]),
                       data='same-prepared-data',
                       source_sha256={name: LOOP_WIDTH_BASE[name][1] for name in names})
        previous = dict(current, source_sha256={name: LOOP_WIDTH_BASE[name][0] for name in names})
        self.assertTrue(pre_cpt_tokens_match(previous, current))
        self.assertFalse(pre_cpt_tokens_match(previous, dict(current, source_sha256={
            **current['source_sha256'], 'qwen.py': 'unreviewed'})))
        self.assertFalse(pre_cpt_tokens_match(
            dict(previous, architecture=architecture_settings('loop', depth=32)), current))

    def test_rebase_bridges_match_both_immediate_parents_exactly(self):
        from training.data_cache_compat import (REBASE_LOOP_PARENT, REBASE_UPSTREAM_PARENT,
                                                pre_cpt_tokens_match)

        for pairs in (REBASE_LOOP_PARENT, REBASE_UPSTREAM_PARENT):
            with self.subTest(parent=pairs['train.py'][0]):
                names = tuple(pairs)
                current = dict(stage='cpt', data='same-prepared-data', seed=42,
                               source_sha256={name: pairs[name][1] for name in names})
                previous = dict(current, source_sha256={name: pairs[name][0] for name in names})
                self.assertTrue(pre_cpt_tokens_match(previous, current))
                self.assertFalse(pre_cpt_tokens_match(dict(previous, seed=43), current))
                self.assertFalse(pre_cpt_tokens_match(dict(previous, data='different-data'), current))
                self.assertFalse(pre_cpt_tokens_match(previous, dict(current, source_sha256={
                    **current['source_sha256'], 'qwen.py': 'unreviewed'})))


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers')),
                     'install SFT dependencies and PyTorch to exercise the architecture')
class ArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from training import prepare_sft
        from .test_sft import tiny_model

        env = patch.dict(os.environ, {'HF_HUB_OFFLINE': '1'})
        env.start()
        cls.addClassCleanup(env.stop)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.snapshot = cls.root / 'tiny'
        tiny_model(cls.snapshot)
        cls.data = cls.root / 'sft-data'
        source = cls.root / 'dialogs.json'
        source.write_text(json.dumps([dict(instruction=q, output=a) for q, a in [
            ('你好', '你好！'), ('早安', '早安！'), ('明天見', '再見。'),
            ('今天？', '今天！'), ('晚安！', '晚安。'), ('我想問你', '你好。')]]), encoding='utf-8')
        with redirect_stdout(io.StringIO()):
            prepare_sft.main(['--input', str(source),
                              '--reviewed', '--output', str(cls.data)])
        cls.sft_argv = ['--model', str(cls.snapshot), '--train', str(cls.data / 'train.jsonl'),
                        '--validation', str(cls.data / 'validation.jsonl'), '--device', 'cpu',
                        '--batch-size', '2', '--gradient-accumulation', '1',
                        '--max-steps', '1']

    def base(self):
        import torch

        from training.qwen import load_model

        return load_model(str(self.snapshot), dtype=torch.float32).eval()

    def tokens(self):
        import torch

        return torch.tensor([[4, 7, 17, 27, 35, 67], [44, 45, 52, 73, 64, 70]])

    def test_dense_cacheless_backbone_matches_stock_logits(self):
        import torch

        from kai_model.forward import CachelessBackbone

        tokens = self.tokens()
        dense, explicit = self.base(), self.base()
        before = dict(explicit.named_parameters())
        explicit.model = CachelessBackbone(explicit.model)
        self.assertEqual(set(before), set(dict(explicit.named_parameters())))
        for name, p in explicit.named_parameters():
            self.assertIs(p, before[name])
        with torch.no_grad():
            torch.testing.assert_close(explicit(tokens, use_cache=False).logits,
                                       dense(tokens, use_cache=False).logits)
        with self.assertRaisesRegex(ValueError, 'use_cache=False'):
            explicit(tokens, use_cache=True)
