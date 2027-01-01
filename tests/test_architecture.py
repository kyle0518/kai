"""Offline contracts and tiny Qwen3.5 round trips for structure experiments."""

from .fixtures.profile_bridge import live_expected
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
        from training.data_cache_compat import ENGINE_SPLIT, NWAY_MP, NWAY_HELPERS, RL_ROLLOUT
        from training.prepare_sft import file_hash

        root = Path(__file__).resolve().parents[1]
        expected = {
            'training/train.py': ENGINE_SPLIT['train.py'],
            'training/data_cache.py': '1f027baeab25aa5fbf57a5a3eac08fdb74dd0bb00105c8876bd0505cde1ebd84',
            'training/validation_sampling.py': '4ad7133a684ae561ab86a6defc3538f8c5a9fdb2acb2c717b6fff6b8afa9ab1d',
            **{'training/' + key: value for key, value in RL_ROLLOUT.items()},
            'training/lr_schedule.py': 'd4a53930da32859b408f1f345d8df27521df30892025087bb37c7a45bb93c33d',
            'training/distributed.py': '91266c10453767910d603c88729621f79666af8757376c5ddcf1543d5ea3f4f1',
            'kai_model/mtp.py': '6f26156e6d5fb7657953081b17bd34e91e4c8cac88b3cd5b25b10b6724d515ef',
            'kai_model/ple.py': 'fd7003febabcd433880d14ee688c58852094bad654e1753900018194aed0e3e7',
            'kai_model/ple_config.py': '1daaa120d4f6432093b0f3a8b59bf319e57e2bcb35d0c0eb1424b12d9150bd2a',
            'training/mp_pipeline.py': 'e858d1825bba7ce44a8af087185f34fec5dc4ca4a0146a2e80af2228f7e32baa',
            'training/mp_dual.py': '188ad6086dc8a9659ad4613d1e08330086398ffd9dec5bdefaefcb182183808c',
            'kai_model/projection.py': '363bd5f5878e047c4c23432f022cde0b1187f7a46012b3361712c1e6b9a05597',
            'kai_model/loss_config.py': '82503c73a3134c964c4f6edfa4ef1b2c932baa6719714cc76ac70ba449e2c88c',
            'training/full.py': '212345fd29f75ac3400b5c046fd25a566933c5e369ec975d3671ad8c3a7997bd',
            'kai_model/architecture.py': '1d5914963a2f3709dc577e2c628c39dc142d8a2d2c330368dc64419f5335ac14',
            'kai_model/architecture_config.py': 'f2cda49aaf8513528bb61356bc67276daf4a20b30afd708dd66bbcfac3b0a2a8',
            'kai_model/s0.py': '715410e55fa73b9eee45d1189c739fad74a590d7a23b65dae322635692425798',
            'kai_model/block_attnres.py': '8b94c4e33c8de2ef2cc293959c1fbf1217c46328513b9194b41331eb1855f918',
            'kai_model/loop_lora.py': 'bb021c97946cd97d392858cc64fc729a8a9e3bc8a43324026b133511aefde224',
            'kai_model/forward.py': '4c2bd6a82af5b0ccef8eea8b133d0915c12fee85b3050afd2c77266e3c40b58a',
            'kai_model/dual_loop.py': '70d76f0e586f5480c9b75589a3a010324b0c99cdecd646434e4ca5e2f380d151',
            'training/qwen.py': '219722b7dd238310b916839e20b039f77df933d9115be3467035dad9d13b6036',
            'kai_model/gated_residual.py': 'd6b497134dfe8a59b9cc16c23fd1b30174027b928506108c5168773cc95a5af3',
        }
        from training.data_cache_compat import (FSDP_POLICIES, LASTKV_OFF, CPT_EXECUTION, CHECKPOINT_CONSISTENCY,
                                                MP_STREAM_OWNERSHIP, LIGER_WORKSPACE, SHARED_CE,
                                                INDEPENDENT_OFFLOAD, PACKING_RUNTIME, LASTKV_COMPILE_SEAM,
                                                LIGER_OPS_COVERAGE, PLAN_PREFETCH_DEFAULTS, HYBRID_CE, PACKED_PROJECTION_BATCH, CHECKPOINT_STORAGE,
                                                MODEL_RUNTIME_FIXES, MIX_ADAPTATION_RATES, CPT_CONTINUATION_SOURCES, LR_TELEMETRY, CPT_WANDB_CONTINUOUS, CHECKPOINT_TIMER, CONTEXT_DEFAULT)
        for name, (old, current) in (*NWAY_MP.items(), *FSDP_POLICIES.items()):
            if 'training/' + name in expected:
                self.assertEqual(old, expected['training/' + name])
            expected['training/' + name] = current
        expected.update({'training/' + key: value for key, value in NWAY_HELPERS.items()})
        for name, (old, current) in (*LASTKV_OFF.items(), *CPT_EXECUTION.items(), *CHECKPOINT_CONSISTENCY.items(),
                                     *MP_STREAM_OWNERSHIP.items(), *LIGER_WORKSPACE.items(),
                                     *PLAN_PREFETCH_DEFAULTS.items(), *INDEPENDENT_OFFLOAD.items(), *SHARED_CE.items(),
                                     *LASTKV_COMPILE_SEAM.items(), *LIGER_OPS_COVERAGE.items(),
                                     *PACKING_RUNTIME.items(), *HYBRID_CE.items(), *PACKED_PROJECTION_BATCH.items(),
                                     *CHECKPOINT_STORAGE.items(), *MODEL_RUNTIME_FIXES.items(),
                                     *MIX_ADAPTATION_RATES.items(), *CPT_CONTINUATION_SOURCES.items(), *LR_TELEMETRY.items(), *CPT_WANDB_CONTINUOUS.items(), *CHECKPOINT_TIMER.items(), *CONTEXT_DEFAULT.items()):
            model_sources = set(SHARED_CE) | set(LASTKV_COMPILE_SEAM)
            path = ('kai_model/' if 'kai_model/' + name in expected or name in model_sources else 'training/') + name
            if path in expected:
                self.assertEqual(old, expected[path])
            expected[path] = current
        for path, digest in expected.items():
            self.assertEqual(file_hash(root / path), live_expected(path, digest), path)

    def test_s0_migration_preserves_original_zero_state_only(self):
        from training.data_cache_compat import S0_OFF, pre_cpt_tokens_match

        for enabled in (False, True):
            arch = architecture_settings('loop', loop_lora=True, block_attnres=True, s0=enabled)
            current = dict(stage='cpt', architecture=arch, source_sha256={k: v[1] for k, v in S0_OFF.items()})
            previous = dict(current, source_sha256={k: v[0] for k, v in S0_OFF.items()})
            self.assertEqual(pre_cpt_tokens_match(previous, current), not enabled)
            for name in S0_OFF:
                changed = dict(current, source_sha256={**current['source_sha256'], name: 'unreviewed'})
                self.assertFalse(pre_cpt_tokens_match(previous, changed))

    def test_resume_preserves_shared_norms_and_checks_source(self):
        from training.data_cache_compat import BLOCK_ATTNRES_OFF, LOOP_SHARED_NORMS, pre_cpt_tokens_match

        for version in (None, 1, 2, 3):
            arch = architecture_settings('loop', loop_lora=version is not None, loop_lora_version=version)
            sources = {'train.py': BLOCK_ATTNRES_OFF['train.py'][1]}
            pairs = {k: v for k, v in LOOP_SHARED_NORMS.items() if version or k != 'loop_lora.py'}
            current = dict(stage='cpt', architecture=arch, source_sha256={**sources, **{k: v[1] for k, v in pairs.items()}})
            previous = dict(current, source_sha256={**sources, **{k: v[0] for k, v in pairs.items()}})
            self.assertEqual(pre_cpt_tokens_match(previous, current), version != 3)
            for name in current['source_sha256']:
                changed = dict(current, source_sha256={**current['source_sha256'], name: 'unreviewed'})
                self.assertFalse(pre_cpt_tokens_match(previous, changed))

    def test_block_attnres_migration_is_opt_in(self):
        from training.data_cache_compat import BLOCK_ATTNRES_OFF as hashes, pre_cpt_tokens_match

        for enabled in (False, True):
            arch = architecture_settings('loop', loop_lora=True, loop_lora_version=2, block_attnres=enabled)
            current = dict(stage='cpt', architecture=arch, source_sha256={k: v[1] for k, v in hashes.items()})
            previous = dict(current, source_sha256={k: v[0] for k, v in hashes.items()})
            self.assertEqual(pre_cpt_tokens_match(previous, current), not enabled)
            current['source_sha256']['forward.py'] = 'unreviewed'
            self.assertFalse(pre_cpt_tokens_match(previous, current))

    def test_old_lora_migration_preserves_adapter_sites(self):
        from training.data_cache_compat import LOOP_LORA_V1, pre_cpt_tokens_match

        old = architecture_settings('loop', loop_lora=True, loop_lora_version=1)
        new = architecture_settings('loop', loop_lora=True)
        current = dict(stage='cpt', architecture=old, source_sha256={k: v[1] for k, v in LOOP_LORA_V1.items()})
        previous = dict(current, source_sha256={k: v[0] for k, v in LOOP_LORA_V1.items()})
        self.assertTrue(pre_cpt_tokens_match(previous, current))
        self.assertFalse(pre_cpt_tokens_match(previous, dict(current, architecture=new)))
        self.assertFalse(pre_cpt_tokens_match(dict(previous, architecture=new), dict(current, architecture=new)))
        for name in LOOP_LORA_V1:
            hashes = {**current['source_sha256'], name: 'unreviewed'}
            self.assertFalse(pre_cpt_tokens_match(previous, dict(current, source_sha256=hashes)))

    def test_loop_lora_resume_never_reinterprets_old_weights(self):
        from training.data_cache_compat import LOOP_LORA_OFF, pre_cpt_tokens_match

        for arch in ('dense', 'loop'):
            current = dict(stage='cpt', architecture=architecture_settings(arch, esc=True),
                           source_sha256={k: pair[1] for k, pair in LOOP_LORA_OFF.items()})
            previous = dict(current, source_sha256={k: pair[0] for k, pair in LOOP_LORA_OFF.items()})
            self.assertTrue(pre_cpt_tokens_match(previous, current))
            enabled = architecture_settings('loop', esc=True, loop_lora=True)
            self.assertFalse(pre_cpt_tokens_match(dict(previous, architecture=enabled),
                                                  dict(current, architecture=enabled)))
            for name in LOOP_LORA_OFF:
                hashes = {**current['source_sha256'], name: 'unreviewed'}
                self.assertFalse(pre_cpt_tokens_match(previous, dict(current, source_sha256=hashes)))

    def test_cli_cleanup_keeps_resume_for_both_esc_settings(self):
        from training.data_cache_compat import CLI_CLEANUP, pre_cpt_tokens_match

        for esc in (True, False):
            current = dict(stage='sft', architecture=architecture_settings(esc=esc),
                           source_sha256={k: pair[1] for k, pair in CLI_CLEANUP.items()})
            previous = dict(current, source_sha256={k: pair[0] for k, pair in CLI_CLEANUP.items()})
            self.assertTrue(pre_cpt_tokens_match(previous, current))
            self.assertFalse(pre_cpt_tokens_match(dict(previous, architecture=architecture_settings(esc=not esc)),
                                                  current))
            for name in CLI_CLEANUP:
                hashes = {**current['source_sha256'], name: 'unreviewed'}
                self.assertFalse(pre_cpt_tokens_match(previous, dict(current, source_sha256=hashes)))

    def test_pre_esc_resume_requires_unchanged_model_and_sources(self):
        from training.data_cache_compat import ESC_OFF, pre_cpt_tokens_match

        for arch in ('dense', 'loop'):
            keys = set(ESC_OFF)
            if arch == 'dense':
                keys.remove('dual_loop.py')
            current = dict(stage='sft', architecture=architecture_settings(arch), data='same',
                           source_sha256={k: ESC_OFF[k][1] for k in keys})
            previous = dict(current, source_sha256={k: ESC_OFF[k][0] for k in keys})
            self.assertTrue(pre_cpt_tokens_match(previous, current))
            self.assertFalse(pre_cpt_tokens_match(dict(previous, data='different'), current))
            enabled = architecture_settings(arch, esc=True)
            self.assertFalse(pre_cpt_tokens_match(dict(previous, architecture=enabled),
                                                  dict(current, architecture=enabled)))
            for name in keys:
                hashes = {**current['source_sha256'], name: 'unreviewed'}
                self.assertFalse(pre_cpt_tokens_match(previous, dict(current, source_sha256=hashes)))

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
