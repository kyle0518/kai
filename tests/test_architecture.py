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

from kai_model.architecture_config import ARCHITECTURES, PUBLIC_ARCHITECTURES, architecture_settings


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


class PackageCompatibilityTests(unittest.TestCase):
    def test_current_source_fingerprints(self):
        # Keep current source pins separate from historical resume fixtures.
        from training.prepare_sft import file_hash

        root = Path(__file__).resolve().parents[1]
        expected = {
            'training/train.py': '12b767f605f48cec9bec82f56fdb6259d4f1d140c6131004d395d5fcada4e9dc',
            'training/rl.py': 'e9494bb59ba4251aaf2395f34a324cfdd0ede7873ee31ae49570184bafeeba48',
            'training/lr_schedule.py': 'd4a53930da32859b408f1f345d8df27521df30892025087bb37c7a45bb93c33d',
            'training/distributed.py': '5b1af7755bde92930483d0f373ba1e71c8dd4bd7f234802d3bc9d842bca407fa',
            'kai_model/mtp.py': '8f0aca7be36f506f891098f85a90881707f3ba7c36a7a815bc4d03a3697a7ea6',
            'kai_model/ple.py': '83911c92c92f2f01aa6252cc08ffcdb6558a28cf941f2f0cf8d1254bf01e4e58',
            'kai_model/ple_config.py': '75e96d06d82601fa0344dc809c586e563b9301ab9d90eeaac60ca85c3e601068',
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
