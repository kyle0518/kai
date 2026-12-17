"""Reload real Kai research adapters and evaluate against a dense tiny Qwen3.5."""
from argparse import Namespace
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import prepare_sft, sft
from . import sft as evaluate


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers', 'peft')),
                     'install training/requirements-sft.txt and PyTorch')
class ArchitectureEvaluationTests(unittest.TestCase):
    def test_train_reload_and_pair_both_architectures(self):
        import torch
        from training.architecture import LoopBackbone, SparseFFN
        from training.test_sft import tiny_model

        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with (TemporaryDirectory() as temp, patch.dict(os.environ, HF_HUB_OFFLINE='1'),
              redirect_stdout(io.StringIO())):
            root = Path(temp)
            snapshot = root / 'tiny'
            data = root / 'data'
            tiny_model(snapshot)
            prepare_sft.main(['--output', str(data)])
            for kind, config in [('loop', ('--loop-repeats', '2')), ('moe', ('--moe-experts', '2'))]:
                with self.subTest(architecture=kind):
                    trained, results = root / kind, root / ('eval-' + kind)
                    sft.main(['--model', str(snapshot), '--device', 'cpu', '--method', 'rslora', '--rank', '4',
                              '--train', str(data / 'train.jsonl'),
                              '--validation', str(data / 'validation.jsonl'),
                              '--architecture', kind, '--architecture-layers', '0', *config,
                              '--max-length', '512', '--max-steps', '1', '--gradient-accumulation', '1',
                              '--output', str(trained)])
                    args = Namespace(device='cpu', model=str(snapshot), revision=None, adapter=trained / 'adapter',
                                     output=results, resume=False, max_new_tokens=2, profile=None)
                    engine = evaluate.HFEngine(args)
                    self.assertEqual(engine.info['architecture']['architecture'], kind)
                    self.assertEqual(engine.use_cache, kind != 'loop')
                    self.assertFalse(any(isinstance(m, (LoopBackbone, SparseFFN)) for m in engine.model.modules()))

                    summary = evaluate.run(engine, args)
                    self.assertEqual(engine.variant, 'adapter')
                    expected = LoopBackbone if kind == 'loop' else SparseFFN
                    self.assertTrue(any(isinstance(m, expected) for m in engine.model.modules()))
                    self.assertEqual(summary['metrics']['base']['exact'][1], 8)
                    self.assertEqual(summary['metrics']['adapter']['exact'][1], 8)
                    self.assertEqual(summary['architecture']['architecture'], kind)
                    self.assertEqual(summary['generation_use_cache'], kind != 'loop')
                    cfg = json.loads((results / 'config.json').read_text(encoding='utf-8'))
                    self.assertEqual(cfg['variants'], ['base', 'adapter'])
                    self.assertEqual(len((results / 'review.jsonl').read_text(encoding='utf-8').splitlines()), 16)

    def test_failure_before_loading_weights_if_adapter_architecture_damaged(self):
        with TemporaryDirectory() as temp:
            adapter = Path(temp)
            (adapter / 'kai_architecture.json').write_text('{"version":2}', encoding='utf-8')
            args = Namespace(device='cpu', model='unused', revision=None, adapter=adapter)
            with (patch.object(evaluate.qwen, 'load_model', side_effect=AssertionError),
                  self.assertRaisesRegex(ValueError, 'architecture')):
                evaluate.HFEngine(args)


if __name__ == '__main__':
    unittest.main()
