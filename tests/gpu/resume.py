"""End-to-end packed BF16 interrupted and continuous training on CUDA."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from ..resume_helpers import assert_checkpoint_equal, assert_trace_continues, prepare_fixture, run_worker, sft_argv


class CudaResumeTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            self.skipTest('BF16 resume requires native BF16')
        self.root = Path(self.enterContext(TemporaryDirectory()))
        prepare_fixture(self.root, cpt=False)

    def request(self, name, argv):
        path = self.root / f'{name}.request.json'
        path.write_text(json.dumps(dict(argv=[str(x) for x in argv])), encoding='utf-8')
        return path

    def test_gpu_bfd_amp_checkpoint_tolerance(self):
        outputs = self.root / 'gpu'
        outputs.mkdir()
        flags = ['--epochs', '2', '--packing', 'bfd', '--token-budget', '24',
                 '--mixed-precision', 'bf16']
        def run(name, steps=3, *extra):
            argv = sft_argv(self.root, outputs / name, *flags, '--max-steps', str(steps), device='cuda')
            argv += list(extra)
            return run_worker(self.request('gpu-' + name, argv), outputs / f'{name}.trace.json', timeout=300)
        a = run('a')
        run('b', 1)
        c = run('c', 3, '--resume', str(outputs / 'b/checkpoint.pt'))
        maxima = assert_trace_continues(a, c, 1, device='cuda')
        expected = torch.load(outputs / 'a/checkpoint.pt', weights_only=True, map_location='cpu')
        actual = torch.load(outputs / 'c/checkpoint.pt', weights_only=True, map_location='cpu')
        self.assertEqual(expected['signature'], actual['signature'])
        self.assertEqual(expected['step'], actual['step'])
        for field in ('attempt', 'consecutive_bad_batches', 'phase'):
            self.assertEqual(expected['extra'][field], actual['extra'][field], field)
        for key in ('full', 'optimizer', 'scaler'):
            for section, maximum in assert_checkpoint_equal(
                    {key: expected[key]}, {key: actual[key]}, device='cuda').items():
                maxima[f'checkpoint.{section}'] = maximum
        print('GPU resume maximum absolute deviations:', json.dumps(maxima, sort_keys=True))
