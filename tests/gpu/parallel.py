"""Two-device DDP, pipelined update and sharded chat inference parity."""
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

from kai_model.architecture_config import architecture_settings
from training import full, mp_pipeline, plan_benchmark, qwen, train
from training.planning.hardware import selected_visibility
from ..fixtures.qwen import ddp_trial_payload, tiny_model


@contextmanager
def no_accumulate_grad_stream_mismatch(torch):
    """Make the actual CUDA regression fail on this warning, even after WARN_ONCE."""
    previous = torch.is_warn_always_enabled()
    torch.set_warn_always(True)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings('error', category=UserWarning,
                                    message=r"The AccumulateGrad node's stream does not match.*")
            yield
    finally:
        torch.set_warn_always(previous)


class ParallelTests(unittest.TestCase):
    def test_two_gpu_full_kai_cuda_parity(self):
        """Keep physical chat sharding parity in the explicit Doctor parallel group."""
        import torch

        if torch.cuda.device_count() < 2:
            self.skipTest('requires two physical CUDA GPUs')
        from ..fixtures.chat_parallel import make_model, replay
        from training.chat_parallel import _split

        model = make_model(True, 'cuda:0', torch.float32)
        expected = replay(model, 'cuda:0')
        _split(model, 'cuda:1')
        self.assertEqual(model.model.layers[0].mlp.remote.gate_proj.weight.device.index, 1)
        self.assertEqual(model.lm_head.remote_weight.device.index, 1)
        for wanted, observed in zip(expected, replay(model, 'cuda:0')):
            torch.testing.assert_close(wanted, observed, atol=5e-5, rtol=5e-4)

    def test_two_cuda_devices_run_ddp_trial(self):
        import torch

        count = torch.cuda.device_count()
        if count < 2 or not torch.distributed.is_nccl_available():
            self.skipTest('requires two physical CUDA GPUs and NCCL')
        payload = ddp_trial_payload()
        layout = SimpleNamespace(mode='ddp', cards=(0, 1))
        devices = selected_visibility((0, 1), count, os.environ.get('CUDA_VISIBLE_DEVICES'))
        measured = plan_benchmark.worker_command(layout, devices, payload=payload)
        self.assertEqual(measured['status'], 'passed', measured)
        self.assertEqual(measured['tokens_per_step'], 2 * (16 - 1) * plan_benchmark.MICROBATCHES)
        self.assertGreater(measured['tokens_per_second'], 0)

    def test_two_cuda_devices_pipeline_matches_serial_updates(self):
        import torch
        from transformers import Qwen3_5TextConfig

        if torch.cuda.device_count() < 2:
            self.skipTest('requires two physical CUDA GPUs')
        cfg = Qwen3_5TextConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
                               num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
                               head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                               linear_num_key_heads=2, linear_num_value_heads=2,
                               layer_types=['linear_attention','full_attention'] * 2,
                               tie_word_embeddings=True,
                               rope_parameters=dict(rope_type='default', rope_theta=10000000,
                                                    mrope_section=[1, 1, 0], partial_rotary_factor=.25))
        device = torch.device('cuda')
        torch.cuda.set_device(0)
        args = SimpleNamespace(method='full', stage='cpt', device='cuda', split_model=True, mp_pipeline=True,
                               model='unused', revision=None, optimizer='adafactor', max_length=16, batch_size=1,
                               architecture_config=architecture_settings('dense'), attention_backend='sdpa',
                               gdn_kernels='off', gradient_accumulation=4)
        def build():
            torch.manual_seed(1)
            hw = dict(mixed_precision='off')
            with patch.object(qwen, 'load_model', side_effect=lambda *a, dtype, attention_backend:
                              plan_benchmark.random_model(cfg, dtype, attention_backend)):
                model = train.create_model(args, torch.float32, device, hw)
            return model, hw
        rows = [train.Example([1], [2,3,4,5,6,7]), train.Example([1,3], [3,4]),
                train.Example([1,2], [4,5,6]), train.Example([1], [5,6,7])]
        # Both full-graph modes use the same stream owner across overlapping
        # microbatch lifetimes, including tied projection and LastKV history.
        for chunk in (None, 2):
            with self.subTest(lastkv_chunk_size=chunk), no_accumulate_grad_stream_mismatch(torch):
                args.architecture_config = architecture_settings('dense', lastkv_chunk_size=chunk)
                a, _ = build()
                b, hw = build()
                mp_pipeline.configure(b, args, hw)
                self.assertEqual(hw['mp_pipeline'], 'lastkv-two-slot-v1' if chunk else mp_pipeline.VERSION)
                aopt, bopt = (full.optimizer(m, 3e-4) for m in (a, b))
                for _ in range(2):
                    x = train.update(a, aopt, torch.amp.GradScaler('cuda', enabled=False), rows, 1, 0, device)
                    y = train.update(b, bopt, torch.amp.GradScaler('cuda', enabled=False), rows, 1, 0, device)
                    torch.testing.assert_close(torch.tensor(x), torch.tensor(y), rtol=1e-4, atol=1e-5)
                    for p, q in zip(a.parameters(), b.parameters(), strict=True):
                        torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-6)
                        torch.testing.assert_close(p, q, rtol=1e-4, atol=1e-6)

    def test_two_cuda_gpu_pipeline_parity(self):
        import torch
        from training import precision

        if torch.cuda.device_count() < 2:
            self.skipTest('requires two physical CUDA GPUs')
        self.source = Path(self.enterContext(TemporaryDirectory())) / 'tiny'
        tiny_model(self.source, (('linear_attention',) * 3 + ('full_attention',)) * 6)
        device = torch.device('cuda')
        state = SimpleNamespace(architecture_config=architecture_settings('dualloop'), method='full',
                                split_model=True, stage='cpt', device='cuda', model=str(self.source), revision=None,
                                optimizer='adafactor', gdn_kernels='off', mixed_precision='off',
                                batch_size=1, max_length=16, gradient_accumulation=3, mp_pipeline=True)
        a, b = [], []
        for pipeline in (False, True):
            _, _, hw = train.configure_device('cuda')
            dtype = precision.runtime(torch, state, device, hw)
            model = train.create_model(state, dtype, device, hw)
            if pipeline:
                mp_pipeline.configure(model, state, hw)
                self.assertEqual(hw['mp_pipeline'], 'dualloop-two-slot-stage-v1')
            a.append(model)
            b.append(full.optimizer(model,.0003))
        rows = [train.Example([1], [2,3,4,5]), train.Example([1,2], [3,4]), train.Example([3], [4,5])]
        with no_accumulate_grad_stream_mismatch(torch):
            out = [train.update(m,o,torch.amp.GradScaler('cuda', enabled=False),rows,1,0,device)
                   for m,o in zip(a,b,strict=True)]
        torch.testing.assert_close(torch.tensor(out[0]),torch.tensor(out[1]),rtol=1e-4,atol=1e-5)
        for x,y in zip(a[0].parameters(), a[1].parameters(), strict=True):
            torch.testing.assert_close(x,y,rtol=1e-4,atol=1e-6)
