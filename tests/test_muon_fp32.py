"""FP32 Muon arithmetic, routing, compatibility, and CUDA planner policy."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import data_cache_compat, optimizer_mix, plan_memory, plan_training, precision, qwen


class MuonPlanner(unittest.TestCase):
    def test_old_bf16_checkpoint_bridge_only_for_unchanged_update(self):
        # This migration predates mandatory validation, projection and stream sources.
        latest = {key: pair[1] for key, pair in data_cache_compat.MUON_FP32.items()}
        current = dict(stage='cpt', optimizer=optimizer_mix.ID, source_sha256=latest)
        previous = dict(current, source_sha256={key: pair[0] for key, pair in data_cache_compat.MUON_FP32.items()})
        self.assertTrue(data_cache_compat.pre_cpt_tokens_match(previous, current))
        for name in latest:
            changed = dict(current, source_sha256={**latest, name: 'unknown'})
            self.assertFalse(data_cache_compat.pre_cpt_tokens_match(previous, changed), name)
        self.assertFalse(data_cache_compat.pre_cpt_tokens_match(previous, dict(current, muon_compute_dtype='fp32')))

    def test_fp32_sharded_workspace_grows_without_changing_momentum_size(self):
        kwargs = dict(optimizer_methods=('muon', 'lion'))
        shape = ((32, 12), (8, 3))
        bf16 = plan_memory.fsdp_state(shape, 2, 'mix', **kwargs, muon_compute_dtype='bf16')
        fp32 = plan_memory.fsdp_state(shape, 2, 'mix', **kwargs, muon_compute_dtype='fp32')
        self.assertEqual(bf16[0], fp32[0])
        self.assertGreater(fp32[1], bf16[1])


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers')), 'requires training dependencies')
class MuonCompute(unittest.TestCase):
    def setUp(self):
        import torch

        if not hasattr(torch.optim, 'Muon'):
            self.skipTest('requires native torch.optim.Muon')

    def test_fp32_update_matches_direct_formula_preserves_momentum_and_autocast(self):
        import torch
        from training.muon_precision import FP32Muon, fp32_newton_schulz

        torch.manual_seed(53)
        coeffs = (3.4445, -4.775, 2.0315)

        def reference(direction):
            x = direction.T.contiguous() if direction.shape[0] > direction.shape[1] else direction
            x = x / max(x.norm().item(), 1e-7)
            a, b, c = coeffs
            for _ in range(5):
                gram = x @ x.T
                x = a * x + (b * gram + c * gram @ gram) @ x
            return x.T if direction.shape[0] > direction.shape[1] else x

        for shape in ((3, 5), (5, 3), (4, 4)):
            for nesterov in (True, False):
                weight = torch.nn.Parameter(torch.randn(shape))
                expected = weight.detach().clone()
                buf = torch.zeros_like(weight)
                opt = FP32Muon([weight], lr=.002, weight_decay=.1, nesterov=nesterov, adjust_lr_fn='match_rms_adamw')
                for _ in range(3):
                    grad = torch.randn_like(weight)
                    weight.grad = grad
                    buf.lerp_(grad, .05)
                    direction = grad.lerp(buf, .95) if nesterov else buf
                    original = direction.clone()
                    with torch.autocast('cpu', dtype=torch.bfloat16):
                        result = fp32_newton_schulz(direction, coeffs, 5, 1e-7)
                        opt.step()
                    self.assertIs(result.dtype, torch.float32)
                    torch.testing.assert_close(direction, original, rtol=0, atol=0)
                    torch.testing.assert_close(result, reference(direction), rtol=3e-5, atol=1e-5)
                    expected = expected * (1 - .002*.1) - (.002 * .2 * max(shape)**.5) * reference(direction)
                    torch.testing.assert_close(weight, expected, atol=1e-7, rtol=1e-5)
                    torch.testing.assert_close(opt.state[weight]['momentum_buffer'], buf, rtol=0, atol=0)
        zeros = torch.zeros((3, 2), dtype=torch.float32)
        torch.testing.assert_close(fp32_newton_schulz(zeros, coeffs, 5, 1e-7), zeros)

    def test_single_and_mixed_optimizer_keep_native_path_or_choose_fp32(self):
        import torch
        from torch import nn
        from training import full, fsdp_optimizers, muon_precision

        model = nn.Module()
        model.model = nn.Module()
        model.model.layers = nn.ModuleList([nn.Module()])
        model.model.layers[0].mlp = nn.Sequential(nn.Linear(4, 4))
        model.model.embed_tokens = nn.Embedding(4, 4)
        for name in ('muon', 'mix'):
            for mode, cls in [('bf16', torch.optim.Muon), ('fp32', muon_precision.FP32Muon)]:
                model._kai_muon_compute_dtype = mode
                optimizer = full.optimizer(model, 2e-5, name, stage='cpt')
                children = optimizer._children
                child = children['muon'] if name == 'mix' else children[0]
                self.assertIs(type(child), cls)
                for param in model.parameters():
                    param.grad = torch.randn_like(param)
                optimizer.step()
                self.assertTrue(all(torch.isfinite(param).all() for param in model.parameters()))
        sharded = muon_precision.muon_class(sharded=True, compute_dtype='fp32')
        self.assertIs(sharded.func, fsdp_optimizers.ShardedMuon)
        self.assertEqual(sharded.keywords['compute_dtype'], 'fp32')

    def test_runtime_uses_fp32_on_t4_even_with_fp16_model_compute_and_in_mixed_rank_set(self):
        import torch

        t4 = precision.Capabilities(False, True, False)
        modern = precision.Capabilities(True, True, True)
        cfg = optimizer_mix.load()
        no_muon = optimizer_mix.load()
        for name in optimizer_mix.MATRIX_ROLES:
            no_muon['groups'][name]['optimizer'] = 'lion'
        device = torch.device('cuda:0')
        for kind, config, caps, compute, chosen in (
            ('muon', None, t4, 'fp16', 'fp32'),
            ('muon', None, modern, 'off', 'bf16'),
            ('mix', cfg, t4, 'off', 'fp32'),
            ('mix', no_muon, t4, 'off', None),
        ):
            with (self.subTest(kind=kind, caps=caps, compute=compute),
                  patch.object(precision, 'capable', return_value=caps), redirect_stderr(io.StringIO())):
                options = SimpleNamespace(optimizer=kind, optimizer_mix=config, mixed_precision=compute)
                hardware = {}
                precision.runtime(torch, options, device, hardware)
                self.assertEqual(hardware.get('muon_compute_dtype'), chosen)
                self.assertEqual(hardware['mixed_precision'], compute)

        group = SimpleNamespace(rank=0, numbers=lambda _, d: [modern.bits(), t4.bits()])
        options = SimpleNamespace(optimizer='muon', mixed_precision='auto', fsdp2=True)
        with patch.object(precision, 'capable', return_value=modern), redirect_stderr(io.StringIO()):
            hw = {}
            precision.runtime(torch, options, device, hw, group=group)
            self.assertEqual((hw['muon_compute_dtype'], hw['mixed_precision']), ('fp32', 'off'))

    def test_sharded_fp32_muon_matches_unsharded(self):
        import torch
        from torch import nn
        from torch import distributed as dist
        from torch.testing._internal.distributed.fake_pg import FakeStore
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Shard
        from training.muon_precision import muon_class

        dist.init_process_group('fake', rank=0, world_size=1, store=FakeStore())
        self.addCleanup(dist.destroy_process_group)
        mesh = init_device_mesh('cpu', (1,))
        data = torch.arange(1., 21.).reshape(4, 5) / 20
        local = nn.Parameter(data.clone())
        # Avoid FakeStore's uninitialized scatter output. A one-rank shard is
        # the whole matrix, and from_local exercises the real DTensor values.
        local_shard = lambda tensor: DTensor.from_local(tensor, mesh, [Shard(0)], run_check=False)
        shard = nn.Parameter(local_shard(data.clone()))
        native = muon_class(sharded=False, compute_dtype='fp32')([local], lr=2e-5, weight_decay=.1)
        distributed = muon_class(sharded=True, compute_dtype='fp32')([shard], lr=2e-5, weight_decay=.1)
        for j in range(3):
            grad = torch.sin(data + j)
            local.grad = grad.clone()
            shard.grad = local_shard(grad.clone())
            native.step()
            distributed.step()
            torch.testing.assert_close(local, shard.to_local(), rtol=0, atol=0)
            torch.testing.assert_close(native.state[local]['momentum_buffer'],
                                       distributed.state[shard]['momentum_buffer'].to_local(), rtol=0, atol=0)

    def test_training_records_fp32_fallback_and_can_resume(self):
        import os
        from tempfile import TemporaryDirectory
        from training import cli
        from .test_sft import tiny_model
        import torch

        real = precision.runtime
        def injected(torch_module, args, device, metadata, **kwargs):
            dtype = real(torch_module, args, device, metadata, **kwargs)
            if args.optimizer == 'mix':
                metadata['muon_compute_dtype'] = 'fp32'
            return dtype

        with TemporaryDirectory() as directory, patch.dict(os.environ, HF_HUB_OFFLINE='1'):
            root = Path(directory)
            tiny_model(root/'tiny')
            base = ['train', 'cpt', '--model', str(root/'tiny'), '--data', str(root/'books'),
                    '--device', 'cpu', '--gradient-accumulation', '1', '--max-length', '32',
                    '--no-wandb', '--no-hf-upload', '--no-data-cache']
            with (patch.object(precision, 'runtime', side_effect=injected),
                  redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
                cli.main(['prepare', 'cpt', '--smoke', '--output', str(root/'books')])
                cli.main([*base, '--optimizer', 'mix', '--max-steps', '1', '--output', str(root/'one')])
                cli.main([*base, '--resume', str(root/'one'/'checkpoint.pt'),
                          '--max-steps', '2', '--output', str(root/'resumed')])
            state = torch.load(root/'resumed'/'checkpoint.pt', map_location='cpu', weights_only=True)
            self.assertEqual(state['step'], 2)
            self.assertEqual(state['signature']['muon_compute_dtype'], 'fp32')
            self.assertIn('muon_precision.py', state['signature']['source_sha256'])

    def test_planner_keeps_requested_optimizer_and_budgets_fp32_on_t4(self):
        import torch
        from training import cli
        from .test_plan_training import card

        argv = ['plan', 'cpt', '--model', qwen.MODEL_ID, '--max-length', '128', '--no-benchmark', '--json']
        for kind in ('muon', 'mix'):
            rows = []
            for bf16 in (True, False):
                gpu = card(0, 120, bf16=bf16)
                with (patch.object(plan_training, 'detect', return_value=([gpu], 1, False, [])),
                      redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
                    report = cli.main([*argv, '--optimizer', kind])
                self.assertEqual(report['optimizer'], kind)
                self.assertEqual(report['recommendation'], 'single')
                self.assertEqual(report['muon_compute_dtype'], 'bf16' if bf16 else 'fp32')
                self.assertIn(f'--optimizer {kind}', report['recommended_usage'])
                rows.append(report['single_floor_bytes'])
            self.assertGreaterEqual(rows[1], rows[0])
            if kind == 'mix':
                # In pure Muon the large AdamW embedding can dominate the floor.
                self.assertGreater(rows[1], rows[0])
