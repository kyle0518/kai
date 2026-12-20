"""Read-only layout selection, pinned model metadata and public launcher."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import cli, plan_training as plan, qwen

ENTRY = Path(__file__).resolve().parents[1] / 'lai'
GIB = plan.GIB


def card(index, free, bf16=True, name='fixture'):
    return plan.GPU(index, name, int(free * GIB), 24 * GIB, bf16)


class PlanTests(unittest.TestCase):
    budget = dict(single=16*GIB, split=(9*GIB, 8*GIB), vocab=248320, shapes=((24576, 12288),))

    def select(self, cards, *, goal='fit', optimizer='adafactor', budget=None, nccl=True):
        return plan.recommend(cards, budget or self.budget, goal=goal, optimizer=optimizer,
                              batch_size=1, max_length=128, nccl=nccl)

    def test_single_by_default_and_ddp_for_throughput(self):
        cards = [card(0, 20), card(1, 23)]
        self.assertEqual(self.select(cards).mode, 'single')
        self.assertEqual(self.select(cards, goal='throughput').mode, 'ddp')
        self.assertEqual(self.select(cards, goal='throughput', nccl=False).mode, 'single')
        self.assertEqual(self.select([cards[0], card(1, 23, False)], goal='throughput').mode, 'single')

    def test_t4_dual_goes_to_split_not_ddp(self):
        t4 = [card(0, 13.9, False, 'Tesla T4'), card(1, 14.2, False, 'Tesla T4')]
        for goal in ('fit', 'throughput'):
            choice = self.select(t4, goal=goal)
            self.assertEqual(choice.mode, 'split')
            self.assertTrue(choice.roomy)
        self.assertIsNone(self.select(t4, optimizer='muon'))

    def test_adamw_selection_can_recommend_fsdp_without_swapping_optimizer(self):
        b = dict(self.budget, single=24*GIB, split=(16*GIB, 15*GIB))
        pair = [card(0, 13), card(1, 13)]
        self.assertIsNone(self.select(pair, budget=b))
        self.assertEqual(self.select(pair, optimizer='adamw', budget=b).mode, 'fsdp2')
        self.assertIsNone(self.select(pair, optimizer='adamw', budget=b, nccl=False))

    def test_tight_and_infeasible_are_distinct(self):
        self.assertIsNone(self.select([card(0, 15.9)]))
        result = self.select([card(0, 16.1)])
        self.assertEqual(result.mode, 'single')
        self.assertFalse(result.roomy)

    def test_recommended_usage_preserves_cuda_mapping_and_does_not_override_training(self):
        root = Path(self.enterContext(TemporaryDirectory(prefix='lai planner ')))
        used = root / 'already exists'
        used.mkdir()
        args = SimpleNamespace(stage='cpt', architecture='loopres', model=qwen.BASE_ID, optimizer='adafactor',
                               max_length=128, batch_size=1, data=str(root / 'my 資料'), output=str(used))
        choice = plan.Layout('split', (card(1, 15), card(0, 14)), (9*GIB, 8*GIB), 2*GIB)
        tokens = shlex.split(plan.command(args, qwen.BASE_REVISION, choice, 2, '3,5'))
        self.assertEqual(tokens[0], 'CUDA_VISIBLE_DEVICES=5,3')
        self.assertIn('--split-model', tokens)
        self.assertNotIn('--nproc', tokens)
        self.assertEqual(tokens[tokens.index('--data')+1], args.data)
        self.assertEqual(tokens[tokens.index('--output')+1], str(used)+'-1')
        for flag in ('--max-steps', '--gradient-accumulation', '--validation-windows',
                     '--no-hf-upload', '--no-wandb'):
            self.assertNotIn(flag, tokens)
        self.assertEqual(list(root.iterdir()), [used])
        self.assertEqual(plan.selected_visibility((0, 1), 2, '3,5'), '3,5')

    def test_public_plan_without_gpu_reports_action_and_does_not_read_model(self):
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        out = io.StringIO()
        with (patch.dict(sys.modules, {'torch': fake_torch}), redirect_stdout(out),
              patch.object(plan, 'model_budget', side_effect=AssertionError('model was read'))):
            cli.main(['plan', '--json'])
        doc = json.loads(out.getvalue())
        self.assertIsNone(doc['recommendation'])
        self.assertIn('doctor', doc['reason'])
        self.assertNotIn('recommended_usage', doc)

    def test_public_plan_without_gpu_explains_why_there_is_no_command(self):
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        out = io.StringIO()
        with (patch.dict(sys.modules, {'torch': fake_torch}), redirect_stdout(out),
              patch.object(plan, 'model_budget', side_effect=AssertionError('model was read'))):
            cli.main(['plan'])
        self.assertIn('No training command available for this setup.', out.getvalue())
        self.assertIn('Could not read free memory on any CUDA GPU.', out.getvalue())
        self.assertIn('./lai doctor', out.getvalue())
        self.assertNotIn('Recommended usage:', out.getvalue())

    def test_display_labels_the_command_recommended_usage(self):
        out = io.StringIO()
        with redirect_stdout(out):
            plan.print_report(dict(gpus=[], recommendation='single', selected_gpus=[0],
                                   floor_bytes=[GIB], reason='Enough free memory', notes=[],
                                   recommended_usage='./lai train cpt --output runs/cpt-01'))
        self.assertIn('Recommended usage:\n./lai train cpt --output runs/cpt-01', out.getvalue())
        self.assertNotIn('smoke', out.getvalue().lower())


@unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers')), 'requires training dependencies')
class RealModelPlan(unittest.TestCase):
    def test_exact_default_pinned_model_is_constructed_on_meta_offline(self):
        import torch
        from transformers import AutoConfig, Qwen3_5ForCausalLM

        args = SimpleNamespace(model=qwen.BASE_ID, revision=qwen.BASE_REVISION,
                               max_length=128, architecture='loopres', optimizer='adafactor')
        with (patch.object(AutoConfig, 'from_pretrained', side_effect=AssertionError('network/cache read')),
              patch.object(Qwen3_5ForCausalLM, 'from_pretrained', side_effect=AssertionError('weight load'))):
            revision, budget = plan.model_budget(args, torch)
        self.assertEqual(revision, qwen.BASE_REVISION)
        self.assertEqual(budget['parameters'], 1882201920)
        self.assertTrue(14*GIB < budget['single'] < 17*GIB)
        gpu = [plan.GPU(i, 'Tesla T4', int(14.5*GIB), 16*GIB, False) for i in range(2)]
        selected = plan.recommend(gpu, budget, goal='fit', optimizer='adafactor', max_length=128,
                                  batch_size=1, nccl=True)
        self.assertEqual(selected.mode, 'split')

    def test_real_launcher_with_no_visible_cuda(self):
        result = subprocess.run([sys.executable, str(ENTRY), 'plan', '--json'],
                                env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'HF_HUB_OFFLINE': '1'},
                                text=True, capture_output=True, check=True, timeout=35)
        self.assertIsNone(json.loads(result.stdout)['recommendation'])
