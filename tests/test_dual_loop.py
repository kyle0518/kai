"""Tests use a real 24-layer tiny Qwen3.5 snapshot, without downloads."""
from contextlib import nullcontext, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lai_model.architecture_config import architecture_settings
from training import full, qwen, train


class DualLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from training import prepare_sft, prepare_stage
        from .test_sft import tiny_model

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.enterClassContext(patch.dict(os.environ, {'HF_HUB_OFFLINE': '1'}))
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.source = cls.root / 'tiny'
        tiny_model(cls.source, (('linear_attention',) * 3 + ('full_attention',)) * 6)
        with redirect_stdout(io.StringIO()):
            prepare_stage.prepare('cpt', cls.root / 'cpt')
            prepare_sft.main(['--output', str(cls.root / 'sft')])

    def load(self, mode='dualloop', *, backend='eager'):
        import torch
        from lai_model.architecture import apply_architecture

        model = qwen.load_model(str(self.source), dtype=torch.float32, attention_backend=backend)
        return apply_architecture(model, mode)

    def test_schedule_weights_zero_initialization_and_gradient(self):
        import torch
        from lai_model.architecture import apply_architecture
        from training.plan_memory import Shape

        ids = torch.arange(1, 9).view(1, -1)
        m = self.load('dense').eval()
        physical = m.model.layers
        count = sum(p.numel() for p in m.parameters())
        with torch.no_grad():
            reference = m(ids, use_cache=False).logits
        apply_architecture(m, 'dualloop')
        shape = Shape.from_model(m, m.config)
        expected = (*range(12), *range(8, 12), *range(12, 16), *range(12, 16), *range(16, 24))
        self.assertIs(m.model.layers, physical)
        self.assertEqual(m.model.schedule, expected)
        self.assertEqual(tuple(x[0] for x in shape.checkpoint_groups), expected)
        self.assertEqual(sum(p.numel() for p in m.parameters()) - count, m.config.hidden_size * 4)
        self.assertEqual(architecture_settings('dualloop')['layers'], list(range(8, 16)))
        with self.assertRaisesRegex(ValueError, 'independent cores'):
            architecture_settings('dualloop', repeats=3)
        for optimizer in ('adafactor', 'adamw', 'muon'):
            cut, _ = full.plan(m, 2, m._lai_architecture, optimizer)
            self.assertNotIn(cut, (9, 10, 11, 13, 14, 15))
        visits = []
        from contextlib import ExitStack
        with ExitStack() as lifetime, torch.no_grad():
            for i, layer in enumerate(physical):
                lifetime.enter_context(layer.register_forward_pre_hook(lambda *_args, i=i: visits.append(i)))
            m.eval()
            torch.testing.assert_close(m(ids, use_cache=False).logits, reference, atol=0, rtol=0)
        self.assertEqual(tuple(visits), expected)
        m.train()
        m(ids, use_cache=False).logits.square().mean().backward()
        for gate in m.model.loop_gates:
            self.assertTrue(gate.bias.grad.abs().sum() > 0)
            self.assertTrue(torch.isfinite(gate.gain.grad).all())

    def test_nonzero_gate_cached_decode_matches_full_and_l15_uses_two_slots(self):
        import torch
        from lai_model.loop_cache import DualLoopCache

        ids = torch.tensor([[3, 5, 13, 34, 25, 18, 42, 31], [0, 0, 9, 11, 24, 39, 31, 19]])
        mask = (ids != 0).long()
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        for backend in ('eager', 'sdpa'):
            m = self.load(backend=backend).eval()
            with torch.no_grad():
                m.model.loop_gates[0].bias.fill_(.45)
                m.model.loop_gates[1].gain.fill_(.33)
                reference = m(ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
                prefill = m(ids[:, :5], attention_mask=mask[:, :5], position_ids=pos[:, :5], use_cache=True)
                cache = prefill.cache
                self.assertIsInstance(cache, DualLoopCache)
                self.assertEqual(len(cache.layers), 32)
                self.assertEqual(cache.get_seq_length(), 5)
                for i in range(5, ids.shape[1]):
                    out = m(ids[:, i:i+1], attention_mask=mask[:, :i+1], position_ids=pos[:, i:i+1],
                            cache=cache, use_cache=True)
                    torch.testing.assert_close(out.logits[:, -1], reference[:, i], rtol=1e-4, atol=2e-5)
                self.assertIsNot(cache.layers[15], cache.layers[31])
                self.assertIsNot(cache.layers[8], cache.layers[24])
                self.assertEqual(cache.get_seq_length(15), 8)
                self.assertEqual(cache.get_seq_length(31), 8)
                with self.assertRaisesRegex(ValueError, 'request-local'):
                    self.load().eval()(ids[:, -1:], cache=cache, use_cache=True)
                from transformers import GenerationConfig
                conf = GenerationConfig(do_sample=False, use_cache=True, max_new_tokens=3,
                                        eos_token_id=None, pad_token_id=0)
                got = m.generate(ids, attention_mask=mask, generation_config=conf)
                self.assertEqual(got.shape[1], ids.shape[1] + 3)

    def test_pipeline_detached_boundary_keeps_gradients_and_update_equivalent(self):
        import torch
        from training.mp_dual import backward_stages, collate

        class LocalTransport:
            def compute_on(self, _):
                return nullcontext()
            def send(self, _source, _dest, values):
                if len(values) == 5 and values[3] is not None:
                    assert values[3].ndim == 2, 'do not send an expanded attention mask between GPUs'
                return tuple(t.detach().clone() if t is not None else None for t in values)
            def receive(self, _dest, message):
                return message
            def inputs(self, rows, pad):
                return collate(rows, pad, torch.device('cpu'))

        device = torch.device('cpu')
        for cut in (8, 12, 16):
            options = SimpleNamespace(model=str(self.source), revision=None, device='cpu',
                                      method='full', architecture_config=architecture_settings('dualloop'))
            a, b = (full.create(options, torch.float32, device, {}) for _ in range(2))
            aopt, bopt = (full.optimizer(m, .0003) for m in (a, b))
            b._lai_mp_pipeline = SimpleNamespace(backward=lambda m, groups, pad, count, scaler:
                backward_stages(torch, LocalTransport(), cut, m, groups, pad, count, scaler))
            rows = [train.Example([1], [2,3,4,5]), train.Example([1,3], [3,4]),
                    train.Example([1,2], [4,5,6]), train.Example([1], [5,6,7]),
                    train.Example([2,3], [6])]
            for _ in range(2):
                x = train.update(a, aopt, torch.amp.GradScaler('cuda', enabled=False), rows, 2, 0, device)
                y = train.update(b, bopt, torch.amp.GradScaler('cuda', enabled=False), rows, 2, 0, device)
                torch.testing.assert_close(torch.tensor(x), torch.tensor(y), rtol=3e-5, atol=1e-5)
                for p, q in zip(a.parameters(), b.parameters(), strict=True):
                    torch.testing.assert_close(p, q, rtol=3e-5, atol=1e-6)

    def invoke(self, *args):
        entry = Path(__file__).resolve().parents[1] / 'lai'
        result = subprocess.run([sys.executable, str(entry), *map(str, args)], capture_output=True,
                                text=True, timeout=120, env={**os.environ, 'HF_HUB_OFFLINE': '1',
                                                            'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_public_cpt_resume_sft_and_explicit_dense_cpt_transfer(self):
        from training import cli

        roots = [self.root / p for p in ('first', 'resumed', 'second', 'dense-cpt', 'transferred')]
        common = ['--model', str(self.source), '--device', 'cpu', '--max-length', '32',
                  '--gradient-accumulation', '1', '--no-hf-upload', '--epochs', '3']
        with redirect_stdout(io.StringIO()):
            cli.main(['train','cpt','--loop','--data',str(self.root/'cpt'),
                      '--output',str(roots[0]),'--max-steps','1',*common])
            cli.main(['train','cpt','--loop','--data',str(self.root/'cpt'),
                      '--resume',str(roots[0]/'checkpoint.pt'),
                      '--output',str(roots[1]),'--max-steps','2',*common])
            cli.main(['train','sft','--loop','--data',str(self.root/'sft'),'--init-full',str(roots[1]),
                      '--output',str(roots[2]),'--max-steps','1',*common,'--max-length','1024'])
            cli.main(['train','cpt','--data',str(self.root/'cpt'),
                      '--output',str(roots[3]),'--max-steps','1',*common])
            cli.main(['train','sft','--loop','--data',str(self.root/'sft'),
                      '--init-full',str(roots[3]),'--output',str(roots[4]),'--max-steps','1',*common,'--max-length','1024'])
        for i in (0,1,2,4):
            saved = json.loads((roots[i]/'run.json').read_text())
            self.assertEqual(saved['signature']['architecture']['architecture'], 'dualloop')
        transferred = json.loads((roots[4]/'run.json').read_text())
        self.assertTrue(transferred['signature']['parent']['initializes_dualloop'])
        import torch
        original = torch.load(roots[0]/'checkpoint.pt', map_location='cpu', weights_only=True)
        advanced = torch.load(roots[1]/'checkpoint.pt', map_location='cpu', weights_only=True)
        self.assertEqual(advanced['step'], original['step']+1)
        for k in ('model.loop_gates.0.bias', 'model.loop_gates.1.bias'):
            self.assertFalse(torch.equal(original['full'][k], advanced['full'][k]))
        from evaluation.sft import HFEngine
        from training import lineage
        with self.assertRaisesRegex(ValueError, 'unquantized evaluation only'):
            full.inspect(roots[2], 'export', str(self.source), None, qwen.load_tokenizer(str(self.source)),
                         lineage.snapshot(str(self.source)))
        engine = HFEngine(SimpleNamespace(model=str(self.source), revision=None,
                                          full_run=roots[2], device='cpu'))
        engine.select_experiment_variant('full')
        with torch.inference_mode():
            result = engine.model.generate(torch.tensor([[5,13,41,17]]), use_cache=True, max_new_tokens=2)
        self.assertEqual(result.shape, (1, 6))

    def test_public_speed_tools(self):
        for mode, flags in (
            ('bench-generate', ['--loop', '--lengths', '12', '--new-tokens', '3']),
            ('bench-train', ['--loop', '--max-length', '12', '--gradient-accumulation', '2']),
        ):
            out = self.root / (mode + '.json')
            self.invoke(mode, '--model',self.source,
                        '--device','cpu','--cpu-threads','1','--warmup','1','--repeats','2','--json',out,*flags)
            data = json.loads(out.read_text())
            if mode == 'bench-train':
                self.assertEqual(data['candidate']['hardware']['logical_layers'], 32)
                self.assertGreater(data['candidate']['effective_tokens_per_second'], 0)
                self.assertEqual(data['candidate']['effective_tokens_per_update'], data['baseline']['effective_tokens_per_update'])
            else:
                counts = data['logical_layer_visits_per_forward']
                self.assertEqual(counts, {'dense':24, 'loop':32})
                self.assertGreater(data['results'][0]['loop_over_dense_latency'], 0)

    def test_training_cli_measures_all_four_features_on_matched_full_updates(self):
        from shutil import copytree
        import torch
        from safetensors.torch import load_file, save_file
        from lai_model import mtp, ple_config

        source = self.root / 'tiny-native-mtp'
        copytree(self.source, source)
        config_path = source / 'config.json'
        config = json.loads(config_path.read_text())
        config['text_config'].update(mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False)
        config_path.write_text(json.dumps(config))
        native = mtp.Predictor(qwen.load_model(str(source), dtype=torch.float32).config)
        tensors = {f'mtp.{name}': value.contiguous() for name, value in native.state_dict().items()}
        shard = next(source.glob('*.safetensors'))
        save_file({**load_file(shard), **tensors}, shard, metadata={'format': 'pt'})

        out = self.root / 'bench-train-four.json'
        result = self.invoke('bench-train', '--model', source, '--device', 'cpu', '--cpu-threads', '1',
                             '--loop', '--ple', '--gated-residual', '--mtp', '--max-length', '12',
                             '--gradient-accumulation', '2', '--warmup', '1', '--repeats', '2', '--json', out)
        report = json.loads(out.read_text())
        base, candidate = report['baseline'], report['candidate']
        self.assertEqual(base['architecture'], 'dense')
        self.assertFalse(base['gated_residual'])
        self.assertIsNone(base['ple'])
        self.assertIsNone(base['mtp'])
        self.assertEqual(candidate['architecture'], 'loop')
        self.assertEqual(candidate['hardware']['logical_layers'], 32)
        self.assertEqual(candidate['hardware']['gated_residual_modules'], 48)
        self.assertEqual(candidate['ple']['bigram_keys'], min(native.config.vocab_size ** 2, ple_config.ROWS))
        self.assertEqual(candidate['ple']['trigram_keys'], ple_config.ROWS)
        self.assertEqual((candidate['mtp']['min_depth'], candidate['mtp']['depth']), (1, 2))
        self.assertEqual(candidate['mtp']['weight'], 0.3)
        self.assertEqual(candidate['mtp']['sampling'], 'uniform-update-v1')
        self.assertEqual(len(candidate['mtp_sampled_depths']), 2)
        self.assertTrue(set(candidate['mtp_sampled_depths']) <= {1, 2})
        self.assertGreater(candidate['hardware']['trainable_parameters'],
                           base['hardware']['trainable_parameters'] + candidate['ple']['added_parameters'])
        self.assertEqual(candidate['effective_tokens_per_update'], base['effective_tokens_per_update'])
        self.assertEqual(len(candidate['samples_ms']), 2)
        self.assertGreater(candidate['losses'][0], base['losses'][0])
        expected = candidate['effective_tokens_per_second'] / base['effective_tokens_per_second'] - 1
        self.assertAlmostEqual(report['effective_tps_delta_percent'], 100 * expected)
        self.assertIn('Step time change:', result.stdout)
        self.assertIn('effective TPS change:', result.stdout)

        generation = self.root / 'bench-generate-four.json'
        result = self.invoke('bench-generate', '--model', source, '--device', 'cpu', '--cpu-threads', '1',
                             '--loop', '--ple', '--gated-residual', '--mtp', '--lengths', '8', '--new-tokens', '5',
                             '--warmup', '1', '--repeats', '1', '--json', generation)
        report = json.loads(generation.read_text())
        name = 'loop+ple+gated-residual+mtp'
        self.assertEqual(report['variants'], ['dense', name])
        self.assertEqual(report['mtp']['status'], 'measured')
        self.assertTrue(report['results'][0][name]['use_cache'])
        self.assertGreater(report['results'][0][name]['mtp']['proposed'], 0)
        self.assertIn('verified MTP drafts:', result.stdout)

    def test_generation_cli_compares_only_stock_and_the_complete_selected_configuration(self):
        import math
        from lai_model import ple_config

        out = self.root / 'generation-ablation.json'
        proc = self.invoke('bench-generate', '--model', self.source, '--device', 'cpu', '--cpu-threads', '1',
                           '--lengths', '8', '12', '--new-tokens', '3', '--warmup', '1', '--repeats', '2',
                           '--loop', '--ple', '--gated-residual', '--json', out)
        data = json.loads(out.read_text())
        names = ['dense', 'loop+ple+gated-residual']
        self.assertEqual(data['variants'], names)
        self.assertEqual(data['architecture'], 'loop')
        self.assertEqual(data['ple_index']['groups'], [1, 3, 5])
        vocab = json.loads((self.source / 'config.json').read_text())['text_config']['vocab_size']
        self.assertEqual(data['ple_index']['bigram_keys'], min(vocab ** 2, ple_config.ROWS))
        self.assertEqual(data['ple_index']['rows_per_order'], 262_144)
        self.assertEqual(data['ple_index']['width_per_order'], 64)
        self.assertEqual(data['ple_index']['layers'], [0, 8, 16])
        self.assertEqual(data['ple_index']['trigram_keys'], ple_config.ROWS)
        self.assertEqual(data['mtp']['status'], 'not_measured')
        self.assertNotIn('mtp', data['variants'])
        self.assertIn('Qwen3.5 (stock)', proc.stdout)
        self.assertIn('decode TPS', proc.stdout)
        self.assertIn('Add --mtp', proc.stdout)
        self.assertEqual([row['prompt_tokens'] for row in data['results']], [8, 12])
        self.assertNotIn('Loop (control)', proc.stdout)
        self.assertNotIn('Add Loop', proc.stdout)
        for row in data['results']:
            self.assertNotIn('loop', row)
            self.assertNotIn('loop+ple', row)
            for name, cache in zip(names, (True, True), strict=True):
                measurement = row[name]
                self.assertIs(measurement['use_cache'], cache)
                self.assertEqual(len(measurement['samples']), 2)
                for field in ('generated_tokens_per_second', 'decode_tokens_per_second', 'median_total_ms'):
                    self.assertTrue(math.isfinite(measurement[field]) and measurement[field] > 0)
                self.assertAlmostEqual(measurement['generated_tokens_per_second'], 3000 / measurement['median_total_ms'])
                self.assertAlmostEqual(measurement['decode_tokens_per_second'], 2000 / measurement['median_decode_ms'])
            self.assertEqual(len(row['comparisons']), 1)
            delta = row['comparisons'][0]
            self.assertEqual((delta['candidate'], delta['baseline']), ('loop+ple+gated-residual', 'dense'))
            candidate, baseline = row[delta['candidate']], row[delta['baseline']]
            self.assertAlmostEqual(delta['total_latency_delta_percent'],
                                   100 * (candidate['median_total_ms'] / baseline['median_total_ms'] - 1))
            self.assertAlmostEqual(delta['decode_tps_delta_percent'],
                                   100 * (candidate['decode_tokens_per_second'] / baseline['decode_tokens_per_second'] - 1))

    def test_generation_without_flags_runs_only_stock_dense_on_a_non_loop_layout(self):
        from .test_sft import tiny_model

        source = self.root / 'tiny-dense-only'
        tiny_model(source)
        out = self.root / 'stock-generation.json'
        proc = self.invoke('bench-generate', '--model', source, '--device', 'cpu', '--cpu-threads', '1',
                           '--lengths', '8', '--new-tokens', '3', '--warmup', '1', '--repeats', '1', '--json', out)
        result = json.loads(out.read_text())
        self.assertEqual(result['architecture'], 'dense')
        self.assertEqual(result['variants'], ['dense'])
        self.assertEqual(result['logical_layer_visits_per_forward'], {'dense': 2})
        row = result['results'][0]
        self.assertEqual(row['comparisons'], [])
        self.assertNotIn('loop_over_dense_latency', row)
        self.assertTrue(row['dense']['use_cache'])
        self.assertGreater(row['dense']['decode_tokens_per_second'], 0)
        self.assertIn('Qwen3.5 (stock)', proc.stdout)
        self.assertNotIn('Loop', proc.stdout)

    def test_generation_ple_and_residual_flags_are_independent_of_loop(self):
        for flags, variants, caches in (
            (('--ple',), ['dense', 'dense+ple'], [True, True]),
            (('--gated-residual',), ['dense', 'dense+gated-residual'], [True, True]),
            (('--ple', '--gated-residual'), ['dense', 'dense+ple+gated-residual'], [True, True]),
            (('--ple', '--no-dense-cache'), ['dense', 'dense+ple'], [False, False]),
        ):
            with self.subTest(flags=flags):
                out = self.root / 'dense-feature-generation.json'
                proc = self.invoke('bench-generate', '--model', self.source, '--device', 'cpu',
                                   '--lengths', '8', '--new-tokens', '3', '--warmup', '1', '--repeats', '1',
                                   '--json', out, *flags)
                result = json.loads(out.read_text())
                self.assertEqual(result['architecture'], 'dense')
                self.assertEqual(result['variants'], variants)
                self.assertEqual(result['logical_layer_visits_per_forward'], dict.fromkeys(variants, 24))
                row = result['results'][0]
                self.assertEqual([row[name]['use_cache'] for name in variants], caches)
                self.assertNotIn('loop_over_dense_latency', row)
                self.assertEqual([(change['candidate'], change['baseline']) for change in row['comparisons']],
                                 [(variants[1], 'dense')])
                self.assertNotIn('Loop', proc.stdout)

    def test_generation_pair_runs_real_cached_and_cache_free_decoding(self):
        import torch
        from evaluation import generation_speed as bench

        args = bench.parser().parse_args(['--model', str(self.source), '--device', 'cpu', '--lengths', '7',
                                          '--warmup', '1', '--repeats', '1', '--new-tokens', '3',
                                          '--loop', '--ple', '--gated-residual'])
        device = torch.device('cpu')
        model, _ = bench.load_benchmark_model(torch, args, device, torch.float32)
        dense = model.model
        ids = torch.tensor([[5, 12, 13, 14, 15, 16, 17]])
        index = bench.synthetic_ple_index(ids.tolist(), model.config.vocab_size, 42, [1, 3, 5])
        packed = lambda *parts: sum(part << (18 * i) for i, part in enumerate(reversed(parts)))
        self.assertIn(packed(5, 12), index['bigram'])
        self.assertIn(packed(5, 12, 13), index['trigram'])
        variants, comparisons = bench.benchmark_variants(torch, model, args, index)
        self.assertEqual(tuple(variants), ('dense', 'loop+ple+gated-residual'))
        self.assertEqual(len(comparisons), 1)
        gated, _ = variants['loop+ple+gated-residual']
        self.assertIs(gated.lai_ple.index, index)
        self.assertEqual(len(gated.loop_gates), 2)
        self.assertFalse(hasattr(dense, 'lai_ple'))
        self.assertIs(dense.layers[0].linear_attn, gated.layers[0].linear_attn)
        self.assertIs(dense.layers[0].mlp, gated.layers[0].mlp)
        self.assertIsNot(dense.layers[0], gated.layers[0])
        self.assertFalse(hasattr(dense.layers[0], 'lai_attn_residual'))
        self.assertTrue(hasattr(gated.layers[0], 'lai_attn_residual'))

        events = {}
        def trace(_model, _args, kwargs):
            identity = (id(model.model), bool(kwargs['use_cache']))
            events.setdefault(identity, []).append(kwargs['input_ids'].shape[-1])
        with model.register_forward_pre_hook(trace, with_kwargs=True):
            bench.compare(torch, model, variants, ids, args, comparisons)
        self.assertIs(model.model, dense)
        for backbone, cache in variants.values():
            self.assertEqual(events[id(backbone), cache], ([7, 1, 1] if cache else [7, 8, 9]) * 2)

        args.recurrent_cache = False
        off, _ = bench.benchmark_variants(torch, model, args, None)
        self.assertEqual(tuple(off), ('dense', 'loop+gated-residual'))
        self.assertFalse(off['loop+gated-residual'][1])
        args.recurrent_cache = True
        cached, _ = bench.benchmark_variants(torch, model, args, None)
        self.assertEqual(tuple(cached), ('dense', 'loop+gated-residual'))
        self.assertTrue(cached['loop+gated-residual'][1])

    def test_public_benchmarks_pin_latest_for_an_unpinned_hub_model(self):
        from huggingface_hub import HfApi
        from training import cli

        model_id, commit = 'Qwen/Qwen3.5-0.8B', 'A1' * 20
        load = qwen.load_model
        for mode, args, expected_loads in (
            ('bench-generate', ['--lengths', '8', '--new-tokens', '3', '--ple', '--gated-residual'], 1),
            ('bench-train', ['--loop', '--max-length', '8', '--gradient-accumulation', '1'], 2),
        ):
            with self.subTest(mode=mode):
                out = self.root / (mode + '-latest.json')
                # Run the real CLI, model forward/decoding and timing; replace
                # only network metadata and the Hub-backed weight load.
                def offline_model(model, revision, **options):
                    self.assertEqual((model, revision), (model_id, commit.lower()))
                    return load(str(self.source), **options)
                with (patch.object(HfApi, 'model_info', return_value=SimpleNamespace(sha=commit)) as lookup,
                      patch.object(qwen, 'load_model', side_effect=offline_model) as weights,
                      redirect_stdout(io.StringIO())):
                    cli.main([mode, '--model', model_id, '--device', 'cpu', '--cpu-threads', '1',
                              '--warmup', '1', '--repeats', '1', '--json', str(out), *args])
                lookup.assert_called_once_with(model_id, revision=None, timeout=15)
                self.assertEqual(weights.call_count, expected_loads)
                report = json.loads(out.read_text())
                self.assertEqual(report['revision'], commit.lower())
                if mode == 'bench-generate':
                    self.assertEqual(report['variants'], ['dense', 'dense+ple+gated-residual'])

    def test_benchmark_revision_honors_local_snapshot_and_explicit_refs(self):
        from huggingface_hub import HfApi
        from evaluation.benchmark_utils import benchmark_revision

        pin = 'b' * 40
        with patch.object(HfApi, 'model_info', return_value=SimpleNamespace(sha=pin)) as lookup:
            self.assertIsNone(benchmark_revision(self.source))
            with self.assertRaisesRegex(ValueError, 'local snapshot'):
                benchmark_revision(self.source, pin)
            self.assertEqual(benchmark_revision(qwen.MODEL_ID, pin.upper()), pin)
            lookup.assert_not_called()
            self.assertEqual(benchmark_revision(qwen.MODEL_ID), pin)
            lookup.assert_called_once_with(qwen.MODEL_ID, revision=None, timeout=15)
            lookup.reset_mock()
            self.assertEqual(benchmark_revision('Qwen/Qwen3.5-0.8B', 'release-tag'), pin)
            lookup.assert_called_once_with('Qwen/Qwen3.5-0.8B', revision='release-tag', timeout=15)
            lookup.return_value = SimpleNamespace(sha='not-a-commit')
            with self.assertRaisesRegex(ValueError, 'did not return a commit SHA'):
                benchmark_revision(qwen.MODEL_ID)
        with (patch.object(HfApi, 'model_info', side_effect=ConnectionError('offline')),
              self.assertRaisesRegex(ValueError, 'use a local snapshot')):
            benchmark_revision(qwen.MODEL_ID)

    def test_kaggle_job_forwards_fixed_architecture(self):
        from training.kaggle_job import architecture_args, job_architecture, normalize_settings
        from training.kaggle_cli import RUNTIME

        for path in ('lai_model/dual_loop.py', 'training/mp_dual.py', 'evaluation/training_speed.py',
                     'evaluation/generation_speed.py', 'evaluation/benchmark_utils.py'):
            self.assertIn(path, RUNTIME)
        self.assertNotIn('evaluation/forward_speed.py', RUNTIME)
        normalized = normalize_settings(dict(architecture='dualloop', parallelism='mp-pipeline'))
        self.assertEqual(normalized['gradient_accumulation'], 2)
        with self.assertRaisesRegex(ValueError, 'microbatches'):
            normalize_settings(dict(architecture='dualloop', parallelism='mp-pipeline', gradient_accumulation=1))

        cfg = dict(architecture='dualloop', architecture_layers=None)
        self.assertEqual(job_architecture(cfg), architecture_settings('dualloop'))
        self.assertEqual(architecture_args(cfg),
                         ['--loop'])

    def test_previous_dense_checkpoint_fingerprints_are_not_dualloop(self):
        from training.data_cache_compat import DUAL_LOOP_INTRO, pre_cpt_tokens_match

        old = dict(stage='cpt', architecture=architecture_settings('dense'), batch_size=1,
                   source_sha256={n: before for n, (before, _) in DUAL_LOOP_INTRO.items()})
        current = dict(old, source_sha256={n: after for n, (_, after) in DUAL_LOOP_INTRO.items()})
        self.assertTrue(pre_cpt_tokens_match(old, current))
        self.assertFalse(pre_cpt_tokens_match(old, dict(current, batch_size=2)))
        self.assertFalse(pre_cpt_tokens_match(old, dict(current, architecture=architecture_settings('dualloop'))))

    def test_two_cuda_gpu_pipeline_parity(self):
        import torch
        from training import mp_pipeline, precision

        if torch.cuda.device_count() < 2:
            self.skipTest('requires two physical CUDA GPUs')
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
        out = [train.update(m,o,torch.amp.GradScaler('cuda', enabled=False),rows,1,0,device)
               for m,o in zip(a,b,strict=True)]
        torch.testing.assert_close(torch.tensor(out[0]),torch.tensor(out[1]),rtol=1e-4,atol=1e-5)
        for x,y in zip(a[0].parameters(), a[1].parameters(), strict=True):
            torch.testing.assert_close(x,y,rtol=1e-4,atol=1e-6)
