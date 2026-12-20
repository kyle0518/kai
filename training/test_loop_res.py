"""LoopRes equations and real small Qwen3.5 CPT/SFT handoff, offline."""
from collections import Counter
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import io
import unittest

from .architecture_config import architecture_settings


class LoopResConfigTests(unittest.TestCase):
    def test_overlong_doc_is_tokenized_without_truncation_then_windowed(self):
        import json

        from .cpt import Corpus

        class Tokenizer:
            model_max_length = 8

            def convert_tokens_to_ids(self, text):
                return 1

            def convert_ids_to_tokens(self, ids):
                return '<|endoftext|>'

            def encode(self, text, *, add_special_tokens, truncation, verbose):
                assert not (add_special_tokens or truncation or verbose)
                return list(range(2, 13))

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'train.jsonl'
            path.write_text(json.dumps({'text': 'raw document'}) + '\n', encoding='utf-8')
            corpus = Corpus(path, Tokenizer(), 4)
            self.addCleanup(corpus.close)
            self.assertEqual(corpus.longest, 4)
            self.assertEqual(corpus.supervised, 12)
            self.assertEqual([token for example in corpus for token in example.target],
                             [*range(2, 13), 1])
            with self.assertRaisesRegex(ValueError, 'window --max-length 9'):
                Corpus(path, Tokenizer(), 9)

    def test_fixed_2b_schedule(self):
        c = architecture_settings('loopres')
        self.assertEqual(c['layers'], list(range(6, 18)))
        self.assertEqual(c['repeats'], 3)
        with self.assertRaisesRegex(ValueError, 'architecture must be'):
            architecture_settings('loop')
        with self.assertRaisesRegex(ValueError, 'fixes layers'):
            architecture_settings('loopres', repeats=2)
        from .kaggle_job import architecture_args
        argv = architecture_args(dict(architecture='loopres', architecture_layers=None,
                                      moe_experts=None))
        self.assertIn('loopres', argv)
        self.assertNotIn('--moe-experts', argv)


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers', 'peft')), 'install training dependencies')
class LoopResTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from . import prepare_sft, prepare_stage
        from .test_sft import tiny_model

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        env = patch.dict('os.environ', HF_HUB_OFFLINE='1')
        env.start()
        cls.addClassCleanup(env.stop)
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.model = cls.root / 'tiny'
        tiny_model(cls.model, (('linear_attention',) * 3 + ('full_attention',)) * 6)
        with redirect_stdout(io.StringIO()):
            prepare_stage.prepare('cpt', cls.root / 'cpt')
            prepare_sft.main(['--output', str(cls.root / 'sft')])

    def test_forward_benchmark_cli_produces_paired_measurements(self):
        import json
        import os
        import subprocess
        import sys

        out = self.root / 'forward-speed.json'
        entry = Path(__file__).resolve().parents[1] / 'lai'
        completed = subprocess.run(
            [sys.executable, str(entry), 'bench-forward', '--architecture', 'loopres', '--model', str(self.model),
             '--device', 'cpu', '--cpu-threads', '1', '--lengths', '4', '7', '--batch-size', '2',
             '--logits-to-keep', '0', '--warmup', '1', '--repeats', '2', '--json', str(out)],
            capture_output=True, text=True, timeout=90,
            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn('latency', completed.stdout)
        report = json.loads(out.read_text(encoding='utf-8'))
        self.assertEqual(report['physical_layers'], 24)
        self.assertEqual(report['logical_layer_visits'], {'dense': 24, 'loopres': 48})
        self.assertEqual(report['dtype'], 'float32')
        self.assertEqual(report['logits_to_keep'], 0)
        self.assertEqual([r['prompt_tokens'] for r in report['results']], [4, 7])
        for row in report['results']:
            self.assertEqual(row['batch_size'], 2)
            for name in ('dense', 'loopres'):
                stats = row[name]
                self.assertEqual(len(stats['samples_ms']), 2)
                self.assertGreater(min(stats['samples_ms']), 0)
                self.assertAlmostEqual(stats['input_tokens_per_second'],
                                       2000 * row['prompt_tokens'] / stats['median_ms'])
            self.assertAlmostEqual(row['loopres_over_dense_latency'],
                                   row['loopres']['median_ms'] / row['dense']['median_ms'])

    def test_generation_benchmark_really_decodes_with_the_expected_cache_paths(self):
        from types import SimpleNamespace

        import torch

        from . import qwen
        from .architecture import apply_architecture
        from evaluation.generation_speed import compare

        model = qwen.load_model(str(self.model), dtype=torch.float32).eval()
        dense = model.model
        loopres = apply_architecture(model, 'loopres').model.eval()
        ids = torch.arange(5).view(1, 5)
        calls = {'dense': [], 'loopres': []}

        def record(lm, _args, kwargs):
            name = 'dense' if lm.model is dense else 'loopres'
            calls[name].append((kwargs['input_ids'].shape[-1], kwargs.get('use_cache')))

        args = SimpleNamespace(dense_cache=True, loopres_cache=True, new_tokens=3, warmup=1, repeats=2)
        with model.register_forward_pre_hook(record, with_kwargs=True):
            row = compare(torch, model, {'dense': dense, 'loopres': loopres}, ids, args)
        self.assertEqual(calls['dense'], [(5, True), (1, True), (1, True)] * 3)
        self.assertEqual(calls['loopres'], [(5, True), (1, True), (1, True)] * 3)
        calls['loopres'].clear()
        args.loopres_cache = False
        with model.register_forward_pre_hook(record, with_kwargs=True):
            off = compare(torch, model, {'dense': dense, 'loopres': loopres}, ids, args)
        self.assertFalse(off['loopres']['use_cache'])
        self.assertEqual(calls['loopres'], [(5, False), (6, False), (7, False)] * 3)
        self.assertIs(model.model, dense)
        self.assertEqual(row['new_tokens_per_sequence'], 3)
        for name in calls:
            self.assertEqual(len(row[name]['samples']), 2)
            self.assertGreater(row[name]['generated_tokens_per_second'], 0)
            for sample in row[name]['samples']:
                self.assertAlmostEqual(sample['total_ms'], sample['ttft_ms'] + sample['decode_ms'])
                self.assertGreater(sample['decode_ms'], 0)

    def test_cached_logits_equal_reference_and_keep_each_logical_visit_separate(self):
        import torch

        from . import qwen
        from .architecture import apply_architecture
        from .loop_cache import LoopResCache

        ids = torch.tensor([[3, 5, 13, 34, 25, 18, 42, 31], [0, 0, 9, 11, 24, 39, 31, 19]])
        mask = (ids != 0).long()
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        for backend in ('eager', 'sdpa'):
            model = qwen.load_model(str(self.model), dtype=torch.float32, attention_backend=backend)
            apply_architecture(model, 'loopres').eval()
            with torch.inference_mode():
                # Use actual teacher-forced input at each continuation. Including
                # a >1 token chunk tests offset/mask handling beyond greedy decode.
                for explicit_positions in (True, False):
                    def forward(start, end, cache=None, use_cache=True):
                        return model(input_ids=ids[:, start:end], attention_mask=mask[:, :end],
                                     position_ids=pos[:, start:end] if explicit_positions else None,
                                     cache=cache, use_cache=use_cache)

                    expected = forward(0, 8, use_cache=False)
                    self.assertIsNone(expected.cache)
                    first = forward(0, 4)
                    cache = first.cache
                    self.assertIsInstance(cache, LoopResCache)
                    self.assertEqual(len(cache), 48)
                    self.assertEqual(sum(cache.is_linear), 36)
                    self.assertEqual(cache.get_seq_length(), 4)
                    one = forward(4, 5, cache)
                    self.assertEqual(cache.get_seq_length(), 5)
                    last = forward(5, 8, cache)
                    self.assertIs(last.cache, cache)
                    self.assertEqual(cache.get_seq_length(), 8)
                    self.assertTrue(all(int(cache.get_seq_length(slot)) == 8 for slot in range(48)))
                    actual = torch.cat([first.logits, one.logits, last.logits], dim=1)
                    torch.testing.assert_close(actual[mask.bool()], expected.logits[mask.bool()],
                                               atol=8e-6, rtol=1e-4)
                    for physical in (6, 7, 8, 15):  # DeltaNet and Full Attention
                        memories = [
                            cache.get_recurrent_state(slot) if cache.is_linear[slot] else cache.layers[slot].keys
                            for slot in (physical, physical + 12, physical + 24)
                        ]
                        self.assertEqual(len({memory.data_ptr() for memory in memories}), 3)
                        self.assertFalse(torch.equal(memories[0], memories[-1]))

                # The public generate path supplies its own fresh native cache
                # placeholder. It must switch to one logical cache per request.
                prompt, padding = ids[:, :4], mask[:, :4]
                opts = dict(attention_mask=padding, do_sample=False, max_new_tokens=4,
                            eos_token_id=None, pad_token_id=0)
                for beams in (1, 2):
                    reference = model.generate(prompt, use_cache=False, num_beams=beams, **opts)
                    for _ in range(2):
                        out = model.generate(prompt, use_cache=True, num_beams=beams,
                                             return_dict_in_generate=True, **opts)
                        self.assertIsInstance(out.cache, LoopResCache)
                        self.assertTrue(torch.equal(out.sequences, reference))
                with self.assertRaisesRegex(ValueError, 'its own dynamic cache'):
                    model.generate(prompt, use_cache=True, cache_implementation='static', **opts)

    def test_generation_benchmark_cli_reports_generated_tokens(self):
        import json
        import os
        import subprocess
        import sys

        out = self.root / 'generation-speed.json'
        entry = Path(__file__).resolve().parents[1] / 'lai'
        completed = subprocess.run(
            [sys.executable, str(entry), 'bench-generate', '--architecture', 'loopres', '--model', str(self.model),
             '--device', 'cpu', '--cpu-threads', '1', '--lengths', '5', '--batch-size', '2',
             '--new-tokens', '3', '--warmup', '1', '--repeats', '2', '--json', str(out)],
            capture_output=True, text=True, timeout=90,
            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn('decode tok/s', completed.stdout)
        row, = json.loads(out.read_text(encoding='utf-8'))['results']
        self.assertEqual((row['batch_size'], row['prompt_tokens'], row['new_tokens_per_sequence']), (2, 5, 3))
        self.assertTrue(row['dense']['use_cache'])
        self.assertTrue(row['loopres']['use_cache'])
        for name in ('dense', 'loopres'):
            stats = row[name]
            self.assertAlmostEqual(stats['generated_tokens_per_second'], 6000 / stats['median_total_ms'])
            self.assertAlmostEqual(stats['decode_tokens_per_second'], 4000 / stats['median_decode_ms'])

    def test_pinned_base_tokenizer_keeps_document_token_but_uses_chat_eos(self):
        from transformers import AutoTokenizer
        from . import qwen

        class Fixture:
            chat_template = '{{ messages }}'
            eos_token = '<|endoftext|>'
            pad_token_id = 248044

            def convert_tokens_to_ids(self, token):
                return {'<|endoftext|>': 248044, '<|im_end|>': 248046}[token]

        tok = Fixture()
        with patch.object(AutoTokenizer, 'from_pretrained', return_value=tok):
            self.assertIs(qwen.load_tokenizer(qwen.BASE_ID, qwen.BASE_REVISION), tok)
            self.assertEqual(tok.eos_token, '<|im_end|>')
            self.assertEqual(tok.pad_token_id, 248044)
            self.assertEqual(tok.convert_tokens_to_ids('<|endoftext|>'), 248044)
            tok.eos_token = '<|endoftext|>'
            with self.assertRaisesRegex(ValueError, 'chat tokenizer'):
                qwen.load_tokenizer(qwen.BASE_ID, '0' * 40)

    def test_depth_read_matches_explicit_reference(self):
        import torch

        from .loop_res import residual_read

        a = torch.tensor([[[2., 0.], [0., 3.]]])
        b = torch.tensor([[[0., 1.], [4., 0.]]])
        keys = (torch.tensor([0., 1.]), torch.tensor([1., 0.]))
        q_loop, q_content, norm = torch.tensor([1., -1.]), torch.tensor([.5, .25]), torch.tensor([1., 2.])
        expected = torch.empty_like(a)
        for i in range(a.shape[1]):
            ys = (a[0, i], b[0, i])
            scores = torch.stack([torch.dot(key, q_loop) + torch.dot(
                y / torch.sqrt(y.square().mean() + 1e-6), norm * q_content) for y, key in zip(ys, keys)])
            expected[0, i] = sum(y * w for y, w in zip(ys, scores.softmax(0)))
        torch.testing.assert_close(residual_read(tuple(zip((a, b), keys)), q_loop, q_content, norm, 1e-6),
                                   expected)

    def test_reuses_physical_layers_and_reads_one_previous_round(self):
        import torch

        from . import loop_res, qwen
        from .architecture import apply_architecture

        base = qwen.load_model(str(self.model), dtype=torch.float32)
        core = apply_architecture(base, 'loopres').eval()
        self.assertEqual(len(core.model.layers), 24)
        self.assertEqual(len(core.model.schedule), 48)
        calls = Counter()
        for i, layer in enumerate(core.model.layers):
            self.addCleanup(layer.mlp.register_forward_hook(
                lambda *_, idx=i: calls.update([idx])).remove)
        seen = []
        actual_read = loop_res.residual_read

        def record(pairs, *args):
            seen.append(tuple(key.data_ptr() for _, key in pairs))
            return actual_read(pairs, *args)

        ids = torch.tensor([[5, 13, 41, 17]])
        with torch.no_grad(), patch.object(loop_res, 'residual_read', side_effect=record):
            out = core(ids, use_cache=False).logits
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(calls, Counter({i: 3 if 6 <= i < 18 else 1 for i in range(24)}))
        keys = core.model.block_keys
        self.assertEqual(seen[-1], (core.model.prefix_key.data_ptr(), keys[1, 0].data_ptr(),
                                    keys[1, 1].data_ptr(), keys[2, 0].data_ptr(), keys[2, 1].data_ptr()))
        self.assertNotIn(keys[0, 0].data_ptr(), seen[-1])
        with torch.no_grad():
            changed = core(torch.tensor([[5, 13, 41, 19]]), use_cache=False).logits
        torch.testing.assert_close(out[:, :-1], changed[:, :-1])
        with self.assertRaisesRegex(ValueError, 'gradients disabled'):
            core(ids, use_cache=True)

    def test_split_planner_never_cuts_the_recurrent_core(self):
        import torch

        from . import full, qwen
        from .architecture import apply_architecture

        model = qwen.load_model(str(self.model), dtype=torch.float32)
        settings = architecture_settings('loopres')
        apply_architecture(model, 'loopres')
        split, memory = full.plan(model, 2, settings)
        self.assertTrue(split <= 6 or split >= 18)
        self.assertEqual(len(memory), 2)
        self.assertEqual(sum(static for static, _ in memory),
                         sum(full.cost(p) for p in model.parameters()))

    def test_public_two_cuda_gpu_loopres_update(self):
        import json
        import torch

        from . import cli

        if torch.cuda.device_count() < 2:
            self.skipTest('requires two physical CUDA GPUs')
        out = self.root / 'split-cpt'
        with redirect_stdout(io.StringIO()):
            cli.main(['train', 'cpt', '--model', str(self.model), '--architecture', 'loopres',
                      '--data', str(self.root / 'cpt'), '--output', str(out), '--validation-windows', '1',
                      '--device', 'cuda', '--split-model', '--gdn-kernels', 'off',
                      '--max-steps', '1', '--batch-size', '1', '--gradient-accumulation', '1',
                      '--max-length', '32', '--no-hf-upload'])
        hardware = json.loads((out / 'run.json').read_text())['hardware']
        self.assertEqual(hardware['logical_layers'], 48)
        self.assertEqual([part['device'] for part in hardware['partitions']], ['cuda:0', 'cuda:1'])
        state = torch.load(out / 'checkpoint.pt', map_location='cpu', weights_only=True)
        self.assertEqual(state['step'], 1)
        self.assertGreater(state['full']['model.queries'].abs().sum().item(), 0)

    def test_public_training_transfer_and_unquantized_eval(self):
        import torch

        from evaluation.sft import HFEngine
        from . import cli, full, lineage, qwen

        common = ['--device', 'cpu', '--max-steps', '1', '--batch-size', '1', '--gradient-accumulation', '1',
                  '--max-length', '256', '--no-hf-upload']
        cpt, sft = self.root / 'trained-cpt', self.root / 'trained-sft'
        with redirect_stdout(io.StringIO()):
            cli.main(['train', 'cpt', '--model', str(self.model), '--architecture', 'loopres',
                      '--data', str(self.root / 'cpt'), '--output', str(cpt), '--validation-windows', '1', *common])
            cli.main(['train', 'sft', '--init-full', str(cpt), '--data', str(self.root / 'sft'),
                      '--output', str(sft), *common, '--max-length', '1024'])
        before = torch.load(cpt / 'checkpoint.pt', map_location='cpu', weights_only=True)
        after = torch.load(sft / 'checkpoint.pt', map_location='cpu', weights_only=True)
        self.assertEqual(after['signature']['architecture'], architecture_settings('loopres'))
        self.assertEqual(after['signature']['parent']['architecture'], architecture_settings('loopres'))
        self.assertIn('loop_res.py', after['signature']['source_sha256'])
        self.assertTrue(torch.isfinite(after['full']['model.queries']).all())
        self.assertGreater(before['full']['model.queries'].abs().sum().item(), 0)
        self.assertFalse(torch.equal(before['full']['model.queries'], after['full']['model.queries']))
        with self.assertRaisesRegex(ValueError, 'unquantized evaluation only'):
            full.inspect(sft, 'export', str(self.model), None, qwen.load_tokenizer(str(self.model)),
                         lineage.snapshot(str(self.model)))
        engine = HFEngine(SimpleNamespace(model=str(self.model), revision=None, adapter=None,
                                          full_run=sft, device='cpu'))
        self.assertTrue(engine.use_cache)
        engine.select_experiment_variant('full')
        ids = torch.tensor([[5, 13, 41, 17]])
        with torch.no_grad():
            result = engine.model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                           use_cache=True, max_new_tokens=3)
        self.assertEqual(result.shape, (1, 7))


def load_tests(loader, tests, _pattern):
    # GitHub Actions names this recurrent suite explicitly.
    from . import test_dual_loop

    tests.addTests(loader.loadTestsFromModule(test_dual_loop))
    return tests
