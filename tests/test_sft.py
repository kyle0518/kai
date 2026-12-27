"""Offline tests: tiny random Qwen3.5 with both attention types and no Hub access."""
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

from training import prepare_sft, qwen, sft


def tiny_model(folder, layer_types=('linear_attention', 'full_attention')):
    """Save an actual multimodal Transformers checkpoint, not a mocked CausalLM."""
    import torch
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5Tokenizer

    pieces = ['<|endoftext|>', '<|im_start|>', '<|im_end|>'] + sorted(ByteLevel.alphabet())
    tok = Qwen3_5Tokenizer(vocab={p: i for i, p in enumerate(pieces)}, merges=[],
                           eos_token='<|im_end|>', pad_token='<|endoftext|>',
                           extra_special_tokens=['<|im_start|>'])
    tok.chat_template = (
        "{% for m in messages %}{{ '<|im_start|>' + m.role + ':' }}"
        "{% if m.role == 'assistant' and loop.last %}{{ '<think></think>' }}{% endif %}"
        "{{ m.content + '<|im_end|>' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant:<think></think>' }}{% endif %}")
    tok.save_pretrained(folder)
    config = Qwen3_5Config(
        text_config=dict(vocab_size=320, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=len(layer_types), num_attention_heads=2, num_key_value_heads=1,
                         head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                         linear_num_key_heads=2, linear_num_value_heads=2,
                         layer_types=list(layer_types),
                         tie_word_embeddings=True, eos_token_id=0,
                         rope_parameters=dict(rope_type='default', rope_theta=10000000,
                                              mrope_section=[1, 1, 0], partial_rotary_factor=.25)),
        vision_config=dict(hidden_size=32, intermediate_size=64, depth=1, num_heads=2,
                           out_hidden_size=32, num_position_embeddings=16),
        tie_word_embeddings=True)
    torch.manual_seed(31)
    model = Qwen3_5ForConditionalGeneration(config)
    model.save_pretrained(folder)
    return model.model.language_model.state_dict()


def two_answer_snapshot(folder):
    """Fit a tiny synthetic policy with two likely numbers for offline RL tests."""
    import torch
    tiny_model(folder)
    model = qwen.load_model(str(folder), dtype=torch.float32)
    tok = qwen.load_tokenizer(str(folder))
    # Tiny random policies almost never sample both a correct answer and EOS.
    # Give this one a noisy binary prior on a separate prompt, not a test answer key.
    prompt = qwen.render_prompt(tok, [{'role': 'user', 'content': '請猜一個數字。'}])
    prefix = tok.encode(prompt, add_special_tokens=False)
    examples = torch.tensor([prefix + tok.encode(x, add_special_tokens=False) + [tok.eos_token_id]
                             for x in ('7', '8')])
    labels = examples.clone()
    labels[:, :len(prefix)] = -100
    opt = torch.optim.AdamW(model.parameters(), lr=.02)
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=examples, labels=labels, use_cache=False).loss
        loss.backward()
        opt.step()
    model.save_pretrained(folder)


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers')),
                     'install training/requirements-sft.txt plus PyTorch')
class SFTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        env = patch.dict(os.environ, {'HF_HUB_OFFLINE': '1'})
        env.start()
        cls.addClassCleanup(env.stop)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.snapshot = cls.root / 'tiny'
        cls.weights = tiny_model(cls.snapshot)
        cls.tokenizer = qwen.load_tokenizer(str(cls.snapshot))
        cls.data = cls.root / 'data'
        source = cls.root / 'dialogs.json'
        dialogs = [dict(instruction=q, output=a) for q, a in [
            ('你好', '你好！'), ('早安', '早安！'), ('明天見', '再見。'),
            ('今天？', '今天！'), ('晚安！', '晚安。'), ('我想問你', '你好。')]]
        source.write_text(json.dumps(dialogs), encoding='utf-8')
        with redirect_stdout(io.StringIO()):
            prepare_sft.main(['--input', str(source),
                              '--reviewed', '--output', str(cls.data)])
        cls.argv = ['--model', str(cls.snapshot), '--train', str(cls.data / 'train.jsonl'),
                    '--validation', str(cls.data / 'validation.jsonl'), '--device', 'cpu',
                    '--batch-size', '2', '--gradient-accumulation', '2']

    def test_projection_matches_full_shifted_loss_and_excludes_history(self):
        import torch
        from torch.nn.functional import cross_entropy

        model = qwen.load_model(str(self.snapshot), dtype=torch.float32)
        for key, expected in self.weights.items():
            torch.testing.assert_close(model.model.state_dict()[key], expected)
        turns = [dict(role='system', content='你好'), dict(role='user', content='早安'),
                 dict(role='assistant', content='早安！'), dict(role='user', content='明天見'),
                 dict(role='assistant', content='再見。')]
        tok = self.tokenizer
        e = sft.encode(tok, turns)
        self.assertEqual(e.prompt, tok.encode(qwen.render_prompt(tok, turns[:-1]), add_special_tokens=False))
        self.assertEqual(e.target, tok.encode('再見。', add_special_tokens=False) + [tok.eos_token_id])
        examples = [e, sft.encode(tok, [turns[1], dict(role='assistant', content='好')])]
        with torch.no_grad():
            actual = sft.loss_sum(model, examples, tok.pad_token_id, torch.device('cpu'))
            expected = 0.
            for example in examples:
                sequence = torch.tensor([example.prompt + example.target])
                labels = torch.tensor([-100] * (len(example.prompt) - 1) + example.target)
                logits = model(sequence, use_cache=False).logits[0, :-1]
                expected += cross_entropy(logits, labels, reduction='sum')
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_failed_preflight_does_not_truncate_or_download_model(self):
        with patch.object(qwen, 'load_model', side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, 'max-length'):
                sft.main(self.argv + ['--max-length', '3', '--dry-run'])
            with redirect_stdout(io.StringIO()):
                splits = sft.main(self.argv + ['--dry-run'])
        self.assertGreater(splits['train']['supervised_tokens'], 0)
        with self.assertRaisesRegex(ValueError, 'one training.prepare_sft'):
            sft.verify_inputs(self.data / 'train.jsonl', self.data / 'train.jsonl')

    def test_hub_resume_reconstructs_sft_validation_cap(self):
        from training import hub_resume

        with redirect_stdout(io.StringIO()):
            sft.main(self.argv + ['--output', str(self.root / 'hub-source'),
                                  '--max-steps', '1', '--eval-every', '0',
                                  '--validation-windows', '1'])
        flags = hub_resume._defaults(self.root / 'hub-source/checkpoint.pt', 'sft', [])
        self.assertIn('--validation-windows', flags)
        self.assertEqual(flags[flags.index('--validation-windows') + 1], '1')

    def test_legacy_sft_resume_keeps_the_complete_validation_view(self):
        import torch
        from training.data_cache_compat import (
            AUTO_VALIDATION, ESC_OFF, LENGTH_BUCKETS, VALIDATION_SAMPLING,
            _before_source_change, before_engine_split,
        )

        def train(folder, *extra):
            with redirect_stdout(io.StringIO()):
                return sft.main(self.argv + ['--output', str(self.root / folder), *extra])

        train('legacy-source', '--max-steps', '1', '--eval-every', '0', '--loss-backend', 'standard')
        state = torch.load(self.root / 'legacy-source/checkpoint.pt',
                           weights_only=True, map_location='cpu')
        from .resume_helpers import validation_at_buckets

        state['signature'] = validation_at_buckets(state['signature'])
        # Build the legacy fixture in the same order as the strict resume bridges.
        prior = _before_source_change(state['signature'], LENGTH_BUCKETS, anchor='engine/policy.py')
        self.assertIsNotNone(prior)
        state['signature'] = before_engine_split(prior)
        self.assertIsNotNone(state['signature'])
        state['signature']['data']['validation'].pop('sampling')
        state['signature']['source_sha256'].pop('validation_sampling.py')
        state['signature'].pop('linear_ce')
        sources = state['signature']['source_sha256']
        sources.pop('prefetch.py')
        sources.pop('update_stream.py')
        sources.pop('projection.py')
        sources.pop('loss_config.py')
        sources.update({name: ESC_OFF[name][0] for name in sources.keys() & ESC_OFF.keys()})
        sources['train.py'] = AUTO_VALIDATION['train.py'][1]
        state['signature']['source_sha256']['data_cache.py'] = VALIDATION_SAMPLING['data_cache.py'][0]
        legacy = self.root / 'legacy-sft.pt'
        torch.save(state, legacy)
        train('legacy-resumed', '--max-steps', '2', '--eval-every', '0',
              '--validation-windows', '1', '--resume', str(legacy))
        resumed = torch.load(self.root / 'legacy-resumed/checkpoint.pt',
                             weights_only=True, map_location='cpu')
        sampling = resumed['signature']['data']['validation']['sampling']
        self.assertGreaterEqual(sampling['selected_count'], 1)
        self.assertEqual(sampling['selected_count'], sampling['row_count'])

    def test_legacy_sft_sampler_bridge_requires_exact_source_and_default_validation(self):
        from training import data_cache_compat as compat

        sampler = 'validation_sampling.py'
        old, new = compat.MULTI_DATASET_VALIDATION[sampler]
        previous = dict(stage='sft', source_sha256={'train.py': compat.AUTO_VALIDATION['train.py'][1]})
        sources = {'train.py': compat.VARIABLE_LENGTH_LEGACY['train.py'][1], sampler: new}
        current = dict(stage='sft', source_sha256=sources)

        def migrated(signature, saved=previous):
            return compat.before_variable_length(signature, saved)['source_sha256'][sampler]

        self.assertEqual(migrated(current), old)
        self.assertEqual(migrated(dict(current, validation={'datasets': ['other']})), new)
        self.assertEqual(migrated(dict(current, source_sha256={**sources, sampler: 'unknown'})), 'unknown')
        self.assertEqual(migrated(current, dict(previous, source_sha256={sampler: new})), new)
        self.assertEqual(sources[sampler], new)

    def test_end_to_end_checkpoint_resume_equals_uninterrupted(self):
        import torch
        from training import full, lineage

        def train(folder, *extra):
            with redirect_stdout(io.StringIO()):
                return sft.main(self.argv + ['--output', str(self.root / folder), *extra])

        first = train('one', '--max-steps', '1')
        self.assertEqual(first['step'], 1)
        uninterrupted = train('all')
        self.assertEqual(uninterrupted['step'], 2)  # 4 examples, then the 1-example tail
        self.assertTrue(math.isfinite(uninterrupted['validation_loss_after']))
        cp = str(self.root / 'one' / 'checkpoint.pt')
        resumed = train('two', '--resume', cp)
        self.assertEqual(resumed['start_step'], 1)
        self.assertEqual(resumed['validation_loss_after'], uninterrupted['validation_loss_after'])
        folder = self.root / 'two'
        def read(path):
            return torch.load(path / 'checkpoint.pt', weights_only=True, map_location='cpu')['full']
        torch.testing.assert_close(read(folder), read(self.root / 'all'), rtol=0, atol=0)
        loaded = qwen.load_model(str(self.snapshot), dtype=torch.float32)
        parent = full.inspect(folder, 'eval', str(self.snapshot), None, self.tokenizer,
                              lineage.snapshot(str(self.snapshot)))
        full.initialize(loaded, folder, parent)
        examples = sft.read_split(self.data / 'validation.jsonl', self.tokenizer, 512)
        score = sft.validate(loaded, examples, 2, self.tokenizer.pad_token_id, torch.device('cpu'))
        self.assertAlmostEqual(score, resumed['validation_loss_after'], places=5)
        with self.assertRaisesRegex(ValueError, 'Resume mismatch'):
            train('bad', '--resume', cp, '--seed', '123')
        with self.assertRaises(FileExistsError):
            train('one')


if __name__ == '__main__':
    unittest.main()
