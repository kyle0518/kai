"""Deterministic QKV tensors and a tiny hybrid model for attention checks."""
from pathlib import Path
from tempfile import TemporaryDirectory


def _qkv(torch, lengths, *, heads=4, kv_heads=2, dim=8, dtype=None, requires_grad=False):
    total = sum(lengths)
    dtype = dtype or torch.float32
    generator = torch.Generator().manual_seed(17)
    query = torch.randn(1, heads, total, dim, dtype=dtype, generator=generator,
                        requires_grad=requires_grad)
    key = torch.randn(1, kv_heads, total, dim, dtype=dtype, generator=generator,
                      requires_grad=requires_grad)
    value = torch.randn(1, kv_heads, total, dim, dtype=dtype, generator=generator,
                        requires_grad=requires_grad)
    boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
    cu = torch.tensor(boundaries, dtype=torch.int64)
    return query, key, value, cu


class AttentionFixture:
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.temp = TemporaryDirectory(prefix='kai varlen attention ')
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.snapshot = cls.root / 'tiny'
        from .qwen import tiny_model

        tiny_model(cls.snapshot)

    def load(self, *, device='cpu', dtype=None):
        from training import qwen

        dtype = dtype or self.torch.float32
        model = qwen.load_model(str(self.snapshot), dtype=dtype, attention_backend='eager')
        model.to(device)
        model.train()
        for module in model.modules():
            if hasattr(module, 'attention_dropout'):
                module.attention_dropout = 0.0
        return model

    def examples(self, lengths):
        from training import train

        examples = []
        for index, length in enumerate(lengths):
            prompt = [10 + index * 20 + offset for offset in range(length)]
            target = [100 + index * 20]
            examples.append(train.Example(prompt, target))
        return examples

    def batch(self, examples):
        from training.variable import VariableLengthBatch, VariableLengthExample

        samples = [VariableLengthExample.from_example(
            example, sample_id=f'sample-{index}', document_id=f'document-{index}',
            sample_index=index, document_index=index)
            for index, example in enumerate(examples)]
        return VariableLengthBatch.from_examples(samples)
