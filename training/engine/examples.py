"""Prompt rendering, answer supervision and mini-batch construction."""
from dataclasses import dataclass
import json
import math

from .. import prepare_sft, qwen
from ..variable import VariableLengthBatch


@dataclass
class Example:
    prompt: list[int]
    target: list[int]

    @property
    def length(self):
        return len(self.prompt) + len(self.target)


def chat_parts(tokenizer, turns):
    """Render the identical historical prompt and final answer used by the reference reader."""
    prefix = qwen.render_prompt(tokenizer, turns[:-1])
    answer = turns[-1]['content']
    rendered = tokenizer.apply_chat_template(
        turns, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    if rendered.rstrip('\n') != prefix + answer + tokenizer.eos_token:
        raise ValueError('Chat template training/generation mismatch')
    return prefix, answer


def encode(tokenizer, turns):
    """Supervise the final answer and its terminator, not historical replies."""
    prefix, answer = chat_parts(tokenizer, turns)
    prompt = tokenizer.encode(prefix, add_special_tokens=False)
    target = tokenizer.encode(answer, add_special_tokens=False)
    if not prompt or not target:
        raise ValueError('Empty prompt or answer tokens')
    return Example(prompt, target + [tokenizer.eos_token_id])


def verify_inputs(train, validation):
    folder = train.parent
    if train.name != 'train.jsonl' or validation != folder / 'validation.jsonl':
        raise ValueError('Use train.jsonl and validation.jsonl from one training.prepare_sft run')
    manifest = prepare_sft.verify(folder)
    if manifest['review_required']:
        raise ValueError('Use reviewed splits, not unreviewed candidates')
    return manifest


def read_split(path, tokenizer, limit):
    examples = []
    with path.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            example = encode(tokenizer, prepare_sft.messages(json.loads(line)))
            if example.length > limit:
                raise ValueError(f'{path.name}:{line_no} has {example.length} tokens; '
                                 'increase --max-length or re-prepare shorter conversations')
            examples.append(example)
    return examples


def collate(examples, pad, device, *, selective_logits=True):
    """Gather only the logits predicting target tokens, not prompt × 248k-vocab logits."""
    import torch

    def width(n):
        return math.ceil(n / 64) * 64 if device.type == 'tpu' else n

    length = width(max(e.length for e in examples) - 1)
    targets = width(max(len(e.target) for e in examples)) if selective_logits else length
    inputs, masks, positions, labels = [], [], [], []
    for e in examples:
        # At position len(prompt)-1 we predict target[0]. Do not shift these labels again.
        tokens = e.prompt + e.target[:-1]
        padding, ignored = length - len(tokens), targets - len(e.target)
        inputs.append(tokens + [pad] * padding)
        masks.append([1] * len(tokens) + [0] * padding)
        positions.append(list(range(len(e.prompt) - 1, len(tokens))) + [0] * ignored)
        if selective_logits:
            labels.append(e.target + [-100] * ignored)
        else:
            labels.append([-100] * (len(e.prompt) - 1) + e.target + [-100] * padding)

    def tensor(x):
        return torch.tensor(x, dtype=torch.long, device=device)

    result = dict(input_ids=tensor(inputs), attention_mask=tensor(masks), use_cache=False)
    if selective_logits:
        result['logits_to_keep'] = tensor(positions)
    return result, tensor(labels)


def batches(examples, n):
    for i in range(0, len(examples), n):
        yield examples[i:i + n]


def token_count(examples):
    """Count supervised tokens in legacy rows or token-planned microbatches."""
    if examples is None:
        return 0
    if isinstance(examples, VariableLengthBatch):
        return examples.supervised_tokens
    if hasattr(examples, 'supervised') and not hasattr(examples, 'target'):
        return examples.supervised
    if isinstance(examples, (list, tuple)):
        if not examples:
            return 0
        if all(isinstance(item, VariableLengthBatch) for item in examples):
            return sum(item.supervised_tokens for item in examples)
        if all(isinstance(item, (list, tuple)) for item in examples):
            return sum(token_count(item) for item in examples)
        return sum(len(item.target) for item in examples)
    if hasattr(examples, 'target'):
        return len(examples.target)
    return sum(len(item.target) for item in examples)
