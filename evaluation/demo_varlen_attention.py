"""Run the packed Full Attention adapter through the real collator and loss.

The production ``varlen._attention_forward`` call site is integrator-owned on
this branch.  This demo temporarily injects ``attention_packed`` at that exact
dispatch point, then compares the packed loss with isolated SFT examples.  It
does not bypass model loading, packed collation, supervision, or source checks.

Examples:
    python -m evaluation.demo_varlen_attention \
        --model /path/to/Qwen3.5-snapshot --device cuda --dtype bfloat16 \
        --backend native
    python -m evaluation.demo_varlen_attention \
        --model /path/to/Qwen3.5-snapshot --device cpu --backend segmented-sdpa
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from unittest.mock import patch


def _dtype(value):
    import torch

    choices = {'float16': torch.float16, 'bfloat16': torch.bfloat16, 'float32': torch.float32}
    try:
        return choices[value]
    except KeyError as error:
        raise argparse.ArgumentTypeError(f'unknown dtype {value!r}') from error


def _lengths(value):
    try:
        lengths = tuple(int(item) for item in value.split(','))
    except ValueError as error:
        raise argparse.ArgumentTypeError('lengths must be comma-separated integers') from error
    if not lengths or any(length < 1 for length in lengths):
        raise argparse.ArgumentTypeError('lengths must contain positive integers')
    return lengths


def _examples(lengths):
    from training import train

    examples = []
    for index, length in enumerate(lengths):
        prompt = [10 + index * 20 + offset for offset in range(length)]
        target = [100 + index * 20]
        examples.append(train.Example(prompt, target))
    return examples


def _batch(examples):
    from training.variable import VariableLengthBatch, VariableLengthExample

    samples = [VariableLengthExample.from_example(
        example, sample_id=f'sample-{index}', document_id=f'document-{index}',
        sample_index=index, document_index=index)
        for index, example in enumerate(examples)]
    return VariableLengthBatch.from_examples(samples)


@contextmanager
def _injected_dispatch(inputs):
    from kai_model import varlen, varlen_attention

    cu = inputs['cu_seqlens']
    maximum = inputs['max_seqlen']

    def injected(module, query, key, value, ranges, dropout, **kwargs):
        if maximum != max(end - start for start, end in ranges):
            raise ValueError('packed max_seqlen does not match the explicit sample ranges')
        return varlen_attention.attention_packed(
            module, query, key, value, cu_seqlens=cu,
            max_seqlen=maximum, dropout=dropout)

    with patch.object(varlen, '_segmented_attention', side_effect=injected), \
            patch.object(varlen_attention, 'attention_packed',
                         wraps=varlen_attention.attention_packed) as called:
        yield called


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='local Qwen3.5 snapshot or Hub model ID')
    parser.add_argument('--revision', help='immutable Hub commit; omit for a local snapshot')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dtype', type=_dtype, default=None,
                        help='float16, bfloat16 or float32 (default: bfloat16 on CUDA)')
    parser.add_argument('--lengths', type=_lengths, default=(1, 3, 2))
    parser.add_argument('--backend', choices=('auto', 'native', 'segmented-sdpa'), default='native')
    parser.add_argument('--require-native', action='store_true',
                        help='fail instead of using segmented SDPA when native is unavailable')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.backend == 'segmented-sdpa' and args.require_native:
        parser.error('--require-native cannot be combined with --backend segmented-sdpa')
    import torch

    device = torch.device(args.device)
    dtype = args.dtype or (torch.bfloat16 if device.type == 'cuda' else torch.float32)
    if device.type == 'cuda' and not torch.cuda.is_available():
        print('SKIP: CUDA is unavailable; use --device cpu for the segmented fallback demo.')
        return 1 if args.require_native or args.backend == 'native' else 2

    from kai_model import varlen, varlen_attention
    from training import qwen, train
    from training.variable import packed_collate

    revision = args.revision or qwen.REVISIONS.get(args.model)
    model = qwen.load_model(
        args.model, revision, dtype=dtype, attention_backend='eager').to(device)
    model.train()
    for module in model.modules():
        if hasattr(module, 'attention_dropout'):
            module.attention_dropout = 0.0
    attention_modules = [module for module in model.modules() if varlen._kind(module) == 'attention']
    if not attention_modules:
        raise ValueError('The selected model has no supported Full Attention modules')
    for module in attention_modules:
        module.kai_varlen_attention_backend = args.backend
        module.kai_require_native_attention = args.require_native

    report = varlen_attention.probe(attention_modules[0], device, dtype, training=True)
    print(f'Probe: backend={report.backend} native={report.native_backend} reason={report.reason}')
    if report.required and not report.native_available:
        print(f'FAIL: {report.reason}')
        return 1

    examples = _examples(args.lengths)
    batch = _batch(examples)
    inputs, labels = packed_collate(batch, 0, device)
    with _injected_dispatch(inputs) as called:
        logits = model(**inputs).logits
        loss = train.cross_entropy_sum(logits, labels)
        loss.backward()
    if called.call_count != len(attention_modules):
        raise RuntimeError(
            f'expected {len(attention_modules)} packed attention calls, observed {called.call_count}')

    isolated_losses = []
    with torch.no_grad():
        for example in examples:
            row_inputs, row_labels = train.collate(
                [example], 0, device, selective_logits=False)
            isolated_losses.append(train.cross_entropy_sum(model(**row_inputs).logits, row_labels))
    isolated_loss = sum(isolated_losses)
    tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(loss, isolated_loss, atol=tolerance, rtol=tolerance)
    print(f'Packed loss: {loss.item():.8g}; isolated loss: {isolated_loss.item():.8g}')
    print(f'Packed attention calls: {called.call_count}; tokens={inputs["input_ids"].numel()}')
    print('PASS: packed and isolated SFT losses match.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
