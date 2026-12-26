"""Shared variable-length CPT/SFT examples and deterministic token packing.

The legacy :class:`training.train.Example` stores ``prompt`` and ``target``.
This module converts it to a full sequence plus labels aligned to decoder-input
positions: ``input_ids == prompt + target`` and ``labels[i]`` predicts
``input_ids[i + 1]``.  Keeping that layout explicit lets CPT and answer-only
SFT share the same packing and collation code without shifting labels twice.
"""
from __future__ import annotations

from array import array
from dataclasses import dataclass
from hashlib import sha256
from heapq import heappop, heappush
from itertools import chain
import math
import random
from typing import Iterable

from .plan_storage import CompactBins, UIntVector, unsigned_typecode


IGNORE_INDEX = -100


def _is_int(value):
    return type(value) is int


def _require_tuple(name, value):
    if not isinstance(value, tuple):
        raise ValueError(f'{name} must be a tuple')


def _require_index(name, value):
    if not _is_int(value) or value < 0:
        raise ValueError(f'{name} must be a non-negative integer')


def _require_token_tuple(name, value, *, labels=False):
    _require_tuple(name, value)
    for token in value:
        if not _is_int(token):
            raise ValueError(f'{name} must contain integers')
        if token < 0 and not (labels and token == IGNORE_INDEX):
            raise ValueError(f'{name} contains an invalid token ID')


@dataclass(frozen=True)
class VariableLengthExample:
    """One complete, untruncated CPT window or SFT example.

    ``input_ids`` is the complete legacy sequence (``prompt + target``).
    ``labels``, ``position_ids`` and ``loss_mask`` align with its decoder-input
    positions ``0 .. L-2``.  Prompt positions use ``IGNORE_INDEX`` and
    ``False``; answer/document positions use a token ID and ``True``.
    """

    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    position_ids: tuple[int, ...]
    loss_mask: tuple[bool, ...]
    sample_id: str
    document_id: str
    sample_index: int
    document_index: int
    source_length: int

    @classmethod
    def from_example(
        cls,
        example,
        sample_id=None,
        document_id=None,
        sample_index=0,
        document_index=0,
        source_length=None,
    ):
        """Convert a legacy ``Example`` without truncating or shifting twice.

        Metadata defaults are deterministic: ``sample-<sample_index>`` is the
        sample ID and, unless supplied separately, also the document ID.
        ``source_length`` defaults to the complete legacy example length.
        """
        try:
            prompt = tuple(example.prompt)
            target = tuple(example.target)
        except (AttributeError, TypeError) as exc:
            raise TypeError('example must provide prompt and target sequences') from exc
        if not prompt or not target:
            raise ValueError('Variable-length examples need a non-empty prompt and target')
        _require_token_tuple('example.prompt', prompt)
        _require_token_tuple('example.target', target)

        sample_id = f'sample-{sample_index}' if sample_id is None else sample_id
        document_id = sample_id if document_id is None else document_id
        source_length = len(prompt) + len(target) if source_length is None else source_length
        input_ids = prompt + target
        labels = (IGNORE_INDEX,) * (len(prompt) - 1) + target
        # Position i predicts input_ids[i + 1].  For SFT, the first
        # supervised position is len(prompt)-1; for CPT it is position zero.
        position_ids = tuple(range(len(input_ids) - 1))
        loss_mask = (False,) * (len(prompt) - 1) + (True,) * len(target)
        return cls(
            input_ids=input_ids,
            labels=labels,
            position_ids=position_ids,
            loss_mask=loss_mask,
            sample_id=sample_id,
            document_id=document_id,
            sample_index=sample_index,
            document_index=document_index,
            source_length=source_length,
        )

    @property
    def num_tokens(self):
        """Number of decoder inputs contributed by this example."""
        return len(self.input_ids) - 1

    def validate(self):
        """Validate alignment and metadata, returning ``self`` when valid."""
        _require_token_tuple('input_ids', self.input_ids)
        _require_token_tuple('labels', self.labels, labels=True)
        _require_token_tuple('position_ids', self.position_ids)
        _require_tuple('loss_mask', self.loss_mask)
        if any(type(value) is not bool for value in self.loss_mask):
            raise ValueError('loss_mask must contain booleans')
        if not self.labels:
            raise ValueError('A variable-length example needs at least one label')
        if len(self.labels) != len(self.input_ids) - 1:
            raise ValueError('labels must align with len(input_ids) - 1')
        if len(self.position_ids) != len(self.input_ids) - 1:
            raise ValueError('position_ids must align with len(input_ids) - 1')
        if len(self.loss_mask) != len(self.input_ids) - 1:
            raise ValueError('loss_mask must align with len(input_ids) - 1')
        if self.position_ids != tuple(range(self.num_tokens)):
            raise ValueError('position_ids must restart at zero for each independent sample')

        supervised = False
        for index, (label, enabled) in enumerate(zip(self.labels, self.loss_mask, strict=True)):
            if enabled:
                supervised = True
                if label == IGNORE_INDEX:
                    raise ValueError('Supervised labels cannot be IGNORE_INDEX')
                if label != self.input_ids[index + 1]:
                    raise ValueError('Supervised labels must predict the next input token')
            else:
                if supervised:
                    raise ValueError('loss_mask must ignore only a prompt prefix')
                if label != IGNORE_INDEX:
                    raise ValueError('Ignored prompt labels must be IGNORE_INDEX')

        if not isinstance(self.sample_id, str) or not isinstance(self.document_id, str):
            raise ValueError('sample_id and document_id must be strings')
        if not supervised:
            raise ValueError('A variable-length example needs at least one supervised token')
        _require_index('sample_index', self.sample_index)
        _require_index('document_index', self.document_index)
        _require_index('source_length', self.source_length)
        if self.source_length < len(self.input_ids):
            raise ValueError('source_length cannot be shorter than the complete example')
        return self


@dataclass(frozen=True)
class VariableLengthBatch:
    """A padding-free packed batch with explicit sample/document boundaries."""

    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    position_ids: tuple[int, ...]
    cu_seqlens: tuple[int, ...]
    max_seqlen: int
    loss_mask: tuple[bool, ...]
    sample_ids: tuple[str, ...]
    document_ids: tuple[str, ...]
    sample_slices: tuple[slice, ...]
    document_slices: tuple[slice, ...]
    samples: tuple[VariableLengthExample, ...]

    @classmethod
    def from_examples(cls, examples: Iterable[VariableLengthExample]):
        """Flatten complete samples and build exact packed boundaries.

        ``sample_slices`` addresses each sample in the flat token tensors.
        ``document_slices`` addresses each maximal contiguous run of samples
        from one document.  A document split by Best-Fit Decreasing therefore
        has one slice per run; ``document_runs`` exposes the corresponding ID.
        """
        samples = tuple(examples)
        if not samples:
            raise ValueError('A packed batch needs at least one sample')
        if any(not isinstance(sample, VariableLengthExample) for sample in samples):
            raise TypeError('samples must contain VariableLengthExample instances')

        sample_slices = []
        starts = [0]
        for sample in samples:
            start = starts[-1]
            stop = start + sample.num_tokens
            sample_slices.append(slice(start, stop))
            starts.append(stop)

        document_slices = []
        run_start = 0
        run_document = samples[0].document_id
        for index in range(1, len(samples) + 1):
            if index == len(samples) or samples[index].document_id != run_document:
                document_slices.append(slice(starts[run_start], starts[index]))
                if index < len(samples):
                    run_start = index
                    run_document = samples[index].document_id

        return cls(
            input_ids=tuple(chain.from_iterable(sample.input_ids[:-1] for sample in samples)),
            labels=tuple(chain.from_iterable(sample.labels for sample in samples)),
            position_ids=tuple(chain.from_iterable(sample.position_ids for sample in samples)),
            cu_seqlens=tuple(starts),
            max_seqlen=max(sample.num_tokens for sample in samples),
            loss_mask=tuple(chain.from_iterable(sample.loss_mask for sample in samples)),
            sample_ids=tuple(sample.sample_id for sample in samples),
            document_ids=tuple(sample.document_id for sample in samples),
            sample_slices=tuple(sample_slices),
            document_slices=tuple(document_slices),
            samples=samples,
        )

    @property
    def num_samples(self):
        return len(self.samples)

    @property
    def num_tokens(self):
        """Decoder-input tokens; equivalently ``sum(Example.length - 1)``."""
        return len(self.input_ids)

    @property
    def supervised_tokens(self):
        return sum(self.loss_mask)

    @property
    def padding_ratio(self):
        return 0.0

    @property
    def document_runs(self):
        """Return ``(document_id, slice)`` pairs for ``document_slices``."""
        by_start = {item.start: sample.document_id
                    for item, sample in zip(self.sample_slices, self.samples, strict=True)}
        return tuple((by_start[item.start], item) for item in self.document_slices)

    def validate(self):
        """Validate flattened tensors and every sample/document boundary."""
        if not isinstance(self.samples, tuple) or not self.samples:
            raise ValueError('samples must be a non-empty tuple')
        for sample in self.samples:
            if not isinstance(sample, VariableLengthExample):
                raise TypeError('samples must contain VariableLengthExample instances')
            sample.validate()
        expected = type(self).from_examples(self.samples)
        for name in (
            'input_ids', 'labels', 'position_ids', 'cu_seqlens', 'max_seqlen',
            'loss_mask', 'sample_ids', 'document_ids', 'sample_slices',
            'document_slices',
        ):
            if getattr(self, name) != getattr(expected, name):
                raise ValueError(f'{name} is inconsistent with samples')
        return self


def _coerce_example(example, index):
    if isinstance(example, VariableLengthExample):
        return example
    if hasattr(example, 'prompt') and hasattr(example, 'target'):
        return VariableLengthExample.from_example(
            example, sample_index=index, document_index=index)
    raise TypeError('expected VariableLengthExample or an object with prompt/target')


def _sample_sort_key(sample):
    """Length-first BFD order with a total, input-order-independent tie-break."""
    return (
        -sample.num_tokens,
        sample.sample_id,
        sample.sample_index,
        sample.document_id,
        sample.document_index,
        sample.source_length,
        sample.input_ids,
        sample.labels,
        sample.position_ids,
        sample.loss_mask,
    )


def _seed_number(seed):
    if seed is None:
        return 0
    if _is_int(seed):
        return seed
    return int.from_bytes(sha256(repr(seed).encode('utf-8')).digest()[:8], 'big')


def _derived_seed(seed, epoch, namespace):
    payload = f'{_seed_number(seed)}:{epoch}:{namespace}'.encode('utf-8')
    return int.from_bytes(sha256(payload).digest()[:16], 'big')


def _ordered_indices(values, *, seed, shuffle, keys):
    """Return the legacy BFD visit order without changing any tie-break."""
    items = list(range(len(values)))
    if shuffle:
        random.Random(_derived_seed(seed, 0, 'examples')).shuffle(items)
        # Python's sort is stable, so equal lengths retain shuffled order.
        items.sort(key=lambda index: -values[index])
    elif keys is None:
        # ``range`` is already in index order; a stable length-only sort is
        # equivalent to the legacy (-length, index) key and allocates fewer
        # temporary key tuples.
        items.sort(key=lambda index: -values[index])
    else:
        items.sort(key=lambda index: (-values[index], keys(index)))
    return items


def _pack_ordered_indices(ordered, values, token_budget, *, compact):
    """Pack sorted indices using two lazy remaining-space heaps.

    Sample costs are non-increasing.  A bin that cannot fit the current cost is
    kept in a max-heap; when a later smaller cost arrives, every newly fitting
    bin is promoted to the min-heap.  The min-heap key ``(remaining, bin_index)``
    is exactly the legacy best-fit and smallest-bin-number tie-break, without
    inserting into or deleting from the middle of a large Python list.
    """
    fit = []
    unfit = []
    if compact:
        count = len(values)
        sentinel = count
        typecode = unsigned_typecode(sentinel)
        next_in_bin = array(typecode, [sentinel]) * count
        heads = array(typecode)
        tails = array(typecode)
    else:
        bins = []

    for index in ordered:
        cost = values[index]
        if cost > token_budget:
            bin_index = len(heads) if compact else len(bins)
            if compact:
                heads.append(index)
                tails.append(index)
            else:
                bins.append([index])
            continue

        # The threshold only decreases, so promoted bins never need to move
        # back unless they receive another sample and lose capacity below the
        # current cost.
        while unfit and -unfit[0][0] >= cost:
            negative_remaining, negative_bin = heappop(unfit)
            heappush(fit, (-negative_remaining, -negative_bin))

        if fit:
            remaining, bin_index = heappop(fit)
            if compact:
                next_in_bin[tails[bin_index]] = index
                tails[bin_index] = index
            else:
                bins[bin_index].append(index)
            remaining -= cost
        else:
            bin_index = len(heads) if compact else len(bins)
            if compact:
                heads.append(index)
                tails.append(index)
            else:
                bins.append([index])
            remaining = token_budget - cost

        if remaining >= cost:
            heappush(fit, (remaining, bin_index))
        else:
            heappush(unfit, (-remaining, -bin_index))

    if not compact:
        return tuple(tuple(bin_) for bin_ in bins)

    flat = array(typecode)
    offsets = array(unsigned_typecode(count), [0])
    for head in heads:
        index = head
        while index != sentinel:
            flat.append(index)
            index = next_in_bin[index]
        offsets.append(len(flat))
    return CompactBins(UIntVector._from_array(flat), UIntVector._from_array(offsets))


def _length_values(lengths):
    if not hasattr(lengths, '__len__') or not hasattr(lengths, '__getitem__'):
        return tuple(lengths)
    return lengths


def pack(
    examples: Iterable[VariableLengthExample],
    token_budget: int,
    seed=None,
    shuffle=False,
    *,
    shuffle_bins=False,
):
    """Best-Fit Decreasing pack complete samples under ``token_budget``.

    The budget counts decoder inputs (``len(example.input_ids) - 1``).  A sample
    over budget is emitted alone in its own bin and is never truncated.  Without
    shuffling, BFD ties use sample ID/index and then bin creation order, so
    results do not depend on input iteration order.  ``shuffle`` shuffles a
    copy before BFD and uses the shuffled index as the equal-length tie-break;
    ``shuffle_bins`` optionally applies a second stable seeded permutation to
    the finished bins.  A ``None`` seed is treated as zero for reproducibility.
    """
    if not _is_int(token_budget) or token_budget <= 0:
        raise ValueError('token_budget must be a positive integer')
    items = tuple(_coerce_example(example, index) for index, example in enumerate(examples))
    for sample in items:
        sample.validate()

    values = tuple(sample.num_tokens for sample in items)
    if shuffle:
        ordered = list(range(len(items)))
        random.Random(_derived_seed(seed, 0, 'examples')).shuffle(ordered)
        ordered.sort(key=lambda index: -values[index])
    else:
        ordered = sorted(range(len(items)), key=lambda index: _sample_sort_key(items[index]))
    index_bins = _pack_ordered_indices(ordered, values, token_budget, compact=False)
    batches = tuple(VariableLengthBatch.from_examples(items[index] for index in bin_)
                    for bin_ in index_bins)
    if shuffle_bins and len(batches) > 1:
        batches = list(batches)
        random.Random(_derived_seed(seed, 0, 'bins')).shuffle(batches)
        batches = tuple(batches)
    return batches


def pack_indices(lengths, token_budget, *, seed=None, shuffle=False, keys=None):
    """Best-Fit Decreasing over integer indices without materializing tokens.

    ``lengths`` contains decoder-input token counts.  The returned bins contain
    indices into that sequence.  This is the lazy counterpart of :func:`pack`
    used by training plans over large mmap-backed CPT splits.
    """
    if not _is_int(token_budget) or token_budget <= 0:
        raise ValueError('token_budget must be a positive integer')
    values = _length_values(lengths)
    if any(not _is_int(length) or length < 1 for length in values):
        raise ValueError('lengths must contain positive integers')
    ordered = _ordered_indices(values, seed=seed, shuffle=shuffle, keys=keys)
    return _pack_ordered_indices(ordered, values, token_budget, compact=False)


def pack_indices_compact(lengths, token_budget, *, seed=None, shuffle=False, keys=None):
    """Compact CSR counterpart of :func:`pack_indices` for stored epoch plans."""
    if not _is_int(token_budget) or token_budget <= 0:
        raise ValueError('token_budget must be a positive integer')
    values = _length_values(lengths)
    if any(not _is_int(length) or length < 1 for length in values):
        raise ValueError('lengths must contain positive integers')
    ordered = _ordered_indices(values, seed=seed, shuffle=shuffle, keys=keys)
    return _pack_ordered_indices(ordered, values, token_budget, compact=True)


def batch_order(batches_or_count, epoch=0, seed=0):
    """Return a deterministic permutation of batch indices for one epoch.

    ``batches_or_count`` may be a batch sequence or an integer count.  The
    permutation is derived only from ``epoch`` and ``seed`` and never mutates
    the supplied batches.
    """
    if _is_int(batches_or_count):
        count = batches_or_count
    else:
        count = len(batches_or_count)
    if count < 0:
        raise ValueError('batch count cannot be negative')
    _require_index('epoch', epoch)
    order = list(range(count))
    random.Random(_derived_seed(seed, epoch, 'batch-order')).shuffle(order)
    return tuple(order)


def batch_sampler(batches, epoch=0, seed=0):
    """Materialize one reproducible epoch of packed batches.

    With an integer argument this returns the same index permutation as
    :func:`batch_order`; with a batch sequence it returns reordered batches.
    """
    if _is_int(batches):
        return batch_order(batches, epoch=epoch, seed=seed)
    items = tuple(batches)
    order = batch_order(items, epoch=epoch, seed=seed)
    return tuple(items[index] for index in order)


def _width(length, device):
    return math.ceil(length / 64) * 64 if device.type == 'tpu' else length


def _validate_pad(pad):
    if not _is_int(pad) or pad < 0:
        raise ValueError('pad must be a non-negative integer')


def padded_collate(examples, pad, device):
    """Pad variable-length examples to the legacy ``train.collate`` layout.

    Returns ``(inputs, labels)`` with the same tensor shapes and values as
    ``train.collate`` for ``input_ids``, ``attention_mask``, ``logits_to_keep``
    and ``labels``.  ``position_ids`` contains the full per-row positions.
    Packed boundaries belong to :class:`VariableLengthBatch`; padded rows must
    not advertise ``cu_seqlens`` because that would select packed execution.
    """
    import torch

    _validate_pad(pad)
    device = torch.device(device)
    samples = tuple(_coerce_example(example, index) for index, example in enumerate(examples))
    if not samples:
        raise ValueError('padded_collate needs at least one example')
    for sample in samples:
        sample.validate()

    length = _width(max(sample.num_tokens for sample in samples), device)
    targets = _width(max(sum(sample.loss_mask) for sample in samples), device)
    inputs, masks, logit_positions, positions, labels = [], [], [], [], []
    for sample in samples:
        padding = length - sample.num_tokens
        supervised = sum(sample.loss_mask)
        ignored = targets - supervised
        decoder_inputs = list(sample.input_ids[:-1])
        inputs.append(decoder_inputs + [pad] * padding)
        masks.append([1] * sample.num_tokens + [0] * padding)
        # Legacy train.collate keeps only logits whose labels are supervised.
        logit_positions.append(
            [index for index, enabled in enumerate(sample.loss_mask) if enabled]
            + [0] * ignored)
        positions.append(list(sample.position_ids) + [0] * padding)
        supervised_labels = [label for label, enabled in zip(sample.labels, sample.loss_mask, strict=True)
                             if enabled]
        labels.append(supervised_labels + [IGNORE_INDEX] * ignored)

    def tensor(values, dtype=torch.long):
        return torch.tensor(values, dtype=dtype, device=device)

    return dict(
        input_ids=tensor(inputs),
        attention_mask=tensor(masks),
        logits_to_keep=tensor(logit_positions),
        position_ids=tensor(positions),
        use_cache=False,
    ), tensor(labels)


def packed_collate(batch, pad, device):
    """Collate a padding-free batch, returning ``(inputs, flat_labels)``.

    Packed CE consumes one flat label per decoder input.  Consequently the
    global logit selector for each sample is ``sample_start + arange(L-1)``;
    it is intentionally not the sample's ``position_ids`` (which restart at
    zero for every sample).  ``kai_seq_ranges`` carries the same boundaries as
    Python integers so CUDA execution need not synchronize once per layer.
    """
    import torch

    _validate_pad(pad)
    device = torch.device(device)
    if not isinstance(batch, VariableLengthBatch):
        raise TypeError('batch must be a VariableLengthBatch')
    batch.validate()

    logits_to_keep = []
    for item in batch.sample_slices:
        logits_to_keep.extend(range(item.start, item.stop))

    def tensor(values, dtype=torch.long):
        return torch.tensor(values, dtype=dtype, device=device)

    inputs = dict(
        input_ids=tensor([batch.input_ids]),
        attention_mask={'full_attention': None, 'linear_attention': None},
        logits_to_keep=tensor(logits_to_keep),
        position_ids=tensor([batch.position_ids]),
        cu_seqlens=tensor(batch.cu_seqlens),
        max_seqlen=batch.max_seqlen,
        kai_seq_ranges=tuple((item.start, item.stop) for item in batch.sample_slices),
        loss_mask=tensor(batch.loss_mask, dtype=torch.bool),
        sample_ids=batch.sample_ids,
        document_ids=batch.document_ids,
        use_cache=False,
    )
    return inputs, tensor(batch.labels)


__all__ = [
    'IGNORE_INDEX',
    'VariableLengthExample',
    'VariableLengthBatch',
    'pack',
    'pack_indices',
    'pack_indices_compact',
    'batch_order',
    'batch_sampler',
    'padded_collate',
    'packed_collate',
]
