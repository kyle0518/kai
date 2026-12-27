"""Estimate training-update time from prepared examples and measured throughput."""
from array import array
from collections.abc import Callable
from contextlib import contextmanager, ExitStack, nullcontext
from copy import copy
from dataclasses import dataclass
from itertools import islice, repeat
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

TRAIN_ACCUMULATION = 16
TRAIN_SEED = 42


def folder_for(args):
    return Path(args.data if args.data is not None else f'data/{args.stage}')


def has_training_file(args):
    return (folder_for(args) / 'train.jsonl').is_file()


@dataclass
class Targets:
    examples: int
    supervised: int
    count_at: Callable[[int], int]


def _array_targets(counts):
    return Targets(len(counts), sum(counts), counts.__getitem__)


def _read_cpt_offsets(folder, tokenizer):
    from . import cpt_tokens, prepare_stage

    prepare_stage.verify(folder, 'cpt')
    eod = cpt_tokens._eod(tokenizer)
    offsets = array('Q', [0])
    with (folder / 'train.jsonl').open(encoding='utf-8') as rows:
        for raw in rows:
            ids = tokenizer.encode(json.loads(raw)['text'], add_special_tokens=False,
                                   truncation=False, verbose=False)
            if not ids or eod in ids:
                raise ValueError('Empty document or unexpected document separator')
            offsets.append(offsets[-1] + len(ids))
    return offsets


def _cpt_targets(args, revision, folder):
    """Share only document boundaries across the context lengths of one plan."""
    from . import cpt_tokens, qwen

    cache = getattr(args, '_kai_cpt_offsets', {})
    key = folder, args.model, revision
    if key not in cache:
        tokenizer = qwen.load_tokenizer(args.model, revision)
        limit = getattr(tokenizer, 'model_max_length', None)
        if limit is not None and args.max_length > limit:
            raise ValueError('CPT context exceeds the tokenizer limit')
        with ExitStack() as stack:
            cached = cpt_tokens.load(SimpleNamespace(max_length=args.max_length), stack, folder, tokenizer)
            # Windows owns a standalone array of offsets. The mmap and the
            # tokenizer can be released before we evaluate any placements.
            offsets = cached[1].offsets if cached is not None else _read_cpt_offsets(folder, tokenizer)
        cache[key] = offsets, limit
    offsets, limit = cache[key]
    if limit is not None and args.max_length > limit:
        raise ValueError('CPT context exceeds the tokenizer limit')
    stride = args.max_length - 1
    counts = array('I')
    for left, right in zip(offsets, islice(offsets, 1, None)):
        # One-token overlap, including supervision of the document separator.
        full, tail = divmod(right - left + 1, stride)
        counts.extend(repeat(stride, full))
        if tail:
            counts.append(tail)
    return _array_targets(counts)


@contextmanager
def prepared_targets(args, revision):
    """Read token counts with the training tokenizer; never create dataset caches."""
    folder = folder_for(args)
    if args.stage == 'cpt':
        targets = _cpt_targets(args, revision, folder)
    else:
        from . import qwen, train

        tokenizer = qwen.load_tokenizer(args.model, revision)
        train.verify_inputs(folder / 'train.jsonl', folder / 'validation.jsonl')
        examples = train.read_split(folder / 'train.jsonl', tokenizer, args.max_length)
        targets = _array_targets(array('I', (len(e.target) for e in examples)))
    if targets.examples <= 0 or targets.supervised <= 0:
        raise ValueError('The training split has no supervised tokens')
    yield targets


def update_budget(targets, *, epochs, step_cap, group_size, seed):
    steps_per_epoch = (targets.examples + group_size - 1) // group_size
    updates = min(epochs * steps_per_epoch, step_cap) if step_cap is not None else epochs * steps_per_epoch
    full, partial = divmod(updates, steps_per_epoch)
    tokens = full * targets.supervised
    if partial:
        indices = list(range(targets.examples))
        random.Random(seed + full).shuffle(indices)
        tokens += sum(targets.count_at(index) for index in islice(indices, partial * group_size))
    return updates, tokens


def report(args, revision, benchmark):
    folder = folder_for(args)
    epochs = getattr(args, 'epochs', 1)
    cap = getattr(args, 'max_steps', None)
    accumulation = getattr(args, 'gradient_accumulation', None) or TRAIN_ACCUMULATION
    seed = getattr(args, 'seed', TRAIN_SEED)
    trials = benchmark['runs']
    base = dict(data=str(folder), stage=getattr(args, 'stage', None),
                data_supplied=args.data is not None, epochs=epochs, max_steps=cap, gradient_accumulation=accumulation,
                trial_microbatches=benchmark['microbatches_per_step'],
                scope='training_updates_only')
    if not any(trial['status'] == 'passed' for trial in trials):
        return dict(base, status='unavailable', reason='No layout completed a timed trial.')
    if not has_training_file(args):
        return dict(base, status='unavailable', reason=f'Prepared train.jsonl was not found in {folder}.')
    rows = []
    try:
        cached = getattr(args, '_kai_batching_lengths_cache', {}).get((revision, getattr(args, 'max_length', None)))
        source = nullcontext(_array_targets(cached[1])) if cached else prepared_targets(args, revision)
        with source as data:
            budgets = {}
            for trial in trials:
                mode = trial['mode']
                item = dict(mode=mode, mp_pipeline=trial['mp_pipeline'], gpus=trial['gpus'],
                            trial_status=trial['status'], linear_ce=trial.get('linear_ce'),
                            selected=trial.get('selected', False), batching=trial.get('batching'),
                            screening_only=trial.get('screening_only', False),
                            gradient_accumulation=trial.get('gradient_accumulation', accumulation))
                if trial['status'] == 'passed':
                    rate = trial['tokens_per_second']
                    workers = len(trial['gpus']) if mode in ('ddp', 'fsdp2') else 1
                    if trial.get('token_budget'):
                        from .planning.batching import batching_policy, batching_update_budget

                        options = copy(args)
                        options.packing = trial['batching']
                        options.token_budget = trial['token_budget']
                        policy = batching_policy(options, world=workers, accumulation=item['gradient_accumulation'])
                        key = workers, policy
                        if key not in budgets:
                            budgets[key] = batching_update_budget(options, revision, policy, world=workers)
                    else:
                        key = workers * trial.get('batch_size', args.batch_size) * item['gradient_accumulation']
                        item['global_batch_size'] = key
                        if key not in budgets:
                            budgets[key] = update_budget(data, epochs=epochs, step_cap=cap,
                                                         group_size=key, seed=seed)
                    updates, tokens = budgets[key]
                    seconds = tokens / rate
                    if math.isfinite(seconds) and seconds > 0:
                        item.update(tokens_per_second=rate, updates=updates, supervised_tokens=tokens,
                                    estimated_training_seconds=seconds)
                rows.append(item)
            return dict(base, status='estimated', examples=data.examples,
                        supervised_tokens_per_epoch=data.supervised, layouts=rows)
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        return dict(base, status='unavailable', reason=str(error))
