"""Read prepared lengths and estimate tokens and updates under the actual batching policy."""
from copy import copy
from types import SimpleNamespace

from .. import plan_eta


def batching_policy(args, *, world, accumulation):
    """Resolve the effective per-microbatch budget for one planned layout."""
    from ..token_batching import policy_from_args

    options = copy(args)
    options.gradient_accumulation = accumulation
    return policy_from_args(options, world)


def batching_lengths(args, revision, *, max_length=None):
    """Return complete example and supervised lengths for the prepared split."""
    length = args.max_length if max_length is None else max_length
    cache = getattr(args, '_kai_batching_lengths_cache', None)
    if cache is None:
        cache = {}
        setattr(args, '_kai_batching_lengths_cache', cache)
    key = (revision, length)
    if key in cache:
        return cache[key]
    if args.stage == 'sft':
        from .. import qwen
        from ..engine.examples import read_split, verify_inputs

        folder = plan_eta.folder_for(args)
        tokenizer = qwen.load_tokenizer(args.model, revision)
        verify_inputs(folder / 'train.jsonl', folder / 'validation.jsonl')
        examples = read_split(folder / 'train.jsonl', tokenizer, length)
        if not examples:
            raise ValueError('The training split has no supervised tokens')
        result = tuple(example.length for example in examples), tuple(len(example.target) for example in examples)
    else:
        options = copy(args)
        options.max_length = length
        with plan_eta.prepared_targets(options, revision) as targets:
            supervised = tuple(targets.count_at(index) for index in range(targets.examples))
            result = tuple(value + 1 for value in supervised), supervised
    cache[key] = result
    return result


def batching_update_budget(args, revision, policy, *, world):
    """Count optimizer updates and supervised tokens under the token plan."""
    from ..token_batching import build_epoch_plan

    lengths, supervised = batching_lengths(args, revision)
    dataset = SimpleNamespace(example_lengths=lambda: lengths, supervised_lengths=lambda: supervised)
    first = build_epoch_plan(dataset, policy, world=world, epoch=0)
    steps_per_epoch = len(first)
    epochs = getattr(args, 'epochs', 1)
    cap = getattr(args, 'max_steps', None)
    updates = min(epochs * steps_per_epoch, cap) if cap is not None else epochs * steps_per_epoch
    full, partial = divmod(updates, steps_per_epoch)
    tokens = full * sum(supervised)
    if partial:
        plan = build_epoch_plan(dataset, policy, world=world, epoch=full)
        tokens += sum(sum(plan.supervised[index] for index in plan.group_indices(group))
                      for group in range(partial))
    return updates, tokens


def batching_metrics(args, revision, policy, *, world, accumulation):
    """Plan epoch 0 from prepared lengths, without materializing training batches."""
    if policy is None or not plan_eta.has_training_file(args):
        return None
    from ..token_batching import build_epoch_plan, epoch_metrics

    try:
        lengths, supervised = batching_lengths(args, revision)
        dataset = SimpleNamespace(example_lengths=lambda: lengths, supervised_lengths=lambda: supervised)
        epoch = build_epoch_plan(dataset, policy, world=world, epoch=0)
        return dict(epoch_metrics(epoch), epoch=0, examples=len(lengths),
                    optimizer_steps=len(epoch), world=world,
                    gradient_accumulation=accumulation)
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        return dict(status='unavailable', reason=str(error))
