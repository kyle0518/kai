"""Full-parameter Qwen3.5 CPT, answer-only SFT and QAT."""
import argparse
from dataclasses import dataclass
from contextlib import ExitStack
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter

from . import data_cache, full, lineage, prepare_sft, qwen, validation_sampling, wandb_monitor, wsd
from .variable import VariableLengthBatch
from kai_model.architecture_config import RECURRENT, architecture_settings, stored_lora_version
from kai_model import loss_config

LOCAL_MAX_LENGTH = 2048
TPU_MAX_LENGTH = 512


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


def cross_entropy_sum(logits, labels):
    import torch.nn.functional as F

    return F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), reduction='sum')


def loss_sum(model, batch, pad, device, *, track_components=False, mtp_depth=None, selective_logits=True):
    packed = isinstance(batch, VariableLengthBatch)
    if packed:
        from .variable import packed_collate

        inputs, labels = packed_collate(batch, pad, device)
        lengths = None
    else:
        inputs, labels = collate(batch, pad, device, selective_logits=selective_logits)
        lengths = tuple(len(row.target) for row in batch) if selective_logits else None
    with full.precision(model):
        base = getattr(model, 'module', model)
        weight = getattr(base, '_kai_mtp_weight', None)
        model_inputs = {key: value for key, value in inputs.items()
                        if key not in ('loss_mask', 'sample_ids', 'document_ids')}
        projection_labels = labels
        if packed:
            # The trunk consumes every prompt token, but the vocabulary head only
            # projects supervised positions so answer-only SFT keeps its savings.
            # Full-logit validation deliberately projects every physical position.
            if selective_logits:
                supervised = inputs['loss_mask'].nonzero(as_tuple=False).flatten()
                model_inputs['logits_to_keep'] = supervised
                projection_labels = labels[supervised]
            else:
                model_inputs['logits_to_keep'] = inputs['logits_to_keep']
                projection_labels = labels
            model_inputs['output_router_logits'] = False
        if weight is None or not base.training:
            if getattr(base, '_kai_linear_ce', None) is not None:
                if selective_logits:
                    return model(**model_inputs, kai_labels=projection_labels, kai_lengths=lengths)
                # Full-logit validation deliberately bypasses the compact CE
                # wrapper, whose forward contract requires selected positions.
                # Keep the call on the DDP/FSDP2 root so its hooks still run.
                return cross_entropy_sum(model(**model_inputs, _kai_full_logits=True).logits, projection_labels)
            return cross_entropy_sum(model(**model_inputs).logits, projection_labels)
        from kai_model.mtp import packed_positions_and_labels, positions_and_labels
        depth = base._kai_mtp_depth if mtp_depth is None else mtp_depth
        if packed:
            positions, targets = packed_positions_and_labels(inputs, labels, depth)
        else:
            positions, targets = positions_and_labels(inputs, labels, depth)
        # The model projects and checkpoints small chunks of vocabulary logits.
        # Both objectives still use the same global NTP denominator in update().
        return model(**model_inputs, mtp_positions=positions, mtp_targets=targets,
                     mtp_main_labels=projection_labels, mtp_loss_components=track_components,
                     mtp_lengths=lengths)


def batches(examples, n):
    for i in range(0, len(examples), n):
        yield examples[i:i + n]


def configure_device(name, *, local_rank=None):
    import torch

    if int(os.environ.get('WORLD_SIZE', '1')) != 1 and local_rank is None:
        raise ValueError('Under torchrun use --ddp for CPT/SFT/QAT; otherwise launch one process')
    if name == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable: select a GPU runtime with CUDA-enabled PyTorch')
        torch.cuda.set_device(0 if local_rank is None else local_rank)
        torch.cuda.reset_peak_memory_stats()
        free, total = torch.cuda.mem_get_info()
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        return torch.device('cuda', local_rank), dtype, dict(name=torch.cuda.get_device_name(),
                                                 free_bytes=free, total_bytes=total)
    if name == 'tpu':
        try:
            import torch_tpu  # noqa: F401 - registers the native backend
        except ImportError as exc:
            raise RuntimeError('Native TorchTPU is required for --device tpu') from exc
        if not torch.accelerator.is_available() or torch.accelerator.current_accelerator().type != 'tpu':
            raise RuntimeError('No TPU device available')
        props = torch.tpu.get_device_properties()
        return torch.device('tpu'), torch.bfloat16, dict(
            name=props.name, total_bytes=props.hbm_bytes_per_device,
            torch_tpu=version('torch-tpu'), libtpu=version('libtpu'))
    return torch.device('cpu'), torch.float32, dict(name='CPU')


def create_model(args, dtype, device, hardware):
    import torch
    backend = getattr(args, 'attention_backend', 'eager')
    hardware['attention_backend'] = backend
    if device.type == 'cuda':
        from . import acceleration, triton_warmup

        count = full.placement_count(device, getattr(args, 'split_model', False))
        devices = [torch.device('cuda', i if device.index is None else device.index) for i in range(count)]
        mode = getattr(args, 'gdn_kernels', 'auto')

        def progress(detail):
            print(f'KAI | {detail}', file=sys.stderr, flush=True)

        packages, dispatch, report = triton_warmup.probe(torch, devices, dtype, args, progress)
        if report.prepared:
            progress(f'Prepared {report.prepared} Triton candidates with up to {report.workers} CPU workers')
        from transformers.models.qwen3_5 import modeling_qwen3_5
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe
        acceleration.route_gdn(modeling_qwen3_5, dispatch)
        acceleration.route_gdn(modeling_qwen3_5_moe, dispatch)
        acceleration.report_gdn(dispatch)
        hardware.update(gdn_kernel_packages=packages, gdn_kernel_dispatch=dispatch, gdn_mode=mode)
        if getattr(args, 'require_gdn_kernels', False):
            hardware['gdn_kernel_probe'] = 'passed'
        progress(f'Building model and placing weights on {", ".join(map(str, devices))}')
    policy = getattr(args, 'linear_ce', None)
    if policy and policy['backend'] == 'fused' and dtype == torch.float16:
        raise ValueError('Fused CE requires --mixed-precision bf16 or off')
    model = full.create(args, dtype, device, hardware)
    if policy:
        from kai_model import projection

        projection.attach(model, policy)
        hardware['linear_ce'] = policy
    return model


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


AUTO_VALIDATION_OVERHEAD = .05
AUTO_CALIBRATION_UPDATES = 3
DEFAULT_VALIDATION_INTERVAL = 50


def parse_eval_every(value):
    if value == 'auto':
        return value
    try:
        interval = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError('--eval-every must be a non-negative integer or auto') from error
    if interval < 0:
        raise argparse.ArgumentTypeError('--eval-every must be a non-negative integer or auto')
    return interval


def parse_eval_batch_size(value):
    if value == 'auto':
        return value
    try:
        size = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError('--eval-batch-size must be a positive integer or auto') from error
    if size < 1:
        raise argparse.ArgumentTypeError('--eval-batch-size must be a positive integer or auto')
    return size


def parse_positive_int(value):
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError('expected a positive integer') from error
    if number < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return number


def automatic_validation_interval(validation_seconds, update_seconds):
    """Budget recurring validation at about 5% of optimizer-update time."""
    if (not math.isfinite(validation_seconds) or not math.isfinite(update_seconds)
            or update_seconds <= 0):
        return DEFAULT_VALIDATION_INTERVAL
    interval = validation_seconds / (update_seconds * AUTO_VALIDATION_OVERHEAD)
    return max(1, math.ceil(interval)) if math.isfinite(interval) else DEFAULT_VALIDATION_INTERVAL


def calibration_seconds(samples, method='median'):
    """Aggregate measured update times without trusting one cold or noisy update."""
    values = [float(value) for value in samples
              if type(value) in (int, float) and math.isfinite(value) and value > 0]
    if not values:
        return 0.
    if method == 'median':
        ordered = sorted(values)
        middle = len(ordered) // 2
        return (ordered[middle] if len(ordered) % 2
                else (ordered[middle - 1] + ordered[middle]) / 2)
    if method == 'ema':
        # A short, fixed-alpha EMA keeps early calibration responsive while
        # rejecting a single unusually slow first update.
        result = values[0]
        for value in values[1:]:
            result = .5 * value + .5 * result
        return result
    raise ValueError(f'Unknown calibration method: {method}')


def smoothed_validation_score(previous, value, alpha):
    """Return the raw score when smoothing is disabled, otherwise an EMA score."""
    if not math.isfinite(value):
        raise FloatingPointError('Non-finite validation loss')
    if alpha == 0 or previous is None:
        return value
    return alpha * value + (1 - alpha) * previous


def validate(model, examples, batch_size, pad, device, budget=None, group=None):
    import torch

    model.eval()
    with torch.no_grad():
        # Match the previous Python-float accumulation order while avoiding one
        # host/device synchronization per batch. Float64 also avoids float32
        # rounding changes in validation scores and best-checkpoint selection.
        # Keep the scalar path on accelerators without reliable float64 support.
        accumulate_on_device = device.type in ('cpu', 'cuda')
        total = torch.zeros((), dtype=torch.float64, device=device) if accumulate_on_device else 0.
        for rows in batches(examples, batch_size):
            if budget and budget.requested(group, device):
                return None  # Caller checkpoints instead of publishing a partial validation loss.
            value = loss_sum(model, rows, pad, device)
            total += value.to(dtype=torch.float64) if accumulate_on_device else value.item()
        value = total.item() if accumulate_on_device else total
    if not math.isfinite(value):
        raise FloatingPointError('Non-finite validation loss')
    return value / token_count(examples)


def update(model, optimizer, scaler, examples, batch_size, pad, device, *, parallel=None, loss_metrics=None,
           mtp_depth=None):
    import torch

    model.train()
    depth = mtp_depth if mtp_depth is not None else getattr(model, '_kai_mtp_depth', None)
    track_components = loss_metrics is not None and depth is not None
    # Token-planned callers supply already materialized microbatches: packed
    # batches are VariableLengthBatch objects and padded plans are lists of
    # legacy Example rows. Legacy callers still supply one flat row list.
    planned = bool(examples) and all(
        isinstance(item, VariableLengthBatch) or isinstance(item, (list, tuple)) for item in examples)
    if parallel:
        group, wrapper, global_tokens, fallback = parallel
    else:
        count = token_count(examples)
    # Normalize by *all* supervised tokens in the optimizer step, including a short last batch.
    for _ in range(12):
        full.zero_grad(model, optimizer)
        total, components = 0., None
        if parallel:
            from .distributed import backward
            result = backward(wrapper, examples, fallback, group, global_tokens, scaler, pad, device,
                              track_components=track_components, mtp_depth=mtp_depth)
            if track_components:
                total, components = result
            else:
                total = result
        elif getattr(model, '_kai_mp_pipeline', None) is not None and (planned or len(examples) > batch_size):
            microbatches = examples if planned else batches(examples, batch_size)
            total = model._kai_mp_pipeline.backward(model, microbatches, pad, count, scaler)
        else:
            microbatches = examples if planned else batches(examples, batch_size)
            for batch in microbatches:
                value = loss_sum(model, batch, pad, device, track_components=track_components, mtp_depth=mtp_depth)
                if track_components:
                    value, parts = value
                    normalized = parts / count
                    components = normalized if components is None else components + normalized
                loss = value / count
                total = total + loss.detach()
                scaler.scale(loss).backward()
        if not torch.isfinite(total).item():
            raise NonFiniteLoss('Non-finite train loss')
        if getattr(model, '_kai_full', False):
            full.check_gradients(model)
        scaler.unscale_(optimizer)
        parameters = full.gradient_parameters(model)
        # Separate the norm check from clipping: a NaN clipping coefficient contaminates
        # otherwise finite gradients, and an infinite norm can silently turn them to zero.
        norm = torch.nn.utils.get_total_norm(
            [p.grad for p in parameters if p.grad is not None], foreach=False)
        finite = bool(torch.isfinite(norm).item())
        if parallel:
            # All ranks must abort/retry/step together, including in AMP.
            finite = parallel[0].all_finite(finite, device)
        if not finite:
            if not scaler.is_enabled():
                raise NonFiniteLoss('Non-finite gradient norm')
            # GradScaler checks elementwise Inf/NaN, not overflow in the aggregate norm.
            # Never call optimizer.step() for a non-finite norm, even if every element is finite.
            next_scale = scaler.get_scale() * scaler.get_backoff_factor()
            if next_scale <= 0:
                scaler.update(new_scale=scaler.get_scale())
                raise NonFiniteLoss('FP16 gradient scale exhausted; no optimizer step completed')
            scaler.update(new_scale=next_scale)
            # An explicit scale override does not reset the growth tracker as normal
            # overflow backoff does. Keep the next successful update from immediately
            # undoing the overflow reduction.
            scale_state = scaler.state_dict()
            scale_state['_growth_tracker'] = 0
            scaler.load_state_dict(scale_state)
            continue
        torch.nn.utils.clip_grads_with_norm_(parameters, 1., norm, foreach=False)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            full.refreshed(model)
            if components is not None:
                ntp, mtp = components.tolist()
                loss_metrics.update(ntp_loss=ntp, mtp_loss=mtp / depth, mtp_depth=depth)
            return total.item(), norm.item()
        # An FP16 overflow skipped the update. Retry exactly the same examples at lower scale.
    raise NonFiniteLoss('Persistent FP16 overflow; no optimizer step completed')


def non_finite_gradients(model, limit=20, *, group=None, device=None):
    """Bound diagnostic memory and combine DTensor shard results across ranks."""
    import torch

    parameters = dict(model.named_parameters())
    # Native TPU training clips host master gradients; a loss failure may occur
    # before those gradients have been transferred, so also inspect live gradients.
    masters = full.weights(model) if hasattr(model, '_kai_host_weights') else {}
    flags = []
    found = 0
    for index, (name, parameter) in enumerate(parameters.items()):
        if found >= limit:
            # Later local names cannot enter the first limit names of the union.
            flags.extend([False] * (len(parameters) - index))
            break
        master = masters.get(name)
        gradient = master.grad if master is not None and master.grad is not None else parameter.grad
        if gradient is not None:
            from torch.distributed.tensor import DTensor
            local = gradient.to_local() if isinstance(gradient, DTensor) else gradient
            # Scan at most one million elements at a time, even for the embedding table.
            if local.is_contiguous():
                chunks = local.detach().view(-1).split(1 << 20)
            else:
                chunks = local.detach().split(1, dim=0) if local.ndim else (local.detach(),)
            bad = any(not bool(torch.isfinite(chunk).all().item()) for chunk in chunks)
        else:
            bad = False
        flags.append(bad)
        found += int(bad)
    if group:
        import torch.distributed as dist
        reduced = torch.tensor(flags, dtype=torch.int32, device=device)
        dist.all_reduce(reduced, op=dist.ReduceOp.MAX)
        flags = reduced.tolist()
    return [name for name, bad in zip(parameters, flags) if bad][:limit]


BAD_BATCH_CONSECUTIVE_LIMIT = 3
BAD_BATCH_RATIO_LIMIT = .05
BAD_BATCH_RATIO_GRACE = 20


def bad_batch_policy(args):
    if not getattr(args, 'skip_bad_batch', False):
        return {'enabled': False}
    return dict(enabled=True,
                max_consecutive=getattr(args, 'max_consecutive_bad_batches', None) or BAD_BATCH_CONSECUTIVE_LIMIT,
                max_ratio=(getattr(args, 'max_bad_batch_ratio', None)
                           if getattr(args, 'max_bad_batch_ratio', None) is not None else BAD_BATCH_RATIO_LIMIT),
                ratio_grace_attempts=BAD_BATCH_RATIO_GRACE)


def bad_batch_stop(policy, step, next_attempt, next_streak):
    """Reject the next failed attempt without consuming it if a safety limit is reached."""
    if not policy['enabled']:
        return 'fail_fast'
    if next_streak >= policy['max_consecutive']:
        return 'consecutive_bad_batch_limit'
    # A grace denominator allows one early outlier at the default 5% cap instead
    # of immediately treating the first failed attempt as 100% of a long run.
    if (next_attempt - step) / max(next_attempt, policy['ratio_grace_attempts']) > policy['max_ratio']:
        return 'bad_batch_ratio_limit'
    return None


class NonFiniteLoss(FloatingPointError):
    """A loss or gradient that is not finite; this update must not be applied."""


def previous_checkpoint(path):
    """The rotated copy kept beside a checkpoint (checkpoint.pt -> checkpoint.prev.pt)."""
    path = Path(path)
    return path.with_name(f'{path.stem}.prev{path.suffix}')


def _fsync_directory(path):
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return  # Directories that cannot be opened still keep the file-level fsync.
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _atomic_copy(source, destination):
    """Durably copy a file without exposing a truncated destination."""
    import shutil
    import tempfile

    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                            dir=destination.parent)
    try:
        with os.fdopen(descriptor, "wb") as target, source.open("rb") as origin:
            shutil.copyfileobj(origin, target)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _copy_best_checkpoint(source, destination):
    """Copy a verified best pair atomically, restoring the old pair on failure."""
    source, destination = Path(source), Path(destination)
    source_metadata = best_metadata_path(source)
    destination_metadata = best_metadata_path(destination)
    previous_metadata = _read_best_metadata(destination) if destination.exists() else None
    backup = None
    if destination.exists():
        import tempfile

        descriptor, backup_name = tempfile.mkstemp(prefix=destination.name + ".backup.",
                                                  suffix=".tmp", dir=destination.parent)
        os.close(descriptor)
        os.unlink(backup_name)
        backup = Path(backup_name)
        _atomic_copy(destination, backup)
    try:
        _atomic_copy(source, destination)
        if source_metadata.is_file():
            _atomic_copy(source_metadata, destination_metadata)
        elif destination_metadata.exists():
            destination_metadata.unlink()
            _fsync_directory(destination.parent)
    except Exception:
        if backup is not None:
            _atomic_copy(backup, destination)
        elif destination.exists():
            destination.unlink()
            _fsync_directory(destination.parent)
        _restore_best_metadata(destination, previous_metadata)
        raise
    finally:
        if backup is not None and backup.exists():
            backup.unlink()
            _fsync_directory(destination.parent)


def _synchronize_rank_error(group, device, error):
    """Make a rank-local publication failure visible before peers continue."""
    if group is None:
        if error is not None:
            raise error
        return
    import torch.distributed as dist

    message = None if error is None else f"{type(error).__name__}: {error}"
    messages = [None] * group.size
    dist.all_gather_object(messages, message)
    failure = next((item for item in messages if item), None)
    if failure is not None:
        raise RuntimeError(f"Distributed checkpoint operation failed: {failure}")


def resolve_checkpoint(path):
    """Return the newest readable checkpoint file, falling back to the rotated copy.

    rename(2) protects against a killed process, not against power loss: the directory
    entry can outlive the data. The previous good save is kept beside the primary so a
    truncated file costs one interval instead of the whole run.
    """
    import torch

    path = Path(path)
    try:
        torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        return path
    except Exception as error:  # noqa: BLE001 - a truncated archive raises many types
        fallback = previous_checkpoint(path)
        if not fallback.is_file():
            raise
        print(f'KAI | {path} is unreadable ({type(error).__name__}: {error}); '
              f'falling back to {fallback}', file=sys.stderr, flush=True)
        torch.load(fallback, map_location='cpu', weights_only=True, mmap=True)
        return fallback


BEST_CHECKPOINT_FORMAT = 'kai-best-checkpoint-v1'


def effective_validation_eval_every(scheduler):
    """Report the effective legacy-facing cadence for a validation scheduler."""
    if scheduler.explicit_full_steps == 0 or scheduler.mode == "off":
        return 0
    if scheduler.explicit_quick_steps is not None:
        return scheduler.explicit_quick_steps
    return "auto"


def validation_source_hashes():
    """Hash every validation module without colliding with trainer basenames."""
    from .validation import benchmark, benchmark_worker, config as validation_config_module
    from .validation import datasets as validation_datasets_module
    from .validation import distributed as validation_distributed_module, engine as validation_engine_module
    from .validation import executor as validation_executor_module, metrics as validation_metrics_module
    from .validation import monitoring as validation_monitoring_module, report as validation_report_module
    from .validation import sampling as validation_sampling_module
    from .validation import scheduler as validation_scheduler_module, selection as validation_selection_module

    modules = (validation_config_module, validation_datasets_module, validation_distributed_module,
               validation_executor_module, validation_metrics_module, validation_monitoring_module,
               validation_report_module, validation_sampling_module, validation_scheduler_module,
               validation_selection_module, validation_engine_module, benchmark, benchmark_worker)
    return {f'validation/{Path(module.__file__).name}': prepare_sft.file_hash(Path(module.__file__))
            for module in modules}


def best_metadata_path(path):
    """Return the sidecar path for a best checkpoint (checkpoint.best.pt -> .json)."""
    return Path(path).with_suffix('.json')


def _validate_best_metadata(metadata):
    if not isinstance(metadata, dict) or metadata.get('format') != BEST_CHECKPOINT_FORMAT:
        raise ValueError('Invalid best checkpoint metadata format')
    if type(metadata.get('step')) is not int or metadata['step'] < 0:
        raise ValueError('Invalid best checkpoint metadata step')
    loss = metadata.get('loss')
    if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss):
        raise ValueError('Invalid best checkpoint metadata loss')
    score = metadata.get('score')
    if score is not None and (isinstance(score, bool) or not isinstance(score, (int, float))
                              or not math.isfinite(score)):
        raise ValueError('Invalid best checkpoint metadata score')
    if type(metadata.get('bytes')) is not int or metadata['bytes'] < 0:
        raise ValueError('Invalid best checkpoint metadata size')
    if not isinstance(metadata.get('phase'), str) or not metadata['phase']:
        raise ValueError('Invalid best checkpoint metadata phase')
    digest = metadata.get('sha256')
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Invalid best checkpoint metadata checksum')
    return metadata


def _read_best_metadata(path):
    path = best_metadata_path(path)
    if not path.is_file():
        return None  # Legacy best checkpoints predate the sidecar.
    try:
        metadata = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise ValueError(f'Invalid best checkpoint metadata: {path}') from error
    return _validate_best_metadata(metadata)


def verify_best_checkpoint(path, *, step=None, loss=None, phase=None, signature=None,
                           require_optimizer=False, check_sidecar=True):
    """Verify a best checkpoint's bytes and metadata without running the model.

    The sidecar is optional for compatibility with older best checkpoints. When present,
    its size and SHA-256 must match before the archive is opened. The returned state is
    memory-mapped and may contain optimizer state, but callers such as restore_best()
    below deliberately ignore it.
    """
    import torch

    path = Path(path)
    metadata = _read_best_metadata(path) if check_sidecar else None
    digest = prepare_sft.file_hash(path)
    size = path.stat().st_size
    if metadata is not None and (metadata['sha256'] != digest or metadata['bytes'] != size):
        raise ValueError(f'Best checkpoint checksum or size mismatch: {path}')
    try:
        state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    except Exception as error:  # noqa: BLE001 - corrupt archives raise several exception types
        raise ValueError(f'Unreadable best checkpoint: {path} ({type(error).__name__}: {error})') from error
    if not isinstance(state, dict) or not isinstance(state.get('full'), dict):
        raise ValueError(f'Best checkpoint has no full-parameter weights: {path}')
    if type(state.get('step')) is not int or state['step'] < 0:
        raise ValueError(f'Best checkpoint has an invalid step: {path}')
    if step is not None and state['step'] != step:
        raise ValueError(f'Best checkpoint step mismatch: {state["step"]} != {step}')
    if signature is not None and state.get('signature') != signature:
        raise ValueError('Best checkpoint signature mismatch')
    # The PLE lookup keys are non-persistent buffers. An embedding tensor's
    # shape alone cannot establish which n-gram each row represents.
    sig = state.get('signature', {})
    if not isinstance(sig, dict):
        raise ValueError('Invalid best checkpoint signature')
    if 'ple' in sig or 'ple_index' in state or any(k.startswith('model.kai_ple.') for k in state['full']):
        from kai_model import ple_config

        if not sig.get('ple') or ple_config.from_checkpoint(state) is None:
            raise ValueError('Missing PLE index or signature in best checkpoint')
    if require_optimizer and not isinstance(state.get('optimizer'), dict):
        raise ValueError('Best checkpoint has no optimizer state')
    extra = state.get('extra')
    if loss is not None or phase is not None:
        if not isinstance(extra, dict):
            raise ValueError('Best checkpoint has no validation metadata')
        if loss is not None and extra.get('best_validation_loss') != loss:
            raise ValueError('Best checkpoint validation loss mismatch')
        if step is not None and extra.get('best_step') != step:
            raise ValueError('Best checkpoint validation step mismatch')
        if phase is not None and extra.get('phase') != phase:
            raise ValueError('Best checkpoint phase mismatch')
    if metadata is not None:
        if metadata['step'] != state['step']:
            raise ValueError('Best checkpoint sidecar step mismatch')
        if (not isinstance(extra, dict) or metadata['loss'] != extra.get('best_validation_loss')
                or metadata['phase'] != extra.get('phase')):
            raise ValueError('Best checkpoint sidecar validation metadata mismatch')
        if metadata.get('score') is not None and metadata['score'] != extra.get('best_score'):
            raise ValueError('Best checkpoint sidecar score mismatch')
    return state, digest, size


def _resolve_best_checkpoint(path):
    """Verify the primary best checkpoint, falling back to its rotated copy if corrupt."""
    path = Path(path)
    failures = []
    for candidate in (path, previous_checkpoint(path)):
        if not candidate.is_file():
            failures.append(f'{candidate}: missing')
            continue
        try:
            state, digest, _ = verify_best_checkpoint(candidate)
        except Exception as error:  # noqa: BLE001 - any unreadable/corrupt best may fall back
            failures.append(f'{candidate}: {error}')
            continue
        if candidate != path:
            print(f'KAI | {path} is unreadable ({failures[0].split(": ", 1)[-1]}); '
                  f'falling back to {candidate}', file=sys.stderr, flush=True)
        return candidate, state, digest
    raise ValueError('No readable best checkpoint; ' + '; '.join(failures))


def restore_best(path, model):
    """Load only full-parameter weights from a best checkpoint into an existing model.

    Unlike resume(), this never reads or requires optimizer, scaler, cursor, or tracking
    state. A corrupt primary falls back to checkpoint.best.prev.pt when one was retained.
    """
    _, state, _ = _resolve_best_checkpoint(path)
    return _restore_best_weights(state, model)


def _restore_best_weights(state, model):
    """Copy from the same verified mapping used to construct the model."""
    import torch

    memory = getattr(getattr(model, 'model', None), 'kai_ple', None)
    if getattr(memory, 'settings', None) != state.get('signature', {}).get('ple'):
        raise ValueError('Best checkpoint PLE index does not match the model')
    params = full.weights(model)
    saved = state['full']
    if params.keys() != saved.keys():
        raise ValueError('Best checkpoint parameters do not match')
    for name, parameter in params.items():
        value = saved[name]
        if not torch.is_tensor(value) or parameter.shape != value.shape or parameter.dtype != value.dtype:
            raise ValueError(f'Best checkpoint parameters do not match: {name}')
    with torch.no_grad():
        for name, parameter in params.items():
            parameter.copy_(saved[name])
    full.refreshed(model)
    return state['step']


def _rotate_best_metadata(path):
    path = best_metadata_path(path)
    rotated = best_metadata_path(previous_checkpoint(path))
    if path.is_file():
        os.replace(path, rotated)
    elif rotated.exists():
        rotated.unlink()
    _fsync_directory(path.parent)


def _checkpoint_identity(path):
    """Identify the current primary so rollback can tell whether it was rotated."""
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return stat.st_dev, stat.st_ino


def _restore_best_metadata(path, metadata):
    """Restore a sidecar for a primary that is known not to have changed."""
    path = best_metadata_path(path)
    if metadata is None:
        if path.exists():
            path.unlink()
    else:
        write_json(path, metadata)
    _fsync_directory(path.parent)


def _restore_best_previous(path):
    path = Path(path)
    previous = previous_checkpoint(path)
    if previous.is_file():
        os.replace(previous, path)
    metadata = best_metadata_path(path)
    previous_metadata = best_metadata_path(previous)
    if previous_metadata.is_file():
        os.replace(previous_metadata, metadata)
    elif metadata.exists():
        metadata.unlink()
    _fsync_directory(path.parent)


def checkpoint(path, signature, step, model, optimizer, scaler, *, extra=None, wandb=None, lead=True,
               rotate=True):
    import torch

    if signature.get('distribution') == 'fsdp2':
        from .fsdp2 import portable_state
        weights, state = portable_state(model, optimizer, lead)
        if not lead:
            return
        weights = {'full': weights}
    else:
        state = optimizer.state_dict()
        state['state'] = {
            key: {k: v.cpu() if torch.is_tensor(v) else v for k, v in values.items()}
            for key, values in state['state'].items()}
        # Keep one copy of tied weights and repeated layers on disk.
        weights = {'full': {k: p.detach() for k, p in full.weights(model).items()}}
    ple = getattr(getattr(model, 'model', None), 'kai_ple', None)
    if (ple is None) != (signature.get('ple') is None):
        raise ValueError('KAI PLE checkpoint signature and module disagree')
    tmp = path.with_suffix('.tmp')
    payload = dict(signature=signature, step=step, **weights,
                   optimizer=state, scaler=scaler.state_dict(), extra=extra,
                   **({'ple_index': ple.index} if ple is not None else {}),
                   **({'wandb': wandb} if wandb is not None else {}))
    # Flush the new file before it replaces the old one: rename(2) is atomic, but the
    # data is only durable after fsync and a host crash otherwise leaves a truncated file.
    with tmp.open('wb') as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    rotated = previous_checkpoint(path)
    if rotate and path.exists():
        os.replace(path, rotated)
    os.replace(tmp, path)
    _fsync_directory(path.parent)


def resume(path, signature, model, optimizer, scaler, *, extra=None, tracking=None, lead=True):
    import torch

    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    from .data_cache_compat import pre_cpt_tokens_match
    from .model_flags import check_resume_switches

    check_resume_switches(state['signature'], signature)

    from .mp_pipeline import serial_resume
    previous = state['signature']
    extended = wsd.compatible_signature(previous, signature, state['step'])
    if extended is not None:
        print(f'KAI | resuming with a re-planned WSD horizon: '
              f'{previous["lr_schedule"]["planned_updates"]} -> '
              f'{signature["lr_schedule"]["planned_updates"]} updates', file=sys.stderr, flush=True)
        previous = extended
    if not (data_cache.resume_matches(previous, signature)
            or pre_cpt_tokens_match(previous, signature)
            or serial_resume(previous, signature, data_cache.resume_matches)):
        raise ValueError('Resume mismatch: model, data or training settings changed')
    if signature.get('ple'):
        from kai_model.ple_config import from_checkpoint

        from_checkpoint(state)
    if signature.get('distribution') == 'fsdp2':
        from .fsdp2 import restore_state
        restore_state(model, optimizer, state, lead)
    else:
        params = {k: p for k, p in full.weights(model).items() if p.requires_grad}
        weights = state['full']
        if params.keys() != weights.keys():
            raise ValueError('Resume parameters do not match')
        with torch.no_grad():
            for k, p in params.items():
                if p.shape != weights[k].shape or p.dtype != weights[k].dtype:
                    raise ValueError(f'Resume parameter mismatch: {k}')
                p.copy_(weights[k])
        full.refreshed(model)
        optimizer.load_state_dict(state['optimizer'])
    scaler.load_state_dict(state['scaler'])
    if extra is not None:
        extra.update(state.get('extra') or {})
    if tracking is not None and 'wandb' in state:
        tracking['wandb'] = state['wandb']
    return state['step']


def write_json(path, obj):
    from .timebox import atomic_json
    atomic_json(path, obj, allow_nan=False)


def run(args):
    with ExitStack() as stack:
        return train(args, stack)


def train(args, stack):
    if getattr(args, 'mtp', False) and args.device == 'tpu':
        raise ValueError('MTP is supported for full-parameter CPT/SFT/QAT on CPU/CUDA only')
    from kai_model import mtp_config
    from . import optimizer_mix

    saved = None
    saved_step = None
    resume_architecture = {}
    checkpoint_seconds_estimate = 0.
    if args.resume:
        import torch
        from .model_flags import check_resume_switches

        # A host crash can truncate the primary file; use the rotated copy when it cannot open.
        args.resume = resolve_checkpoint(args.resume)
        saved_state = torch.load(args.resume, map_location='cpu', weights_only=True, mmap=True)
        saved = saved_state.get('signature') if isinstance(saved_state, dict) else None
        if not isinstance(saved, dict) or saved.get('stage') != args.stage:
            raise ValueError('--resume requires a KAI checkpoint from the same training stage')
        resolve_batching_args(args, saved)
        saved_step = saved_state.get('step', 0)
        check_resume_switches(saved, {'architecture': args.architecture_config,
                                     'ple': getattr(args, 'ple', False), 'mtp': getattr(args, 'mtp', False)})
        resume_architecture = saved.get('architecture') or {}
        if resume_architecture.get('architecture') in RECURRENT:
            rank = getattr(args, 'loop_lora_rank', None)
            if rank is not None and rank != resume_architecture.get('loop_lora_rank'):
                raise ValueError('Cannot change Loop LoRA rank on resume')
            saved_width = len(resume_architecture.get('layers', ()))
            requested_width = getattr(args, 'loop_layers', None)
            if requested_width is not None and requested_width != saved_width:
                raise ValueError('Cannot change Loop width on resume; omit --loop-layers to inherit the checkpoint')
        mtp_config.inherit_resume_depth(args, saved)
        full.restore_lion(args, saved)
        saved_validation_config = ((saved.get('validation') or {}).get('config'))
        if saved_validation_config:
            from .validation import ValidationConfig

            inherited = ValidationConfig.from_mapping(saved_validation_config)
            if args.validation_config_obj is None:
                args.validation_config_obj = inherited
            elif args.validation_config_obj.to_dict() != inherited.to_dict():
                raise ValueError('--validation-config does not match the checkpoint validation configuration')
            if getattr(args, 'eval_batch_size', None) is None:
                args.eval_batch_size = (saved.get('validation') or {}).get('eval_batch_size')
        del saved_state
    resolve_batching_args(args, saved)
    if args.packing == 'bfd' and getattr(args, 'mp_pipeline', False):
        raise ValueError('--packing bfd is not supported with --mp-pipeline; use serial/split MP or DDP/FSDP2')
    disable_packed_mp_pipeline(args)
    validation_tokens_override = getattr(args, 'validation_tokens', None)
    if validation_tokens_override is not None:
        if args.validation_config_obj is None:
            raise ValueError('--validation-tokens requires --validation-config or a resumable validation checkpoint')
        from dataclasses import replace

        args.validation_config_obj = replace(
            args.validation_config_obj,
            quick=replace(args.validation_config_obj.quick, max_tokens=validation_tokens_override))
    if args.save_best:
        if args.eval_every == 0 and args.validation_config_obj is None:
            raise ValueError('--save-best requires --eval-every > 0 or auto')
        if args.validation_config_obj is not None:
            if args.validation_config_obj.selection is None:
                raise ValueError('--save-best requires validation.selection in --validation-config')
            if getattr(args, 'best_loss_ema', 0.) != 0:
                raise ValueError('--best-loss-ema is only supported by legacy validation; '
                                 'multi-dataset selection uses the raw configured objective')
    args.linear_ce = loss_config.resolve(args, saved)
    optimizer_mix.resolve_training(args, saved)
    if args.stage == 'qat' and not args.init_full:
        raise ValueError('QAT needs an SFT or RL --init-full')
    if args.stage == 'cpt':
        from . import cpt, cpt_tokens, prepare_stage
        if args.init_full:
            raise ValueError('Start CPT from a fresh backbone')
        if args.train.name != 'train.jsonl' or args.validation != args.train.parent / 'validation.jsonl':
            raise ValueError('Supply the two files from a single CPT split')
        def verify_data():
            return prepare_stage.verify(args.train.parent, 'cpt')
    else:
        def verify_data():
            return verify_inputs(args.train, args.validation)
        if args.train.name != 'train.jsonl' or args.validation != args.train.parent / 'validation.jsonl':
            raise ValueError('Use train.jsonl and validation.jsonl from one training.prepare_sft run')
    group = None
    sharded = getattr(args, 'fsdp2', False)
    if getattr(args, 'ddp', False) or sharded:
        from . import distributed
        if args.dry_run:
            raise ValueError('Distributed training does not support --dry-run')
        group = distributed.Group.open(args.device, stack)
    lead = group is None or group.rank == 0
    budget = getattr(args, 'budget', None)
    backup_repo = getattr(args, 'backup_repo', None)
    if lead and backup_repo:
        from .timebox import private_api
        private_api(backup_repo)
    if not args.dry_run:
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError('Use a new output directory; never overwrite previous runs')
        from . import precision
        import torch

        device, _, hardware = configure_device(args.device, local_rank=group.local if group else None)
        dtype = precision.runtime(torch, args, device, hardware, group=group)
    args.model, args.revision = lineage.training_model(args, args.stage)
    tokenizer = qwen.load_tokenizer(args.model, args.revision)
    local_files = lineage.snapshot(args.model) if args.init_full or not args.dry_run else {}
    if args.architecture_config['architecture'] in RECURRENT or getattr(args, 'ple', False):
        config = qwen.config_for_model(args.model, args.revision)
        args._kai_depth = config.num_hidden_layers
        args._kai_model_type = config.model_type
        if resume_architecture.get('architecture') in RECURRENT:
            # Resume from the serialized interval, never from today's default.
            args.architecture_config = architecture_settings(
                resume_architecture['architecture'], layers=resume_architecture['layers'],
                repeats=resume_architecture['repeats'], experts=resume_architecture['experts'],
                gated_residual=resume_architecture.get('gated_residual', False),
                loop_lora=resume_architecture.get('loop_lora', False),
                loop_lora_rank=resume_architecture.get('loop_lora_rank'),
                loop_lora_version=stored_lora_version(resume_architecture),
                s0=resume_architecture.get('s0', False),
                block_attnres=resume_architecture.get('block_attnres', False),
                esc=resume_architecture.get('esc', False), depth=args._kai_depth)
            args._kai_architecture_resolved = True
        else:
            full.resolve_architecture(args, args._kai_depth)
    parent = full.resolve(args, tokenizer, local_files)
    settings = args.architecture_config
    if settings.get('block_attnres'):
        if args.stage not in ('cpt', 'sft') or args.device not in ('cpu', 'cuda'):
            raise ValueError('Block AttnRes supports full CPT/SFT on CPU or CUDA')
        if args.mp_pipeline:
            raise ValueError('Block AttnRes requires serial MP, use --parallelism mp')
        args.mp_pipeline = False
    if settings.get('esc'):
        if args.stage not in ('cpt', 'sft') or args.device not in ('cpu', 'cuda'):
            raise ValueError('ESC supports full CPT/SFT on CPU or CUDA')
        if args.mp_pipeline:
            raise ValueError('ESC requires serial MP, use --parallelism mp')
        args.mp_pipeline = False
    if settings.get('s0') and (args.stage not in ('cpt', 'sft') or args.device not in ('cpu', 'cuda')):
        raise ValueError('S0 supports full CPT/SFT on CPU or CUDA')
    if settings.get('gated_residual') and (args.stage not in ('cpt', 'sft') or args.device not in ('cpu', 'cuda')):
        raise ValueError('Gated Residual supports full CPT/SFT on CPU or CUDA')
    if settings['architecture'] in RECURRENT and (
            args.stage not in ('cpt', 'sft') or args.device not in ('cpu', 'cuda')):
        raise ValueError('Loop supports full CPT/SFT on CPU or CUDA')
    kind = 'cpt' if args.stage == 'cpt' else 'sft'
    cached = (cpt_tokens.load(args, stack, args.train.parent, tokenizer,
                              cap=args.validation_windows, group=group) if kind == 'cpt' else None)
    if cached is None:
        cached = data_cache.load(args, stack, args.train.parent, kind, tokenizer, verify_data,
                                 cap=args.validation_windows if kind == 'cpt' else None, group=group)
    if cached is not None:
        manifest, train, valid = cached
    else:
        manifest = verify_data()
        if kind == 'cpt':
            train = cpt.Corpus(args.train, tokenizer, args.max_length)
            stack.callback(train.close)
            valid = cpt.Corpus(args.validation, tokenizer, args.max_length)
            stack.callback(valid.close)
        else:
            train, valid = [read_split(path, tokenizer, args.max_length)
                            for path in (args.train, args.validation)]
    # Older checkpoints scored a bounded CPT prefix or the complete SFT split.
    # Reproduce that exact view on resume; new runs use reproducible stratification.
    saved_validation = ((saved or {}).get('data') or {}).get('validation') or {}
    legacy_sampling = saved is not None and kind in ('cpt', 'sft') and 'sampling' not in saved_validation
    if legacy_sampling and kind == 'cpt':
        selection_cap = saved_validation.get('used_windows', args.validation_windows)
        selection_method = 'prefix'
    elif legacy_sampling:
        selection_cap, selection_method = len(valid), 'stratified'
    else:
        selection_cap, selection_method = args.validation_windows, 'stratified'
    valid = validation_sampling.select_validation(
        valid, cap=selection_cap, seed=args.seed, kind=kind, method=selection_method)
    validation_datasets = None
    if args.validation_config_obj is not None:
        if args.stage not in ('cpt', 'sft'):
            raise ValueError('Multi-dataset validation currently supports CPT and SFT')
        from .validation.datasets import load_datasets

        cache_root = data_cache.location(args)
        cache_dir = cache_root / 'validation' if cache_root is not None else None
        validation_datasets = load_datasets(args.validation_config_obj, tokenizer, args.max_length,
                                            cache_dir=cache_dir)
    splits = {}
    for name, rows in [('train', train), ('validation', valid)]:
        splits[name] = dict(**manifest['files'][name],
                            supervised_tokens=rows.supervised if hasattr(rows, 'supervised') else token_count(rows),
                            max_tokens=rows.longest if hasattr(rows, 'longest') else max(e.length for e in rows))
        if kind == 'cpt':
            splits[name]['used_windows'] = len(rows)
        if name == 'validation':
            splits[name]['sampling'] = rows.spec
    world = group.size if group else 1
    from . import token_batching

    batching_policy = token_batching.policy_from_args(args, world)
    epoch_plans = {}

    def plan_for_epoch(epoch):
        if batching_policy is None:
            return None
        if epoch not in epoch_plans:
            epoch_plans[epoch] = token_batching.build_epoch_plan(
                train, batching_policy, world=world, epoch=epoch)
        return epoch_plans[epoch]

    if batching_policy is None:
        group_size = world * args.batch_size * args.gradient_accumulation
        steps_per_epoch = math.ceil(len(train) / group_size)
    else:
        group_size = None
        steps_per_epoch = len(plan_for_epoch(0))
    attempt_limit = args.epochs * steps_per_epoch
    stop = min(attempt_limit, args.max_steps or math.inf)
    # WSD and --max-steps count successful updates; attempt_limit bounds data cursor advancement.
    schedule_saved = dict(saved, step=saved_step) if saved is not None else None
    schedule = wsd.select(args, stop, schedule_saved)
    policy = bad_batch_policy(args)
    if args.dry_run:
        splits.update(wsd.preview(schedule))
        if batching_policy is not None:
            splits['batching'] = batching_policy.record()
            splits['batching_metrics'] = token_batching.epoch_metrics(plan_for_epoch(0))
        if args.linear_ce:
            splits['linear_ce'] = args.linear_ce
        splits.update(attempt_limit=attempt_limit, planned_optimizer_steps=stop, bad_batch_policy=policy,
                      eval_every=args.eval_every, save_best=args.save_best)
    if lead:
        print(json.dumps(splits), flush=True)
    if args.dry_run:
        return splits

    import torch
    from kai_model import ple_config

    best_state = best_index = None
    restore_info = {}
    if getattr(args, 'restore_best', None) is not None:
        best_path, best_state, digest = _resolve_best_checkpoint(args.restore_best)
        restore_info = dict(restore_best=str(best_path), restore_best_sha256=digest,
                            restore_best_step=best_state['step'])
        best_index = best_state.get('ple_index')
        if (best_index is not None) != args.ple:
            raise ValueError('--restore-best requires the same --ple setting as the checkpoint')
        if best_index is not None:
            sig = best_state['signature']
            if (sig.get('snapshots') != local_files
                    or (not local_files and (sig.get('model'), sig.get('revision')) != (args.model, args.revision))
                    or sig.get('template_sha256') != lineage.template_hash(tokenizer)):
                raise ValueError('PLE best checkpoint requires the same model, revision and tokenizer')
            if sig.get('architecture') != settings:
                raise ValueError('PLE best checkpoint requires the same model architecture and Loop layout')
    if getattr(args, 'ple', False):
        if lead and best_index is None and not args.resume and not (parent and parent.get('ple')):
            print('Building exact PLE bigram/trigram keys from the training split', flush=True)
        args._kai_ple_index = ple_config.resolve(args, train, tokenizer, parent, group, best_index=best_index)
    torch.manual_seed(args.seed)
    model = create_model(args, dtype, device, hardware)
    from . import mp_pipeline

    mp_pipeline.configure(model, args, hardware)
    if parent:
        full.initialize(model, args.init_full, parent)
    if best_state is not None:
        # This is a fresh run initialized from weights only. It must not inherit the
        # best checkpoint's optimizer, scaler, data cursor, or resume signature.
        # Restore before FSDP2 wrapping so parameters are ordinary local tensors.
        _restore_best_weights(best_state, model)
        del best_state
    if sharded:
        from . import fsdp2
        fsdp2.wrap(model, device, group, dtype, args.fsdp_cpu_offload)
        hardware.update(
            sharded_parameters_per_rank=group.numbers(fsdp2.local_elements(model), device),
            fsdp_cpu_offload=args.fsdp_cpu_offload, compute_dtype=str(dtype).removeprefix('torch.'))
    if args.stage == 'qat':
        from . import qat
        scheme = qat.enable_full(model)
    args.pretrained_ple = (saved.get('optimizer_mix_ple_pretrained', False) if saved is not None else
                           bool(args.ple and (best_index is not None or (parent and parent.get('ple')))))
    optimizer = full.optimizer(model, args.learning_rate, args.optimizer,
                               mix_config=getattr(args, 'optimizer_mix', None), stage=args.stage,
                               pretrained_ple=args.pretrained_ple)
    if args.optimizer == 'mix':
        hardware['optimizer_groups'] = {g['kai_role']: dict(optimizer=g['kai_update'], weight_decay=g['weight_decay'],
                                                            peak_lr=g['kai_peak_lr'],
                                                            parameters=sum(p.numel() for p in g['params']))
                                        for g in optimizer.param_groups}
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    pad = tokenizer.pad_token_id
    distribution = 'fsdp2' if sharded else 'ddp'
    if group:
        hardware.update(distribution=distribution, backend=group.backend, world_size=world)
    # Local snapshots can be replaced without changing their path. Bind resumes to
    # their actual weights and tokenizer as well as the train and validation checksums.
    signature = dict(stage=args.stage, parent=parent, model=args.model, revision=args.revision, dtype=str(dtype), snapshots=local_files,
                     source_sha256={Path(f).name: prepare_sft.file_hash(Path(f))
                                    for f in (__file__, qwen.__file__, data_cache.__file__, validation_sampling.__file__)},
                     template_sha256=lineage.template_hash(tokenizer),
                     data=splits, seed=args.seed, batch_size=args.batch_size,
                     gradient_accumulation=args.gradient_accumulation, method='full',
                     data_lineage=dict(
                         prepared_manifest_sha256=prepare_sft.file_hash(args.train.parent / 'manifest.json'),
                         studio=manifest.get('studio'),
                         studio_exports=[source['studio_export'] for source in manifest['sources']
                                         if 'studio_export' in source]),
                     lr=args.learning_rate, attention_backend=hardware['attention_backend'],
                     gdn_kernel_packages=hardware.get('gdn_kernel_packages', {}))
    if batching_policy is not None:
        from . import plan_storage, token_batching as batching_module, variable

        signature['batching'] = batching_policy.record()
        for module in (variable, plan_storage, batching_module):
            path = Path(module.__file__)
            signature['source_sha256'][path.name] = prepare_sft.file_hash(path)
        if batching_policy.packing:
            from kai_model import varlen

            signature['source_sha256']['varlen.py'] = prepare_sft.file_hash(Path(varlen.__file__))
            signature['packed_execution'] = varlen.describe(model)
    if getattr(model, '_kai_mp_pipeline', None) is not None:
        signature['mp_pipeline'] = hardware['mp_pipeline']
        signature['source_sha256']['mp_pipeline.py'] = prepare_sft.file_hash(Path(mp_pipeline.__file__))
        if settings['architecture'] == 'dualloop':
            from . import mp_dual

            signature['source_sha256']['mp_dual.py'] = prepare_sft.file_hash(Path(mp_dual.__file__))
    if device.type == 'cuda':
        from . import acceleration
        signature.update(acceleration.gdn_signature(hardware))
        signature['source_sha256']['acceleration.py'] = prepare_sft.file_hash(Path(acceleration.__file__))
        if args.mixed_precision is not None or args.tf32 is not None:
            signature['tf32'] = hardware['tf32']
            signature['source_sha256']['precision.py'] = prepare_sft.file_hash(Path(precision.__file__))
    signature.update(full.signature(args))
    if args.validation_config_obj is not None:
        signature['validation'] = dict(
            config=args.validation_config_obj.to_dict(),
            eval_batch_size=args.eval_batch_size,
            max_length=args.max_length,
            datasets={name: dict(fingerprint=dataset.fingerprint,
                                 source_fingerprint=dataset.source_fingerprint,
                                 kind=dataset.kind, role=dataset.role, rows=len(dataset),
                                 supervised_tokens=dataset.supervised_tokens())
                      for name, dataset in validation_datasets.items()})
        signature['source_sha256'].update(validation_source_hashes())
        if args.validation_config_obj.padding_free:
            from . import plan_storage, variable
            from kai_model import varlen

            for module in (variable, plan_storage, varlen):
                path = Path(module.__file__)
                signature['source_sha256'][path.name] = prepare_sft.file_hash(path)
            signature['packed_execution'] = varlen.describe(model)
    from kai_model import projection

    if args.linear_ce:
        signature['linear_ce'] = args.linear_ce
    for module in (projection, loss_config):
        path = Path(module.__file__)
        signature['source_sha256'][path.name] = prepare_sft.file_hash(path)
    if hardware.get('muon_compute_dtype') == 'fp32':
        from . import muon_precision

        signature['muon_compute_dtype'] = 'fp32'
        signature['source_sha256']['muon_precision.py'] = prepare_sft.file_hash(Path(muon_precision.__file__))
    wsd.record(signature, schedule)
    if getattr(args, '_kai_ple_index', None) is not None:
        from kai_model import ple

        for module in (ple, ple_config):
            signature['source_sha256'][Path(module.__file__).name] = prepare_sft.file_hash(Path(module.__file__))
    if getattr(args, 'mtp', False):
        from kai_model import mtp
        signature['source_sha256']['mtp.py'] = prepare_sft.file_hash(Path(mtp.__file__))
        if signature['mtp'].get('sampling'):
            signature['source_sha256']['mtp_config.py'] = prepare_sft.file_hash(Path(mtp_config.__file__))
    signature['source_sha256']['full.py'] = prepare_sft.file_hash(Path(full.__file__))
    if args.optimizer == 'muon':
        from . import optimizers
        signature['source_sha256']['optimizers.py'] = prepare_sft.file_hash(Path(optimizers.__file__))
    if args.optimizer in ('lion', 'mix'):
        from . import lion
        signature['source_sha256']['lion.py'] = prepare_sft.file_hash(Path(lion.__file__))
    if args.optimizer == 'mix':
        from . import mixed_optimizer

        for module in (mixed_optimizer, optimizer_mix, wsd, wsd.lr_schedule):
            path = Path(module.__file__)
            signature['source_sha256'][path.name] = prepare_sft.file_hash(path)
    if args.device == 'tpu':
        from . import tpu_full
        signature['source_sha256']['tpu_full.py'] = prepare_sft.file_hash(Path(tpu_full.__file__))
    if args.stage == 'qat':
        signature['quantization'] = scheme
        signature['source_sha256']['qat.py'] = prepare_sft.file_hash(Path(qat.__file__))
    if args.stage == 'cpt':
        signature['max_length'] = args.max_length
        signature['source_sha256']['cpt.py'] = prepare_sft.file_hash(Path(cpt.__file__))
        signature['source_sha256']['cpt_tokens.py'] = prepare_sft.file_hash(Path(cpt_tokens.__file__))
    from kai_model import architecture, architecture_config, forward

    signature['architecture'] = settings
    signature['source_sha256'].update(
        {Path(f).name: prepare_sft.file_hash(Path(f))
         for f in (architecture.__file__, architecture_config.__file__, forward.__file__)})
    if settings.get('loop_lora'):
        from kai_model import loop_lora

        signature['source_sha256']['loop_lora.py'] = prepare_sft.file_hash(Path(loop_lora.__file__))
    if settings.get('s0'):
        from kai_model import s0

        signature['source_sha256']['s0.py'] = prepare_sft.file_hash(Path(s0.__file__))
    if settings.get('block_attnres'):
        from kai_model import block_attnres

        signature['source_sha256']['block_attnres.py'] = prepare_sft.file_hash(Path(block_attnres.__file__))
    if settings.get('gated_residual'):
        from kai_model import gated_residual

        signature['source_sha256']['gated_residual.py'] = prepare_sft.file_hash(Path(gated_residual.__file__))
    if settings['architecture'] == 'dualloop':
        from kai_model import dual_loop, loop_cache

        signature['source_sha256'].update(
            {Path(f).name: prepare_sft.file_hash(Path(f)) for f in (dual_loop.__file__, loop_cache.__file__)})
    if group:
        signature.update(distribution=distribution, world_size=world)
        signature['source_sha256']['distributed.py'] = prepare_sft.file_hash(Path(distributed.__file__))
        if sharded:
            signature['fsdp_cpu_offload'] = args.fsdp_cpu_offload
            signature['source_sha256']['fsdp2.py'] = prepare_sft.file_hash(Path(fsdp2.__file__))
            if args.optimizer in ('adafactor', 'muon', 'mix'):
                from . import fsdp_optimizers

                signature['source_sha256']['fsdp_optimizers.py'] = prepare_sft.file_hash(Path(fsdp_optimizers.__file__))
    tracking = {} if lead else None
    cursor = {}
    start = resume(args.resume, signature, model, optimizer, scaler, extra=cursor,
                   tracking=tracking, lead=lead) if args.resume else 0
    # Legacy checkpoints had no skipped attempts, so their data cursor equals the optimizer step.
    start_attempt = cursor.get('attempt', start) if args.resume else 0
    start_streak = cursor.get('consecutive_bad_batches', 0)
    if (type(start) is not int or type(start_attempt) is not int or
            not 0 <= start <= start_attempt or start_attempt > attempt_limit or
            type(start_streak) is not int or not 0 <= start_streak <= start_attempt - start):
        raise ValueError('Invalid checkpoint progress cursor')
    wrapper = model if sharded else group.wrap(model, device) if group else None
    out = args.output
    validation_engine = None
    if args.validation_config_obj is not None:
        from .validation.distributed import ValidationDistribution
        from .validation.engine import ValidationEngine

        distribution = ValidationDistribution.from_training(
            group=group, sharded=sharded, parallelism=getattr(args, 'parallelism', None), device=device)
        validation_state = cursor.get('validation')
        if validation_state is None and cursor.get('tokens_seen') is not None:
            validation_state = {'tokens_seen': cursor['tokens_seen']}
        validation_engine = ValidationEngine(
            args.validation_config_obj, validation_datasets, model=wrapper or model, pad=pad, device=device,
            distribution=distribution, output=out, state=validation_state,
            quick_steps=args.eval_every if isinstance(args.eval_every, int) else None,
            full_steps=0 if args.eval_every == 0 else None, batch_size=args.eval_batch_size,
            schedule_explicit=bool(getattr(args, '_eval_every_explicit', False)))
    effective_eval_every = (effective_validation_eval_every(validation_engine.scheduler)
                            if validation_engine is not None else args.eval_every)
    effective_eval_interval = effective_eval_every if isinstance(effective_eval_every, int) else None
    at_stop = start_attempt >= attempt_limit or start >= stop
    from .timebox import finalization_mode
    local_error = None
    try:
        finalize_only = finalization_mode(args, cursor, at_stop)
    except ValueError as error:
        local_error, finalize_only = error, False
    if group:
        # All ranks must take the same branch even if a local receipt is missing or stale.
        modes = group.numbers(-1 if local_error else int(finalize_only), device)
        if -1 in modes or len(set(modes)) != 1:
            if local_error:
                raise local_error
            raise ValueError('Distributed checkpoint finalization state mismatch')
        finalize_only = bool(modes[0])
    elif local_error:
        raise local_error
    monitor = wandb_monitor.Monitor()
    resume_best_error = None
    resume_best = validation_engine is not None and validation_engine.best_step is not None and args.resume
    if lead:
        out.mkdir(parents=True)
        if resume_best:
            try:
                source_best = args.resume.parent / 'checkpoint.best.pt'
                if not source_best.is_file() and not previous_checkpoint(source_best).is_file():
                    raise ValueError('Checkpoint records a best model but checkpoint.best.pt is missing')

                best_path, best_state, _ = _resolve_best_checkpoint(source_best)
                expected_loss = (validation_engine.best_result.target.loss
                                 if validation_engine.best_result is not None
                                 and validation_engine.best_result.target is not None else None)
                verify_best_checkpoint(best_path, step=validation_engine.best_step, loss=expected_loss,
                                       signature=signature, require_optimizer=True)
                best_extra = best_state.get('extra') or {}
                if best_extra.get('best_score') != validation_engine.best_score:
                    raise ValueError('Best checkpoint score does not match validation resume state')
                destination_best = out / 'checkpoint.best.pt'
                if best_path.resolve() != destination_best.resolve():
                    _copy_best_checkpoint(best_path, destination_best)
            except Exception as error:
                resume_best_error = error
    if resume_best:
        _synchronize_rank_error(group, device, resume_best_error)
    if lead:
        monitor = wandb_monitor.start(args, out, args.stage, tracking.get('wandb'), stack)
    info = dict(signature=signature, hardware=hardware, start_step=start, stop_step=stop,
                start_attempt=start_attempt, attempt_limit=attempt_limit, finalize_only=finalize_only,
                start_consecutive_bad_batches=start_streak, bad_batch_policy=policy,
                epochs=args.epochs, max_length=args.max_length, manifest=manifest,
                eval_every=effective_eval_every, requested_eval_every=args.eval_every,
                eval_every_interval=effective_eval_interval, save_best=args.save_best,
                keep_best_previous=getattr(args, 'keep_best_previous', False),
                best_loss_ema=getattr(args, 'best_loss_ema', 0.),
                calibration_method=getattr(args, 'calibration_method', 'median'),
                eval_batch_size=args.eval_batch_size,
                **({'validation_config': args.validation_config_obj.to_dict()} if validation_engine is not None else {}),
                **restore_info,
                versions={name: version(name) for name in ('torch', 'transformers', 'accelerate')})
    if budget:
        info['budget'] = budget.info()
    if batching_policy is not None:
        info['batching'] = batching_policy.record()
        info['batching_metrics'] = token_batching.epoch_metrics(plan_for_epoch(0))
    if backup_repo:
        info['hf_backup_repo'] = backup_repo
    if monitor.identity is not None:
        info['wandb'] = monitor.identity
    if lead:
        write_json(out / 'run.json', info)
        print(json.dumps(hardware), flush=True)
    # DDP validates only on the unwrapped rank-0 replica. FSDP2 validation
    # requires every rank to enter the same collectives and forward batches.
    step, attempt, tokens, longest_update, saved = start, start_attempt, 0, 0., None
    valid_tokens = 0
    streak = start_streak
    last_failure = None
    validation_seconds_total = 0.
    validation_tokens_this_run = 0
    training_seconds_total = 0.
    checkpoint_seconds_total = 0.
    validation_deferred_total = 0
    best_checkpoint_deferred = False
    validation_tokens = token_count(valid)
    calibration_updates = []
    calibration_validation_seconds = []
    calibration_resolved = False
    calibration_recalibrated = False

    def done():
        return attempt >= attempt_limit or step >= stop

    def save_checkpoint(path, *, published=False):
        nonlocal saved, checkpoint_seconds_estimate, checkpoint_seconds_total
        if not (lead or sharded):
            return 0.
        source_phase = cursor.get('phase')
        eligible = step > start or (finalize_only and step > 0
                                    and source_phase in (None, 'finalize', 'publish'))
        if published and not eligible:
            raise RuntimeError('Refusing to publish a checkpoint without a successful optimizer update')
        phase = ('publish' if published else
                 'finalize' if done() and eligible else
                 'no_updates' if done() else 'train')
        extra = dict(cursor, attempt=attempt, consecutive_bad_batches=streak, phase=phase)
        if validation_engine is not None:
            extra['validation'] = validation_engine.state_dict()
            extra['tokens_seen'] = validation_engine.tokens_seen
        started = perf_counter()
        try:
            checkpoint(path, signature, step, model, optimizer, scaler,
                       extra=extra, wandb=monitor.identity, lead=lead)
        finally:
            elapsed = perf_counter() - started
            if lead:
                checkpoint_seconds_total += elapsed
                checkpoint_seconds_estimate = max(checkpoint_seconds_estimate, elapsed)
        saved = (step, attempt, phase)
        return elapsed if lead else 0.

    def save_for_attempt(successful):
        if done() or (successful and step % args.save_every == 0):
            return save_checkpoint(out / 'checkpoint.pt')
        return 0.

    # Legacy best state is local to each output run. The opt-in validation
    # engine persists its protocol, constraints and score for exact resume.
    if validation_engine is None:
        cursor.pop('best_validation_loss', None)
        cursor.pop('best_step', None)
        cursor.pop('best_score', None)
    best_loss = (validation_engine.best_result.target.loss
                 if validation_engine is not None and validation_engine.best_result is not None
                 and validation_engine.best_result.target is not None else None)
    best_step = validation_engine.best_step if validation_engine is not None else None
    best_score = validation_engine.best_score if validation_engine is not None else None
    smoothed_loss = None

    def record_validation_score(validation_loss):
        nonlocal smoothed_loss
        if validation_loss is None:
            return None
        smoothed_loss = smoothed_validation_score(
            smoothed_loss, validation_loss, getattr(args, 'best_loss_ema', 0.))
        return smoothed_loss

    def save_best_checkpoint(validation_step, validation_loss, validation_score, *, phase,
                             validation_result=None, selection_mode='min'):
        nonlocal best_loss, best_step, best_score, checkpoint_seconds_estimate, checkpoint_seconds_total
        if not args.save_best or validation_loss is None:
            return 0.
        improved = (best_score is None or
                    (validation_score > best_score if selection_mode == 'max'
                     else validation_score < best_score))
        if best_score is not None and not improved:
            return 0.
        extra = dict(cursor, attempt=attempt, consecutive_bad_batches=streak, phase=phase,
                     best_validation_loss=validation_loss, best_step=validation_step,
                     best_score=validation_score)
        if validation_engine is not None and validation_result is not None:
            # A best checkpoint is independently resumable. Persist the engine
            # state with this candidate promoted before the atomic write; the
            # in-memory promotion below still happens only after verification.
            validation_state = validation_engine.state_dict()
            validation_state.update(best_score=validation_score, best_step=validation_step,
                                    best_result=validation_result.to_dict())
            extra.update(validation=validation_state, tokens_seen=validation_engine.tokens_seen)
        path = out / 'checkpoint.best.pt'
        local_error = None
        best_started = perf_counter()
        if lead:
            metadata_path = best_metadata_path(path)
            keep_previous = getattr(args, 'keep_best_previous', False)
            rotated = keep_previous and path.exists()
            previous_metadata = None
            previous_identity = None
            rotated_metadata = None
            gather_entered = False
            mutation_started = False
            try:
                # Read the old pair before the FSDP2 gather, but defer any error
                # until after the collective so non-leads cannot be stranded.
                previous_metadata = _read_best_metadata(path) if path.exists() else None
                previous_identity = _checkpoint_identity(path) if rotated else None
                if rotated:
                    try:
                        rotated_metadata = _read_best_metadata(previous_checkpoint(path))
                    except ValueError:
                        rotated_metadata = None
                # Rotate/remove the old sidecar before replacing its checkpoint.
                # A crash then leaves either a valid legacy checkpoint or a valid
                # rotated pair, never new bytes paired with an old checksum.
                mutation_started = True
                if rotated:
                    _rotate_best_metadata(path)
                elif metadata_path.exists():
                    metadata_path.unlink()
                    _fsync_directory(out)
                gather_entered = True
                checkpoint(path, signature, validation_step, model, optimizer, scaler,
                           extra=extra, wandb=monitor.identity, lead=lead, rotate=keep_previous)
                _, digest, size = verify_best_checkpoint(
                    path, step=validation_step, loss=validation_loss, phase=phase,
                    signature=signature, require_optimizer=True, check_sidecar=False)
                write_json(metadata_path, dict(format=BEST_CHECKPOINT_FORMAT, sha256=digest, bytes=size,
                                               step=validation_step, loss=validation_loss,
                                               score=validation_score, phase=phase))
            except Exception as error:
                # Never advertise a best score for an unverified write. Restore
                # the last verified pair before broadcasting the failure.
                try:
                    if mutation_started:
                        if rotated:
                            if _checkpoint_identity(path) == previous_identity:
                                _restore_best_metadata(path, previous_metadata)
                                _restore_best_metadata(previous_checkpoint(path), rotated_metadata)
                            elif (previous_checkpoint(path).is_file() or best_metadata_path(
                                    previous_checkpoint(path)).is_file()):
                                _restore_best_previous(path)
                        elif not rotated:
                            if previous_metadata is not None and path.is_file():
                                try:
                                    _, old_digest, old_size = verify_best_checkpoint(path, check_sidecar=False)
                                except ValueError:
                                    pass
                                else:
                                    if (old_digest == previous_metadata['sha256']
                                            and old_size == previous_metadata['bytes']):
                                        write_json(metadata_path, previous_metadata)
                            if metadata_path.exists() and previous_metadata is None:
                                metadata_path.unlink()
                except Exception as rollback_error:
                    error = rollback_error
                local_error = error
                if sharded and not gather_entered:
                    # Preflight failed before rank 0 entered portable_state().
                    # Join the single gather already waiting on non-lead ranks.
                    try:
                        from .fsdp2 import portable_state

                        portable_state(model, optimizer, lead=True)
                    except Exception as gather_error:
                        local_error = gather_error
        elif sharded:
            # Every FSDP2 rank must enter portable_state() collectives, even though
            # only rank 0 writes and verifies files. Commit state only after the
            # rank-0 write has been synchronized as successful.
            try:
                checkpoint(path, signature, validation_step, model, optimizer, scaler,
                           extra=extra, wandb=monitor.identity, lead=False, rotate=False)
            except Exception as error:
                local_error = error
        # DDP non-leads skip file ownership but still wait here. No rank may enter
        # the next training collective while rank 0 is aborting a failed write.
        message = _synchronize_rank_error(group, device, local_error)
        if message is not None:
            if group is None:
                raise local_error
            raise RuntimeError(f"Distributed checkpoint operation failed: {message}")
        if lead:
            # Include post-write hashing/loading, sidecar publication, synchronization
            # and any rollback in both the timebox estimate and reported overhead.
            best_elapsed = perf_counter() - best_started
            checkpoint_seconds_total += best_elapsed
            checkpoint_seconds_estimate = max(checkpoint_seconds_estimate, best_elapsed)
        cursor.update(best_validation_loss=validation_loss, best_step=validation_step,
                      best_score=validation_score)
        best_loss, best_step, best_score = validation_loss, validation_step, validation_score
        if validation_engine is not None and validation_result is not None:
            validation_engine.commit_best(validation_result, validation_score)
        return best_elapsed if lead else 0.

    def best_write_deferred_by_budget():
        if budget is None:
            return False
        # Before the first completed checkpoint write there is no trustworthy
        # duration estimate. Defer optionally rather than guessing and risking
        # the upload reserve; the collective still keeps every rank aligned.
        estimate = checkpoint_seconds_estimate if checkpoint_seconds_estimate > 0 else math.inf
        return budget.requested(group, device, estimate=estimate)

    def synchronize_validation(value, seconds):
        if not group:
            return value, seconds
        # DDP validates only on rank 0; FSDP2 validates on every rank. Broadcast the
        # authoritative loss and slowest-rank duration so scheduling, calibration,
        # metrics, and best selection make the same decision on every worker.
        import torch.distributed as dist

        shared = torch.tensor([value is not None, value if value is not None else 0.,
                               seconds if seconds is not None else 0.],
                              dtype=torch.float64, device=device)
        dist.broadcast(shared, src=0)
        if sharded:
            duration = torch.tensor([seconds if seconds is not None else 0.],
                                    dtype=torch.float64, device=device)
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
            shared[2] = duration[0]
        return (float(shared[1]) if shared[0].item() else None), float(shared[2])

    def resolve_auto_interval(*, validation_seconds):
        nonlocal eval_every, calibration_resolved, calibration_recalibrated
        if not auto_eval_every or len(calibration_updates) < AUTO_CALIBRATION_UPDATES:
            return False
        update_seconds = calibration_seconds(
            calibration_updates, getattr(args, 'calibration_method', 'median'))
        proposed = (automatic_validation_interval(validation_seconds, update_seconds)
                    if lead else 0)
        if group:
            # DDP and FSDP2 ranks must agree on the schedule. In particular, an
            # FSDP2 rank must not skip a validation collective chosen by rank 0.
            import torch.distributed as dist

            shared = torch.tensor([proposed], dtype=torch.int64, device=device)
            dist.broadcast(shared, src=0)
            eval_every = int(shared.item())
        else:
            eval_every = proposed
        if not calibration_resolved:
            calibration_resolved = True
        else:
            calibration_recalibrated = True
        if lead:
            write_json(out / 'run.json', dict(
                info, eval_every_interval=eval_every,
                calibration=dict(
                    method=getattr(args, 'calibration_method', 'median'),
                    update_count=len(calibration_updates),
                    update_seconds=list(calibration_updates),
                    update_estimate=update_seconds,
                    validation_seconds=list(calibration_validation_seconds),
                    resolved=calibration_resolved, recalibrated=calibration_recalibrated)))
        return True

    def pause_if_due(estimate=0.):
        if done():
            return False  # Terminal no-update handlers must run; never upload them as paused work.
        if not budget or not budget.requested(group, device, estimate=estimate):
            return False
        if lead or sharded:
            # DDP can leave non-leads immediately because rank 0 owns a complete
            # replica. FSDP2 must gather its sharded state on every rank; Budget
            # keeps the workers alive through rank-0 publication and synchronizes
            # upload failures. Checkpoint-collective failures close the group so
            # peers fail instead of hanging in mismatched collectives.
            budget.pause(out, start, step, save_checkpoint,
                         already_saved=saved == (step, attempt, 'train'),
                         group=group if sharded else None)
        return True

    requested_eval_every = args.eval_every
    # Auto scheduling stays pending until three successful updates provide a
    # stable update-time sample. None cannot accidentally satisfy a modulo test.
    eval_every = None if requested_eval_every == 'auto' else requested_eval_every
    auto_eval_every = requested_eval_every == 'auto' and validation_engine is None

    def run_engine_validation(level, step, *, validation_budget=budget, train_loss=None):
        if validation_engine is None:
            return None
        from .validation.executor import ValidationInterrupted

        try:
            return validation_engine.run(level, step=step, budget=validation_budget, train_loss=train_loss)
        except ValidationInterrupted:
            # The engine never appended history or published a partial result.
            return None

    def save_engine_best(result, *, phase):
        if validation_engine is None or result is None or result.level != 'full' or not args.save_best:
            return 0., False, None
        decision = validation_engine.selection_decision(result, best_score=best_score)
        if not decision.eligible or not decision.improved:
            return 0., False, decision
        # An improving Full result is the only copy of these weights. Deferring
        # it while training continues would permanently lose the best model when
        # a later result is worse, so publish the candidate before the next update.
        score = decision.score
        elapsed = save_best_checkpoint(
            result.step, result.target.loss, score, phase=phase, validation_result=result,
            selection_mode=validation_engine.config.selection.mode)
        return elapsed, False, decision

    initial_validation_seconds = None
    before = None
    if not finalize_only:
        if pause_if_due():
            return
        if validation_engine is not None:
            baseline_level = 'full' if validation_engine.config.baseline_full else 'quick'
            initial_run = None
            restored_baseline = validation_engine.baselines.get(baseline_level) if args.resume else None
            if restored_baseline is not None:
                before = restored_baseline.target.loss
                initial_validation_seconds = 0.
                validation_tokens = restored_baseline.total_tokens
            else:
                initial_run = run_engine_validation(baseline_level, start)
            if initial_run is None and restored_baseline is None:
                before, initial_validation_seconds = None, None
            elif initial_run is not None:
                before = initial_run.result.target.loss
                initial_validation_seconds = initial_run.result.seconds
                validation_tokens = initial_run.result.total_tokens
                validation_tokens_this_run += validation_tokens
                if lead:
                    print(initial_run.text, flush=True)
        else:
            validation_started = perf_counter()
            before = validate(model, valid, args.batch_size, pad, device, budget=budget,
                              group=group if sharded else None) if lead or sharded else None
            validation_elapsed = perf_counter() - validation_started if lead or sharded else None
            before, initial_validation_seconds = synchronize_validation(before, validation_elapsed)
            if initial_validation_seconds is not None:
                calibration_validation_seconds.append(initial_validation_seconds)
        validation_seconds_total += initial_validation_seconds or 0.
        if pause_if_due():
            return
        if lead:
            initial_row = dict(step=start, validation_loss=before,
                               validation_seconds=initial_validation_seconds,
                               validation_tokens=validation_tokens,
                               validation_kind='initial')
            if initial_validation_seconds and initial_validation_seconds > 0:
                initial_row['validation_tokens_per_second'] = validation_tokens / initial_validation_seconds
            if validation_engine is not None and initial_run is not None:
                initial_row['validation_datasets'] = {
                    name: item.loss for name, item in initial_run.result.datasets.items()}
                initial_row['validation_level'] = initial_run.result.level
            print(json.dumps(initial_row), flush=True)
            monitor.mark(validation_loss_before=before,
                         validation_seconds_initial=initial_validation_seconds,
                         validation_tokens=validation_tokens)
    with ((out / 'metrics.jsonl').open('x', encoding='utf-8') if lead else open(os.devnull, 'w')) as log:
        if finalize_only:
            row = dict(finalize_only=True, step=step, attempt=attempt)
            print(json.dumps(row), file=log, flush=True)
            if lead:
                print(json.dumps(row), flush=True)
        for epoch in range(start_attempt // steps_per_epoch, args.epochs):
            if batching_policy is None:
                rows = list(range(len(train)))
                random.Random(args.seed + epoch).shuffle(rows)
                prepared = enumerate(batches(rows, group_size))
            else:
                plan = plan_for_epoch(epoch)
                prepared = ((group_index, plan.group_indices(group_index))
                            for group_index in range(len(plan)))
            for index, indices in prepared:
                if done():
                    break
                if epoch * steps_per_epoch + index < attempt:
                    continue
                if pause_if_due(longest_update):
                    return
                t0 = perf_counter()
                parallel = None
                rank_metrics = None
                if batching_policy is not None:
                    plan = plan_for_epoch(epoch)
                    rank_metrics = plan.metrics(index)
                if group:
                    # Shard before reading rows. With an uneven tail every rank still runs the same
                    # number of backwards, but only real examples enter the token denominator.
                    if batching_policy is None:
                        micro = args.batch_size
                        offset = group.rank * micro
                        examples = [[train[i] for i in batch[offset:offset+micro]]
                                    for batch in batches(indices, world * micro)]
                    else:
                        examples = token_batching.materialize_group(plan, train, index, group.rank)
                        local_count = len(examples)
                        counts = group.numbers(local_count, device)
                        examples.extend([None] * (max(counts) - local_count))
                    rank_tokens = group.numbers(sum(token_count(batch) for batch in examples), device)
                    n = sum(rank_tokens)
                    if batching_policy is None:
                        fallback = train[indices[0]]
                    else:
                        fallback = (token_batching.fallback_batch(plan, train)
                                    if any(batch is None for batch in examples) else None)
                    parallel = (group, wrapper, n, fallback)
                else:
                    if batching_policy is None:
                        examples = [train[i] for i in indices]
                    else:
                        examples = token_batching.materialize(
                            train, plan.group_bins(index), packing=plan.packing)
                    n = token_count(examples)
                apply_schedule = optimizer_mix.apply_schedule if args.optimizer == 'mix' else wsd.apply
                lr_metrics = apply_schedule(optimizer, args.learning_rate, schedule, step)
                mtp_depth = mtp_config.sample_depth(args, step)
                objectives = {} if mtp_depth is not None else None
                try:
                    loss, norm = update(model, optimizer, scaler, examples,
                                        1 if batching_policy is not None else args.batch_size,
                                        pad, device, parallel=parallel, loss_metrics=objectives,
                                        mtp_depth=mtp_depth)
                except NonFiniteLoss as error:
                    # Never change weights, the LR schedule, or MTP depth on a failed update.
                    # Only explicitly permitted skips advance the dataset cursor.
                    next_attempt, next_streak = attempt + 1, streak + 1
                    stop_reason = bad_batch_stop(policy, step, next_attempt, next_streak)
                    failure = dict(attempt=next_attempt, step=step, next_optimizer_step=step + 1,
                                   epoch=epoch + 1, reason=str(error), supervised_tokens=n,
                                   prepared_indices=indices, index_kind='cpt_window' if kind == 'cpt' else 'prepared_example',
                                   learning_rate=lr_metrics.get('learning_rate', args.learning_rate),
                                   mtp_depth=mtp_depth, consecutive_bad_batches=next_streak,
                                   non_finite_parameters=non_finite_gradients(model, group=group, device=device))
                    last_failure = failure
                    full.zero_grad(model, optimizer)
                    seconds = perf_counter() - t0
                    longest_update = max(longest_update, seconds)
                    if stop_reason:
                        failure.update(stop_reason=stop_reason, checkpoint_attempt=attempt,
                                       skipped_batches_total=attempt - step, bad_batch_policy=policy)
                        if lead:
                            write_json(out / 'failure.json', failure)
                            monitor.mark(failure_reason=stop_reason, skipped_batches_total=attempt - step,
                                         optimizer_step=step, attempt=attempt)
                        # Persist the latest successful state, but deliberately do not consume
                        # the offending attempt; it may be retried after investigating the cause.
                        if saved != (step, attempt, 'train'):
                            save_checkpoint(out / 'checkpoint.pt')
                        raise NonFiniteLoss(
                            f'{error} at attempt {next_attempt} (next optimizer step {step + 1}); '
                            f'{stop_reason}. No optimizer step was applied. '
                            f'Checkpoint: {out / "checkpoint.pt"}. Details: {out / "failure.json"}. ' +
                            ('Investigate the non-finite loss/gradient before resuming.' if policy['enabled'] else
                             'Investigate the cause, or explicitly opt in to --skip-bad-batch.')
                            ) from error
                    attempt, streak = next_attempt, next_streak
                    row = dict(seconds=seconds, skipped=True, skipped_batches_total=attempt-step, **failure)
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
                    if lead:
                        print(json.dumps(row), flush=True)
                        monitor.log(row)
                    save_for_attempt(False)
                    if done():
                        break
                    if pause_if_due():
                        return
                    continue
                seconds = perf_counter() - t0
                if group:
                    # Calibration and ETA must use the slowest worker, not a
                    # potentially faster rank-0 replica.
                    import torch.distributed as dist

                    shared_seconds = torch.tensor([seconds], dtype=torch.float64, device=device)
                    dist.all_reduce(shared_seconds, op=dist.ReduceOp.MAX)
                    seconds = float(shared_seconds[0])
                training_seconds_total += seconds
                longest_update = max(longest_update, seconds)
                attempt += 1
                step += 1
                streak = 0
                tokens += n
                if validation_engine is not None:
                    validation_engine.advance(n)
                    validation_engine.observe_update(seconds, n)
                if rank_metrics is not None:
                    valid_tokens += rank_metrics['valid_tokens']
                row = dict(step=step, attempt=attempt, epoch=epoch + 1, loss=loss, grad_norm=norm,
                           skipped_batches_total=attempt-step, consecutive_bad_batches=streak,
                           supervised_tokens=n, seconds=seconds, supervised_tokens_per_second=n / seconds)
                if rank_metrics is not None:
                    row.update({key: value for key, value in rank_metrics.items()
                                if key != 'supervised_tokens'})
                    row['valid_tokens_per_second'] = rank_metrics['valid_tokens'] / seconds
                    if rank_metrics['rank_workload_difference'] is not None:
                        row['rank_workload_difference'] = rank_metrics['rank_workload_difference']
                row.update(lr_metrics)
                if objectives is not None:
                    row.update(objectives)
                if group:
                    row['supervised_tokens_per_rank'] = rank_tokens
                if device.type == 'tpu':
                    row['peak_allocated_tpu_bytes'] = torch.accelerator.max_memory_allocated()
                if device.type == 'cuda':
                    row['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
                    if group:
                        row['peak_allocated_per_gpu'] = group.numbers(row['peak_allocated_bytes'], device)
                    else:
                        row['peak_allocated_per_gpu'] = full.peaks(hardware)
                # Keep the normal save schedule, but make a due save durable before
                # optional validation can fail or hit the time budget.
                checkpoint_elapsed = save_for_attempt(True)
                if auto_eval_every:
                    calibration_updates.append(seconds)
                    update_estimate = calibration_seconds(
                        calibration_updates, getattr(args, 'calibration_method', 'median'))
                    row.update(calibration_update_count=len(calibration_updates),
                               calibration_update_estimate=update_estimate,
                               calibration_method=getattr(args, 'calibration_method', 'median'),
                               calibration_complete=len(calibration_updates) >= AUTO_CALIBRATION_UPDATES)
                    if len(calibration_updates) <= AUTO_CALIBRATION_UPDATES:
                        row.update(calibration_update_seconds=list(calibration_updates),
                                   calibration_validation_seconds=list(calibration_validation_seconds))
                    if len(calibration_updates) == AUTO_CALIBRATION_UPDATES:
                        resolve_auto_interval(validation_seconds=calibration_seconds(
                            calibration_validation_seconds, getattr(args, 'calibration_method', 'median')))
                        row['eval_every_interval'] = eval_every
                periodic_loss = None
                periodic_seconds = None
                periodic_result = None
                periodic_level = None
                validation_deferred = False
                if validation_engine is not None:
                    average_tokens = validation_engine.scheduler.update_tokens_ema or n
                    remaining_tokens = max(0, int((stop - step) * average_tokens))
                    tokens_to_checkpoint = max(0, (args.save_every - step % args.save_every) * int(average_tokens))
                    full_due = (not done() and validation_engine.due(
                        'full', step=step, remaining_tokens=remaining_tokens,
                        tokens_to_checkpoint=tokens_to_checkpoint))
                    quick_due = (not done() and validation_engine.due(
                        'quick', step=step, remaining_tokens=remaining_tokens,
                        tokens_to_checkpoint=tokens_to_checkpoint))
                    periodic_due = full_due or quick_due
                    # When both levels are due, serve the one that has waited
                    # longer. Always choosing Quick starves Full under a fast
                    # Quick cadence (for example --eval-every 1).
                    if full_due and quick_due:
                        periodic_level = ('full' if step - validation_engine.scheduler.last_full_step
                                          >= step - validation_engine.scheduler.last_quick_step else 'quick')
                    else:
                        periodic_level = 'quick' if quick_due else 'full'
                else:
                    updates_this_run = step - start
                    schedule_step = updates_this_run if auto_eval_every else step
                    periodic_due = (not done() and isinstance(eval_every, int) and eval_every > 0
                                    and schedule_step % eval_every == 0)
                if periodic_due:
                    validation_estimate = max(
                        [item.seconds for item in validation_engine.history] if validation_engine is not None
                        else calibration_validation_seconds or [0.])
                    # This collective is intentionally outside any rank-local loss
                    # branch: every DDP/FSDP2 worker must make the same defer decision.
                    if budget and budget.requested(group, device, estimate=validation_estimate):
                        validation_deferred = True
                        validation_deferred_total += 1
                        row.update(validation_kind='periodic_deferred',
                                   validation_seconds_estimate=validation_estimate)
                    elif validation_engine is not None:
                        full.zero_grad(model, optimizer)
                        periodic_run = run_engine_validation(periodic_level, step, train_loss=loss)
                        if periodic_run is None:
                            row['validation_kind'] = 'periodic_incomplete'
                        else:
                            periodic_result = periodic_run.result
                            periodic_loss = periodic_result.target.loss
                            periodic_seconds = periodic_result.seconds
                            validation_tokens = periodic_result.total_tokens
                            validation_tokens_this_run += validation_tokens
                            validation_engine.mark(periodic_level, step=step)
                            row.update(validation_loss=periodic_loss,
                                       validation_kind='periodic_' + periodic_level,
                                       validation_level=periodic_level,
                                       validation_seconds=periodic_seconds,
                                       validation_tokens=validation_tokens,
                                       validation_datasets={name: item.loss
                                                            for name, item in periodic_result.datasets.items()},
                                       validation_issues=[issue.to_dict() for issue in periodic_run.issues])
                            if periodic_seconds and periodic_seconds > 0:
                                row['validation_tokens_per_second'] = validation_tokens / periodic_seconds
                            validation_seconds_total += periodic_seconds
                            if lead:
                                print(periodic_run.text, flush=True)
                            # A quick run may request an unscheduled full run. The
                            # quick result remains valid history; only the complete
                            # full result is eligible for best-checkpoint selection.
                            if periodic_level == 'quick' and not done() and validation_engine.quick_requests_full():
                                full_run = run_engine_validation('full', step, train_loss=loss)
                                if full_run is not None:
                                    periodic_result = full_run.result
                                    periodic_loss = full_run.result.target.loss
                                    periodic_seconds += full_run.result.seconds
                                    validation_tokens += full_run.result.total_tokens
                                    validation_tokens_this_run += full_run.result.total_tokens
                                    validation_engine.mark('full', step=step)
                                    row.update(validation_loss=periodic_loss,
                                               validation_kind='periodic_full_triggered',
                                               validation_level='full',
                                               validation_seconds=periodic_seconds,
                                               validation_tokens=validation_tokens,
                                               validation_datasets={name: item.loss
                                                                    for name, item in full_run.result.datasets.items()})
                                    validation_seconds_total += full_run.result.seconds
                                    if periodic_seconds and periodic_seconds > 0:
                                        row['validation_tokens_per_second'] = validation_tokens / periodic_seconds
                                    if lead:
                                        print(full_run.text, flush=True)
                    else:
                        # Match the gradient-free initial/final validation path. Besides
                        # lowering peak memory, this keeps auto calibration comparable.
                        full.zero_grad(model, optimizer)
                        if lead or sharded:
                            validation_started = perf_counter()
                            periodic_loss = validate(model, valid, args.batch_size, pad, device, budget=budget,
                                                     group=group if sharded else None)
                            validation_elapsed = perf_counter() - validation_started
                            periodic_loss, periodic_seconds = synchronize_validation(
                                periodic_loss, validation_elapsed)
                        else:
                            periodic_loss, periodic_seconds = synchronize_validation(None, None)
                        row['validation_seconds'] = periodic_seconds
                        row['validation_tokens'] = validation_tokens
                        if periodic_seconds and periodic_seconds > 0:
                            row['validation_tokens_per_second'] = validation_tokens / periodic_seconds
                        validation_seconds_total += periodic_seconds or 0.
                        if periodic_loss is None:
                            row['validation_kind'] = 'periodic_incomplete'
                        else:
                            row.update(validation_loss=periodic_loss, validation_kind='periodic')
                            if not calibration_recalibrated:
                                calibration_validation_seconds.append(periodic_seconds or 0.)
                                if auto_eval_every and calibration_resolved:
                                    resolve_auto_interval(validation_seconds=calibration_seconds(
                                        calibration_validation_seconds,
                                        getattr(args, 'calibration_method', 'median')))
                                    row.update(calibration_recalibrated=True,
                                               calibration_update_seconds=list(calibration_updates),
                                               calibration_validation_seconds=list(calibration_validation_seconds),
                                               eval_every_interval=eval_every)
                best_deferred = False
                best_decision = None
                best_elapsed = 0.
                if validation_engine is not None:
                    best_elapsed, best_deferred, best_decision = save_engine_best(
                        periodic_result, phase='train')
                    if best_decision is not None:
                        row['best_selection'] = best_decision.reason
                        row['best_constraint_violations'] = best_decision.violations
                else:
                    score = record_validation_score(periodic_loss) if periodic_loss is not None else None
                    if args.save_best and periodic_loss is not None:
                        best_deferred = best_write_deferred_by_budget()
                        if best_deferred:
                            best_checkpoint_deferred = True
                        row['best_checkpoint_deferred'] = best_deferred
                    if periodic_loss is not None and not best_deferred:
                        best_elapsed = save_best_checkpoint(step, periodic_loss, score, phase='train')
                if validation_engine is not None:
                    row['best_checkpoint_deferred'] = best_deferred
                row['checkpoint_seconds'] = checkpoint_elapsed + best_elapsed
                row['wall_seconds'] = perf_counter() - t0
                row['validation_overhead_seconds'] = periodic_seconds or 0.
                if row['wall_seconds'] > 0:
                    row['validation_overhead_fraction'] = row['validation_overhead_seconds'] / row['wall_seconds']
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                if lead:
                    print(json.dumps(row), flush=True)
                    monitor.log(row)
                if done():
                    break
                if pause_if_due():
                    return
            if done():
                break
    full.zero_grad(model, optimizer)
    if (step == start and not finalize_only) or (finalize_only and step == 0):
        # Preserve the data cursor for a later resume, but never publish a completed run with no real update.
        save_checkpoint(out / 'checkpoint.pt')
        if lead:
            write_json(out / 'failure.json', dict(
                reason='no_successful_updates', start_step=start, step=step,
                start_attempt=start_attempt, attempt=attempt,
                skipped_batches_this_run=attempt - start_attempt,
                skipped_batches_total=attempt-step, consecutive_bad_batches=streak,
                bad_batch_policy=policy, last_failure=last_failure))
            monitor.mark(failure_reason='no_successful_updates', skipped_batches_total=attempt-step,
                         optimizer_step=step, attempt=attempt)
        raise RuntimeError('No successful optimizer updates in this run; increase --epochs or --max-steps '
                           'after fixing the non-finite batches. See failure.json; no summary was published.')
    # Terminal validation is part of publication, not another training-time pause point.
    # The unpublished terminal checkpoint lets a crash resume finalize without new updates.
    if saved != (step, attempt, 'finalize'):
        save_checkpoint(out / 'checkpoint.pt')
    final_result = None
    final_validation_seconds = None
    after = None
    if validation_engine is not None:
        if validation_engine.config.final_full:
            final_result = validation_engine.result_at('full', step)
            restored_final = final_result is not None
            if final_result is None:
                final_run = run_engine_validation('full', step, validation_budget=None)
                if final_run is not None:
                    final_result = final_run.result
                    validation_tokens_this_run += final_result.total_tokens
            if final_result is not None:
                after = final_result.target.loss
                final_validation_seconds = 0. if restored_final else final_result.seconds
                validation_tokens = final_result.total_tokens
                validation_seconds_total += final_validation_seconds
                validation_engine.mark('full', step=step)
                if lead and not restored_final:
                    print(final_run.text, flush=True)
        final_best_deferred = False
        if final_result is not None:
            _, final_best_deferred, final_decision = save_engine_best(final_result, phase='finalize')
            if final_best_deferred:
                best_checkpoint_deferred = True
    else:
        validation_started = perf_counter()
        after = validate(model, valid, args.batch_size, pad, device) if lead or sharded else None
        validation_elapsed = perf_counter() - validation_started if lead or sharded else None
        after, final_validation_seconds = synchronize_validation(after, validation_elapsed)
        validation_seconds_total += final_validation_seconds or 0.
        final_score = record_validation_score(after)
        final_best_deferred = bool(args.save_best and after is not None and best_write_deferred_by_budget())
        if final_best_deferred:
            best_checkpoint_deferred = True
        elif after is not None:
            save_best_checkpoint(step, after, final_score, phase='finalize')
    if saved != (step, attempt, 'publish'):
        save_checkpoint(out / 'checkpoint.pt', published=True)
    benchmark_status = None
    benchmark_name = None
    if validation_engine is not None and validation_engine.config.benchmark is not None \
            and validation_engine.config.benchmark.run_at_end:
        from .validation.benchmark import reconcile_final_benchmark

        benchmark_config = validation_engine.config.benchmark
        benchmark_name = benchmark_config.output_name
        benchmark_status = reconcile_final_benchmark(
            benchmark_config, out / 'checkpoint.pt', out / benchmark_name,
            stored_status=validation_engine.benchmarks.get(benchmark_name),
            resume=args.resume, device=args.device)
    if group:
        # Only rank 0 owns the optional worker/files. Share its serializable
        # status before the FSDP2 state gather so every rank checkpoints it.
        import torch.distributed as dist

        shared = [benchmark_status]
        dist.broadcast_object_list(shared, src=0)
        benchmark_status = shared[0]
    if validation_engine is not None and benchmark_name is not None:
        validation_engine.benchmarks[benchmark_name] = benchmark_status
        save_checkpoint(out / 'checkpoint.pt', published=True)
    if not lead:
        return
    state = torch.load(out / 'checkpoint.pt', map_location='cpu', weights_only=True, mmap=True)
    checkpoint_step = state.get('step')
    extra = state.get('extra') or {}
    checkpoint_attempt = extra.get('attempt', checkpoint_step)
    checkpoint_streak = extra.get('consecutive_bad_batches', 0)
    published = extra.get('phase') == 'publish'
    del state
    if ((checkpoint_step, checkpoint_attempt, checkpoint_streak) != (step, attempt, streak)
            or not published):
        raise RuntimeError(
            f'Refusing to publish summary: checkpoint progress mismatch '
            f'(checkpoint step/attempt/streak {checkpoint_step}/{checkpoint_attempt}/{checkpoint_streak}, '
            f'summary step/attempt/streak {step}/{attempt}/{streak})')
    artifact = full.result(out)
    reported_eval_every = effective_eval_every
    reported_eval_interval = effective_eval_interval
    if validation_engine is None:
        reported_eval_every = requested_eval_every
        reported_eval_interval = eval_every if isinstance(eval_every, int) else None
    summary = dict(start_step=start, step=step, start_attempt=start_attempt, attempt=attempt,
                   skipped_batches_this_run=(attempt - start_attempt) - (step - start),
                   skipped_batches_total=attempt-step, consecutive_bad_batches=streak,
                   stop_reason='epoch_limit' if attempt >= attempt_limit else 'max_steps',
                   supervised_tokens_this_run=tokens, training_complete=True,
                   **({'valid_tokens_this_run': valid_tokens,
                       'valid_tokens_per_second': (valid_tokens / training_seconds_total
                                                   if training_seconds_total > 0 else None),
                       'supervised_tokens_per_second': (tokens / training_seconds_total
                                                        if training_seconds_total > 0 else None),
                       'batching': batching_policy.record(),
                       'batching_metrics': token_batching.epoch_metrics(plan_for_epoch(0))}
                      if batching_policy is not None else {}),
                   **({'finalize_only': True} if finalize_only else {}), **artifact,
                   eval_every=reported_eval_every, requested_eval_every=requested_eval_every,
                   eval_every_interval=reported_eval_interval,
                   validation_loss_before=before, validation_loss_after=after,
                   validation_seconds_initial=initial_validation_seconds,
                   validation_seconds_final=final_validation_seconds,
                   validation_seconds_total=validation_seconds_total,
                   validation_tokens=validation_tokens,
                   validation_deferred_total=validation_deferred_total,
                   **({'tokens_seen': validation_engine.tokens_seen,
                      'validation_datasets_after': ({name: item.loss for name, item in final_result.datasets.items()}
                                                    if final_result is not None else None),
                      'validation_fingerprint': validation_engine.fingerprint,
                      'validation_scheduler': validation_engine.scheduler.to_dict()}
                     if validation_engine is not None else {}),
                   best_checkpoint_deferred=best_checkpoint_deferred,
                   training_seconds_total=training_seconds_total,
                   checkpoint_seconds_total=checkpoint_seconds_total,
                   calibration=dict(
                       method=getattr(args, 'calibration_method', 'median'),
                       update_count=len(calibration_updates),
                       update_seconds=list(calibration_updates),
                       update_estimate=calibration_seconds(
                           calibration_updates, getattr(args, 'calibration_method', 'median')),
                       validation_seconds=list(calibration_validation_seconds),
                       resolved=calibration_resolved, recalibrated=calibration_recalibrated),
                   **({'best_loss_ema': getattr(args, 'best_loss_ema', 0.)} if args.save_best else {}))
    accounted_seconds = training_seconds_total + validation_seconds_total + checkpoint_seconds_total
    summary['validation_overhead_fraction'] = (
        validation_seconds_total / accounted_seconds if accounted_seconds > 0 else 0.)
    if validation_engine is not None:
        summary['validation_tokens_per_second'] = (
            validation_tokens_this_run / validation_seconds_total if validation_seconds_total > 0 else None)
        summary['validation_peak_bytes'] = max(
            (item.peak_bytes for item in validation_engine.history), default=0)
    summary.setdefault('supervised_tokens_per_second',
                       tokens / training_seconds_total if training_seconds_total > 0 else None)
    if args.save_best:
        summary.update(best_validation_loss=best_loss, best_step=best_step, best_score=best_score,
                       best_checkpoint='checkpoint.best.pt' if best_step is not None else None)
    if validation_engine is not None:
        summary['capability_benchmarks'] = validation_engine.benchmarks
    write_json(out / 'summary.json', summary)
    if validation_engine is not None:
        from .validation.monitoring import assess
        from .validation.report import training_report

        report_result = final_result or validation_engine.latest('full')
        final_issues = (assess(validation_engine.config, validation_engine.baselines.get('full'), report_result,
                               history=validation_engine.history, train_loss=loss if 'loss' in locals() else None)
                        if report_result is not None else [])
        training_report(out, summary, validation_engine.history,
                        benchmarks=validation_engine.benchmarks, issues=final_issues)
    monitor.mark(validation_loss_after=after, optimizer_step=step, attempt=attempt,
                 skipped_batches_total=attempt-step, skipped_batches_this_run=summary['skipped_batches_this_run'],
                 validation_seconds_initial=initial_validation_seconds,
                 validation_seconds_final=final_validation_seconds,
                 validation_seconds_total=validation_seconds_total,
                 validation_tokens=validation_tokens,
                 validation_overhead_fraction=summary['validation_overhead_fraction'],
                 validation_deferred_total=validation_deferred_total,
                 best_checkpoint_deferred=best_checkpoint_deferred,
                 training_seconds_total=training_seconds_total,
                 checkpoint_seconds_total=checkpoint_seconds_total,
                 calibration_method=summary['calibration']['method'],
                 calibration_update_count=summary['calibration']['update_count'],
                 calibration_update_estimate=summary['calibration']['update_estimate'],
                 calibration_update_seconds=summary['calibration']['update_seconds'],
                 calibration_validation_seconds=summary['calibration']['validation_seconds'],
                 calibration_resolved=summary['calibration']['resolved'],
                 calibration_recalibrated=summary['calibration']['recalibrated'],
                 **({k: summary[k] for k in ('best_validation_loss', 'best_step', 'best_score')
                    if summary.get(k) is not None}))
    if backup_repo:
        from .timebox import complete
        complete(out, backup_repo, step)
    print(json.dumps(summary), flush=True)
    return summary


def resolve_batching_args(args, saved=None, *, resuming=False):
    """Fill optional batching flags, inheriting the complete policy on resume."""
    recorded = (saved or {}).get('batching') if saved else None
    if recorded is not None:
        if getattr(args, 'packing', None) is None:
            args.packing = 'bfd' if recorded.get('mode') == 'packed' else 'off'
        if getattr(args, 'token_budget', None) is None:
            args.token_budget = recorded.get('requested_token_budget', recorded.get('token_budget'))
        if getattr(args, 'token_budget_scope', None) is None:
            args.token_budget_scope = recorded.get('token_budget_scope', 'rank')
        if getattr(args, 'packing_shuffle', None) is None:
            args.packing_shuffle = recorded.get('shuffle', True)
    if getattr(args, 'packing', None) is None and not resuming:
        args.packing = 'off'
    if getattr(args, 'token_budget_scope', None) is None and not resuming:
        args.token_budget_scope = 'rank'
    if getattr(args, 'packing_shuffle', None) is None and not resuming:
        args.packing_shuffle = True
    if getattr(args, 'packing', None) is not None and args.packing not in ('off', 'bfd'):
        raise ValueError('--packing must be off or bfd')
    if args.token_budget is not None and (type(args.token_budget) is not int or args.token_budget < 1):
        raise ValueError('--token-budget must be positive')
    if args.packing == 'bfd' and args.token_budget is None and not resuming:
        raise ValueError('--packing bfd requires --token-budget')
    if getattr(args, 'token_budget_scope', None) is not None and args.token_budget_scope not in ('rank', 'global'):
        raise ValueError('--token-budget-scope must be rank or global')
    return args


def disable_packed_mp_pipeline(args):
    """Keep legacy --split-model on the serial path for packed batches."""
    if args.packing == 'bfd' and getattr(args, 'split_model', False):
        args.mp_pipeline = False
    return args


def main(argv=None, *, stage=None, prog=None):
    from .arguments import (add_runtime, add_split, apply_training_parallelism,
                            check_attention_options, check_model_split, require_model_source, resolve_split)
    from .timebox import configure, origin
    started = origin(perf_counter())

    p = argparse.ArgumentParser(prog=prog, description=__doc__, allow_abbrev=False)
    if stage is None:
        p.add_argument('--stage', choices=('sft', 'cpt', 'qat'), default='sft')
    else:
        p.set_defaults(stage=stage)
    p.add_argument('--init-full', type=Path, help='previous full run directory, with checkpoint.pt + run/summary')
    p.add_argument('--validation-windows', type=int, default=128, help='maximum validation rows selected by supervised-length quartiles')
    p.add_argument('--validation-config', type=Path,
                   help='YAML multi-dataset validation config; omitted keeps legacy validation behavior')
    p.add_argument('--validation-tokens', type=parse_positive_int,
                   help='hard supervised-token cap for quick validation (overrides YAML)')
    p.add_argument('--eval-batch-size', type=parse_eval_batch_size, default=None, metavar='N|auto',
                   help='validation batch size independent of training; auto probes a safe value (default: YAML setting)')
    add_split(p, directory_only=stage is not None)
    add_runtime(p)
    from . import mp_pipeline
    mp_pipeline.add_option(p, argparse)
    data_cache.add_options(p)
    parallel = p.add_mutually_exclusive_group()
    parallel.add_argument('--ddp', action='store_true', help=argparse.SUPPRESS)
    parallel.add_argument('--fsdp2', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--fsdp-cpu-offload', action='store_true',
                   help='with --parallelism fsdp2 on CUDA and AdamW, keep shards on host CPU')
    p.add_argument('--nproc', type=int, metavar='N',
                   help='local workers with --parallelism ddp or fsdp2 (default: 2)')
    from .model_flags import add_loop_option, add_loop_layers_option, check_loop_layers

    add_loop_option(p)
    add_loop_layers_option(p)
    p.set_defaults(method='full')
    from kai_model import mtp_config, ple_config
    from kai_model.architecture_config import add_residual_options

    mtp_config.add_options(p)
    loss_config.add_options(p)
    add_residual_options(p)
    ple_config.add_options(p)
    p.add_argument('--optimizer', choices=tuple(full.OPTIMIZER_IDS),
                   help='default: Adafactor (FSDP2: AdamW); mix uses configurable parameter groups')
    from . import optimizer_mix

    optimizer_mix.add_option(p)
    p.add_argument('--learning-rate', type=float)
    wsd.add_options(p)
    p.add_argument('--max-length', type=int,
                   help=f'tokens per CPT window or conversation (default: {LOCAL_MAX_LENGTH} '
                        f'on CPU/CUDA; {TPU_MAX_LENGTH} on TPU)')
    for name, default in [('epochs', 1), ('max-steps', None),
                          ('batch-size', 1), ('gradient-accumulation', 16),
                          ('save-every', 50)]:
        p.add_argument('--' + name, type=int, default=default)
    p.add_argument('--packing', choices=('off', 'bfd'), default=None,
                   help='opt-in Best-Fit Decreasing sequence packing; off keeps samples isolated')
    p.add_argument('--token-budget', type=int, metavar='N',
                   help='decoder-token budget per microbatch; automatically chooses its example count')
    p.add_argument('--token-budget-scope', choices=('rank', 'global'), default=None,
                   help='whether --token-budget is per rank and microbatch or per whole optimizer step (default: rank)')
    p.add_argument('--packing-shuffle', action=argparse.BooleanOptionalAction, default=None,
                   help='seeded per-epoch repacking and bin shuffle (default: on)')
    p.add_argument('--eval-every', type=parse_eval_every, default=None, metavar='N|auto',
                   help='validate after every N successful optimizer updates; auto budgets periodic '
                        'validation at about 5%% of update time (default: auto); 0 disables periodic validation')
    p.add_argument('--calibration-method', choices=('median', 'ema'), default='median',
                   help='aggregate the first three successful update times for auto validation; '
                        'ema uses a fixed 0.5 smoothing factor (default: median)')
    p.add_argument('--best-loss-ema', type=float, default=0., metavar='ALPHA',
                   help='with --save-best, select checkpoints by an EMA of validation loss; '
                        '0 disables smoothing, 1 is equivalent to raw loss (default: 0)')
    p.add_argument('--save-best', action='store_true',
                   help='write checkpoint.best.pt when periodic or final validation loss improves; '
                        'requires --eval-every > 0 or auto')
    p.add_argument('--keep-best-previous', action='store_true',
                   help='with --save-best, retain the replaced checkpoint as checkpoint.best.prev.pt '
                        'with its metadata sidecar; default: replace without rotation')
    p.add_argument('--restore-best', type=Path, metavar='PATH',
                   help='start a fresh run from checkpoint.best.pt weights only; never restores optimizer, '
                        'scaler, cursor, or resume state (cannot be combined with --resume or --init-full)')
    p.add_argument('--skip-bad-batch', action='store_true',
                   help='optionally skip non-finite attempts within safety limits; default: fail fast')
    p.add_argument('--max-consecutive-bad-batches', type=int,
                   help='abort at this consecutive failure count (default: 3; requires --skip-bad-batch)')
    p.add_argument('--max-bad-batch-ratio', type=float,
                   help='maximum cumulative skipped fraction (default: 0.05; first 20 attempts use a grace denominator)')
    args = p.parse_args(argv)
    args._eval_every_explicit = args.eval_every is not None
    if args.eval_every is None:
        args.eval_every = 'auto'
    resolve_batching_args(args, resuming=args.resume is not None)
    if args.packing == 'bfd' and args.mp_pipeline:
        p.error('--packing bfd is not supported with --mp-pipeline; use serial/split MP or DDP/FSDP2')
    if args.validation_windows < 1:
        p.error('--validation-windows must be positive')
    if args.validation_tokens is not None and args.validation_config is None and not args.resume:
        p.error('--validation-tokens requires --validation-config or a resumable validation checkpoint')
    if args.validation_config is not None:
        from .validation import load_validation_config

        try:
            args.validation_config_obj = load_validation_config(args.validation_config)
        except (OSError, ValueError) as error:
            p.error(str(error))
        if args.validation_tokens is not None:
            from dataclasses import replace

            args.validation_config_obj = replace(
                args.validation_config_obj,
                quick=replace(args.validation_config_obj.quick, max_tokens=args.validation_tokens))
    else:
        args.validation_config_obj = None
    limits = (args.max_consecutive_bad_batches, args.max_bad_batch_ratio)
    if any(value is not None for value in limits) and not args.skip_bad_batch:
        p.error('bad batch limits require --skip-bad-batch')
    if args.max_consecutive_bad_batches is not None and args.max_consecutive_bad_batches < 1:
        p.error('--max-consecutive-bad-batches must be positive')
    if args.max_bad_batch_ratio is not None and not 0 < args.max_bad_batch_ratio <= 1:
        p.error('--max-bad-batch-ratio must be in (0, 1]')
    if args.save_best and args.eval_every == 0 and args.validation_config_obj is None and not args.resume:
        p.error('--save-best requires --eval-every > 0 or auto')
    if args.save_best and args.validation_config_obj is not None and args.validation_config_obj.selection is None:
        p.error('--save-best requires validation.selection in --validation-config')
    if not math.isfinite(args.best_loss_ema) or not 0 <= args.best_loss_ema <= 1:
        p.error('--best-loss-ema must be in [0, 1]')
    if args.best_loss_ema and not args.save_best:
        p.error('--best-loss-ema requires --save-best')
    if args.best_loss_ema and args.validation_config_obj is not None:
        p.error('--best-loss-ema is only supported by legacy validation; '
                'multi-dataset selection uses the raw configured objective')
    if args.keep_best_previous and not args.save_best:
        p.error('--keep-best-previous requires --save-best')
    if args.restore_best is not None:
        if args.resume or args.init_full:
            p.error('--restore-best cannot be combined with --resume or --init-full')
        if args.dry_run:
            p.error('--restore-best cannot be combined with --dry-run')
        if not args.restore_best.is_file() and not previous_checkpoint(args.restore_best).is_file():
            p.error(f'--restore-best checkpoint does not exist: {args.restore_best}')
    check_loop_layers(p, args)
    loss_config.check_args(p, args)
    wsd.check_args(p, args)
    optimizer_mix.check_args(p, args)
    args._optimizer_explicit = args.optimizer is not None
    args._lr_explicit = args.learning_rate is not None
    apply_training_parallelism(p, args, stage=args.stage)
    if args.packing == 'bfd' and args.mp_pipeline:
        p.error('--packing bfd is not supported with --mp-pipeline; use serial/split MP or DDP/FSDP2')
    disable_packed_mp_pipeline(args)
    if args.ple_groups is not None:
        if not args.ple:
            p.error('--ple-groups requires --ple')
        try:
            args.ple_groups = ','.join(map(str, ple_config.groups(args.ple_groups)))
        except ValueError as error:
            p.error(str(error))
    if args.ple and not ple_config.supports(args):
        p.error('--ple supports full Dense/Loop CPT and SFT on CPU or CUDA')
    if args.block_attnres and args.mp_pipeline:
        p.error('--block-attnres requires serial MP, use --parallelism mp')
    if args.block_attnres and (args.stage not in ('cpt', 'sft') or args.device == 'tpu'):
        p.error('--block-attnres requires full CPT/SFT on CPU or CUDA')
    if args.s0 and (args.stage not in ('cpt', 'sft') or args.device == 'tpu'):
        p.error('--s0 requires full CPT/SFT on CPU or CUDA')
    if args.esc and args.mp_pipeline:
        p.error('--esc requires serial MP, use --parallelism mp')
    if args.ple and args.mp_pipeline:
        p.error('--ple supports serial MP, not --parallelism mp-pipeline')
    if args.mp_pipeline and not mp_pipeline.compatible(args):
        p.error('--mp-pipeline requires CUDA full CPT or SFT with --split-model and without MTP.')
    check_model_split(p, args, full=True,
                      ddp=args.ddp or args.fsdp2 or getattr(args, 'nproc', None) is not None)
    check_attention_options(p, args)
    from .precision import check_args as check_precision_args

    check_precision_args(p, args)
    if args.max_length is None:
        args.max_length = TPU_MAX_LENGTH if args.device == 'tpu' else LOCAL_MAX_LENGTH
    resolve_split(p, args)
    args.backup_repo, args.budget = configure(p, args, started)
    require_model_source(p, args)
    mtp_config.check_args(p, args, supported=args.device != 'tpu')
    if args.esc and (args.stage not in ('cpt', 'sft') or args.device == 'tpu'):
        p.error('--esc requires full CPT/SFT on CPU or CUDA')
    if args.gated_residual and (args.stage not in ('cpt', 'sft') or args.device == 'tpu'):
        p.error('--gated-residual requires full CPT/SFT on CPU or CUDA')
    if args.fsdp_cpu_offload and (not args.fsdp2 or args.device != 'cuda'):
        p.error('--fsdp-cpu-offload requires --fsdp2 on CUDA')
    if args.fsdp2:
        if args.stage not in ('cpt', 'sft') or args.device not in ('cpu', 'cuda') or args.dry_run:
            p.error('--fsdp2 supports full Dense/Loop CPT and SFT on CUDA/CPU, without --dry-run')
        if getattr(args, 'nproc', None) is None and 'LOCAL_RANK' not in os.environ:
            p.error('--fsdp2 needs --nproc N (N >= 2) or an external torchrun launcher')
        args.optimizer = args.optimizer or 'adamw'
        if args.fsdp_cpu_offload and args.optimizer != 'adamw':
            p.error('--fsdp-cpu-offload is currently supported with --optimizer adamw')
    args.optimizer = args.optimizer or 'adafactor'
    if args.device == 'tpu' and args.optimizer != 'adafactor':
        p.error('Full TPU training requires --optimizer adafactor')
    if args.optimizer == 'muon':
        import torch
        if not hasattr(torch.optim, 'Muon'):
            p.error('Muon requires the native torch.optim.Muon from the pinned PyTorch environment')
    if getattr(args, 'nproc', None) is not None:
        if args.ddp or args.dry_run or args.nproc < 2:
            p.error('--nproc requires N >= 2 and cannot be combined with --ddp or --dry-run')
        from .distributed import launch
        import sys
        flags = list(sys.argv[1:] if argv is None else argv)
        # Strip the launcher-only option. The ordinary parser has already validated the values.
        normalized = []
        it = iter(flags)
        parent_flags = ('--nproc', '--model', '--revision', '--stage', '--parallelism')
        parent_prefixes = tuple(f'{flag}=' for flag in parent_flags)
        for flag in it:
            if flag in parent_flags:
                next(it)
            elif flag != '--fsdp2' and not flag.startswith(parent_prefixes):
                normalized.append(flag)
        # Pin symbolic Hub refs once before starting ranks, so they cannot resolve different commits.
        model, revision = lineage.training_model(args, args.stage)
        normalized.extend(('--model', model))
        if revision is not None:
            normalized.extend(('--revision', revision))
        return launch(args.stage, normalized, args.nproc, args.device, fsdp2=args.fsdp2)
    if args.learning_rate is None:
        args.learning_rate = full.default_lr(args.stage, args.optimizer)
    if args.max_length < 2:
        p.error('--max-length must be at least two')
    if not args.dry_run and not args.output:
        p.error('--output is required unless --dry-run')
    if any(value <= 0 or not math.isfinite(value) for key, value in vars(args).items()
           if type(value) in (int, float) and key not in (
                'seed', 'warmup_steps', 'eval_every', 'best_loss_ema')):
        p.error('Training sizes and learning rate must be positive and finite')
    try:
        args.architecture_config = architecture_settings(
            args.architecture, gated_residual=args.gated_residual, esc=args.esc,
            s0=args.s0, block_attnres=args.block_attnres,
            loop_layers=args.loop_layers, loop_lora=args.loop_lora, loop_lora_rank=args.loop_lora_rank)
    except ValueError as e:
        p.error(str(e))
    return run(args)


if __name__ == '__main__':
    main()
