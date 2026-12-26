"""Subprocess entry point used only by tests/test_resume_matrix.py."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import random
import sys
from unittest.mock import patch

import numpy as np

from tests.resume_helpers import (
    batch_identity, clean_metrics, normalized_row, rng_digest, state_digest,
)
import torch
import torch.distributed as dist

from training import full, lineage, qwen, sft, train


def main(request_path, trace_path):
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # Another test may already have initialized the inter-op pool.
    request = json.loads(Path(request_path).read_text(encoding='utf-8'))
    argv = request['argv']
    seed = int(argv[argv.index('--seed') + 1]) if '--seed' in argv else 42
    # Fresh workers must start from identical module-level generators. The
    # trainer seeds Torch again at its normal initialization point; Python and
    # NumPy are not used by the deterministic data/MTP planners, but seeding them
    # makes their recorded state comparable instead of OS-entropy-dependent.
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    updates, checkpoints, failures, faults = [], [], [], []
    best_writes = 0
    real_update, real_checkpoint = train.update, train.checkpoint
    real_validate = train.validate
    collective_names = ('all_reduce', 'all_gather', 'all_gather_into_tensor',
                        'all_gather_object', 'broadcast', 'reduce_scatter', 'gather', 'scatter')
    real_collectives = {name: getattr(dist, name) for name in collective_names
                        if dist.is_available() and hasattr(dist, name)}
    collective_counts = dict.fromkeys(real_collectives, 0)

    def counted(name):
        def wrapper(*args, **kwargs):
            collective_counts[name] += 1
            return real_collectives[name](*args, **kwargs)
        return wrapper

    start_step = start_attempt = 0
    if '--resume' in request['argv']:
        resume_path = train.resolve_checkpoint(
            request['argv'][request['argv'].index('--resume') + 1])
        saved = torch.load(resume_path, weights_only=True, map_location='cpu')
        start_step = saved['step']
        start_attempt = (saved.get('extra') or {}).get('attempt', start_step)

    def update(model, optimizer, scaler, examples, *args, **kwargs):
        attempt = start_attempt + len(updates) + len(failures) + 1
        identity = batch_identity(examples)
        if attempt == request.get('fail_at'):
            failures.append(dict(attempt=attempt, step=start_step + len(updates), data=identity, reason='injected_non_finite'))
            raise train.NonFiniteLoss('injected_non_finite')
        before = collective_counts.copy()
        result = real_update(model, optimizer, scaler, examples, *args, **kwargs)
        base = getattr(model, 'module', model)
        row = dict(
            step=start_step + len(updates) + 1, attempt=attempt, data=identity,
            loss=result[0], grad_norm=result[1],
            supervised_tokens=sum(
                (batch.supervised_tokens if hasattr(batch, 'supervised_tokens') else train.token_count(batch))
                if batch is not None else 0 for batch in examples),
            lr=optimizer.param_groups[0]['lr'],
            mtp_depth=getattr(base, '_kai_mtp_depth', None),
            state=state_digest(dict(
                full={k: p for k, p in full.weights(model).items()},
                optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), rng=rng_digest())),
        )
        if dist.is_initialized():
            row['collectives'] = {name: value - before[name]
                                  for name, value in collective_counts.items()}
        updates.append(row)
        return result

    def checkpoint(path, signature, step, model, optimizer, scaler, **kwargs):
        nonlocal best_writes
        before = collective_counts.copy()
        kind = 'best' if Path(path).name == 'checkpoint.best.pt' else 'resume'
        if kind == 'best':
            best_writes += 1
        result = real_checkpoint(path, signature, step, model, optimizer, scaler, **kwargs)
        # Interrupt after the new best archive is durable but before its sidecar
        # is published. save_best_checkpoint() must roll back to the valid pair.
        if best_writes == request.get('fail_best_attempt') and kind == 'best':
            faults.append(dict(kind='best_sidecar', attempt=best_writes, step=step,
                               phase=(kwargs.get('extra') or {}).get('phase'),
                               reason='injected_after_best_archive_before_sidecar'))
            raise RuntimeError('injected best-checkpoint sidecar interruption')
        row = dict(kind=kind, step=step, extra=kwargs.get('extra'), signature=signature,
                   state=state_digest(dict(optimizer=optimizer.state_dict(),
                                           scaler=scaler.state_dict(), rng=rng_digest())))
        if dist.is_initialized():
            row['collectives'] = {name: value - before[name]
                                  for name, value in collective_counts.items()}
        checkpoints.append(row)
        return result

    def validate(*args, **kwargs):
        target = request.get('fail_validation')
        current = checkpoints[-1] if checkpoints else None
        matches = (target and current and current['step'] == target['step']
                   and (not target.get('phase') or current['extra']['phase'] == target['phase']))
        if matches and target.get('when') == 'before':
            raise RuntimeError('injected validation interruption before evaluation')
        result = real_validate(*args, **kwargs)
        if matches and target.get('when') == 'after':
            raise RuntimeError('injected validation interruption after evaluation')
        return result

    error = None
    summary = None
    output = io.StringIO()
    with ExitStack() as stack:
        stack.enter_context(patch.object(train, 'update', side_effect=update))
        stack.enter_context(patch.object(train, 'checkpoint', side_effect=checkpoint))
        stack.enter_context(patch.object(train, 'validate', side_effect=validate))
        for name in real_collectives:
            stack.enter_context(patch.object(dist, name, side_effect=counted(name)))
        stack.enter_context(redirect_stdout(output))
        stack.enter_context(redirect_stderr(output))
        try:
            summary = sft.main(request['argv'])
        except Exception as exc:
            if not request.get('expect_failure'):
                raise
            error = dict(type=type(exc).__name__, message=str(exc))
    output_dir = Path(request['argv'][request['argv'].index('--output') + 1])
    metrics = [clean_metrics(normalized_row(json.loads(line)))
               for line in (output_dir / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    trace = dict(summary=clean_metrics({k: v for k, v in (summary or {}).items() if k not in {
        'training_seconds_total', 'validation_seconds_total', 'checkpoint_seconds_total',
        'validation_seconds_initial', 'validation_seconds_final', 'supervised_tokens_this_run',
        'start_step', 'start_attempt', 'skipped_batches_this_run', 'calibration',
    }}), updates=updates, checkpoints=checkpoints, failures=failures, faults=faults, metrics=metrics,
                error=error)
    if request.get('fixed_logits'):
        tokenizer = qwen.load_tokenizer(request['argv'][request['argv'].index('--model') + 1])
        rows = train.read_split(Path(request['argv'][request['argv'].index('--validation') + 1]),
                                tokenizer, 256)
        examples = [rows[0]]
        inputs, labels = train.collate(examples, tokenizer.pad_token_id, torch_device())
        net = qwen.load_model(request['argv'][request['argv'].index('--model') + 1], dtype=torch.float32)
        parent = full.inspect(output_dir, 'eval',
                              request['argv'][request['argv'].index('--model') + 1],
                              None, tokenizer, lineage.snapshot(request['argv'][request['argv'].index('--model') + 1]))
        full.initialize(net, output_dir, parent)
        if request['argv'][request['argv'].index('--stage') + 1] == 'qat':
            from training import qat
            net._kai_full = True  # Match full.create()'s fresh-training marker.
            qat.enable_full(net)
        net.eval()
        with torch.no_grad():
            trace['fixed_logits'] = state_digest(net(**inputs).logits)
        trace['labels'] = labels.tolist()
    if os.getenv('KAI_RESUME_DISTRIBUTED') == '1':
        trace_path = Path(trace_path).with_name(
            f'{Path(trace_path).stem}.rank{os.environ["RANK"]}{Path(trace_path).suffix}')
    Path(trace_path).write_text(json.dumps(trace, ensure_ascii=False), encoding='utf-8')


def torch_device():
    import torch
    return torch.device('cpu')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
