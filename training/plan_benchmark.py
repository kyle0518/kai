"""Bounded, isolated synthetic full-training timings for the planner."""
from contextlib import ExitStack
import errno
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import statistics
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

MARKER = 'LAI_PLAN_BENCHMARK '
TIMEOUT = 120
WARMUP = 1
SAMPLES = 2
MICROBATCHES = 2
ROOT = Path(__file__).resolve().parents[1]


def worker_command(layout, visible, *, payload, timeout=TIMEOUT):
    ranks = len(layout.cards) if layout.mode == 'fsdp2' else 1
    # The planner has already gated this layout on VRAM. Linux free-page counts
    # omit reclaimable memory and are not a reliable reason to skip a CUDA trial.
    env = dict(os.environ)
    for key in ('LOCAL_RANK', 'RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
                'MASTER_ADDR', 'MASTER_PORT', 'TORCHELASTIC_RUN_ID'):
        env.pop(key, None)
    if visible is not None:
        env['CUDA_VISIBLE_DEVICES'] = visible
    env.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    child = [sys.executable]
    if ranks > 1:
        child += ['-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--max-restarts=0',
                  f'--nproc-per-node={ranks}', '--module']
    else:
        child += ['-m']
    child += ['training.plan_benchmark', json.dumps(payload, separators=(',', ':'))]
    try:
        worker = subprocess.Popen(child, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, start_new_session=True)
    except OSError as exc:
        if exc.errno == errno.ENOMEM:
            return dict(status='host_oom', error='The operating system reported insufficient RAM when starting the trial.')
        return dict(status='skipped', error=f'Could not start the trial: {exc}')
    def stop_worker():
        try:
            os.killpg(worker.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        worker.communicate()

    try:
        output, _ = worker.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        stop_worker()
        return dict(status='timeout', error=f'Exceeded the {timeout}s per-layout trial limit.')
    except BaseException:
        # A cancelled plan must not leave orphan torchrun ranks using the GPUs.
        stop_worker()
        raise
    for line in reversed(output.splitlines()):
        if worker.returncode == 0 and line.startswith(MARKER):
            try:
                result = json.loads(line[len(MARKER):])
                if all(math.isfinite(t) and t > 0 for t in result['step_seconds']) and len(result['step_seconds']) == SAMPLES:
                    rate = result['tokens_per_step'] / statistics.median(result['step_seconds'])
                    if rate > 0 and math.isfinite(rate):
                        return dict(status='passed', tokens_per_second=rate, **result)
            except (TypeError, ValueError, KeyError):
                pass
    detail = output.lower()
    if 'cuda out of memory' in detail or 'cuda error: out of memory' in detail:
        return dict(status='oom', error='CUDA ran out of memory during the synthetic trial.')
    if (any(x in detail for x in ('defaultcpuallocator', 'alloc_cpu.cpp', 'std::bad_alloc',
                                  'cpu out of memory', 'cannot allocate memory'))
            or re.search(r'\bmemoryerror\b', detail)):
        return dict(status='host_oom', error='The synthetic worker reported a CPU RAM allocation failure.')
    if 'outofmemoryerror' in detail:
        return dict(status='oom', error='The synthetic CUDA worker reported an out-of-memory error.')
    if (worker.returncode == -signal.SIGKILL or 'signal 9 (sigkill)' in detail or 'exitcode: -9' in detail):
        return dict(status='terminated', error='The runtime killed the worker without reporting whether RAM was exhausted.')
    if 'non-finite' in detail or 'overflow' in detail:
        return dict(status='nonfinite', error='The synthetic trial encountered non-finite values.')
    return dict(status='failed', error=f'The synthetic worker did not complete (exit {worker.returncode}).')


def random_model(config, dtype, attention_backend):
    from transformers import Qwen3_5ForCausalLM

    model = Qwen3_5ForCausalLM._from_config(config, dtype=dtype, attn_implementation=attention_backend)
    model.tie_weights()
    return model


def train_trial(payload):
    import torch
    from transformers import Qwen3_5TextConfig

    from . import distributed, fsdp2, full, mp_pipeline, mtp, precision, qwen, train
    from .architecture_config import architecture_settings

    is_fsdp = payload['mode'] == 'fsdp2'
    args = SimpleNamespace(stage=payload['stage'], model=payload['model'], revision=None, device='cuda',
                           method='full', architecture_config=architecture_settings(payload['architecture']),
                           attention_backend='sdpa', split_model=not is_fsdp, fsdp2=is_fsdp,
                           mixed_precision=payload['mixed_precision'], tf32='on' if payload['tf32'] else 'off',
                           optimizer=payload['optimizer'], mp_pipeline=payload.get('mp_pipeline', False),
                           batch_size=payload['batch_size'], max_length=payload['max_length'],
                           gradient_accumulation=MICROBATCHES)
    config = Qwen3_5TextConfig.from_dict(payload['config'])

    def random_backbone(*_, dtype, attention_backend, **__):
        # The real trainer's FP32 master layout, checkpointing and GDN routing are
        # used below; only the weights and inputs are synthetic.
        model = random_model(config, dtype, attention_backend)
        if depth := payload.get('mtp_depth'):
            # Synthetic trials never open original model or MTP weights.
            mtp.attach(model, mtp.Predictor(model.config).to(dtype=dtype), payload['mtp_weight'], depth)
        return model

    with ExitStack() as stack:
        group = distributed.Group.open('cuda', stack) if is_fsdp else None
        device, _, hw = train.configure_device('cuda', local_rank=group.local if group else None)
        dtype = precision.runtime(torch, args, device, hw, group=group)
        rng = random.Random(371 + (group.rank if group else 0))
        count = payload['batch_size']
        length = payload['max_length']
        examples = [train.Example([1], [rng.randrange(1, config.vocab_size) for _ in range(length - 1)])
                    for _ in range(count * MICROBATCHES)]
        world = group.size if group else 1
        tokens = count * world * (length - 1) * MICROBATCHES
        torch.manual_seed(319)
        with patch.object(qwen, 'load_model', random_backbone):
            model = train.create_model(args, dtype, device, hw)
        args.mtp = bool(payload.get('mtp_depth'))
        mp_pipeline.configure(model, args, hw)
        parallel = None
        if group:
            fsdp2.wrap(model, device, group, dtype, False)
            parallel = (group, model, tokens, examples[:count])
        lr = full.LR[args.stage] if args.optimizer == 'adafactor' else full.ADAM_STYLE_LR[args.stage]
        optimizer = full.optimizer(model, lr, args.optimizer)
        scaler = torch.amp.GradScaler('cuda', enabled=(dtype == torch.float16))
        times = []
        for step in range(WARMUP + SAMPLES):
            if group:
                torch.cuda.synchronize(device)
                torch.distributed.barrier(device_ids=[group.local])
            else:
                for i in range(2):
                    torch.cuda.synchronize(i)
            start = perf_counter()
            rows = list(train.batches(examples, count)) if group else examples
            train.update(model, optimizer, scaler, rows, count, 0, device, parallel=parallel)
            if group:
                torch.cuda.synchronize(device)
                elapsed = max(group.numbers(round((perf_counter() - start) * 1e6), device)) / 1e6
            else:
                for i in range(2):
                    torch.cuda.synchronize(i)
                elapsed = perf_counter() - start
            if step >= WARMUP:
                times.append(elapsed)
        if group is None or group.rank == 0:
            print(MARKER + json.dumps(dict(step_seconds=times, tokens_per_step=tokens)), flush=True)


if __name__ == '__main__':
    train_trial(json.loads(sys.argv[1]))
