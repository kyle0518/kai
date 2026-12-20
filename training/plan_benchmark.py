"""Bounded, isolated synthetic full-training timings for the planner."""
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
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
import traceback
from types import SimpleNamespace
from unittest.mock import patch

MARKER = 'LAI_PLAN_BENCHMARK '
ERROR_MARKER = 'LAI_PLAN_BENCHMARK_ERROR '
DETAIL_LINES = 6
DETAIL_CHARS = 1280
ANSI = re.compile(r'\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))')
TOKEN = re.compile(r'\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,})\b')
PYTHON_ERROR = re.compile(r'\b(?:[\w.]*Error|[\w.]*Exception|SystemExit):')
TIMEOUT = 120
WARMUP = 1
SAMPLES = 2
MICROBATCHES = 2
ROOT = Path(__file__).resolve().parents[1]


def bounded_detail(value):
    """Preserve useful console text without terminal sequences or a log dump."""
    if not isinstance(value, str):
        return ''
    clean = TOKEN.sub('[redacted]', ANSI.sub('', value))
    lines = [''.join(c for c in line if c.isprintable() or c == '\t').strip()
             for line in clean.splitlines()]
    lines = [line[:420] + ('…' if len(line) > 420 else '') for line in lines if line]
    excerpt = '\n'.join(lines[:DETAIL_LINES])
    if len(excerpt) > DETAIL_CHARS:
        return excerpt[:DETAIL_CHARS - 1] + '…'
    return excerpt


def expected_transformers():
    try:
        req = ROOT / 'training' / 'requirements-sft.txt'
        for line in req.read_text(encoding='utf-8').splitlines():
            if line.startswith('transformers=='):
                return line.partition('==')[2].strip()
    except OSError:
        pass
    return None


def exception_diagnostic(error, phase):
    try:
        installed = version('transformers')
    except (PackageNotFoundError, ValueError):
        installed = 'not installed'
    expected = expected_transformers()
    tb = traceback.extract_tb(error.__traceback__)
    location = ''
    if tb:
        frame = tb[-1]
        source = Path(frame.filename)
        try:
            source = source.relative_to(ROOT)
        except ValueError:
            source = Path(*source.parts[-3:])
        location = f'{source}:{frame.lineno} ({frame.name})'
    headline = ' '.join(bounded_detail(str(error)).splitlines()[:2])
    detail = [f'{phase}: {type(error).__name__}: {headline}']
    if location:
        detail.append(f'At {location}')
    if cause := error.__cause__:
        cause_lines = bounded_detail(str(cause)).splitlines()
        detail.append(f'Caused by {type(cause).__name__}: {cause_lines[0]}' if cause_lines
                      else f'Caused by {type(cause).__name__}')
    runtime = f'Worker Python: {sys.executable}; Transformers: {installed}'
    if expected and installed != expected:
        runtime += f' (Lai pins {expected})'
    if module_path := getattr(sys.modules.get('transformers'), '__file__', None):
        runtime += f'; module: {module_path}'
    detail.append(runtime)
    text = str(error)
    wrong_mask_api = 'unexpected keyword argument' in text and (
        'create_causal_mask' in text or 'create_recurrent_attention_mask' in text)
    if (expected and installed != expected) or wrong_mask_api:
        detail.append('Use the pinned environment: run .venv/bin/python lai plan … after setup.')
    rank = os.environ.get('RANK')
    return dict(rank=int(rank) if rank and rank.isdecimal() else None,
                detail=bounded_detail('\n'.join(detail)))


def worker_detail(output):
    """Prefer the child failure itself, not torchrun's generic wrapper."""
    if isinstance(output, bytes):
        output = output.decode(errors='replace')
    if not output:
        return ''
    diagnostics = []
    seen = set()
    lines = output.splitlines()
    for line in lines:
        if ERROR_MARKER not in line:
            continue
        try:
            record = json.loads(line.partition(ERROR_MARKER)[2])
            body = bounded_detail(record.get('detail'))
        except (AttributeError, ValueError):
            continue
        if not body or body in seen:
            continue
        seen.add(body)
        rank = record.get('rank')
        diagnostics.append(f'Rank {rank}: {body}' if type(rank) is int else body)
    if diagnostics:
        return bounded_detail('\n'.join(diagnostics))
    causes = [i for i, line in enumerate(lines)
              if PYTHON_ERROR.search(line) and 'ChildFailedError' not in line]
    if causes:
        last = causes[-1]
        frame = next((line for line in reversed(lines[max(0, last - 8):last]) if 'File "' in line), '')
        return bounded_detail('\n'.join((frame, lines[last])))
    return bounded_detail('\n'.join(lines[-DETAIL_LINES:]))


def failed_trial(status, error, output=''):
    result = dict(status=status, error=error)
    if detail := worker_detail(output):
        result['detail'] = detail
    return result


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
        return worker.communicate()[0]

    try:
        output, _ = worker.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as error:
        output = stop_worker() or error.output
        return failed_trial('timeout', f'Exceeded the {timeout}s per-layout trial limit.', output)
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
    detail = worker_detail(output).lower()
    if 'cuda out of memory' in detail or 'cuda error: out of memory' in detail:
        return failed_trial('oom', 'CUDA ran out of memory during the synthetic trial.', output)
    if (any(x in detail for x in ('defaultcpuallocator', 'alloc_cpu.cpp', 'std::bad_alloc',
                                  'cpu out of memory', 'cannot allocate memory'))
            or re.search(r'\bmemoryerror\b', detail)):
        return failed_trial('host_oom', 'The synthetic worker reported a CPU RAM allocation failure.', output)
    if 'outofmemoryerror' in detail:
        return failed_trial('oom', 'The synthetic CUDA worker reported an out-of-memory error.', output)
    if (worker.returncode == -signal.SIGKILL or 'signal 9 (sigkill)' in output.lower()
            or 'exitcode: -9' in output.lower()):
        return failed_trial('terminated', 'The runtime killed the worker without reporting whether RAM was exhausted.', output)
    if 'non-finite' in detail or ('floatingpointerror:' in detail and 'overflow' in detail):
        return failed_trial('nonfinite', 'The synthetic trial encountered non-finite values.', output)
    msg = (f'The synthetic worker did not complete (exit {worker.returncode}).' if worker.returncode
           else 'The synthetic worker returned no valid timing result.')
    return failed_trial('failed', msg, output)


def random_model(config, dtype, attention_backend):
    from transformers import Qwen3_5ForCausalLM

    model = Qwen3_5ForCausalLM._from_config(config, dtype=dtype, attn_implementation=attention_backend)
    model.tie_weights()
    return model


def train_trial(payload, *, phase=lambda _name: None):
    phase('Importing the worker dependencies')
    import torch
    from transformers import Qwen3_5TextConfig

    from . import distributed, fsdp2, full, mp_pipeline, mtp, precision, qwen, train
    from .architecture_config import architecture_settings

    phase('Reading the synthetic model configuration')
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
        phase('Initializing the CUDA training runtime')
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
        phase('Creating the synthetic model and checking kernels')
        with patch.object(qwen, 'load_model', random_backbone):
            model = train.create_model(args, dtype, device, hw)
        phase('Configuring layout and optimizer')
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
            phase('Running warm-up update' if step < WARMUP else f'Measuring update {step - WARMUP + 1}')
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


def worker_main(raw):
    current_phase = 'Parsing worker arguments'

    def phase(name):
        nonlocal current_phase
        current_phase = name

    try:
        train_trial(json.loads(raw), phase=phase)
    except Exception as error:
        try:
            record = exception_diagnostic(error, current_phase)
        except Exception:
            record = dict(detail=bounded_detail(f'{current_phase}: {type(error).__name__}: {error}'))
        print(ERROR_MARKER + json.dumps(record), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(worker_main(sys.argv[1] if len(sys.argv) > 1 else ''))
