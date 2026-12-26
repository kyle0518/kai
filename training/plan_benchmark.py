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

MARKER = 'KAI_PLAN_BENCHMARK '
ERROR_MARKER = 'KAI_PLAN_BENCHMARK_ERROR '
PHASE_MARKER = 'KAI_PLAN_BENCHMARK_PHASE '
DETAIL_LINES = 6
DETAIL_CHARS = 1280
ANSI = re.compile(r'\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))')
TOKEN = re.compile(r'\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,})\b')
PYTHON_ERROR = re.compile(r'\b(?:[\w.]*Error|[\w.]*Exception|SystemExit):')
STARTUP_TIMEOUT = 300
TIMEOUT = 120
POLL_SECONDS = 2
HEARTBEAT_SECONDS = 30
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
        runtime += f' (KAI pins {expected})'
    if module_path := getattr(sys.modules.get('transformers'), '__file__', None):
        runtime += f'; module: {module_path}'
    detail.append(runtime)
    text = str(error)
    wrong_mask_api = 'unexpected keyword argument' in text and (
        'create_causal_mask' in text or 'create_recurrent_attention_mask' in text)
    if (expected and installed != expected) or wrong_mask_api:
        detail.append('Use the pinned environment: run .venv/bin/python kai plan … after setup.')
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
    lines = [line for line in output.splitlines() if PHASE_MARKER not in line]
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


def worker_phases(output):
    if isinstance(output, bytes):
        output = output.decode(errors='replace')
    for line in (output or '').splitlines():
        _, marker, data = line.partition(PHASE_MARKER)
        if not marker:
            continue
        try:
            item = json.loads(data)
        except ValueError:
            continue
        if not isinstance(item, dict) or not isinstance(item.get('name'), str):
            continue
        yield item


def wait_for_trial(worker, stop_worker, *, started, startup_timeout, timeout, show_progress=None):
    # Popen.communicate can be retried after TimeoutExpired without losing the
    # captured output. The worker and parent share the system monotonic clock.
    startup_deadline = started + startup_timeout
    deadline = startup_deadline
    measuring = False
    current = None
    last_printed = None
    last_notice = started

    def progress(now, *, final=False):
        nonlocal last_notice, last_printed
        name = bounded_detail(current['name']) if current else 'Waiting for the worker to start'
        done = current.get('completed') if current else None
        key = name, done
        if show_progress is None or (final and done != WARMUP + SAMPLES):
            return
        if key == last_printed and (final or now - last_notice < HEARTBEAT_SECONDS):
            return
        count = None
        if type(done) is int and WARMUP <= done <= WARMUP + SAMPLES:
            count = (done - WARMUP, SAMPLES, 'timed updates')
        if key == last_printed:
            at = current.get('at') if current else None
            since = at if type(at) in (int, float) and started <= at <= now else started
            name += f' ({int(now - since)}s in this stage)'
        show_progress(name, count=count)
        last_printed = key
        last_notice = now

    while True:
        try:
            output, _ = worker.communicate(timeout=max(0, min(POLL_SECONDS, deadline - perf_counter())))
        except subprocess.TimeoutExpired as error:
            now = perf_counter()
            for item in worker_phases(error.output):
                current = item
                stamp = item.get('at')
                if (not measuring and item.get('timing') is True and type(stamp) in (int, float)
                        and started <= stamp <= min(now, startup_deadline)):
                    measuring = True
                    deadline = stamp + timeout
            if now >= deadline:
                output = stop_worker() or error.output
                # stdout may have advanced during cleanup; timeout_phase still
                # names the deadline in force when the stop decision was made.
                final = list(worker_phases(output))
                if final:
                    current = final[-1]
                name = bounded_detail(current['name']) if current else None
                which = 'measurement' if measuring else 'startup/warm-up'
                seconds = timeout if measuring else startup_timeout
                message = f'Exceeded the {seconds:g}s {which} limit.'
                if name:
                    message += f' Last reported stage: {name}.'
                return None, dict(failed_trial('timeout', message, output),
                                  timeout_phase='measurement' if measuring else 'startup',
                                  last_stage=name)
            progress(now)
        except BaseException:
            # A cancelled plan must not leave orphan torchrun ranks using the GPUs.
            stop_worker()
            raise
        else:
            final = list(worker_phases(output))
            if final:
                current = final[-1]
                progress(perf_counter(), final=True)
            return output, None


def worker_command(layout, visible, *, payload, timeout=None, startup_timeout=None, show_progress=None):
    timeout = payload.get('measurement_timeout', TIMEOUT) if timeout is None else timeout
    startup_timeout = payload.get('startup_timeout', STARTUP_TIMEOUT) if startup_timeout is None else startup_timeout
    ranks = len(layout.cards) if layout.mode in ('ddp', 'fsdp2') else 1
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
        child += ['-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                  '--local-addr=127.0.0.1', '--max-restarts=0',
                  f'--nproc-per-node={ranks}', '--module']
    else:
        child += ['-m']
    child += ['training.plan_benchmark', json.dumps(payload, separators=(',', ':'))]
    started = perf_counter()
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
        try:
            return worker.communicate(timeout=5)[0]
        except subprocess.TimeoutExpired as error:
            return error.output

    output, failure = wait_for_trial(worker, stop_worker, started=started, startup_timeout=startup_timeout,
                                     timeout=timeout, show_progress=show_progress)
    if failure is not None:
        return failure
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
    from .qwen import text_classes

    _, causal_lm = text_classes(config.model_type)
    model = causal_lm._from_config(config, dtype=dtype, attn_implementation=attention_backend)
    model.tie_weights()
    return model


def synthetic_targets(index, length, vocab_size):
    """The same global row has identical tokens regardless of the number of replicas."""
    rng = random.Random(371 + index)
    return [rng.randrange(1, vocab_size) for _ in range(length - 1)]


def train_trial(payload, *, phase=lambda _name, **_state: None):
    phase('Importing training packages')
    import torch

    from . import distributed, fsdp2, full, mp_pipeline, precision, qwen, train
    from kai_model import mtp, mtp_config
    from kai_model.architecture_config import architecture_settings, stored_lora_version

    phase('Reading model configuration')
    mode = payload['mode']
    is_fsdp = mode == 'fsdp2'
    microbatches = payload.get('microbatches', MICROBATCHES)
    saved_architecture = payload.get('architecture_config')
    if saved_architecture is not None:
        settings = architecture_settings(
            saved_architecture['architecture'], layers=saved_architecture['layers'],
            repeats=saved_architecture.get('repeats'), experts=saved_architecture.get('experts'),
            depth=payload['config']['num_hidden_layers'],
            s0=saved_architecture.get('s0', False),
            block_attnres=saved_architecture.get('block_attnres', False),
            loop_lora=saved_architecture.get('loop_lora', False),
            loop_lora_rank=saved_architecture.get('loop_lora_rank'),
            loop_lora_version=stored_lora_version(saved_architecture),
            gated_residual=saved_architecture.get('gated_residual', False), esc=saved_architecture.get('esc', False))
    else:
        settings = architecture_settings(
            payload['architecture'], depth=payload['config']['num_hidden_layers'],
            gated_residual=payload.get('gated_residual', False), esc=payload.get('esc', False),
            s0=payload.get('s0', False),
            block_attnres=payload.get('block_attnres', False),
            loop_lora_rank=payload.get('loop_lora_rank'),
            loop_lora=payload.get('loop_lora', False), loop_layers=payload.get('loop_layers'))
    args = SimpleNamespace(stage=payload['stage'], model=payload['model'], revision=None, device='cuda',
                           method='full', architecture_config=settings,
                           loop_layers=payload.get('loop_layers'),
                           attention_backend='sdpa', split_model=mode == 'split', fsdp2=is_fsdp,
                           mixed_precision=payload['mixed_precision'], tf32='on' if payload['tf32'] else 'off',
                           optimizer=payload['optimizer'], mp_pipeline=payload.get('mp_pipeline', False),
                           batch_size=payload['batch_size'], max_length=payload['max_length'],
                           gradient_accumulation=microbatches)
    args._kai_architecture_resolved = saved_architecture is not None
    config_cls, _ = qwen.text_classes(payload['config']['model_type'])
    config = config_cls.from_dict(payload['config'])

    def random_backbone(*_, dtype, attention_backend, **__):
        # The real trainer's FP32 master layout, checkpointing and GDN routing are
        # used below; only the weights and inputs are synthetic.
        model = random_model(config, dtype, attention_backend)
        if depth := payload.get('mtp_depth'):
            # Synthetic trials never open original model or MTP weights.
            mtp.attach(model, mtp.Predictor(model.config).to(dtype=dtype), payload['mtp_weight'], depth)
        return model

    args.optimizer_mix = payload.get('optimizer_mix')
    args.linear_ce = payload.get('linear_ce')
    args.gdn_compile_workers = payload.get('gdn_compile_workers')
    with ExitStack() as stack:
        phase('Starting CUDA')
        group = distributed.Group.open('cuda', stack) if mode in ('ddp', 'fsdp2') else None
        device, _, hw = train.configure_device('cuda', local_rank=group.local if group else None)
        dtype = precision.runtime(torch, args, device, hw, group=group)
        requested_ple = payload.get('ple_groups')
        count = payload['batch_size']
        length = payload['max_length']
        world = group.size if group else 1
        rank = group.rank if group else 0
        total = count * microbatches * world

        def example(index):
            return train.Example([1], synthetic_targets(index, length, config.vocab_size))

        indices = range(rank, total, world)
        if requested_ple:
            from kai_model import ple_config

            # Build the same lookup vocabulary on every replica before taking its shard.
            rows = [example(i) for i in range(total)]
            args._kai_ple_index = ple_config.build(
                rows, SimpleNamespace(all_special_ids=[], eos_token_id=None, pad_token_id=0), requested_ple)
            examples = [rows[i] for i in indices]
            del rows
        else:
            examples = [example(i) for i in indices]
        tokens = count * world * (length - 1) * microbatches
        torch.manual_seed(319)
        phase('Building synthetic model and checking kernels')
        with patch.object(qwen, 'load_model', random_backbone):
            model = train.create_model(args, dtype, device, hw)
        phase('Setting up the optimizer and GPU layout')
        args.mtp = bool(payload.get('mtp_depth'))
        mp_pipeline.configure(model, args, hw)
        parallel = None
        if group:
            if is_fsdp:
                fsdp2.wrap(model, device, group, dtype, False)
                wrapper = model
            else:
                wrapper = group.wrap(model, device)
            parallel = (group, wrapper, tokens, examples[:count])
        lr = full.default_lr(args.stage, args.optimizer)
        mix = dict(mix_config=args.optimizer_mix, stage=args.stage) if args.optimizer == 'mix' else {}
        optimizer = full.optimizer(model, lr, args.optimizer, **mix)
        scaler = torch.amp.GradScaler('cuda', enabled=(dtype == torch.float16))
        times = []
        local_devices = (0, 1) if mode == 'split' else (device,)
        for step in range(WARMUP + SAMPLES):
            if step < WARMUP:
                phase('Warming up (may compile kernels)', completed=step)
            if group:
                torch.cuda.synchronize(device)
                torch.distributed.barrier(device_ids=[group.local])
            else:
                for local_device in local_devices:
                    torch.cuda.synchronize(local_device)
            if step >= WARMUP:
                phase('Measuring', completed=step, timing=step == WARMUP)
            start = perf_counter()
            rows = list(train.batches(examples, count)) if group else examples
            high = payload.get('mtp_depth')
            depth = (mtp_config.depth_at(payload.get('seed', 42), step, payload.get('mtp_min_depth', high), high)
                     if high else None)
            train.update(model, optimizer, scaler, rows, count, 0, device, parallel=parallel, mtp_depth=depth)
            if group:
                torch.cuda.synchronize(device)
                elapsed = max(group.numbers(round((perf_counter() - start) * 1e6), device)) / 1e6
            else:
                for local_device in local_devices:
                    torch.cuda.synchronize(local_device)
                elapsed = perf_counter() - start
            if step >= WARMUP:
                times.append(elapsed)
        if group is None or group.rank == 0:
            phase('Collecting trial results', completed=WARMUP + SAMPLES)
            print(MARKER + json.dumps(dict(step_seconds=times, tokens_per_step=tokens)), flush=True)


def worker_main(raw):
    current_phase = 'Parsing worker arguments'

    def phase(name, *, completed=None, timing=False):
        nonlocal current_phase
        current_phase = name
        if os.environ.get('RANK', '0') == '0':
            print(PHASE_MARKER + json.dumps(dict(name=name, completed=completed, timing=timing,
                                                 at=perf_counter())), flush=True)

    try:
        phase(current_phase)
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
