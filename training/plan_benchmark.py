"""Bounded, isolated synthetic full-training timings for the planner."""
from contextlib import ExitStack, nullcontext
from importlib.metadata import PackageNotFoundError, version
import errno
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter
import traceback
from types import SimpleNamespace
from unittest.mock import patch

from .arguments import CONTEXT_MODES, PROCESS_MODES
from .planning.workload import synthetic_targets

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
    from .dependency_profiles import profile_for_runtime
    try:
        return profile_for_runtime().transformers
    except ValueError:
        # Diagnostics must not assume the primary pin for an unidentified
        # interpreter/Torch ABI, or hide the original worker exception.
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
    if note := getattr(error, '_kai_trial_memory', None):
        detail.append(note)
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


def wait_for_trial(worker, stop_worker, *, started, startup_timeout, timeout, show_progress=None,
                   samples=SAMPLES, end_by=None, trace=None, warmup_limit=None, progress_timeout=False,
                   warmup_steps=WARMUP):
    # Popen.communicate can be retried after TimeoutExpired without losing the
    # captured output. The worker and parent share the system monotonic clock.
    end_by = math.inf if end_by is None else end_by
    startup_deadline = min(started + startup_timeout, end_by)
    deadline = startup_deadline
    measuring = False
    current = None
    last_printed = None
    last_notice = started
    forwarded = 0
    processed = 0
    last_advance = started

    def phases(output):
        # communicate() returns cumulative output, including fast stages which
        # started and finished between two polls. Forward each exactly once.
        nonlocal forwarded
        items = list(worker_phases(output))
        if trace:
            for item in items[forwarded:]:
                name = bounded_detail(item['name'])
                done = item.get('completed')
                if type(done) is int and warmup_steps <= done <= warmup_steps + samples:
                    name += f' | {done - warmup_steps}/{samples} timed updates'
                trace(name)
            forwarded = len(items)
        return items

    def progress(now, *, final=False):
        nonlocal last_notice, last_printed
        name = bounded_detail(current['name']) if current else 'Waiting for the worker to start'
        done = current.get('completed') if current else None
        key = name, done
        if show_progress is None or (final and done != warmup_steps + samples
                                     and not name.startswith('Collecting trial results | screen')):
            return
        if key == last_printed and (final or now - last_notice < HEARTBEAT_SECONDS):
            return
        count = None
        if type(done) is int and warmup_steps <= done <= warmup_steps + samples:
            count = (done - warmup_steps, samples, 'timed updates')
        if key == last_printed:
            at = current.get('at') if current else None
            since = at if type(at) in (int, float) and started <= at <= now else started
            name += f' ({int(now - since)}s in this stage)'
        show_progress(name, count=count)
        last_printed = key
        last_notice = now

    while True:
        poll_deadline = deadline
        if progress_timeout and not measuring and current:
            limit, stamp = current.get('probe_seconds'), current.get('at')
            if (type(limit) in (int, float) and limit > 0 and
                    type(stamp) in (int, float)):
                poll_deadline = min(poll_deadline, stamp + limit)
        try:
            output, _ = worker.communicate(timeout=max(0, min(POLL_SECONDS, poll_deadline - perf_counter())))
        except subprocess.TimeoutExpired as error:
            now = perf_counter()
            items = phases(error.output)
            if progress_timeout:
                # Verify has an inactivity watchdog, not an absolute trial
                # duration. Only *new*, timely, genuine progress resets it.
                # Replayed cumulative output or passive GDN heartbeats cannot
                # keep a stuck worker alive; an explicit total cap still wins.
                for item in items[processed:]:
                    current = item
                    stamp = item.get('at')
                    if (item.get('progress', True) and type(stamp) in (int, float)
                            and last_advance <= stamp <= min(now, deadline)):
                        measuring = measuring or item.get('timing') is True
                        last_advance = stamp
                        deadline = min(stamp + (timeout if measuring else startup_timeout), end_by)
                processed = len(items)
            else:
                # Plan's existing fixed startup and measurement windows.
                for item in items:
                    current = item
                    stamp = item.get('at')
                    if (not measuring and warmup_limit and warmup_limit > startup_timeout
                            and type(item.get('completed')) is int and 0 <= item['completed'] < warmup_steps
                            and type(stamp) in (int, float) and started <= stamp <= min(now, startup_deadline)):
                        startup_timeout = warmup_limit
                        deadline = startup_deadline = min(started + startup_timeout, end_by)
                    if (not measuring and item.get('timing') is True and type(stamp) in (int, float)
                            and started <= stamp <= min(now, startup_deadline)):
                        measuring = True
                        deadline = min(stamp + timeout, end_by)
            # The optional probe cap applies only while the worker is still
            # probing. Import, initialization and warmup have their own stages.
            probe_limit = (current or {}).get('probe_seconds')
            probe_start = (current or {}).get('at')
            cold = (not measuring and now < end_by and isinstance(probe_limit, (float, int))
                    and probe_limit > 0 and isinstance(probe_start, (float, int))
                    and now >= probe_start + probe_limit)
            if cold or now >= deadline:
                output = stop_worker() or error.output
                # stdout may have advanced during cleanup; timeout_phase still
                # names the deadline in force when the stop decision was made.
                final = phases(output)
                if final:
                    current = final[-1]
                name = bounded_detail(current['name']) if current else None
                which = 'measurement' if measuring else 'startup/warm-up'
                seconds = timeout if measuring else startup_timeout
                exhausted = not cold and deadline == end_by
                idle_probe = (progress_timeout and not measuring and not exhausted and name is not None
                              and (name.startswith('Probing Gated DeltaNet') or name.startswith('GDN +')))
                message = ('Total time budget exhausted.' if exhausted else
                           f'No worker progress for {seconds:g}s during {which}.' if progress_timeout else
                           f'Exceeded the {seconds:g}s {which} limit.')
                if cold:
                    message = f'Gated DeltaNet probe exceeded {probe_limit:g}s.'
                if name:
                    message += f' Last reported stage: {name}.'
                return None, dict(failed_trial('timeout', message, output),
                                  budget_exhausted=exhausted,
                                  timeout_phase='gdn_probe' if cold or idle_probe else 'measurement' if measuring else 'startup',
                                  last_stage=name)
            progress(now)
        else:
            final = phases(output)
            if final:
                current = final[-1]
                progress(perf_counter(), final=True)
            return output, None


def worker_command(layout, visible, *, payload, timeout=None, startup_timeout=None, show_progress=None):
    options = dict(timeout=timeout, startup_timeout=startup_timeout, show_progress=show_progress)
    if payload.get('progress_timeout'):
        with tempfile.TemporaryDirectory(prefix='kai-progress-') as directory:
            progress_path = str(Path(directory) / 'progress')
            return _worker_command(layout, visible, dict(payload, progress_path=progress_path), options)
    return _worker_command(layout, visible, payload, options)


def _worker_command(layout, visible, payload, options):
    raw = json.dumps(payload, separators=(',', ':'))
    if len(raw) < 64000:
        return _launch(layout, visible, payload, raw, **options)
    # Avoid Linux's per-argument size limit on large packed updates.
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8') as file:
        file.write(raw)
        file.flush()
        return _launch(layout, visible, payload, '@' + file.name, **options)


def _unconfirmed(payload, result, ranks):
    """Optional kernels and collectives must positively identify the path they exercised."""
    decoder = result.get('decoder_kernels') or {}
    attention = payload.get('attention_backend') or ''
    if attention.startswith('flash_attention_') and decoder.get('attention') != attention:
        return attention
    if payload.get('fused_ops') == 'liger' and (decoder.get('fused_ops') != 'liger'
                                                or not decoder.get('rms_norm') or not decoder.get('swiglu')):
        return 'Liger decoder'
    if payload.get('float8') not in (None, 'off'):
        fp8 = result.get('float8') or {}
        if fp8.get('recipe') != payload['float8'] or not fp8.get('modules'):
            return 'FP8'
    if payload.get('mode') in CONTEXT_MODES and (result.get('context_parallel') or {}).get('world_size') != ranks:
        return 'context parallelism'
    for setting in ('ddp_batched_grad_copy', 'fsdp_prefetch_depth', 'fsdp_cpu_offload'):
        if payload.get(setting) and result.get(setting) != payload[setting]:
            return setting


def _launch(layout, visible, payload, raw, *, timeout, startup_timeout, show_progress):
    timeout = payload.get('measurement_timeout', TIMEOUT) if timeout is None else timeout
    startup_timeout = payload.get('startup_timeout', STARTUP_TIMEOUT) if startup_timeout is None else startup_timeout
    ranks = len(layout.cards) if layout.mode in PROCESS_MODES else 1
    # The planner has already gated this layout on VRAM. Linux free-page counts
    # omit reclaimable memory and are not a reliable reason to skip a CUDA trial.
    env = dict(os.environ)
    for key in ('LOCAL_RANK', 'RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
                'MASTER_ADDR', 'MASTER_PORT', 'TORCHELASTIC_RUN_ID'):
        env.pop(key, None)
    if visible is not None:
        env['CUDA_VISIBLE_DEVICES'] = visible
    env.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if payload.get('cpu_compile_lanes', 1) > 1:
        from .cpu_resources import LANE_INDEX_ENV, LANES_ENV

        env[LANES_ENV] = str(payload['cpu_compile_lanes'])
        env[LANE_INDEX_ENV] = str(payload.get('cpu_compile_lane_index', 0))
    if payload.get('device', 'cuda') == 'cuda':
        # Share Triton's kernel tuning across isolated trials.
        env.setdefault('TRITON_CACHE_AUTOTUNING', '1')
    child = [sys.executable]
    if ranks > 1:
        child += ['-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                  '--local-addr=127.0.0.1', '--max-restarts=0',
                  f'--nproc-per-node={ranks}', '--module']
    else:
        child += ['-m']
    child += ['training.plan_benchmark', raw]
    started = perf_counter()
    guarded = sys.platform == 'linux'
    if guarded:
        guard = Path(__file__).with_name('trial_guard.py')
        if payload.get('progress_timeout'):
            # Verify has no default absolute trial limit. The independently
            # supervised progress sidecar prevents even a blocked terminal
            # callback from leaving a permanently stalled worker alive.
            from .benchmarking.process import supervised

            end_by = payload.get('end_by')
            child = supervised(child, math.inf if end_by is None else end_by + 2,
                               progress_path=payload['progress_path'],
                               idle_timeout=max(startup_timeout, timeout) + 2)
        else:
            # Explicitly fixed-window diagnostic callers retain the absolute watchdog.
            limit = started + max(startup_timeout, payload.get('warmup_limit', 0)) + timeout
            if payload.get('end_by') is not None:
                limit = min(limit, payload['end_by'])
            child = [sys.executable, str(guard), str(os.getpid()), str(limit + 2), *child]
    try:
        worker = subprocess.Popen(child, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, start_new_session=True)
    except OSError as exc:
        if exc.errno == errno.ENOMEM:
            return dict(status='host_oom', error='The operating system reported insufficient RAM when starting the trial.')
        return dict(status='skipped', error=f'Could not start the trial: {exc}')

    stopping = False

    def stop_worker():
        nonlocal stopping
        stopping = True
        try:
            if guarded:
                # The guard must stay alive to reap ranks outside our session.
                worker.terminate()
            else:
                os.killpg(worker.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            return worker.communicate(timeout=5)[0]
        except subprocess.TimeoutExpired as error:
            raise RuntimeError('Trial cleanup did not finish within 5s. Stopping further trials. '
                               'Check nvidia-smi before retrying.') from error

    try:
        diagnostic = payload.get('gdn_diagnostic')
        stream_phases = diagnostic or payload.get('trace_packed_gdn')
        output, failure = wait_for_trial(worker, stop_worker, started=started, startup_timeout=startup_timeout,
                                         timeout=timeout, show_progress=None if stream_phases else show_progress,
                                         trace=show_progress if stream_phases else None,
                                         warmup_limit=payload.get('warmup_limit'),
                                         samples=payload.get('samples', SAMPLES), end_by=payload.get('end_by'),
                                         warmup_steps=payload.get('warmup_steps', WARMUP),
                                         progress_timeout=bool(payload.get('progress_timeout')))
    finally:
        # Also covers signals and progress callbacks inside timeout handling.
        if worker.returncode is None and not stopping:
            stop_worker()
    if failure is not None:
        return failure
    if guarded and (worker.returncode == 124 or payload.get('progress_timeout') and worker.returncode == 125):
        message = ('Trial watchdog saw no worker progress. Workers reaped.' if worker.returncode == 125 else
                   'Trial watchdog deadline exceeded. Workers reaped.')
        return dict(failed_trial('timeout', message, output), timeout_phase='watchdog',
                    **({'budget_exhausted': worker.returncode == 124 and payload.get('end_by') is not None}
                       if payload.get('progress_timeout') else {}))
    for line in reversed(output.splitlines()):
        if worker.returncode == 0 and line.startswith(MARKER):
            try:
                result = json.loads(line[len(MARKER):])
                if diagnostic:
                    if (result.get('status') == 'passed' and result.get('backend') == 'fla+causal-conv1d'
                            and math.isfinite(result['probe_seconds']) and result['probe_seconds'] >= 0):
                        return result
                    continue
                if payload.get('probe_kind') and result.get('status') == 'fallback':
                    return result
                if result.get('status') == 'compile_unstable':
                    return result
                if result.get('status') == 'failed' and result.get('activation_offload_exercised') is False:
                    # Preserve measured pool/exclusion diagnostics instead of
                    # reducing an entirely resident trial to a generic error.
                    return result
                if missing := _unconfirmed(payload, result, ranks):
                    return failed_trial('failed', f'Training worker did not confirm {missing}.', output)
                ce_backend = (payload.get('linear_ce') or {}).get('backend')
                if (ce_backend in ('fused', 'cut', 'streamed', 'fused-hybrid') and not result.get('measured_peak_bytes')
                        and payload.get('device', 'cuda') != 'cpu'):
                    return failed_trial('failed', f'{ce_backend.capitalize()} CE trial returned no measured VRAM peak.', output)
                from .verification.evidence import valid_mtp_witness
                if not valid_mtp_witness(payload, result):
                    return failed_trial('failed', 'Training worker did not confirm each executed MTP depth gradient.', output)
                from .verification.screen import allowed_result
                if allowed_result(payload, result, payload.get('samples', SAMPLES)):
                    average = statistics.mean if payload.get('quick_verify') else statistics.median
                    rate = result['tokens_per_step'] / average(result['step_seconds'])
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
    from kai_model.hf_compat import attach_batched_logits

    attach_batched_logits(model)
    return model


def memory_snapshot(cuda, devices, group, device):
    """Collect whole-layout VRAM counters outside the timed update."""
    def gather(values):
        return group.numbers(values[0], device) if group else values

    return dict(peak_bytes=gather([cuda.max_memory_allocated(d) for d in devices]),
                reserved_peak_bytes=gather([cuda.max_memory_reserved(d) for d in devices]),
                available_bytes=gather([cuda.mem_get_info(d)[0] + cuda.memory_reserved(d) for d in devices]))


def merge_memory_peaks(previous, current):
    if previous is None:
        return current
    return {key: [fn(a, b) for a, b in zip(previous[key], values, strict=True)]
            for key, values in current.items()
            for fn in (min if key == 'available_bytes' else max,)}


def train_trial(payload, *, phase=lambda _name, **_state: None):
    started = perf_counter()
    phase('Importing training packages')
    import torch

    from . import distributed, fsdp2, full, mp_pipeline, precision, qwen, train
    from kai_model import mtp, mtp_config
    from kai_model.architecture_config import architecture_settings, stored_lora_version

    phase('Reading model configuration')
    mode = payload['mode']
    target = payload.get('device', 'cuda')
    samples = payload.get('samples', SAMPLES)
    warmup_steps = payload.get('warmup_steps', WARMUP)
    if type(warmup_steps) is not int or not 1 <= warmup_steps <= 10:
        raise ValueError('Warmup updates must be between 1 and 10')
    checks = {}
    quick = payload.get('quick_verify', False)
    if quick:
        from .verification import screen

        if not payload.get('verify') or samples < 3:
            raise ValueError('Quick screening requires verification and at least three available updates')
        quick_depths = screen.depths(payload, warmup_steps, samples)
        checks['quick_verify'] = True
    is_fsdp = mode in ('fsdp2', 'cp-fsdp2')
    microbatches = payload.get('microbatches', MICROBATCHES)
    saved_architecture = payload.get('architecture_config')
    if saved_architecture is not None:
        settings = architecture_settings(
            saved_architecture['architecture'], layers=saved_architecture['layers'],
            repeats=saved_architecture.get('repeats'), experts=saved_architecture.get('experts'),
            depth=payload['config']['num_hidden_layers'],
            s0=saved_architecture.get('s0', False),
            lastkv_chunk_size=saved_architecture.get('lastkv_chunk_size'),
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
            lastkv_chunk_size=payload.get('lastkv_chunk_size'),
            block_attnres=payload.get('block_attnres', False),
            loop_lora_rank=payload.get('loop_lora_rank'),
            loop_lora=payload.get('loop_lora', False), loop_layers=payload.get('loop_layers'))
    args = SimpleNamespace(stage=payload['stage'], model=payload['model'], revision=payload.get('revision'), device=target,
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
        if payload.get('verify') or payload.get('snapshot_path'):
            from .benchmarking.weights import initialize
            loading = perf_counter()
            model, checks['snapshot_status'] = initialize(
                torch, lambda: random_model(config, dtype, attention_backend), payload, phase, rank=rank)
            checks['initialization_seconds'] = perf_counter() - loading
        else:
            phase('Initializing synthetic weights on CPU')
            model = random_model(config, dtype, attention_backend)
        if depth := payload.get('mtp_depth'):
            # Synthetic trials never open original model or MTP weights.
            mtp.attach(model, mtp.Predictor(model.config).to(dtype=dtype), payload['mtp_weight'], depth)
        phase('Placing model on ' + target)
        return model

    from . import execution
    from .planning import cache as trial_cache, workload as trial_workload

    spec = payload.get('workload')
    args.packing = spec['packing'] if spec else 'off'
    if payload.get('attention_backend', 'auto') != 'auto':
        args._explicit_attention = True
        args.attention_backend = payload['attention_backend']
    args.varlen_attention = payload.get('varlen_attention')
    args.varlen_gdn = payload.get('varlen_gdn')
    args.gdn_kernels = payload.get('gdn_kernels', 'auto')
    args.require_gdn_kernels = payload.get('require_gdn_kernels', False)
    args.optimizer_mix = payload.get('optimizer_mix')
    args.linear_ce = payload.get('linear_ce')
    args.fsdp_policy = payload.get('fsdp_policy')
    args.fsdp_cpu_offload = payload.get('fsdp_cpu_offload', False)
    args.fsdp_prefetch_depth = payload.get('fsdp_prefetch_depth')
    args.mp_size = payload.get('mp_size')
    args.mp_cuts = payload.get('mp_cuts')
    args.activation_checkpointing = payload.get('activation_checkpointing', 'full')
    args.activation_offload = payload.get('activation_offload')
    args.fused_ops = payload.get('fused_ops', 'torch')
    args.float8 = payload.get('float8', 'off')
    args.context_parallel = mode in CONTEXT_MODES
    args.ddp_batched_grad_copy = payload.get('ddp_batched_grad_copy', False)
    args.activation_offload_mib = payload.get('activation_offload_mib', 1024)
    args.h2d_prefetch = payload.get('h2d_prefetch', 'off')
    args.compile_mode = payload.get('compile_mode', 'off')
    args.gdn_compile_workers = payload.get('gdn_compile_workers')
    with ExitStack() as stack:
        phase('Starting ' + target)
        group = distributed.Group.open(target, stack) if mode in PROCESS_MODES else None
        device, _, hw = train.configure_device(target, local_rank=group.local if group else None)
        dtype = precision.runtime(torch, args, device, hw, group=group)
        if payload.get('gdn_diagnostic'):
            from .benchmarking.gdn import diagnose
            result = diagnose(torch, args, dtype, config, phase, payload.get('probe_seconds'))
            print(MARKER + json.dumps(result), flush=True)
            return
        requested_ple = payload.get('ple_groups')
        count = payload['batch_size']
        length = payload['max_length']
        world = group.size if group else 1
        rank = group.rank if group else 0
        replicas = 1 if args.context_parallel else world
        replica = 0 if args.context_parallel else rank
        total = count * microbatches * replicas

        def example(index):
            return train.Example([1], synthetic_targets(index, length, config.vocab_size))

        if spec:
            if len(spec['ranks']) != replicas:
                raise ValueError('Trial rank count mismatch')
            examples, fallback, lookup = trial_workload.materialize(
                spec, replica, config.vocab_size, ple=bool(requested_ple))
            tokens = spec['supervised_tokens']
            if args.context_parallel:
                from kai_model.context_parallel import local_token_count
                local_tokens = local_token_count(examples, rank, world)
            else:
                local_tokens = sum(train.token_count(batch) for batch in examples)
            actual = sum(group.numbers(local_tokens, device)) if group else local_tokens
            if actual != tokens:
                raise ValueError('Materialized trial supervision differs from the planned token count')
        else:
            lookup = [example(i) for i in range(total)] if requested_ple else None
            examples = [example(i) for i in range(replica, total, replicas)]
            fallback = examples[:count]
            tokens = total * (length - 1)
        if requested_ple:
            from kai_model import ple_config
            args._kai_ple_index = ple_config.build(
                lookup, SimpleNamespace(all_special_ids=[], eos_token_id=None, pad_token_id=0), requested_ple)
            del lookup
        torch.manual_seed(319)
        if target == 'cuda' and args.gdn_kernels != 'off':
            phase('Probing Gated DeltaNet forward/backward (may compile Triton)',
                  probe_seconds=payload.get('probe_seconds'))
        with ExitStack() as startup:
            if target == 'cuda' and args.gdn_kernels != 'off' and payload.get('plan_gdn_progress'):
                from .benchmarking.gdn import plan_probe_trace

                startup.enter_context(plan_probe_trace(phase, payload.get('probe_seconds')))
            startup.enter_context(patch.object(qwen, 'load_model', random_backbone))
            model = train.create_model(args, dtype, device, hw)
        kind = payload.get('probe_kind')
        with ExitStack() as probes:
            if (target == 'cuda' and 'lastkv_chunk_size' not in settings
                    and args.packing == 'bfd' and args.gdn_kernels != 'off'
                    and args.varlen_gdn in (None, 'auto', 'native')):
                from .triton_warmup import parallel_autotune
                phase('Probing packed Gated DeltaNet forward/backward (may compile Triton)')
                if payload.get('trace_packed_gdn'):
                    from .benchmarking.gdn import packed_trace
                    probes.enter_context(packed_trace(phase, checks))
                probes.enter_context(parallel_autotune(args.gdn_compile_workers))
            else:
                phase('Checking packed execution backends')
            execution.configure(model, args, dtype, device, hw, group=group)
            if 'compile' in hw:
                hw['compile']['observe_calls'] = True
        for feature in ('decoder_kernels', 'float8', 'context_parallel', 'ddp_batched_grad_copy', 'fsdp_prefetch_depth'):
            if feature in hw:
                checks[feature] = hw[feature]
        if kind and hw['varlen'][kind]['backend'] != 'native':
            if not rank:
                print(MARKER + json.dumps(dict(status='fallback', varlen=hw['varlen'],
                                               error=hw['varlen'][kind]['reason'])), flush=True)
            return
        phase('Setting up the optimizer and GPU layout')
        args.mtp = bool(payload.get('mtp_depth'))
        mp_pipeline.configure(model, args, hw)
        if payload.get('verify_combo'):
            from .benchmarking.checks import audit_worker
            audit_worker(payload, model, hw)
        parallel = None
        if group:
            if is_fsdp:
                fsdp2.wrap(model, device, group, dtype, args.fsdp_cpu_offload)
                if args.fsdp_cpu_offload:
                    if not all(p.to_local().device.type == 'cpu' for p in model.parameters()):
                        raise RuntimeError('FSDP2 CPU state offload was not applied')
                    checks['fsdp_cpu_offload'] = True
                wrapper = model
            else:
                options = dict(batched_grad_copy=True) if args.ddp_batched_grad_copy else {}
                wrapper = group.wrap(model, device, **options)
            parallel = (group, wrapper, tokens, fallback)
        lr = full.default_lr(args.stage, args.optimizer)
        mix = dict(mix_config=args.optimizer_mix, stage=args.stage) if args.optimizer == 'mix' else {}
        optimizer = full.optimizer(model, lr, args.optimizer, **mix)
        scaler = torch.amp.GradScaler('cuda', enabled=(dtype == torch.float16))
        times = []
        local_devices = tuple(range(len(hw['partitions']))) if mode == 'split' else (device,)
        if mode == 'split':
            checks['stage_ends'] = [p['end_layer'] for p in hw['partitions']]
        if target == 'cpu':
            torch.set_num_threads(1)
            local_devices = ()
        handle = hit = None
        cache_status = 'off'
        cpu_queue = None
        if spec and 'prefetch_depth' in payload:
            cpu_queue = stack.enter_context(trial_workload.update_queue(
                spec, replica, config.vocab_size, payload['prefetch_depth'],
                payload.get('prefetch_mib', 256), warmup_steps + samples))
        checkpoint_trial = payload.get('checkpoint_trial')
        writer = None
        if checkpoint_trial and not rank and checkpoint_trial['mib']:
            from .engine.checkpoints import CheckpointWriter
            writer = CheckpointWriter(checkpoint_trial['mib'])
            stack.callback(writer.close)
        setup_elapsed = perf_counter() - started
        warmup_elapsed = 0.
        offload_warmup = None
        checks['warmup_steps'] = warmup_steps
        witnessed_depths, measured_memory = [], None
        if payload.get('verify') and payload.get('mtp_depth'):
            checks['mtp_depth_range'] = [payload.get('mtp_min_depth', payload['mtp_depth']), payload['mtp_depth']]
            checks['mtp_depth_evidence'] = {}
        if 'compile' in hw:
            from . import compilation

            hw['compile']['observe_shapes'] = True
            if spec:
                row_lengths = sorted({n - 1 for shard in spec['ranks'] for batch in shard for _, n, _ in batch})
                packed = spec['packing'] == 'bfd'
                batch_shapes = sorted({(1, sum(n - 1 for _, n, _ in batch)) if packed else
                                       (len(batch), max(n - 1 for _, n, _ in batch))
                                       for shard in spec['ranks'] for batch in shard})
            else:
                row_lengths = [length - 1]
                batch_shapes = [(count, length - 1)]
            checks['compile_workload'] = dict(batch_shapes=batch_shapes, row_lengths=row_lengths, repeated_update=True,
                                              packing=args.packing,
                                              length_mode='fixed' if len(row_lengths) == 1 else 'mixed')
        for step in range(warmup_steps + samples):
            if step < warmup_steps:
                label = ('Compiling ' + args.compile_mode + ' and warming up' if 'compile' in hw
                         else 'Warming up (may compile kernels)')
                phase(f'{label} | {step + 1}/{warmup_steps}' if warmup_steps > 1 else label, completed=step)
            if group:
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                torch.distributed.barrier(device_ids=[group.local] if device.type == 'cuda' else None)
            else:
                for local_device in local_devices:
                    torch.cuda.synchronize(local_device)
            if step == warmup_steps and hasattr(model, '_kai_offload'):
                pool = model._kai_offload
                pool.freeze_lookahead()
                offload_warmup = dict(stats=pool.report(), devices=pool.device_report())
            if step == warmup_steps and device.type == 'cuda':
                if payload.get('startup_peak') or payload.get('verify'):
                    startup = memory_snapshot(torch.cuda, local_devices, group, device)
                    checks.update({'startup_' + key: value for key, value in startup.items()})
                if payload.get('verify'):
                    resident = [torch.cuda.memory_allocated(d) for d in local_devices]
                    checks['post_warmup_allocated_bytes'] = group.numbers(resident[0], device) if group else resident
                for local_device in local_devices:
                    torch.cuda.reset_peak_memory_stats(local_device)
            if (step == warmup_steps and payload.get('benchmark_cache') and spec and 'compile' not in hw
                    and not hasattr(model, '_kai_offload')):
                if not rank:
                    handle, hit, cache_status = trial_cache.lookup(torch, payload, hw, warmup_steps, SAMPLES)
                if (any(group.numbers(int(bool(hit)), device)) if group else hit):
                    break
            if step == warmup_steps and 'compile' in hw:
                compile_warmup = compilation.snapshot(hw['compile'])
                # Shape/stride inventory is a cold diagnostic only. Timing
                # retains inexpensive region call counts, not per-call strings.
                hw['compile']['observe_shapes'] = False
                graphs = compile_warmup['graphs']
                if not (group.all_finite(graphs > 0, device) if group else graphs):
                    if not rank:
                        info = compilation.timing_report(compile_warmup, compile_warmup)
                        info['stable'] = False
                        print(MARKER + json.dumps(dict(status='compile_unstable', compile=info,
                              error='torch.compile did not compile any training graphs on at least one rank',
                              warmup_seconds=warmup_elapsed, **checks)), flush=True)
                    return
            if step >= warmup_steps:
                phase('Measuring', completed=step, timing=step == warmup_steps)
            start = perf_counter()
            if step == warmup_steps and checkpoint_trial:
                from .engine.checkpoints import checkpoint

                phase('Measuring periodic checkpoint and following optimizer updates', completed=step)
                signature = dict(distribution='fsdp2' if is_fsdp else 'replicated',
                                 ple=True if requested_ple else None)
                path = Path(checkpoint_trial['path'])
                if not rank or is_fsdp:
                    checkpoint(path, signature, step, model, optimizer, scaler, lead=not rank,
                               extra=dict(attempt=step, phase='train'), rotate=False, writer=writer)
            if cpu_queue is not None:
                from .prefetch import coordinate_prefetch_error

                error = None
                try:
                    rows, local_fallback = cpu_queue.take().value
                except Exception as exc:
                    error = exc
                coordinate_prefetch_error(error, group=group, device=device)
                if group:
                    parallel = (group, wrapper, tokens, local_fallback)
            else:
                rows = list(train.batches(examples, count)) if group and not spec else examples
            high = payload.get('mtp_depth')
            depth = (quick_depths[step] if quick and high else
                     mtp_config.depth_at(payload.get('seed', 42), step, payload.get('mtp_min_depth', high), high)
                     if high else None)
            if not step and payload.get('verify_lastkv_gates'):
                from .benchmarking.lastkv import HistoryGradients
                history = HistoryGradients(model)
            if step < warmup_steps and payload.get('verify') and not rank:
                from .benchmarking.warmup import progress
                warmup = progress(phase, payload, hw, completed=step)
            else:
                warmup = nullcontext()
            packing_witness = []
            if not step and payload.get('verify') and args.packing == 'bfd':
                if hasattr(model.model, 'kai_lastkv_chunk_size'):
                    stats = dict(exact_equal_batches=0, batched_documents=0, segmented_batches=0)
                    packing_witness.append(('lastkv', model.model, stats))
                if getattr(model, 'mtp', None) is not None:
                    stats = dict(compact_calls=0, compact_documents=0, segmented_calls=0)
                    packing_witness.append(('mtp', model.mtp, stats))
                for _, owner, stats in packing_witness:
                    owner._kai_packing_witness = stats
            h2d_witness = None
            if not step and payload.get('verify') and args.h2d_prefetch == 'on':
                from .benchmarking.h2d import H2DWitness
                if not hasattr(model, '_kai_copy_stream'):
                    raise RuntimeError('H2D prefetch requested but the trainer copy stream was not configured')
                h2d_witness = model._kai_h2d_witness = H2DWitness()
            try:
                with warmup:
                    loss, norm = train.update(model, optimizer, scaler, rows, count, 0, device,
                                              parallel=parallel, mtp_depth=depth)
            except torch.cuda.OutOfMemoryError as error:
                if step >= warmup_steps and 'post_warmup_allocated_bytes' in checks:
                    from .benchmarking.checks import oom_note
                    error._kai_trial_memory = oom_note(config, checks, step - warmup_steps + 1, depth)
                raise
            finally:
                if h2d_witness is not None:
                    del model._kai_h2d_witness
                for _, owner, _ in packing_witness:
                    del owner._kai_packing_witness
            if packing_witness:
                checks['packed_execution_witness'] = dict(
                    scope='first untimed warmup update, including checkpoint replay',
                    rank=rank, **{name: stats for name, _, stats in packing_witness})
            if not step and payload.get('verify'):
                phase('Warmup | sampling gradients', completed=0)
                from .benchmarking.checks import sample_gradients
                if is_fsdp:
                    from .benchmarking.checks import collect_gradients
                    gradients = collect_gradients(sample_gradients(model, allow_empty=True), group, device)
                else:
                    gradients = sample_gradients(model)
                checks.update(first_loss=loss, first_grad_norm=norm, gradients=gradients)
                if depth is not None:
                    checks['mtp_depth_evidence'][str(depth)] = dict(
                        step=step, first_loss=loss, first_grad_norm=norm, gradients=gradients)
                if payload.get('verify_lastkv_gates'):
                    checks['history_grad_norms'] = history.finish()
                if payload.get('verify_lastkv_gates') or payload.get('verify_lastkv_blend'):
                    from .benchmarking.lastkv import gate_gradients
                    checks.update(gate_gradients(model))
            if group:
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                elapsed = max(group.numbers(round((perf_counter() - start) * 1e6), device)) / 1e6
            else:
                for local_device in local_devices:
                    torch.cuda.synchronize(local_device)
                elapsed = perf_counter() - start
            if h2d_witness is not None:
                checks['h2d_prefetch'] = h2d_witness.report(rank=rank)

            if payload.get('verify') and depth is not None:
                witnessed_depths.append(depth)
                if str(depth) not in checks['mtp_depth_evidence']:
                    # Numerical evidence for a new depth is sampled AFTER
                    # collecting its elapsed time and CUDA training peak.
                    # Reset afterwards so witness allocations cannot inflate
                    # the measured peak of a later update.
                    if step >= warmup_steps and device.type == 'cuda':
                        measured_memory = merge_memory_peaks(measured_memory, memory_snapshot(
                            torch.cuda, local_devices, group, device))
                    from .benchmarking.checks import sample_gradients, collect_gradients
                    gradients = (collect_gradients(sample_gradients(model, allow_empty=True), group, device)
                                 if is_fsdp else sample_gradients(model))
                    checks['mtp_depth_evidence'][str(depth)] = dict(
                        step=step, first_loss=loss, first_grad_norm=norm, gradients=gradients)
                    if step >= warmup_steps and device.type == 'cuda':
                        for local_device in local_devices:
                            torch.cuda.synchronize(local_device)
                            torch.cuda.reset_peak_memory_stats(local_device)
            if step >= warmup_steps:
                times.append(elapsed)
                if quick and len(times) == screen.MIN_SAMPLES:
                    # Match peak memory over exactly the timed screening
                    # prefix even though the shared control may run longer.
                    if device.type == 'cuda':
                        checks['screen_peak_bytes'] = merge_memory_peaks(measured_memory, memory_snapshot(
                            torch.cuda, local_devices, group, device))['peak_bytes']
                    else:
                        checks['screen_peak_bytes'] = []
                    reason = screen.stop_reason(payload.get('screen_reference') or (), times)
                    if reason:
                        checks['screen_stop'] = reason
                        phase(f'Screen {reason} after {len(times)} timed updates', completed=step+1)
                        break
                    if payload.get('screen_reference'):
                        phase('Quick screen needs another measured update', completed=step+1)
            else:
                warmup_elapsed += elapsed
        if witnessed_depths or quick:
            checks['mtp_depths'] = witnessed_depths
        if checkpoint_trial:
            # Charge any unfinished background write to this probe; never
            # report a staged snapshot as a completed checkpoint.
            wait_started = perf_counter()
            if writer:
                writer.drain()
                checks['checkpoint_writer'] = writer.report()
                if not checks['checkpoint_writer']['completed'] or checks['checkpoint_writer']['synchronous_fallbacks']:
                    raise RuntimeError('Asynchronous checkpoint trial fell back to synchronous saving')
            wait = perf_counter() - wait_started
            if group:
                wait = max(group.numbers(round(wait * 1e6), device)) / 1e6
            if not rank:
                checks['checkpoint_cycle_seconds'] = sum(times) + wait
                checks['checkpoint_bytes'] = Path(checkpoint_trial['path']).stat().st_size
        if cpu_queue is not None:
            from dataclasses import asdict
            stats = asdict(cpu_queue.stats())
            checks['cpu_prefetch'] = dict(stats, source='cached-synthetic-token-bytes')
            if payload['prefetch_depth'] and not stats['background_fetches']:
                raise RuntimeError('CPU prefetch did not execute a background read')
        if 'compile' in hw:
            info = checks['compile'] = compilation.timing_report(compile_warmup, compilation.snapshot(hw['compile']))
            valid = info['stable'] and (info['strategy'] != 'tensor-regions' or info['coverage_verified'])
            if group:
                info['graphs_per_rank'] = group.numbers(info['graphs'], device)
                info['new_graphs_per_rank'] = group.numbers(info['timed_new_graphs'], device)
                info['coverage_verified_per_rank'] = group.numbers(int(info['coverage_verified']), device)
                valid = group.all_finite(valid, device)
            if not valid:
                # Retain the diagnostic instead of publishing unstable timings
                # as a passed throughput result or losing the graph evidence.
                if not rank:
                    print(MARKER + json.dumps(dict(status='compile_unstable',
                          error='Compilation changed during timing or intended regions were not fully exercised. '
                                'Repeat with more matched warmup updates.',
                          warmup_seconds=warmup_elapsed, step_seconds=times, **checks)), flush=True)
                return
        peaks = []
        if device.type == 'cuda':
            memory = merge_memory_peaks(measured_memory, memory_snapshot(torch.cuda, local_devices, group, device))
            peaks = memory.pop('peak_bytes')
            checks.update(memory)
        if hasattr(model, '_kai_offload'):
            pool = model._kai_offload
            local = dict(stats=pool.report(), devices=pool.device_report())
            # Keep both cumulative totals and deltas for timed updates, but
            # don't subtract high-water marks to invent a timed peak.
            fields = ('moved_bytes', 'restored_bytes', 'eligible_bytes', 'budget_fallback_bytes',
                      'inflight_fallback_bytes', 'allocation_fallback_bytes', 'moved_tensors',
                      'reused_saves', 'restore_copies', 'reused_restores', 'avoided_restore_bytes',
                      'cache_reuses', 'cross_node_reuses', 'weak_reuses', 'resident_reuses',
                      'resident_avoided_restore_bytes', 'resident_alias_skipped_bytes',
                      'resident_alias_skips', 'prefetch_copies', 'prefetched_bytes',
                      'prefetch_hits', 'prefetch_hit_bytes', 'prefetch_wasted_bytes')
            def delta(stats, before):
                return {key: stats[key] - before.get(key, 0) for key in fields}
            local['timed'] = delta(local['stats'], offload_warmup['stats'])
            local['timed_devices'] = {name: delta(stats, offload_warmup['devices'].get(name, {}))
                                      for name, stats in local['devices'].items()}
            reports = [local]
            if group:
                # Gather all counters in one collective after the timed
                # updates. Device names are worker-local CUDA ordinals.
                reports = [None] * group.size
                torch.distributed.all_gather_object(reports, local)
            rank_stats = checks['activation_offload_by_rank'] = [r['stats'] for r in reports]
            checks['activation_offload'] = {key: max(r[key] for r in rank_stats) for key in local['stats']}
            checks['activation_offload_timed_by_rank'] = [r['timed'] for r in reports]
            checks['activation_offload_timed'] = {key: max(r['timed'][key] for r in reports) for key in fields}
            checks['activation_offload_by_device'] = [
                dict(rank=i, device=name, timed=report['timed_devices'][name], **stats)
                for i, report in enumerate(reports) for name, stats in report['devices'].items()]
            checks['activation_offload_scope'] = 'warmup+measured updates; max per-rank aggregate'
            host_peaks = [r['peak_bytes'] for r in rank_stats]
            checks['activation_offload_exercised'] = all(r['timed']['moved_bytes'] > 0 for r in reports)
            checks['offloaded_bytes'] = max(host_peaks)
            if not checks['activation_offload_exercised']:
                # No claim of a successful offload if safety classification
                # or host capacity left every save resident on any rank.
                checks.update(status='failed', error='Activation offload did not move a saved activation during measured updates on every rank')
        if group is None or group.rank == 0:
            if payload.get('verify') and sys.platform == 'linux':
                import resource
                checks['worker_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            if length := payload.get('eval_cache_tokens'):
                from .benchmarking.lastkv import measure_cache

                # Freeze training timings and peaks before the evaluation pass.
                phase('Measuring persistent evaluation KV', completed=warmup_steps + samples)
                try:
                    checks['eval_cache'] = measure_cache(model, device, length)
                except torch.OutOfMemoryError:
                    checks['eval_cache_error'] = 'Out of memory during evaluation'
            phase('Collecting trial results | screen completed' if checks.get('screen_stop')
                  else 'Collecting trial results', completed=warmup_steps + (len(times) if quick else samples))
            if hit:
                times, peaks = hit['step_seconds'], hit['measured_peak_bytes']
            elif handle:
                cache_status += '/' + trial_cache.save(handle, payload, times, peaks)
            effective = spec['effective_tokens'] if spec else tokens
            print(MARKER + json.dumps(dict(
                step_seconds=times, tokens_per_step=tokens, supervised_tokens=tokens,
                effective_tokens=effective, effective_tokens_per_second=effective / (
                    statistics.mean(times) if quick else statistics.median(times)),
                measured_peak_bytes=peaks, cache=cache_status, setup_seconds=setup_elapsed,
                gdn_dispatch=[r['backend'] for r in hw.get('gdn_kernel_dispatch', ())],
                warmup_seconds=warmup_elapsed, varlen=hw.get('varlen'), **checks)), flush=True)
        if group and target == 'cpu':
            # DDP keeps its own process-group reference. Drop it while all peers
            # and the default Gloo group are still alive, outside measurements.
            import gc
            del parallel, wrapper
            gc.collect()
            torch.distributed.barrier()


def worker_main(raw):
    current_phase = 'Parsing worker arguments'
    progress_path = None

    def phase(name, *, completed=None, timing=False, probe_seconds=None, progress=True):
        nonlocal current_phase
        current_phase = name
        if os.environ.get('RANK', '0') == '0':
            if progress and progress_path is not None:
                progress_path.touch()
            message = dict(name=name, completed=completed, timing=timing,
                           at=perf_counter(), probe_seconds=probe_seconds)
            if not progress:
                message['progress'] = False
            print(PHASE_MARKER + json.dumps(message), flush=True)

    try:
        phase(current_phase)
        if raw.startswith('@'):
            raw = Path(raw[1:]).read_text(encoding='utf-8')
        payload = json.loads(raw)
        if payload.get('progress_timeout') and payload.get('progress_path'):
            progress_path = Path(payload['progress_path'])
            phase(current_phase)
        train_trial(payload, phase=phase)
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
