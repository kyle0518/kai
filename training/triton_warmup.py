"""Parallel, compile-only warm-up for FLA's CUDA autotuner during CUDA initialization."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import os
import sys
from threading import Lock, get_ident
from weakref import WeakKeyDictionary

from . import cpu_resources
from .prep_workers import cpu_workers


_PATCH = Lock()


def available_workers(requested=None, *, kind='triton'):
    """Use the effective per-rank/lane CPU and RAM, with an optional ceiling."""
    if requested == 1:
        return 1
    resources = cpu_resources.budget(cpu_total=cpu_workers(round_up_quota=True, local_share=False))
    ram = cpu_resources.INDUCTOR_RAM_PER_WORKER if kind == 'inductor' else cpu_resources.TRITON_RAM_PER_WORKER
    available = resources.workers(ram)
    selected = available if requested is None else max(1, min(available, requested))
    ceiling = '' if requested is None else f'; requested ceiling {requested}'
    print(f'CPU compiler | {kind} | {selected} worker(s) | {resources.describe()}{ceiling}',
          file=sys.stderr, flush=True)
    return selected


@dataclass
class CompileReport:
    workers: int = 1
    prepared: int = 0


def _triton_runtime():
    try:
        from triton import knobs
        from triton.runtime import _async_compile
        from triton.runtime.autotuner import Autotuner, Heuristics
        from triton.runtime.jit import JITFunction

        # Leave interpreters, custom compiler hooks, and dump/reproducer
        # sessions untouched. Older Triton without async warm-up runs serially.
        if (knobs.runtime.interpret or _async_compile.active_mode.get() is not None
                or any(getattr(knobs.runtime, name, None) is not None for name in (
                    'jit_cache_hook', 'jit_post_compile_hook', 'add_stages_inspection_hook'))
                or any(os.environ.get(name) not in (None, '', '0') for name in (
                    'MLIR_ENABLE_DUMP', 'LLVM_IR_ENABLE_DUMP', 'TRITON_REPRODUCER_PATH',
                    'TRITON_KERNEL_DUMP', 'TRITON_KERNEL_OVERRIDE', 'LLVM_PASS_PLUGIN_PATH'))):
            return None
        if not all(callable(item) for item in (Autotuner.prune_configs, Autotuner._bench,
                                                  _async_compile.AsyncCompileMode)):
            return None
        return Autotuner, Heuristics, JITFunction, _async_compile
    except (ImportError, OSError, AttributeError, RuntimeError):
        return None


def _warm_candidates(tuner, jit, configs, args, meta, async_compile, executor):
    # Pass the exact tensor arguments, so Triton uses the same alignment and
    # specialization as the real launch. warmup=True never launches a kernel.
    if ('grid' not in meta or meta.get('warmup')
            or any(cfg.pre_hook is not None or cfg.kwargs.keys() & meta.keys() for cfg in configs)
            or getattr(tuner, 'user_defined_pre_hook', False)
            or getattr(tuner, 'user_defined_post_hook', False)):
        return 0

    active = async_compile.active_mode
    token = active.set(None)
    submitted = ()
    try:
        with async_compile.AsyncCompileMode(executor, ignore_errors=True) as batch:
            try:
                for cfg in configs:
                    launch = {**meta, **cfg.all_kwargs(), 'warmup': True}
                    tuner.fn.run(*args, **launch)
            finally:
                submitted = tuple(batch.future_kernels.values())
    except Exception:
        # This is only speculative compilation. The original autotuner will
        # still try actual candidates and handle compile errors normally.
        pass
    finally:
        # Triton 3.7 can leave failed futures in the in-memory JIT cache.
        # Remove only failed futures belonging to this batch, before real use.
        failed = {id(result) for result in submitted if result.kernel is None}
        if failed:
            for entry in jit.device_caches.values():
                cache = entry[0]
                for key, result in tuple(cache.items()):
                    if id(result) in failed:
                        del cache[key]
        active.reset(token)
    return len(submitted) - len(failed)


@contextmanager
def parallel_autotune(requested=None):
    """Prepare a cold FLA candidate batch; keep its GPU autotuning serial."""
    report = CompileReport()
    workers = available_workers(requested)
    runtime = _triton_runtime() if workers > 1 else None
    if runtime is None or not _PATCH.acquire(blocking=False):
        yield report
        return
    autotuner, heuristics, jit_function, async_compile = runtime
    prune, bench = autotuner.prune_configs, autotuner._bench
    owner = get_ident()
    pending = WeakKeyDictionary()

    def remember(tuner, kwargs):
        chosen = prune(tuner, kwargs)
        if get_ident() == owner:
            pending.pop(tuner, None)
            if len(chosen) < 2:
                return chosen
            leaf = tuner.fn
            while isinstance(leaf, heuristics):
                leaf = leaf.fn
            if isinstance(leaf, jit_function) and leaf.module.startswith('fla.'):
                pending[tuner] = leaf, tuple(chosen)
        return chosen

    # Triton only reaches _bench on an actual tuning miss, including a disk
    # cache miss when enabled. Do not precompile candidates on cache hits.
    def prepare_then_benchmark(tuner, *args, config, **meta):
        if get_ident() == owner:
            batch = pending.pop(tuner, None)
            if batch is not None and config is batch[1][0]:
                jit, configs = batch
                report.prepared += _warm_candidates(tuner, jit, configs, args, meta, async_compile, executor)
        return bench(tuner, *args, config=config, **meta)

    try:
        import torch

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='kai-triton') as executor:
            report.workers = workers
            autotuner.prune_configs = remember
            autotuner._bench = prepare_then_benchmark
            try:
                # CUDA backward normally runs on an autograd worker, outside
                # the owner-only hooks above. Keep only the probe on this
                # thread so backward misses use the same compile pool as forward.
                with torch.autograd.set_multithreading_enabled(False):
                    yield report
            finally:
                autotuner.prune_configs = prune
                autotuner._bench = bench
    finally:
        _PATCH.release()


def probe(torch, devices, dtype, args, progress):
    """Run the real GDN probe under compile-only warm-up before loading weights."""
    from . import acceleration, qwen

    mode = getattr(args, 'gdn_kernels', 'auto')
    required = getattr(args, 'require_gdn_kernels', False)
    model = getattr(args, 'model', None) or qwen.MODEL_ID
    revision = getattr(args, 'revision', None)
    label = ', '.join(map(str, devices))
    # Only the dedicated CE sweep process supplies a cache, never training ranks.
    cache = getattr(args, '_gdn_probe_cache', None)
    key = (tuple(devices), dtype, model, revision, mode, required)
    if cache is not None and key in cache:
        progress(f'{label}: Reusing Gated DeltaNet probe for {dtype}')
        return *cache[key], CompileReport()

    requested = getattr(args, 'gdn_compile_workers', None) if mode != 'off' else 1
    with parallel_autotune(requested) as report:
        if mode != 'off':
            detail = f'{label}: Testing Gated DeltaNet (may compile)'
            if report.workers > 1:
                detail += f' with up to {report.workers} CPU workers for Triton'
            progress(detail)
        result = acceleration.gdn_plan(torch, devices, dtype, mode=mode, required=required,
                                       model=model, revision=revision)
    if cache is not None:
        cache[key] = result
    return *result, report
