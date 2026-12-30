"""One isolated CUDA probe and a fresh-process retry to diagnose GDN startup."""
from contextlib import ExitStack, contextmanager
from functools import wraps
import os
import sys
import threading
from time import perf_counter, process_time
from unittest.mock import patch


def _stacks():
    """Sample function names only. No arguments, local variables or paths."""
    samples = []
    for ident, frame in sys._current_frames().items():
        if ident == threading.get_ident():
            continue
        frames = []
        relevant = ident == threading.main_thread().ident
        while frame:
            module = frame.f_globals.get('__name__', '')
            if module.startswith(('triton.', 'fla.', 'training.qwen', 'training.triton_warmup')):
                relevant = True
            if len(frames) < 4:
                frames.append(f'{module}.{frame.f_code.co_name}')
            frame = frame.f_back
        sample = ' <- '.join(frames)
        if relevant and sample not in samples:
            samples.append(sample)
    return ' / '.join(samples[:3]) or 'waiting outside FLA/Triton'


class Trace:
    """Worker-only diagnostics. Hooks are removed before leaving the probe."""
    def __init__(self, phase, limit):
        self.phase = phase
        self.started = perf_counter()
        self.cpu_start = process_time()
        self.limit = limit
        self.owner = threading.get_ident()
        self.tuning_seconds = 0.
        self.counts = dict(main_trials=0, other_trials=0, hits=0, misses=0, prepared=0)
        self.active = 'imports'

    def emit(self, message, *, progress=True):
        elapsed = perf_counter() - self.started
        # Substage messages must never extend the probe deadline.
        left = max(.001, self.limit - elapsed) if self.limit else None
        self.phase(f'GDN +{elapsed:.2f}s | {message}', probe_seconds=left, progress=progress)

    def monitor(self, stop):
        previous = self.counts.copy()
        while not stop.wait(10):
            cpu = process_time() - self.cpu_start
            counts = self.counts.copy()
            # A live diagnostic thread is not evidence that the underlying
            # CUDA/kernel operation progressed. Only advancing counters renew
            # Verify's inactivity watchdog; passive stacks still get displayed.
            self.emit(f'{self.active} | CPU {cpu:.1f}s | {counts} | {_stacks()}',
                      progress=counts != previous)
            previous = counts

    @contextmanager
    def observe(self):
        stop = threading.Event()
        monitor = threading.Thread(target=self.monitor, args=(stop,), daemon=True)
        monitor.start()
        try:
            yield
        finally:
            stop.set()
            monitor.join()

    def timed(self, function, label):
        @wraps(function)
        def call(*args, **kwargs):
            self.active = label
            self.emit(label)
            start = perf_counter()
            result = function(*args, **kwargs)
            self.emit(f'{label} returned in {perf_counter()-start:.2f}s')
            self.active = 'probe checks'
            return result
        return call

    def instrument(self, stack, tuner, warmup):
        bench = getattr(tuner, '_bench', None)
        disk = getattr(tuner, 'check_disk_cache', None)
        prepare = warmup._warm_candidates

        def name(t):
            return getattr(getattr(t, 'base_fn', None), '__name__', 'unknown')

        def trial(t, *args, **kwargs):
            key = 'main_trials' if threading.get_ident() == self.owner else 'other_trials'
            self.counts[key] += 1
            self.active = f'autotuning {name(t)}'
            return bench(t, *args, **kwargs)

        def lookup(t, tuning_key, configs, bench_fn):
            self.active = f'{name(t)} ({len(configs)} candidates)'
            start = perf_counter()

            def measure():
                # Record a miss before compilation so a timeout cannot hide it.
                self.counts['misses'] += 1
                self.emit(f'{name(t)} | autotune cache miss, testing {len(configs)} candidates')
                tuning = perf_counter()
                try:
                    return bench_fn()
                finally:
                    self.tuning_seconds += perf_counter() - tuning

            hit = disk(t, tuning_key, configs, measure)
            if hit:
                self.counts['hits'] += 1
            self.emit(f"{name(t)} | {len(configs)} candidates | autotune cache "
                      f"{'hit' if hit else 'miss'} | {perf_counter()-start:.2f}s")
            return hit

        def compile_batch(t, jit, configs, *args):
            self.active = f'preparing {name(t)} ({len(configs)} candidates)'
            self.emit(self.active)
            start = perf_counter()
            n = prepare(t, jit, configs, *args)
            self.counts['prepared'] += n
            self.emit(f'{name(t)} | parallel preparation {n}/{len(configs)} | {perf_counter()-start:.2f}s')
            return n

        if callable(bench):
            stack.enter_context(patch.object(tuner, '_bench', trial))
        if callable(disk):
            stack.enter_context(patch.object(tuner, 'check_disk_cache', lookup))
        stack.enter_context(patch.object(warmup, '_warm_candidates', compile_batch))


def diagnose(torch, args, dtype, config, phase, limit):
    from .. import qwen, triton_warmup

    trace = Trace(phase, limit)
    device = torch.device('cuda', 0)
    with trace.observe(), ExitStack() as stack:
        trace.emit(f'torch {torch.__version__} CUDA {torch.version.cuda} | {dtype} | {qwen.gdn_kernel_versions()}')
        trace.emit(f'probe shapes {qwen.gdn_probe_shapes(config)}')
        trace.emit('importing Triton')
        import triton
        from triton.runtime.autotuner import Autotuner
        trace.emit(f"Triton {triton.__version__} | TRITON_CACHE_AUTOTUNING={os.getenv('TRITON_CACHE_AUTOTUNING')} "
                   f"| FLA_CACHE_RESULTS={os.getenv('FLA_CACHE_RESULTS', 'default')}")
        trace.active = 'importing causal-conv1d'
        trace.emit(trace.active)
        import causal_conv1d
        trace.active = 'importing FLA'
        trace.emit(trace.active)
        from fla.ops import gated_delta_rule
        trace.active = 'setting up probe'
        trace.emit('imports complete')
        trace.instrument(stack, Autotuner, triton_warmup)
        for obj, field, label in ((gated_delta_rule, 'chunk_gated_delta_rule', 'FLA forward'),
                                  (causal_conv1d, 'causal_conv1d_fn', 'causal-conv1d forward'),
                                  (torch.Tensor, 'backward', 'combined backward')):
            stack.enter_context(patch.object(obj, field, trace.timed(getattr(obj, field), label)))
        torch.manual_seed(319)

        def progress(message):
            policy = 'device workers' if torch.autograd.is_multithreading_enabled() else 'calling thread'
            trace.emit(f'{message} | probe backward on {policy}')

        _, dispatch, report = triton_warmup.probe(torch, [device], dtype, args, progress)
        if dispatch[0]['backend'] == 'torch':
            raise RuntimeError('Native GDN probe selected PyTorch')
        trace.emit(f'finite output and gradients | workers {report.workers} | {trace.counts}')
    return dict(status='passed', probe_seconds=perf_counter()-trace.started, workers=report.workers,
                backend=dispatch[0]['backend'], **trace.counts)


@contextmanager
def packed_trace(phase, checks):
    """Trace the actual per-layer packed probe, removing hooks before warmup."""
    from triton.runtime.autotuner import Autotuner
    from kai_model import varlen_gdn
    from .. import triton_warmup

    trace = Trace(phase, None)
    probe = varlen_gdn.probe
    durations = []

    @wraps(probe)
    def layer(module, *args, **kwargs):
        label = f"packed GDN layer {getattr(module, 'layer_idx', '?')}"
        trace.active = label
        start = perf_counter()
        result = probe(module, *args, **kwargs)
        elapsed = perf_counter() - start
        durations.append(elapsed)
        if len(durations) == 1 or elapsed >= 1 or not result['available']:
            trace.emit(f"{label} | {elapsed:.2f}s | {result['support']} | {result['reason'] or 'passed'}")
        return result

    with trace.observe(), ExitStack() as stack:
        trace.instrument(stack, Autotuner, triton_warmup)
        stack.enter_context(patch.object(varlen_gdn, 'probe', layer))
        # Show each operator in the first layer. Later layers still run all
        # numerical checks, with a separate line only for slow or failed layers.
        def operator(fn, name):
            traced = trace.timed(fn, name)

            @wraps(fn)
            def call(*args, **kwargs):
                return (fn if durations else traced)(*args, **kwargs)
            return call

        for field, name in (('_probe_conv', 'packed convolution vs isolated'),
                            ('_probe_gdn', 'packed delta rule vs isolated')):
            stack.enter_context(patch.object(varlen_gdn, field, operator(getattr(varlen_gdn, field), name)))
        yield
    checks.update(packed_layer_seconds=durations, packed_tuning_seconds=trace.tuning_seconds)
    trace.emit(f'packed GDN | {len(durations)} layers checked | tuning {trace.tuning_seconds:.2f}s | {trace.counts}')


@contextmanager
def plan_probe_trace(phase, limit):
    """Observe the actual native probe of a Plan worker, not a second test.

    Use the existing autotuner witnesses to renew an inactivity watchdog only
    when a real operation/candidate advances. Stack/CPU heartbeats alone do
    not prove progress. Hooks never survive the probe or touch timed updates.
    """
    from .. import qwen, triton_warmup

    trace = Trace(phase, limit)
    probe = triton_warmup.probe

    @wraps(probe)
    def traced_probe(*args, **kwargs):
        with trace.observe(), ExitStack() as stack:
            try:
                from triton.runtime.autotuner import Autotuner
            except (ImportError, OSError, AttributeError, RuntimeError):
                # Missing native packages keep their existing fallback.
                pass
            else:
                trace.instrument(stack, Autotuner, triton_warmup)
            stack.enter_context(patch.object(qwen, 'probe_gdn_kernels',
                                             trace.timed(qwen.probe_gdn_kernels, 'native forward/backward')))
            result = probe(*args, **kwargs)
        phase('Gated DeltaNet probe completed; building model')
        return result

    with patch.object(triton_warmup, 'probe', traced_probe):
        yield
