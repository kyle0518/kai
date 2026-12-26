"""One isolated CUDA probe and a fresh-process retry to diagnose GDN startup."""
from contextlib import ExitStack, contextmanager
from functools import wraps
import os
import sys
import threading
from time import perf_counter, process_time
from types import SimpleNamespace
from unittest.mock import patch


def run(args, torch):
    from . import plan_benchmark, plan_training, qwen
    from .verify import setup_budget

    deadline = args.started + args.budget_seconds
    with setup_budget(deadline):
        count = torch.cuda.device_count()
        if not count:
            raise ValueError('No CUDA GPUs visible. Run kai doctor on the GPU host.')
        index = max(range(count), key=lambda i: torch.cuda.mem_get_info(i)[0])
        visible = plan_training.selected_visibility((index,), count, os.environ.get('CUDA_VISIBLE_DEVICES'))
        precision = args.mixed_precision
        if precision == 'auto':
            precision = 'bf16' if torch.cuda.get_device_capability(index)[0] >= 8 else 'off'
        revision = plan_training.model_revision(args.model, args.revision)
        config = qwen.config_for_model(args.model, revision).to_dict()
    print(f'KAI verify | GDN diagnostic | {args.model} | cuda:{index} {torch.cuda.get_device_name(index)} '
          f'| {precision} | budget {args.budget_seconds}s | no training weights or fallback', flush=True)
    report = dict(focus='gdn', model=args.model, revision=revision, precision=precision,
                  cuda_indices=[index], budget_seconds=args.budget_seconds, runs=[])
    payload = dict(verify=True, gdn_diagnostic=True, mode='single', device='cuda', end_by=deadline,
                   model=args.model, revision=revision, config=config, stage=args.stage, architecture='dense',
                   mixed_precision=precision, optimizer=args.optimizer, tf32=False, batch_size=1, max_length=64,
                   require_gdn_kernels=True, gdn_compile_workers=args.gdn_compile_workers,
                   probe_seconds=args.gdn_probe_seconds)
    layout = SimpleNamespace(mode='single', cards=[index])
    for name in ('initial', 'fresh-process'):
        remaining = deadline - perf_counter()
        if remaining < (10 if report['runs'] else 1):
            print(f'{name} SKIP | insufficient budget', flush=True)
            break
        print(f'{name} | startup limit {min(remaining, args.timeout):.0f}s', flush=True)
        events = []

        def show(message, *, count=None):
            events.append(message)
            print(f'  {message}', flush=True)

        started = perf_counter()
        row = plan_benchmark.worker_command(layout, visible, payload=payload, timeout=args.timeout,
                                            startup_timeout=args.timeout, show_progress=show)
        row.update(name=name, elapsed_seconds=perf_counter()-started, events=events)
        report['runs'].append(row)
        if row['status'] != 'passed':
            print(f"{name} {row['status'].upper()} | {row.get('error', '')}", flush=True)
            if row.get('detail') and row['status'] != 'timeout':
                print(row['detail'], flush=True)
            break
        print(f"{name} PASS | native forward/backward {row['probe_seconds']:.2f}s including imports "
              f"| worker {row['elapsed_seconds']:.2f}s", flush=True)
    report['ok'] = len(report['runs']) == 2 and all(r['status'] == 'passed' for r in report['runs'])
    report['elapsed_seconds'] = perf_counter() - args.started
    print(f"GDN diagnostic | {report['elapsed_seconds']:.1f}s | "
          + ('both probes passed' if report['ok'] else 'incomplete'), flush=True)
    return report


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

    def emit(self, message):
        elapsed = perf_counter() - self.started
        # Substage messages must never extend the probe deadline.
        left = max(.001, self.limit - elapsed) if self.limit else None
        self.phase(f'GDN +{elapsed:.2f}s | {message}', probe_seconds=left)

    def monitor(self, stop):
        while not stop.wait(10):
            cpu = process_time() - self.cpu_start
            self.emit(f'{self.active} | CPU {cpu:.1f}s | {self.counts} | {_stacks()}')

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
    from . import qwen, triton_warmup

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
    from . import triton_warmup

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
