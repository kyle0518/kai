"""Doctor-only compile warm-up preserves the real Triton autotuner."""
from contextvars import ContextVar
from threading import Barrier, get_ident
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from training import prep_workers, triton_warmup as warmup


class Candidate:
    def __init__(self, warps, *, hook=None):
        self.warps = warps
        self.kwargs = {}
        self.pre_hook = hook

    def all_kwargs(self):
        return {'num_warps': self.warps}


class FutureKernel:
    def __init__(self, future, finalize):
        self.future = future
        self.finalize = finalize
        self.kernel = None


def runtime_fixture(*, fail=None):
    """Mock the Triton 3.7 contract, including its stale failed FutureKernel."""
    active = ContextVar('fixture_triton_async', default=None)
    compiled_by = []
    gpu = []
    compiling = Barrier(2, timeout=3)
    args_seen = []

    class Mode:
        def __init__(self, executor, *, ignore_errors):
            self.executor, self.ignore_errors = executor, ignore_errors
            self.future_kernels = {}

        def __enter__(self):
            active.set(self)
            return self

        def __exit__(self, *exc):
            for key, future in self.future_kernels.items():
                try:
                    compiled = future.future.result()
                except ValueError:
                    if not self.ignore_errors:
                        raise
                    continue  # Simulate Triton v3.7, which leaves the failed future behind.
                future.kernel = compiled
                future.finalize(key, compiled)
            active.set(None)

    class Jit:
        def __init__(self):
            self.module = 'fla.ops.fixture'
            self.cache = {}
            self.device_caches = {0: (self.cache,)}

        def run(self, *args, **kwargs):
            warps = kwargs['num_warps']
            if not kwargs['warmup']:
                gpu.append((warps, get_ident(), warps in self.cache))
                return
            args_seen.append((args, kwargs))
            mode = active.get()

            def compile_variant():
                compiled_by.append(get_ident())
                compiling.wait()
                if warps == fail:
                    raise ValueError('compiler rejected this candidate')
                return f'kernel-{warps}'

            future = FutureKernel(mode.executor.submit(compile_variant), self.cache.__setitem__)
            self.cache[warps] = mode.future_kernels[warps] = future

    class Heuristics:
        def __init__(self, fn):
            self.fn = fn

        def run(self, *args, **kwargs):
            self.fn.run(*args, **kwargs, flag=True)

    class Autotuner:
        def __init__(self, kernel):
            self.fn = Heuristics(kernel)
            self.configs = [Candidate(2), Candidate(4)]

        def prune_configs(self, _):
            return self.configs

        def _bench(self, *args, config, **meta):
            self.fn.run(*args, **meta, **config.all_kwargs())

        def trial(self, args, *, cache_hit=False):
            meta = {'grid': (1,), 'warmup': False}
            configs = self.prune_configs(meta)
            if not cache_hit:
                for c in configs:
                    self._bench(args, config=c, **meta)

    return SimpleNamespace(active=active, jit=Jit, autotuner=Autotuner, compiled_by=compiled_by, gpu=gpu,
                           args_seen=args_seen, api=(Autotuner, Heuristics, Jit,
                           SimpleNamespace(AsyncCompileMode=Mode, active_mode=active)))


class DoctorTritonWarmupTests(TestCase):
    def test_parallel_compilation_preserves_sequential_benchmark_and_tensor_specialization(self):
        fixture = runtime_fixture()
        kernel = fixture.jit()
        tuner = fixture.autotuner(kernel)
        tensor = object()
        original_prune, original_bench = fixture.autotuner.prune_configs, fixture.autotuner._bench
        with (patch.object(warmup, '_triton_runtime', return_value=fixture.api),
              patch.object(warmup, 'available_workers', return_value=2),
              warmup.parallel_autotune(2) as report):
            tuner.trial(tensor, cache_hit=True)
            self.assertEqual(fixture.compiled_by, [])
            tuner.trial(tensor)
            self.assertEqual(report.prepared, 2)
            self.assertEqual(len(set(fixture.compiled_by)), 2)
            self.assertNotIn(get_ident(), fixture.compiled_by)
            self.assertEqual(fixture.gpu, [(2, get_ident(), True), (4, get_ident(), True)])
            self.assertTrue(all(args[0] is tensor and opts['flag'] for args, opts in fixture.args_seen))
        self.assertIsNone(fixture.active.get())
        self.assertIs(fixture.autotuner.prune_configs, original_prune)
        self.assertIs(fixture.autotuner._bench, original_bench)

    def test_failed_warmup_does_not_leave_a_failed_future_in_the_jit_cache(self):
        fixture = runtime_fixture(fail=2)
        kernel = fixture.jit()
        tuner = fixture.autotuner(kernel)
        with (patch.object(warmup, '_triton_runtime', return_value=fixture.api),
              patch.object(warmup, 'available_workers', return_value=2),
              warmup.parallel_autotune(2) as report):
            tuner.trial(object())
            self.assertEqual(report.prepared, 1)
            self.assertEqual(fixture.gpu, [(2, get_ident(), False), (4, get_ident(), True)])
            self.assertEqual(kernel.cache, {4: 'kernel-4'})
        self.assertIsNone(fixture.active.get())

    def test_serial_opt_out_unknown_runtime_and_unrelated_kernels_are_unmodified(self):
        fixture = runtime_fixture()
        kernel = fixture.jit()
        kernel.module = 'other_package.ops'
        tuner = fixture.autotuner(kernel)
        with (patch.object(warmup, 'available_workers', return_value=1),
              patch.object(warmup, '_triton_runtime') as runtime,
              warmup.parallel_autotune(1) as report):
            runtime.assert_not_called()
            self.assertEqual(report.workers, 1)
        with (patch.object(warmup, 'available_workers', return_value=4),
              patch.object(warmup, '_triton_runtime', return_value=None),
              warmup.parallel_autotune() as report):
            self.assertEqual(report.workers, 1)
        with (patch.object(warmup, '_triton_runtime', return_value=fixture.api),
              patch.object(warmup, 'available_workers', return_value=2),
              warmup.parallel_autotune(2) as report):
            tuner.trial(object())
            self.assertEqual(report.prepared, 0)
        self.assertEqual(fixture.compiled_by, [])
        self.assertEqual(fixture.gpu, [(2, get_ident(), False), (4, get_ident(), False)])

    def test_default_uses_all_available_cpus_and_manual_limit_still_works(self):
        with (patch.object(prep_workers.os, 'sched_getaffinity', return_value=set(range(12)), create=True),
              patch.object(prep_workers, '_cpu_quotas', return_value=())):
            self.assertEqual(warmup.available_workers(), 12)
            self.assertEqual(warmup.available_workers(64), 12)
            self.assertEqual(warmup.available_workers(3), 3)
            self.assertEqual(warmup.available_workers(1), 1)

    def test_cgroup_v2_uses_tightest_visible_ancestor_quota(self):
        files = {
            '/proc/self/cgroup': '0::/container/parent/current\n',
            '/proc/self/mountinfo': r'33 25 0:29 /container /sys/cgroup\040cpu rw - cgroup2 cgroup rw',
            '/sys/cgroup cpu/parent/current/cpu.max': 'max 100000',
            '/sys/cgroup cpu/parent/cpu.max': '550000 100000',
            '/sys/cgroup cpu/cpu.max': '800000 100000',
        }
        with (patch.object(prep_workers.os, 'sched_getaffinity', return_value=set(range(16)), create=True),
              patch.object(prep_workers, '_read_text', side_effect=lambda path: files.get(str(path), ''))):
            self.assertEqual(warmup.available_workers(), 6)
            self.assertEqual(warmup.available_workers(16), 6)
            self.assertEqual(prep_workers.cpu_workers(), 5)
            files['/sys/cgroup cpu/parent/cpu.max'] = 'unavailable'
            self.assertEqual(warmup.available_workers(), 8)
            files['/sys/cgroup cpu/cpu.max'] = '50000 100000'
            self.assertEqual(warmup.available_workers(), 1)

    def test_cgroup_v1_combined_cpu_mount_only_reads_own_group_and_ancestors(self):
        files = {
            '/proc/self/cgroup': '7:cpu,cpuacct:/guest/worker\n',
            '/proc/self/mountinfo': ('54 25 0:42 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n'
                                     '55 25 0:43 / /sys/fs/cgroup/cpu,cpuacct rw - cgroup cgroup rw,cpu,cpuacct'),
            '/sys/fs/cgroup/cpu,cpuacct/guest/worker/cpu.cfs_quota_us': '-1',
            '/sys/fs/cgroup/cpu,cpuacct/guest/worker/cpu.cfs_period_us': '100000',
            '/sys/fs/cgroup/cpu,cpuacct/guest/cpu.cfs_quota_us': '700000',
            '/sys/fs/cgroup/cpu,cpuacct/guest/cpu.cfs_period_us': '100000',
        }
        with (patch.object(prep_workers.os, 'sched_getaffinity', return_value=set(range(12)), create=True),
              patch.object(prep_workers, '_read_text', side_effect=lambda path: files.get(str(path), ''))):
            self.assertEqual(warmup.available_workers(), 7)

    def test_missing_cpu_affinity_and_quota_fall_back_to_cpu_count(self):
        with (patch.object(prep_workers.os, 'sched_getaffinity', side_effect=OSError, create=True),
              patch.object(prep_workers.os, 'process_cpu_count', return_value=None, create=True),
              patch.object(prep_workers.os, 'cpu_count', side_effect=[8, None]),
              patch.object(prep_workers, '_read_text', return_value='')):
            self.assertEqual(warmup.available_workers(), 8)
            self.assertEqual(warmup.available_workers(), 1)
