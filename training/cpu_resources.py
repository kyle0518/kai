"""Shared CPU and host-RAM budgets for compilation and data preparation.

The memory costs are scheduling estimates, not measured compiler peaks. Respect
scheduler/container limits; never silently replace an explicit build limit.
"""
from dataclasses import dataclass
import os
from pathlib import Path
import re

GIB = 1 << 30
MIB = 1 << 20
LANES_ENV = 'KAI_CPU_LANES'
LANE_INDEX_ENV = 'KAI_CPU_LANE_INDEX'
CAUSAL_CUDA_UNITS = 3
CAUSAL_CPP_UNITS = 1
# Exact SHA-pinned causal-conv1d 1.7.0 setup.py supplies --threads 4,
# not NVCC_THREADS. It builds three .cu files and one .cpp file.
CAUSAL_NVCC_THREADS = 4
CAUSAL_CUDA_RAM = 4 * GIB
CAUSAL_CPP_RAM = GIB
BUILD_RESERVE = GIB
# FA2 v2.8.3.post2 documents 8–9 GiB per job. A large backward CUDA
# translation unit also has substantial base compiler memory: reducing
# --threads does not make the entire TU footprint scale linearly.
# Keep the upstream upper estimate as a per-job floor and scale above it
# for larger explicit thread counts. This is conservative, not measured.
FLASH_MIN_RAM_PER_JOB = 9 * GIB
FLASH_RAM_PER_THREAD = 9 * GIB // 4
TRITON_RAM_PER_WORKER = GIB
INDUCTOR_RAM_PER_WORKER = 2 * GIB
PREP_RAM_PER_WORKER = 256 * MIB
POOL_RESERVE = 512 * MIB


def read_text(path):
    try:
        return Path(path).read_text(encoding='utf-8')
    except (OSError, UnicodeError):
        return ''


def mount_path(value):
    return Path(re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), value))


def controller_dirs(controller, read=read_text):
    """Find a process's v1/v2 cgroup and every visible ancestor.

    mountinfo roots may be remapped by a container namespace. A standard-mount
    fallback also covers bind-mounted controller files with unavailable mountinfo.
    """
    memberships = {}
    for row in read('/proc/self/cgroup').splitlines():
        fields = row.split(':', 2)
        if len(fields) != 3 or not fields[2].startswith('/'):
            continue
        group = Path(fields[2])
        if '..' in group.parts:
            continue
        if not fields[1]:
            memberships['cgroup2'] = group
        elif controller in fields[1].split(','):
            memberships['cgroup'] = group

    seen = set()

    def ancestors(kind, point, directory):
        while directory == point or point in directory.parents:
            entry = kind, directory
            if entry not in seen:
                seen.add(entry)
                yield entry
            if directory == point:
                break
            directory = directory.parent

    for row in read('/proc/self/mountinfo').splitlines():
        left, sep, right = row.partition(' - ')
        mount, fs = left.split(), right.split()
        if not sep or len(mount) < 5 or len(fs) < 3:
            continue
        kind = fs[0]
        group = memberships.get(kind)
        if group is None or (kind == 'cgroup' and controller not in fs[2].split(',')):
            continue
        root, point = mount_path(mount[3]), mount_path(mount[4])
        if not root.is_absolute() or not point.is_absolute() or '..' in point.parts:
            continue
        try:
            relative = group.relative_to(root)
        except ValueError:
            # A namespace-relative membership may use '/' or its own
            # child path even though mountinfo names the host mount root.
            relative = group.relative_to('/')
        yield from ancestors(kind, point, point / relative)

    # These are only additional read-only probes; missing controllers are
    # ignored. Include the conventional mount root when membership is hidden.
    for kind, base in (('cgroup2', Path('/sys/fs/cgroup')),
                       ('cgroup', Path('/sys/fs/cgroup') / controller)):
        group = memberships.get(kind, Path('/'))
        yield from ancestors(kind, base, base / group.relative_to('/'))


def cpu_quotas(read=read_text):
    for kind, directory in controller_dirs('cpu', read):
        try:
            if kind == 'cgroup2':
                quota, period = map(int, read(directory / 'cpu.max').split())
            else:
                quota = int(read(directory / 'cpu.cfs_quota_us'))
                period = int(read(directory / 'cpu.cfs_period_us'))
            if quota > 0 and period > 0:
                yield quota, period
        except ValueError:
            pass


def effective_cpus(*, round_up_quota=False, quotas=None):
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = getattr(os, 'process_cpu_count', os.cpu_count)() or os.cpu_count() or 1
    for quota, period in cpu_quotas() if quotas is None else quotas:
        slots = (quota + (period - 1 if round_up_quota else 0)) // period
        count = min(count, max(1, slots))
    return max(1, count)


def _positive_env(env, key):
    try:
        return max(1, int(env.get(key, '1')))
    except (TypeError, ValueError):
        return 1


def shares(env=None):
    env = os.environ if env is None else env
    return _positive_env(env, 'LOCAL_WORLD_SIZE') * _positive_env(env, LANES_ENV)


def _divide(total, n, index):
    base, remainder = divmod(total, n)
    # When the scheduler supplies a known index, distribute the remainder
    # rather than wasting slots; without an index, take the conservative floor.
    try:
        index = int(index)
    except (TypeError, ValueError):
        index = -1
    return base + int(0 <= index < remainder)


def cpu_share(total, env=None):
    env = os.environ if env is None else env
    lane_count = _positive_env(env, LANES_ENV)
    lane = _divide(total, lane_count, env.get(LANE_INDEX_ENV))
    rank_count = _positive_env(env, 'LOCAL_WORLD_SIZE')
    return max(1, _divide(lane, rank_count, env.get('LOCAL_RANK')))


def available_ram(read=read_text):
    """Return host MemAvailable and the tightest current cgroup headroom.

    Do not treat a missing probe or v1's enormous unlimited sentinel as
    available memory, or overlook a stricter ancestor. memory.high is a
    throttling boundary, so avoid deliberately scheduling above it as well.
    """
    try:
        host = next(int(row.split()[1]) * 1024 for row in read('/proc/meminfo').splitlines()
                    if row.startswith('MemAvailable:'))
    except (ValueError, StopIteration, IndexError):
        host = None
    bounded = []
    for kind, directory in controller_dirs('memory', read):
        limits = ('memory.max', 'memory.high') if kind == 'cgroup2' else ('memory.limit_in_bytes',)
        usage = 'memory.current' if kind == 'cgroup2' else 'memory.usage_in_bytes'
        try:
            used = int(read(directory / usage))
            if used < 0:
                continue
        except ValueError:
            continue
        for name in limits:
            try:
                limit = int(read(directory / name))
                if 0 <= limit < (1 << 60):
                    bounded.append(max(0, limit - used))
            except ValueError:
                pass
    return host, min(bounded, default=None)


@dataclass(frozen=True)
class Budget:
    cpu_total: int
    ram_host: int | None
    ram_cgroup: int | None
    shared: int = 1
    cpu_slice: int | None = None

    @property
    def cpus(self):
        # One worker is necessary even if there are more ranks than slots.
        return max(1, self.cpu_total // self.shared if self.cpu_slice is None else self.cpu_slice)

    @property
    def ram(self):
        available = [max(0, value) for value in (self.ram_host, self.ram_cgroup) if value is not None]
        return min(available) // self.shared if available else None

    def fits(self, *, cpu, ram):
        return cpu <= self.cpus and self.ram is not None and ram <= self.ram

    def workers(self, ram_per_worker, *, reserve=POOL_RESERVE, cpu_per_worker=1):
        if self.ram is None:
            # No memory evidence: keep one worker, allow an explicit native
            # build/Inductor override rather than risk an unbounded spawn.
            return 1
        return max(1, min(self.cpus // cpu_per_worker,
                          max(0, self.ram - reserve) // ram_per_worker))

    def describe(self):
        def gib(value):
            return 'unknown' if value is None else f'{value/GIB:.1f} GiB'
        return (f'{self.cpu_total} affinity/quota CPUs across {self.shared} rank/lane share(s) '
                f'→ {self.cpus} CPUs; host available {gib(self.ram_host)}, '
                f'cgroup headroom {gib(self.ram_cgroup)} → {gib(self.ram)} RAM/share')


def budget(*, cpu_total=None, round_up_quota=False, env=None):
    host, cgroup = available_ram()
    total = effective_cpus(round_up_quota=round_up_quota) if cpu_total is None else cpu_total
    return Budget(total, host, cgroup, shares(env), cpu_share(total, env))


def _job_override(env, name, explicit=None):
    """Keep a genuine user override, including Ninja/nvcc's explicit zero."""
    raw = explicit if explicit is not None else env.get(name)
    if raw is None:
        return None
    if not str(raw).isascii() or not str(raw).isdigit():
        raise ValueError(f'{name} must be a nonnegative integer')
    return int(raw)


def causal_build_jobs(env, *, jobs=None, resources=None):
    resources = budget(env=env) if resources is None else resources
    override = _job_override(env, 'MAX_JOBS', jobs)
    if jobs is not None and override < 1:
        raise ValueError('--jobs must be positive')
    if override is not None:
        return override, (f'causal-conv1d compile | MAX_JOBS={override} '
                          f'({"--jobs" if jobs is not None else "environment override"}); '
                          f'{CAUSAL_NVCC_THREADS} threads/nvcc; {resources.describe()}')
    # At most four translation units actually exist. For any schedule of
    # n ninja jobs, assume as many expensive CUDA units run simultaneously
    # as possible, then account for the one cheaper C++ unit.
    def demand(n):
        cuda = min(n, CAUSAL_CUDA_UNITS)
        cpp = n - cuda
        return (cuda * CAUSAL_NVCC_THREADS + cpp,
                BUILD_RESERVE + cuda * CAUSAL_CUDA_RAM + cpp * CAUSAL_CPP_RAM)

    count = max((n for n in range(1, CAUSAL_CUDA_UNITS + CAUSAL_CPP_UNITS + 1)
                 if resources.fits(cpu=demand(n)[0], ram=demand(n)[1])), default=1)
    cpu, ram = demand(count)
    warning = '' if resources.fits(cpu=cpu, ram=ram) else '; minimum one job, estimated headroom may be insufficient'
    return count, (f'causal-conv1d compile | auto MAX_JOBS={count} '
                   f'({resources.describe()}; estimate {cpu} CPU threads/{ram/GIB:.1f} GiB; '
                   f'{CAUSAL_NVCC_THREADS} threads/nvcc, {CAUSAL_CUDA_UNITS} CUDA + {CAUSAL_CPP_UNITS} C++ files)'
                   + warning)


def flash_build_jobs(env, *, architectures, resources=None):
    resources = budget(env=env) if resources is None else resources
    threads = _job_override(env, 'NVCC_THREADS')
    explicit_threads = threads is not None
    jobs = _job_override(env, 'MAX_JOBS')
    explicit_jobs = jobs is not None

    def job_ram(n):
        return max(FLASH_MIN_RAM_PER_JOB, FLASH_RAM_PER_THREAD * n)

    def pool(n):
        # NVCC_THREADS=0 explicitly requests all underlying CPUs; do not
        # multiply it by a pool of additional automatic ninja jobs.
        demand = n if n > 0 else resources.cpus
        return (resources.workers(job_ram(demand), reserve=BUILD_RESERVE,
                                  cpu_per_worker=demand) if jobs is None else jobs)

    if threads is None:
        # Optimize both levels together instead of holding nvcc threads
        # fixed. More than one nvcc thread is useful only with more than
        # one architecture. On a tight/odd budget, fewer threads may fit
        # more translation units and/or avoid a single-job memory failure.
        choices = [(pool(n), n) for n in range(1, min(resources.cpus, max(1, architectures)) + 1)]
        feasible = [(j, n) for j, n in choices if j > 0 and resources.fits(
            cpu=j * n, ram=BUILD_RESERVE + j * job_ram(n))]
        _, threads = max(feasible, key=lambda x: (x[0]*x[1], x[1]), default=choices[0])
    if jobs is None:
        jobs = pool(threads)
    thread_demand = threads if threads > 0 else resources.cpus
    demand = BUILD_RESERVE + jobs * job_ram(thread_demand)
    warning = ('; estimate exceeds detected headroom' if jobs > 0 and
               not resources.fits(cpu=jobs * thread_demand, ram=demand) else '')
    memory = ('unlimited Ninja jobs: total peak unknown' if jobs == 0 else
              f'conservative RAM estimate {demand/GIB:.1f} GiB ({job_ram(thread_demand)/GIB:.1f} GiB/job; not measured)')
    if threads == 0:
        memory += '; explicit nvcc all-CPU mode may exceed the detected quota'
    return jobs, threads, (f'FlashAttention compile | MAX_JOBS={jobs} '
                           f'({"override" if explicit_jobs else "auto"}), NVCC_THREADS={threads} '
                           f'({"override" if explicit_threads else "auto"}); {resources.describe()}; '
                           + memory + warning)
