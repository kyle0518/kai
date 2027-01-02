"""Container-aware CPU compiler and data pools without physical CUDA."""

import argparse
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from training import cpu_resources as cpu, data_cache, flash_setup, gpu_kernels, prep_workers, triton_warmup
from training import plan_benchmark

G = cpu.GIB


def files(mapping):
    return lambda path: mapping.get(str(path), '')


def test_nested_v2_quota_and_memory_current_parent_limit_and_high():
    read = files({
        '/proc/self/cgroup': '0::/host/container/inner\n',
        '/proc/self/mountinfo': r'33 25 0:29 /host /sys/cgroup\040cpu rw - cgroup2 cgroup rw',
        '/proc/meminfo': f'MemAvailable: {80*G//1024} kB\n',
        '/sys/cgroup cpu/container/inner/cpu.max':'max 100000',
        '/sys/cgroup cpu/container/cpu.max':'550000 100000',
        '/sys/cgroup cpu/cpu.max':'900000 100000',
        '/sys/cgroup cpu/container/inner/memory.max':'max',
        '/sys/cgroup cpu/container/inner/memory.current':str(2*G),
        '/sys/cgroup cpu/container/memory.max':str(14*G),
        '/sys/cgroup cpu/container/memory.high':str(12*G),
        '/sys/cgroup cpu/container/memory.current':str(4*G),
        '/sys/cgroup cpu/memory.max':str(20*G),
        '/sys/cgroup cpu/memory.current':str(8*G),
    })
    assert list(cpu.cpu_quotas(read)) == [(550000,100000),(900000,100000)]
    assert cpu.available_ram(read) == (80*G,8*G)
    with patch.object(cpu.os, 'sched_getaffinity', return_value=set(range(32)), create=True):
        assert cpu.effective_cpus(quotas=cpu.cpu_quotas(read)) == 5
        assert cpu.effective_cpus(round_up_quota=True, quotas=cpu.cpu_quotas(read)) == 6


def test_v1_combined_controller_and_unlimited_limit_and_missing_meminfo():
    read=files({
        '/proc/self/cgroup':'3:cpu,cpuacct,memory:/group/child\n',
        '/proc/self/mountinfo':'44 25 0:55 / /custom/controller rw - cgroup cgroup rw,cpu,cpuacct,memory',
        '/custom/controller/group/child/cpu.cfs_quota_us':'-1',
        '/custom/controller/group/child/cpu.cfs_period_us':'100000',
        '/custom/controller/group/cpu.cfs_quota_us':'800000',
        '/custom/controller/group/cpu.cfs_period_us':'100000',
        '/custom/controller/group/child/memory.limit_in_bytes':str((1<<63)-4096),
        '/custom/controller/group/child/memory.usage_in_bytes':str(G),
        '/custom/controller/group/memory.limit_in_bytes':str(16*G),
        '/custom/controller/group/memory.usage_in_bytes':str(5*G),
    })
    assert list(cpu.cpu_quotas(read))==[(800000,100000)]
    assert cpu.available_ram(read)==(None,11*G)


def test_namespace_root_and_conventional_mount_fallback():
    read=files({
        '/proc/self/cgroup':'0::/child\n',
        '/proc/self/mountinfo':'44 25 0:55 /host/private /sys/custom rw - cgroup2 cgroup rw',
        '/sys/custom/child/cpu.max':'250000 100000',
        '/sys/custom/cpu.max':'400000 100000',
        '/sys/custom/child/memory.max':str(8*G),
        '/sys/custom/child/memory.current':str(9*G),
    })
    assert list(cpu.cpu_quotas(read))==[(250000,100000),(400000,100000)]
    assert cpu.available_ram(read)==(None,0)
    fallback=files({'/sys/fs/cgroup/cpu.max':'300000 100000',
                    '/sys/fs/cgroup/memory.max':str(8*G),
                    '/sys/fs/cgroup/memory.current':str(3*G)})
    assert list(cpu.cpu_quotas(fallback))==[(300000,100000)]
    assert cpu.available_ram(fallback)==(None,5*G)


def test_rank_and_verify_lane_shares_use_integer_remainder_without_oversubscription():
    # Two concurrent lanes, each with three ranks, share 17 real CPU slots.
    envs=[{cpu.LANES_ENV:'2',cpu.LANE_INDEX_ENV:str(lane),
           'LOCAL_WORLD_SIZE':'3','LOCAL_RANK':str(rank)}
          for lane in range(2) for rank in range(3)]
    with patch.object(cpu,'available_ram',return_value=(80*G,60*G)):
        budgets=[cpu.budget(cpu_total=17,env=env) for env in envs]
    assert [b.cpus for b in budgets]==[3,3,3,3,3,2]
    assert sum(b.cpus for b in budgets)==17
    assert all(b.ram==10*G for b in budgets)
    assert cpu.cpu_share(5,{'LOCAL_WORLD_SIZE':'2','LOCAL_RANK':'0'})==3
    assert cpu.cpu_share(5,{'LOCAL_WORLD_SIZE':'2','LOCAL_RANK':'1'})==2
    assert cpu.cpu_share(5,{'LOCAL_WORLD_SIZE':'2'})==2


@pytest.mark.parametrize('slots,ram,want', [
    (64,128,4),(13,128,4),(12,128,3),(8,128,2),(4,128,1),
    (64,14,4),(64,13,3),(64,10,2),(64,6,1),(64,None,1),(2,2,1),
])
def test_causal_build_selects_largest_useful_pool(slots,ram,want):
    budget=cpu.Budget(slots,None if ram is None else ram*G,None)
    actual,reason=cpu.causal_build_jobs({},resources=budget)
    assert actual==want
    assert f'auto MAX_JOBS={want}' in reason and '4 threads/nvcc' in reason
    assert '3 CUDA + 1 C++ files' in reason


def test_native_build_overrides_and_automatic_env_use_exact_shared_policy(capsys):
    ample=cpu.Budget(16,32*G,None)
    with patch.object(cpu,'budget',return_value=ample),patch.dict(gpu_kernels.os.environ,{},clear=True):
        gpu_kernels.os.environ['TORCH_CUDA_ARCH_LIST']='8.0'
        auto=gpu_kernels.causal_build_env()
        assert auto['MAX_JOBS']=='4' and 'TORCH_CUDA_ARCH_LIST' not in auto
        assert gpu_kernels.causal_build_env(jobs=3)['MAX_JOBS']=='3'
        gpu_kernels.os.environ['MAX_JOBS']='8'
        assert gpu_kernels.causal_build_env()['MAX_JOBS']=='8'
        assert gpu_kernels.causal_build_env(jobs=2)['MAX_JOBS']=='2'
        gpu_kernels.os.environ['MAX_JOBS']='0'
        assert gpu_kernels.causal_build_env()['MAX_JOBS']=='0'
        gpu_kernels.os.environ['MAX_JOBS']='bad'
        with pytest.raises(ValueError,match='MAX_JOBS'):
            gpu_kernels.causal_build_env()
    assert 'environment override' in capsys.readouterr().out


def test_flash_attention_controls_real_nvcc_threads_without_fixed_two_job_ceiling():
    # No fixed two-job ceiling: a genuinely ample memory budget can use
    # every core. A narrower cgroup follows the per-TU memory floor.
    ample=cpu.Budget(64,600*G,None)
    assert cpu.flash_build_jobs({},architectures=1,resources=ample)[:2]==(64,1)
    assert cpu.flash_build_jobs({},architectures=2,resources=ample)[:2]==(32,2)
    assert cpu.flash_build_jobs({},architectures=2,resources=cpu.Budget(5,80*G,None))[:2]==(5,1)
    assert cpu.flash_build_jobs({},architectures=2,resources=cpu.Budget(8,4*G,None))[:2]==(1,1)
    limited=cpu.Budget(24,12*G,7*G)
    assert cpu.flash_build_jobs({},architectures=1,resources=limited)[:2]==(1,1)
    assert cpu.flash_build_jobs({'NVCC_THREADS':'2'},architectures=1,resources=limited)[:2]==(1,2)
    gpu_tw=cpu.Budget(8,80*G,21*G)
    jobs, threads, reason=cpu.flash_build_jobs({},architectures=1,resources=gpu_tw)
    assert (jobs,threads)==(2,1)
    assert '9.0 GiB/job' in reason and 'not measured' in reason
    jobs, threads, reason=cpu.flash_build_jobs({'MAX_JOBS':'8','NVCC_THREADS':'1'},architectures=1,resources=gpu_tw)
    assert (jobs,threads)==(8,1) and 'estimate exceeds detected headroom' in reason
    # Threads no longer linearly reduce the large backward TU footprint.
    assert cpu.flash_build_jobs({},architectures=1,resources=cpu.Budget(64,160*G,None))[:2]==(17,1)
    assert cpu.flash_build_jobs({'MAX_JOBS':'7','NVCC_THREADS':'5'},architectures=1,resources=limited)[:2]==(7,5)
    assert cpu.flash_build_jobs({'NVCC_THREADS':'0'},architectures=1,resources=ample)[:2]==(1,0)
    with patch.object(cpu,'budget',return_value=ample),patch.dict(flash_setup.os.environ,{},clear=True):
        env=flash_setup.source_env(2,[(8,0),(8,6),(9,0)])
        assert env['MAX_JOBS']=='32' and env['NVCC_THREADS']=='2'
        assert env['FLASH_ATTN_CUDA_ARCHS']=='80;90'
        env=flash_setup.source_env(3,[(9,0)])
        assert env['MAX_JOBS']=='64' and env['NVCC_THREADS']=='1'


def test_triton_inductor_and_preparation_share_budget_and_respect_overrides():
    with (patch.object(cpu,'available_ram',return_value=(128*G,128*G)),
          patch.object(cpu,'effective_cpus',return_value=96),
          patch.dict(cpu.os.environ,{'LOCAL_WORLD_SIZE':'2','LOCAL_RANK':'0'},clear=True)):
        assert triton_warmup.available_workers()==48
        assert triton_warmup.available_workers(3)==3
        assert triton_warmup.available_workers(kind='inductor')==31
        assert prep_workers.cpu_workers()==48
        data_cache.fast_threads()
        assert cpu.os.environ['RAYON_NUM_THREADS']=='48'
        cpu.os.environ['RAYON_NUM_THREADS']='7'
        data_cache.fast_threads()
        assert cpu.os.environ['RAYON_NUM_THREADS']=='7'
        assert prep_workers.select(None,512*cpu.MIB)==48
        assert prep_workers.select(None,cpu.MIB)==2
        assert prep_workers.select(100,512*cpu.MIB)==100
        prep_workers.check_jobs(argparse.ArgumentParser(),100)
    with (patch.object(cpu,'available_ram',return_value=(128*G,6*G)),
          patch.object(cpu,'effective_cpus',return_value=64),
          patch.dict(cpu.os.environ,{'LOCAL_WORLD_SIZE':'2','LOCAL_RANK':'1'},clear=True)):
        assert triton_warmup.available_workers()==2
        assert triton_warmup.available_workers(kind='inductor')==1
        assert prep_workers.select(None,512*cpu.MIB)==10


def test_real_benchmark_launcher_passes_lane_share_to_child(monkeypatch):
    observed={}
    def stop(argv,**kwargs):
        observed.update(kwargs['env'])
        raise OSError('fixture: stop before subprocess launch')
    monkeypatch.setattr(plan_benchmark.subprocess,'Popen',stop)
    monkeypatch.setenv('LOCAL_WORLD_SIZE','8')
    monkeypatch.setenv('LOCAL_RANK','3')
    result=plan_benchmark._launch(NS(cards=(0,1),mode='fsdp2'),'0,1',
                                  {'device':'cuda','cpu_compile_lanes':3,'cpu_compile_lane_index':2},
                                  'fixture',timeout=1,startup_timeout=1,show_progress=None)
    assert result['status']=='skipped'
    assert observed[cpu.LANES_ENV]=='3' and observed[cpu.LANE_INDEX_ENV]=='2'
    assert 'LOCAL_WORLD_SIZE' not in observed and 'LOCAL_RANK' not in observed
    # CUDA benchmarking's deterministic CPU math thread settings are not
    # changed by the compilation-worker controls.
    assert observed['OMP_NUM_THREADS']==observed['MKL_NUM_THREADS']=='1'


def test_inductor_configures_real_training_entrypoint_without_default_32_cap(monkeypatch):
    import torch
    from torch._inductor import config
    from training import compilation

    def model():
        m=torch.nn.Module()
        m.model=torch.nn.Module()
        block=torch.nn.Module()
        block.mlp=torch.nn.Linear(2,2)
        m.model.layers=torch.nn.ModuleList([block])
        return m

    monkeypatch.setattr(torch,'compile',lambda fn,**_:fn)
    monkeypatch.setattr(cpu,'available_ram',lambda:(256*G,None))
    monkeypatch.setattr(cpu,'effective_cpus',lambda **_:96)
    monkeypatch.setenv('LOCAL_WORLD_SIZE','2')
    monkeypatch.setenv('LOCAL_RANK','0')
    monkeypatch.delenv(cpu.LANES_ENV,raising=False)
    monkeypatch.delenv(cpu.LANE_INDEX_ENV,raising=False)
    monkeypatch.delenv('TORCHINDUCTOR_COMPILE_THREADS',raising=False)
    monkeypatch.setattr(config,'compile_threads',32)
    info={}
    compilation.configure(model(),'mlp',info)
    assert info['compile']['compile_threads']==48
    assert config.compile_threads==48
    monkeypatch.setenv('TORCHINDUCTOR_COMPILE_THREADS','7')
    monkeypatch.setattr(config,'compile_threads',7)
    info={}
    compilation.configure(model(),'mlp',info)
    assert info['compile']['compile_threads']==7
