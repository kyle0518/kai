"""Optional exact-match replay after a live backend probe and full warmup update."""
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import json
import platform
import time

from .. import benchmark_cache as cache


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def source_digest():
    root = Path(__file__).resolve().parents[2]
    result = sha256()
    for folder in ('training', 'kai_model'):
        for path in sorted((root / folder).rglob('*.py')):
            result.update(str(path.relative_to(root)).encode())
            result.update(sha256(path.read_bytes()).digest())
    return result.hexdigest()


def context(torch, payload, hw, warmup, samples):
    def package(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return 'absent'

    gpus = payload['selected_gpus']
    props = [torch.cuda.get_device_properties(i) for i in range(len(gpus))]
    topology = dict(devices=[dict(name=p.name, sm=[p.major, p.minor], total=p.total_memory,
                                  uuid=str(p.uuid)) for p in props],
                    peer=[[i != j and torch.cuda.can_device_access_peer(i, j)
                           for j in range(len(props))] for i in range(len(props))])
    spec = payload['workload']
    policy = payload.get('linear_ce') or dict(backend='standard')
    flags = {k: v for k, v in payload.items() if k not in
             ('benchmark_cache', 'free_bytes', 'estimated_bytes', 'measurement_timeout', 'startup_timeout',
              'snapshot_path', 'reuse_snapshot', 'end_by', 'probe_seconds', 'progress_path',
              'progress_timeout', 'plan_gdn_progress')}
    selected = hw.get('varlen', {})
    return dict(
        hardware=dict(gpu_name=props[0].name, architecture=f'sm{props[0].major}{props[0].minor}',
                      total_memory_bytes=sum(p.total_memory for p in props), selected_gpus=gpus,
                      topology=topology, cuda_version=torch.version.cuda,
                      driver_version=Path('/proc/driver/nvidia/version').read_text().splitlines()[0]),
        software=dict(python_version=platform.python_version(), pytorch=str(torch.__version__),
                      transformers=package('transformers'), triton=package('triton'),
                      kernel_versions={n: package(n) for n in ('liger-kernel', 'cut-cross-entropy', 'flash-attn',
                                        'flash-attn-3', 'flash-attn-4', 'torchao',
                                        'flash-linear-attention', 'causal-conv1d', 'nvidia-nccl-cu13')},
                      execution_version=source_digest()),
        model=dict(revision_or_digest=digest([payload['model'], payload.get('revision'), payload['config']]),
                   config_digest=digest(payload['config'])),
        workload=dict(stage=payload['stage'], model_options=digest(flags), precision=payload['mixed_precision'],
                      tf32=payload['tf32'], optimizer=payload['optimizer'], parallel_mode=payload['mode'],
                      rank_count=len(gpus) if payload['mode'] in ('cp', 'cp-fsdp2') else len(spec['ranks']),
                      sharding='fsdp2' if payload['mode'] in ('fsdp2', 'cp-fsdp2') else 'none',
                      gradient_accumulation=payload['microbatches'], microbatch=payload['batch_size'],
                      length_summary=dict(tokens=spec['effective_tokens'], examples=spec['examples']),
                      supervision_summary=dict(tokens=spec['supervised_tokens']), packing=spec['packing'],
                      token_budget=spec['token_budget'], data_distribution=dict(shape_digest=digest(spec))),
        execution=dict(ce_backend=policy['backend'], ce_chunk=policy.get('chunk_size'),
                       gdn_path=selected.get('gdn', {}).get('backend') or digest(hw.get('gdn_kernel_dispatch')),
                       attention_path=selected.get('attention', {}).get('backend') or hw['attention_backend']),
        method=dict(kind=spec['kind'], warmup_steps=warmup, samples=samples))


def lookup(torch, payload, hw, warmup, samples):
    try:
        key = cache.make_key(context(torch, payload, hw, warmup, samples))
        store = cache.BenchmarkCache(payload['benchmark_cache'])
        hit = store.lookup(key)
        if hit.hit:
            m = hit.measurement
            # Only called after model construction and successful full backward + optimizer.
            eligibility = cache.check_eligibility(
                key.context, hardware_matches=True, kernels_available=True, compatibility_checks_passed=True,
                free_memory_bytes=payload['free_bytes'], safety_margin_bytes=256 << 20, measurement=m)
            if (eligibility['eligible'] and len(m['step_seconds']) == samples
                    and all(m[k] == payload['workload'][k] for k in ('supervised_tokens', 'effective_tokens'))):
                return (store, key), m, 'hit'
            return (store, key), None, 'ineligible'
        return (store, key), None, hit.status
    except (OSError, AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        return None, None, 'unavailable: ' + type(error).__name__


def save(handle, payload, steps, peaks):
    store, key = handle
    spec = payload['workload']
    try:
        return store.store(key, dict(status='passed', measured_at=time.time(), step_seconds=steps,
            effective_tokens=spec['effective_tokens'], supervised_tokens=spec['supervised_tokens'],
            measured_peak_bytes=peaks, peak_method='cuda.max_memory_allocated',
            peak_estimated_bytes=payload['estimated_bytes'])).status
    except (OSError, ValueError):
        return 'write failed'
