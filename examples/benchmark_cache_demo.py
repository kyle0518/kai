#!/usr/bin/env python3
"""Executable cache integration walkthrough; CPU-only, no Plan changes.

Run from the repository root:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        python examples/benchmark_cache_demo.py --directory /tmp/kilo2/kai-benchmark-demo

The worker below measures a tiny CPU loop, NOT model throughput. It demonstrates
cache semantics only. A real integrator must replace it with the existing
isolated ``plan_benchmark.worker_command`` worker and measured per-card peaks.
"""
import argparse
from pathlib import Path
import platform
import resource
import sys
import time

# Allow both `python examples/...` and `python -m examples....`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import benchmark_cache as bc  # noqa: E402


def fixture_context(chunk=128):
    """All non-Plan runtime metadata is explicitly a fixture, never inferred."""
    return {
        'hardware': {
            'gpu_name': 'DEMO ONLY - no GPU queried', 'architecture': 'fixture_arch',
            'total_memory_bytes': 24_000_000_000, 'selected_gpus': [0],
            'topology': {'kind': 'fixture_single', 'links': []},
            'driver_version': 'fixture-driver', 'cuda_version': 'fixture-cuda',
        },
        'software': {
            'python_version': platform.python_version(), 'pytorch': 'fixture-torch',
            'transformers': 'fixture-transformers', 'triton': 'fixture-triton',
            'kernel_versions': {'ce': 'fixture-ce', 'gdn': 'fixture-gdn', 'attention': 'fixture-attn'},
            'execution_version': 'demo-method-v1',
        },
        'model': {'revision_or_digest': 'sha256:fixture-revision', 'config_digest': 'sha256:fixture-config'},
        'workload': {
            'stage': 'sft', 'model_options': {'mtp': False, 'ple': False}, 'precision': 'bf16',
            'tf32': False, 'optimizer': 'adamw', 'parallel_mode': 'single', 'rank_count': 1,
            'sharding': 'none', 'gradient_accumulation': 2,
            'microbatch': {'batch_size': 2, 'max_length': 128},
            'length_summary': {'fixed': 128}, 'supervision_summary': {'targets_per_example': 127},
            'packing': False, 'token_budget': None,
            'data_distribution': {'kind': 'fixed_length_synthetic', 'seed': 371},
        },
        'execution': {'ce_backend': 'chunked', 'ce_chunk': chunk,
                      'gdn_path': 'fixture-gdn', 'attention_path': 'sdpa'},
        'method': {'kind': 'fixed_length_synthetic', 'warmup_steps': 1, 'samples': 3},
    }


def availability(plan_availability):
    for field in bc.REQUIRED_FIELDS:
        state = plan_availability.get(field, 'integrator')
        if state == 'plan':
            marker = 'Plan 已有'
        elif state == 'derived':
            marker = 'Plan 可推導'
        else:
            marker = '待整合者補齊'
        print(f'  {marker:12} {field}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, help='cache directory (required unless --fields)')
    parser.add_argument('--force', action='store_true', help='force the first candidate to remeasure')
    parser.add_argument('--fields', action='store_true', help='print Plan/integrator field inventory')
    args = parser.parse_args()
    if args.fields:
        availability({
            'hardware.gpu_name': 'plan', 'hardware.total_memory_bytes': 'plan',
            'hardware.selected_gpus': 'plan', 'software.pytorch': 'plan',
            'model.config_digest': 'derived', 'workload.stage': 'plan',
            'workload.model_options': 'derived', 'workload.precision': 'plan',
            'workload.tf32': 'plan', 'workload.optimizer': 'plan',
            'workload.parallel_mode': 'plan', 'workload.rank_count': 'derived',
            'workload.sharding': 'derived', 'workload.gradient_accumulation': 'plan',
            'workload.microbatch': 'plan', 'workload.length_summary': 'derived',
            'workload.supervision_summary': 'derived', 'execution.ce_backend': 'plan',
            'execution.ce_chunk': 'plan', 'execution.attention_path': 'plan',
            'method.kind': 'derived', 'method.warmup_steps': 'plan', 'method.samples': 'plan',
        })
        print('Note: gradient_accumulation above means the timed trial microbatches, not projected training accumulation.')
        return 0
    if args.directory is None:
        parser.error('--directory is required unless --fields is used')

    calls = {'worker': 0}
    current_free = [10_000_000_000]
    current_kernels = True

    def cpu_fixture_worker():
        calls['worker'] += 1
        samples = []
        for index in range(3):
            start = time.perf_counter()
            # Deliberately trivial, measured CPU work: never present this as a
            # GPU benchmark or fill absent measurements with invented values.
            sum(value * value for value in range(2000))
            samples.append(time.perf_counter() - start)
        return dict(status='passed', measured_at=time.time(), step_seconds=samples,
                    effective_tokens=240, supervised_tokens=240,
                    measured_peak_bytes=[max(1, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)],
                    peak_estimated_bytes=[0],
                    peak_method='CPU fixture: process max RSS, NOT a measured CUDA peak')

    def current_eligibility(context, measurement):
        # Real integration: detect() NOW, precision/qualification checks NOW,
        # ce.fused_availability()/GDN probe NOW, data_cache compatibility NOW.
        return bc.check_eligibility(context, hardware_matches=True,
                                    free_memory_bytes=current_free, safety_margin_bytes=1,
                                    kernels_available=current_kernels,
                                    compatibility_checks_passed=True, measurement=measurement)

    cache = bc.BenchmarkCache(args.directory, ttl_seconds=3600)
    candidates = [fixture_context(), fixture_context(chunk=256)]
    print('CPU FIXTURE ONLY: timings below are not GPU/model throughput; no Plan decision is changed.')
    for label, context, force in [('cold', candidates[0], args.force),
                                  ('hit (fresh cache object)', candidates[0], False),
                                  ('hit (fresh cache object)', candidates[1], False),
                                  ('force', candidates[0], True)]:
        # Reopening models a new planner process without sharing probe state.
        cache = bc.BenchmarkCache(args.directory, ttl_seconds=3600)
        result = cache.measure(context, cpu_fixture_worker, force=force, eligibility=current_eligibility)
        saved = cache.lookup(bc.make_key(context)).measurement or {}
        rate = saved.get('supervised_tokens_per_second')
        print(f'{label:27} status={result["status"]:9} source={result["source"]:6} '
              f'cache={result["cache_status"]:7} worker_calls={calls["worker"]} '
              f'elapsed={result["elapsed_seconds"]:.6f}s ' +
              (f'fixture_tokens/s={rate:,.0f}' if rate else result['reason']))
        if result['status'] == 'hit':
            print(f'  hit reason: {result["reason"]}')

    print('Simulating less free VRAM with a cache hit:')
    current_free = [0]
    result = cache.measure(candidates[0], cpu_fixture_worker, eligibility=current_eligibility)
    print(f'  status={result["status"]}; reasons={result.get("eligibility", {}).get("reasons")}')
    print('Simulating an unavailable CE/GDN kernel with a cache hit:')
    current_free = [10_000_000_000]
    current_kernels = False
    result = cache.measure(candidates[0], cpu_fixture_worker, eligibility=current_eligibility)
    print(f'  status={result["status"]}; reasons={result.get("eligibility", {}).get("reasons")}')
    print(f'Final worker calls: {calls["worker"]} (an empty cache needs cold + changed chunk + forced = 3; hits add none)')
    print(f'Cache directory: {args.directory}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
