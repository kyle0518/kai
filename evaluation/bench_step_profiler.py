#!/usr/bin/env python3
"""Real-update demo and isolated off/summary/trace benchmark.

Examples (from the repository root)::

    python3 evaluation/bench_step_profiler.py demo --device cpu
    python3 evaluation/bench_step_profiler.py bench --device cpu --repeats 3
    python3 evaluation/bench_step_profiler.py bench --device cuda --verify-gpu-trace

Every worker is single-threaded.  Benchmark mode runs each profiler mode in a
fresh process so wall time and peak RSS are comparable.  Only numeric
summaries and fingerprints are emitted; no dataset, weights, or raw trace is
written unless the caller explicitly chooses a JSON report path.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import struct
import subprocess
import sys
import time
from typing import Any


for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.step_profiler import (  # noqa: E402
    BACKWARD,
    CHECKPOINT,
    CPU_COLLATE,
    DATA_WAIT,
    GRADIENT_PROCESSING,
    H2D,
    MODEL_FORWARD,
    OPTIMIZER,
    PROJECTION_CE,
    VALIDATION,
    StepProfiler,
    StepProfilerConfig,
    TokenCounts,
    format_terminal,
)


@dataclass
class Workload:
    steps: int
    batch_size: int
    sequence_length: int
    features: int
    hidden: int
    vocabulary: int
    data_wait_ms: float
    seed: int
    include_tail: bool


def _torch():
    try:
        import torch
    except Exception as exc:  # pragma: no cover - depends on worker environment
        raise SystemExit(f"PyTorch is required for the real-update demo: {type(exc).__name__}") from exc
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return torch


def _device(torch: Any, name: str) -> Any:
    if name == "cpu":
        return torch.device("cpu")
    if name != "cuda":
        raise ValueError(f"unsupported device: {name}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable; rerun with --device cpu")
    return torch.device("cuda")


def _make_model(torch: Any, workload: Workload, device: Any) -> Any:
    class TinyProjectionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(workload.features, workload.hidden)
            self.head = torch.nn.Linear(workload.hidden, workload.vocabulary)

        def forward(self, inputs):
            return self.head(torch.tanh(self.encoder(inputs)))

    return TinyProjectionModel().to(device)


def _make_batches(torch: Any, workload: Workload) -> list[tuple[Any, Any]]:
    generator = torch.Generator().manual_seed(workload.seed + 1)
    batches = []
    for index in range(workload.steps):
        rows = workload.batch_size
        sequence_length = workload.sequence_length
        if workload.include_tail and index == workload.steps - 1:
            rows = max(1, rows - 1)
            if rows == workload.batch_size:
                sequence_length = max(1, sequence_length - 1)
        inputs = torch.randn(rows, sequence_length, workload.features, generator=generator)
        targets = torch.randint(workload.vocabulary, (rows, sequence_length), generator=generator)
        batches.append((inputs, targets))
    return batches


def _hash_tensor(digest: "hashlib._Hash", label: str, tensor: Any) -> None:
    values = tensor.detach().cpu().contiguous()
    flat = values.reshape(-1).tolist()
    if values.dtype.is_floating_point:
        payload = struct.pack(f"<{len(flat)}d", *(float(value) for value in flat))
    else:
        payload = struct.pack(f"<{len(flat)}q", *(int(value) for value in flat))
    digest.update(label.encode("utf-8"))
    digest.update(str(tuple(values.shape)).encode("ascii"))
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(payload)


def _hash_checkpoint_value(digest: "hashlib._Hash", label: str, value: Any) -> None:
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "shape"):
        _hash_tensor(digest, label, value)
    elif isinstance(value, dict):
        for key in sorted(value, key=lambda item: str(item)):
            _hash_checkpoint_value(digest, f"{label}.{key}", value[key])
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _hash_checkpoint_value(digest, f"{label}[{index}]", item)
    else:
        digest.update(label.encode("utf-8"))
        digest.update(repr(value).encode("utf-8"))


def _fingerprint(
    torch: Any,
    model: Any,
    batches: list[tuple[Any, Any]],
    losses: list[Any],
    *,
    validation_losses: list[Any] | None = None,
) -> dict[str, str]:
    sample_digest = hashlib.sha256()
    for index, (inputs, targets) in enumerate(batches):
        _hash_tensor(sample_digest, f"sample-{index}-inputs", inputs)
        _hash_tensor(sample_digest, f"sample-{index}-targets", targets)

    loss_digest = hashlib.sha256()
    for index, loss in enumerate(losses):
        _hash_tensor(loss_digest, f"loss-{index}", loss.reshape(1))

    gradient_digest = hashlib.sha256()
    weight_digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters(), key=lambda item: item[0]):
        _hash_tensor(weight_digest, f"weight-{name}", parameter)
        if parameter.grad is None:
            gradient_digest.update(f"gradient-{name}-none".encode("ascii"))
        else:
            _hash_tensor(gradient_digest, f"gradient-{name}", parameter.grad)

    fingerprint = {
        "samples": sample_digest.hexdigest(),
        "losses": loss_digest.hexdigest(),
        "gradients": gradient_digest.hexdigest(),
        "weights": weight_digest.hexdigest(),
    }
    if validation_losses:
        validation_digest = hashlib.sha256()
        for index, loss in enumerate(validation_losses):
            _hash_tensor(validation_digest, f"validation-{index}", loss.reshape(1))
        fingerprint["validation"] = validation_digest.hexdigest()
    return fingerprint


def _peak_rss_mib() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(value) / (1024.0**2) if sys.platform == "darwin" else float(value) / 1024.0


def _gpu_memory(torch: Any) -> dict[str, dict[str, int]]:
    if not torch.cuda.is_available():
        return {}
    return {
        f"cuda:{index}": {
            "allocated_bytes": int(torch.cuda.max_memory_allocated(index)),
            "reserved_bytes": int(torch.cuda.max_memory_reserved(index)),
        }
        for index in range(torch.cuda.device_count())
    }


def _run_training(torch: Any, args: argparse.Namespace, mode: str) -> dict[str, Any]:
    from kai_model.projection import linear_ce

    device = _device(torch, args.device)
    workload = Workload(
        steps=args.steps,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        features=args.features,
        hidden=args.hidden,
        vocabulary=args.vocabulary,
        data_wait_ms=args.data_wait_ms,
        seed=args.seed,
        include_tail=args.include_tail,
    )
    torch.manual_seed(workload.seed)
    model = _make_model(torch, workload, device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate)
    batches = _make_batches(torch, workload)
    config = StepProfilerConfig(
        mode=mode,
        warmup_steps=args.warmup,
        sample_interval=args.sample_interval,
        max_steps=args.max_steps,
        max_events=args.max_events,
        max_spans=args.max_spans,
        trace_steps=args.trace_steps,
        trace_topk=args.trace_topk,
    )
    profiler = StepProfiler(config)
    losses: list[Any] = []
    validation_losses: list[Any] = []
    tail_checkpoint: Any = None
    periodic_summaries = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for step, (raw_inputs, raw_targets) in enumerate(batches):
        profiler.begin_step(step)
        optimizer.zero_grad(set_to_none=True)
        with profiler.span(DATA_WAIT):
            if workload.data_wait_ms > 0:
                time.sleep(workload.data_wait_ms / 1000.0)
        with profiler.span(CPU_COLLATE):
            inputs = torch.stack([raw_inputs])
            targets = torch.stack([raw_targets])
        with profiler.span(H2D, device=device):
            inputs = inputs.to(device)
            targets = targets.to(device)
        with profiler.span(MODEL_FORWARD, device=device):
            hidden = torch.tanh(model.encoder(inputs))
            with profiler.span(PROJECTION_CE, device=device):
                loss_sum = linear_ce(
                    model.head,
                    hidden,
                    targets.reshape(-1),
                    {"backend": "standard"},
                )
                loss = loss_sum / targets.numel()
        losses.append(loss.detach())
        with profiler.span(BACKWARD, device=device):
            loss.backward()
        with profiler.span(GRADIENT_PROCESSING, device=device):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        with profiler.span(OPTIMIZER, device=device):
            optimizer.step()
        if workload.include_tail and step == workload.steps - 1:
            with profiler.span(VALIDATION, device=device):
                with torch.no_grad():
                    validation_logits = model(inputs)
                    validation_loss = torch.nn.functional.cross_entropy(
                        validation_logits.reshape(-1, workload.vocabulary),
                        targets.reshape(-1),
                    )
                    validation_losses.append(validation_loss.detach())
            with profiler.span(CHECKPOINT):
                tail_checkpoint = {
                    name: value.detach().clone() for name, value in model.state_dict().items()
                }
        token_count = targets.numel()
        tokens = TokenCounts(
            padded=token_count,
            effective=token_count,
            supervised=token_count,
        )
        profiler.end_step(tokens=tokens, global_tokens=tokens)
        if args.report_interval > 0 and (step + 1) % args.report_interval == 0:
            profiler.summary()
            periodic_summaries += 1
    if device.type == "cuda":
        torch.cuda.synchronize()
    finalization_started = time.perf_counter()
    profiler.close()
    summary = profiler.summary()
    finalization_seconds = time.perf_counter() - finalization_started
    wall_seconds = time.perf_counter() - started
    peak_rss_mib = _peak_rss_mib()
    gpu_peak_memory = _gpu_memory(torch)

    fingerprint = _fingerprint(
        torch,
        model,
        batches,
        losses,
        validation_losses=validation_losses,
    )
    if tail_checkpoint is not None:
        checkpoint_digest = hashlib.sha256()
        for name, value in sorted(tail_checkpoint.items()):
            _hash_tensor(checkpoint_digest, f"checkpoint-{name}", value)
        _hash_checkpoint_value(checkpoint_digest, "checkpoint-optimizer", optimizer.state_dict())
        fingerprint["checkpoint"] = checkpoint_digest.hexdigest()
    return {
        "mode": mode,
        "device": str(device),
        "steps": workload.steps,
        "wall_seconds": wall_seconds,
        "finalization_seconds": finalization_seconds,
        "periodic_summaries": periodic_summaries,
        "report_interval": args.report_interval,
        "mean_step_ms_including_reporting": wall_seconds * 1000.0 / max(1, workload.steps),
        "peak_rss_mib": peak_rss_mib,
        "gpu_peak_memory": gpu_peak_memory,
        "fingerprint": fingerprint,
        "fingerprint_coverage": {
            "gradient_parameters": sum(parameter.grad is not None for parameter in model.parameters()),
            "validation_losses": len(validation_losses),
            "checkpoint_tensors": len(tail_checkpoint) if tail_checkpoint is not None else 0,
        },
        "summary": summary,
    }


def _verify_gpu_trace(torch: Any, args: argparse.Namespace) -> dict[str, Any]:
    if args.device != "cuda" or not torch.cuda.is_available():
        return {"status": "skipped", "reason": "CUDA unavailable; GPU async/operator parity not claimed"}
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    inputs = torch.randn(512, 512, device=device)
    # Warm up kernels outside the measured span.
    inputs @ inputs
    torch.cuda.synchronize()
    profiler = StepProfiler(
        StepProfilerConfig(
            mode="trace",
            warmup_steps=0,
            sample_interval=1,
            max_steps=1,
            max_events=8,
            trace_steps=1,
            trace_topk=20,
        )
    )
    stream = torch.cuda.current_stream(device)
    external_start = torch.cuda.Event(enable_timing=True)
    external_end = torch.cuda.Event(enable_timing=True)
    profiler.begin_step(0)
    with profiler.span(MODEL_FORWARD, device=device, stream=stream):
        external_start.record(stream)
        outputs = inputs @ inputs
        external_end.record(stream)
    profiler.end_step(tokens=TokenCounts(512, 512, 512))
    before_sync = profiler.summary()
    torch.cuda.synchronize()
    after_sync = profiler.summary()
    external_ms = float(external_end.elapsed_time(external_start))
    measured = (after_sync.get("spans", {}).get(MODEL_FORWARD, {}).get("gpu") or {}).get("p50_ms")
    operators = after_sync.get("trace", {}).get("top_operators", [])
    matching = [row for row in operators if "aten::mm" in row.get("operator", "")]
    operator_measured = bool(matching) and float(matching[0].get("self_device_ms", 0.0)) > 0.0
    tolerance_ms = max(0.05, external_ms * 0.25)
    timing_matches = measured is not None and abs(float(measured) - external_ms) <= tolerance_ms
    profiler.close()
    return {
        "status": "pass" if timing_matches and operator_measured else "fail",
        "external_event_ms": external_ms,
        "profiler_event_ms": measured,
        "tolerance_ms": tolerance_ms,
        "aten_mm_in_trace": bool(matching),
        "aten_mm_device_time_positive": operator_measured,
        "pending_before_explicit_sync": before_sync.get("counts", {}).get("pending_gpu_events"),
        "note": "Explicit synchronize is benchmark-only; StepProfiler itself never synchronizes.",
    }


def _demo(args: argparse.Namespace) -> int:
    torch = _torch()
    reference = _run_training(torch, args, "off")
    measured = _run_training(torch, args, args.mode)
    parity = {
        key: reference["fingerprint"].get(key) == measured["fingerprint"].get(key)
        for key in ("samples", "losses", "gradients", "weights")
    }
    if args.include_tail:
        parity["validation"] = reference["fingerprint"].get("validation") == measured["fingerprint"].get(
            "validation"
        )
        parity["checkpoint"] = reference["fingerprint"].get("checkpoint") == measured["fingerprint"].get(
            "checkpoint"
        )
    print(f"real update demo: device={args.device} steps={args.steps} seed={args.seed}")
    print("parity: " + ("PASS" if all(parity.values()) else "FAIL") + f" {parity}")
    print(format_terminal(measured["summary"]))
    if args.mode == "trace":
        print("trace top operators (aggregated):")
        for row in measured["summary"].get("trace", {}).get("top_operators", [])[:5]:
            print(
                f"  {row['operator']}: count={row['count']} "
                f"self_cpu={row['self_cpu_ms']:.3f}ms self_device={row['self_device_ms']:.3f}ms"
            )
    gpu_verification = None
    if args.verify_gpu_trace:
        gpu_verification = _verify_gpu_trace(torch, args)
        print("GPU trace verification: " + json.dumps(gpu_verification, sort_keys=True))
    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "parity": parity,
                    "gpu_trace_verification": gpu_verification,
                    "reference": reference,
                    "measured": measured,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
    verification_ok = gpu_verification is None or gpu_verification.get("status") in {"pass", "skipped"}
    return 0 if all(parity.values()) and verification_ok else 1


def _worker(args: argparse.Namespace) -> int:
    torch = _torch()
    result = _run_training(torch, args, args.mode)
    result["environment"] = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "cuda_available": bool(torch.cuda.is_available()),
        "platform": platform.platform(),
        "threads": 1,
    }
    verification = None
    if args.mode == "trace" and args.verify_gpu_trace:
        verification = _verify_gpu_trace(torch, args)
        result["gpu_trace_verification"] = verification
    print(json.dumps(result, sort_keys=True))
    return 0 if verification is None or verification.get("status") in {"pass", "skipped"} else 1


def _bench(args: argparse.Namespace) -> int:
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    if not modes or any(mode not in {"off", "summary", "trace"} for mode in modes):
        raise SystemExit("--modes must be a comma-separated subset of off,summary,trace")
    if "off" not in modes:
        modes.insert(0, "off")
    if args.verify_gpu_trace and "trace" not in modes:
        modes.append("trace")
    script = str(Path(__file__).resolve())
    results: dict[str, list[dict[str, Any]]] = {mode: [] for mode in modes}
    for repeat in range(args.repeats):
        offset = repeat % len(modes)
        run_order = modes[offset:] + modes[:offset]
        for mode in run_order:
            command = [
                sys.executable,
                script,
                "worker",
                "--mode",
                mode,
                "--device",
                args.device,
                "--steps",
                str(args.steps),
                "--batch-size",
                str(args.batch_size),
                "--sequence-length",
                str(args.sequence_length),
                "--features",
                str(args.features),
                "--hidden",
                str(args.hidden),
                "--vocabulary",
                str(args.vocabulary),
                "--data-wait-ms",
                str(args.data_wait_ms),
                "--learning-rate",
                str(args.learning_rate),
                "--seed",
                str(args.seed),
                "--warmup",
                str(args.warmup),
                "--sample-interval",
                str(args.sample_interval),
                "--max-steps",
                str(args.max_steps),
                "--max-events",
                str(args.max_events),
                "--max-spans",
                str(args.max_spans),
                "--trace-steps",
                str(args.trace_steps),
                "--trace-topk",
                str(args.trace_topk),
                "--report-interval",
                str(args.report_interval),
            ]
            if args.include_tail:
                command.append("--include-tail")
            if args.verify_gpu_trace:
                command.append("--verify-gpu-trace")
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            try:
                payload = json.loads(completed.stdout)
            except json.JSONDecodeError:
                payload = None
            if completed.returncode != 0:
                detail = ""
                if payload and payload.get("gpu_trace_verification"):
                    detail = " GPU trace verification: " + json.dumps(
                        payload["gpu_trace_verification"], sort_keys=True
                    )
                raise SystemExit(
                    f"worker failed for mode={mode} repeat={repeat}: "
                    f"{completed.stderr.strip() or 'acceptance check failed'}{detail}"
                )
            if payload is None:
                raise SystemExit(f"worker returned invalid JSON for mode={mode} repeat={repeat}")
            results[mode].append(payload)

    reference = results["off"][0]["fingerprint"]
    parity = {
        mode: all(run["fingerprint"] == reference for run in runs) for mode, runs in results.items()
    }
    baseline_rss = statistics.median(run["peak_rss_mib"] for run in results["off"])
    rows = []
    for mode, runs in results.items():
        wall = statistics.median(run["wall_seconds"] for run in runs)
        rss = statistics.median(run["peak_rss_mib"] for run in runs)
        paired_ms = [
            (run["wall_seconds"] - results["off"][index]["wall_seconds"]) * 1000.0
            for index, run in enumerate(runs)
        ]
        paired_percent = [
            (run["wall_seconds"] - results["off"][index]["wall_seconds"])
            / results["off"][index]["wall_seconds"]
            * 100.0
            if results["off"][index]["wall_seconds"] > 0
            else None
            for index, run in enumerate(runs)
        ]
        overhead_ms = statistics.median(paired_ms)
        overhead_percent = statistics.median(
            value for value in paired_percent if value is not None
        ) if any(value is not None for value in paired_percent) else None
        suggestion = None
        if mode == "summary" and overhead_percent is not None and overhead_percent >= 2.0:
            suggestion = max(
                args.sample_interval,
                int(math.ceil(args.sample_interval * max(2.0, overhead_percent / 1.5))),
            )
        rows.append(
            {
                "mode": mode,
                "wall_seconds_median": wall,
                "wall_seconds_samples": [run["wall_seconds"] for run in runs],
                "finalization_seconds_median": statistics.median(
                    run["finalization_seconds"] for run in runs
                ),
                "periodic_summaries": runs[0]["periodic_summaries"],
                "report_interval": runs[0]["report_interval"],
                "fingerprint_coverage": runs[0]["fingerprint_coverage"],
                "overhead_ms": overhead_ms,
                "overhead_percent": overhead_percent,
                "paired_overhead_ms_samples": paired_ms,
                "paired_overhead_percent_samples": paired_percent,
                "peak_rss_mib_median": rss,
                "peak_rss_delta_mib": rss - baseline_rss,
                "summary_target_under_2_percent": None
                if mode != "summary" or overhead_percent is None
                else overhead_percent < 2.0,
                "suggested_sample_interval": suggestion,
                "parity": parity[mode],
                "gpu_trace_verification": next(
                    (run["gpu_trace_verification"] for run in runs if "gpu_trace_verification" in run),
                    None,
                ),
            }
        )

    print(f"isolated benchmark: device={args.device} steps={args.steps} repeats={args.repeats} threads=1")
    print("mode     wall(s)   paired ovh(ms)  paired ovh(%)  peak RSS(MiB)  delta(MiB)  parity")
    for row in rows:
        overhead = "n/a" if row["overhead_percent"] is None else f"{row['overhead_percent']:.2f}"
        print(
            f"{row['mode']:<8} {row['wall_seconds_median']:.6f}  "
            f"{row['overhead_ms']:>12.3f}  {overhead:>11}  "
            f"{row['peak_rss_mib_median']:>12.2f}  {row['peak_rss_delta_mib']:>10.2f}  "
            f"{'PASS' if row['parity'] else 'FAIL'}"
        )
    for row in rows:
        if row["suggested_sample_interval"] is not None:
            print(
                f"summary overhead >=2%: event/context-manager sampling cost is material; "
                f"increase --sample-interval from {args.sample_interval} to "
                f"{row['suggested_sample_interval']} and rerun."
            )
        if row["gpu_trace_verification"] is not None:
            print(
                f"GPU trace verification ({row['mode']}): "
                f"{json.dumps(row['gpu_trace_verification'], sort_keys=True)}"
            )
    report = {
        "device": args.device,
        "steps": args.steps,
        "repeats": args.repeats,
        "threads": 1,
        "environment": results["off"][0]["environment"],
        "rows": rows,
        "fingerprints": {mode: runs[0]["fingerprint"] for mode, runs in results.items()},
        "limitations": [
            "Peak RSS is process-level and includes interpreter/PyTorch baseline.",
            "Overhead is the median within-repeat difference against off; process startup is excluded.",
            "GPU peak memory uses existing torch counters and is never reset by the profiler.",
            "No raw trace, dataset, or weights are written by this script.",
        ],
    }
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    verification_ok = all(
        row["gpu_trace_verification"] is None
        or row["gpu_trace_verification"].get("status") in {"pass", "skipped"}
        for row in rows
    )
    return 0 if all(parity.values()) and verification_ok else 1


def _add_workload_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--features", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--vocabulary", type=int, default=32)
    parser.add_argument("--data-wait-ms", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--sample-interval", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-events", type=int, default=4096)
    parser.add_argument("--max-spans", type=int, default=65536)
    parser.add_argument("--trace-steps", type=int, default=1)
    parser.add_argument("--trace-topk", type=int, default=20)
    parser.add_argument(
        "--report-interval",
        type=int,
        default=100,
        help="summarize every N steps; 0 disables periodic reports",
    )
    parser.add_argument("--include-tail", action="store_true", help="validate and snapshot on the last step")
    parser.add_argument("--verify-gpu-trace", action="store_true")
    parser.add_argument("--json", help="optional numeric JSON report path")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo", help="run off and instrumented real updates and compare fingerprints")
    demo.add_argument("--mode", choices=("summary", "trace"), default="summary")
    _add_workload_arguments(demo)
    demo.set_defaults(func=_demo)

    bench = subparsers.add_parser("bench", help="compare modes in isolated single-threaded workers")
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--modes", default="off,summary,trace")
    _add_workload_arguments(bench)
    bench.set_defaults(func=_bench)

    worker = subparsers.add_parser("worker", help=argparse.SUPPRESS)
    worker.add_argument("--mode", choices=("off", "summary", "trace"), required=True)
    _add_workload_arguments(worker)
    worker.set_defaults(func=_worker)

    args = parser.parse_args(argv)
    if args.steps < 1 or args.batch_size < 1 or args.sequence_length < 1:
        parser.error("steps, batch-size, and sequence-length must be positive")
    if args.features < 1 or args.hidden < 1 or args.vocabulary < 2:
        parser.error("features/hidden must be positive and vocabulary must be at least 2")
    if args.warmup < 0 or args.sample_interval < 1 or args.max_steps < 0:
        parser.error("warmup/max-steps must be non-negative and sample-interval at least 1")
    if args.max_events < 0 or args.max_spans < 0 or args.trace_steps < 0 or args.trace_topk < 1:
        parser.error("max-events/max-spans/trace-steps must be non-negative and trace-topk at least 1")
    if args.report_interval < 0:
        parser.error("report-interval must be non-negative")
    if args.data_wait_ms < 0 or args.learning_rate <= 0:
        parser.error("data-wait-ms must be non-negative and learning-rate positive")
    if args.command == "bench" and args.repeats < 1:
        parser.error("repeats must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
