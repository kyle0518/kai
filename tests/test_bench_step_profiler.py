"""Acceptance tests for the real-update demo and benchmark harness."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation import bench_step_profiler as bench

try:
    import torch
except Exception:  # pragma: no cover - depends on the test environment
    torch = None


def make_args(**overrides):
    values = {
        "device": "cpu",
        "steps": 3,
        "batch_size": 4,
        "sequence_length": 5,
        "features": 4,
        "hidden": 8,
        "vocabulary": 8,
        "data_wait_ms": 0.0,
        "learning_rate": 0.05,
        "seed": 1234,
        "warmup": 1,
        "sample_interval": 1,
        "max_steps": 8,
        "max_events": 128,
        "max_spans": 1024,
        "trace_steps": 1,
        "trace_topk": 5,
        "report_interval": 1,
        "include_tail": True,
        "mode": "summary",
        "verify_gpu_trace": False,
        "json": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def fake_torch():
    return SimpleNamespace(
        __version__="test",
        version=SimpleNamespace(cuda=None),
        cuda=SimpleNamespace(is_available=lambda: False),
    )


def fake_training_result():
    fingerprint = {key: "same" for key in ("samples", "losses", "gradients", "weights")}
    return {"fingerprint": fingerprint, "summary": {"enabled": False}}


class GPUAcceptanceTests(unittest.TestCase):
    def test_worker_fails_when_gpu_trace_verification_fails(self):
        output = io.StringIO()
        with (
            patch.object(bench, "_torch", return_value=fake_torch()),
            patch.object(bench, "_run_training", return_value=fake_training_result()),
            patch.object(bench, "_verify_gpu_trace", return_value={"status": "fail", "reason": "mismatch"}),
            redirect_stdout(output),
        ):
            status = bench._worker(make_args(mode="trace", verify_gpu_trace=True))
        self.assertEqual(status, 1)
        self.assertEqual(json.loads(output.getvalue())["gpu_trace_verification"]["status"], "fail")

    def test_worker_reports_skip_without_claiming_pass(self):
        output = io.StringIO()
        with (
            patch.object(bench, "_torch", return_value=fake_torch()),
            patch.object(bench, "_run_training", return_value=fake_training_result()),
            patch.object(
                bench,
                "_verify_gpu_trace",
                return_value={"status": "skipped", "reason": "CUDA unavailable"},
            ),
            redirect_stdout(output),
        ):
            status = bench._worker(make_args(mode="trace", verify_gpu_trace=True))
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(output.getvalue())["gpu_trace_verification"]["status"], "skipped")

    def test_demo_fails_when_gpu_trace_verification_fails(self):
        output = io.StringIO()
        with (
            patch.object(bench, "_torch", return_value=fake_torch()),
            patch.object(bench, "_run_training", return_value=fake_training_result()),
            patch.object(bench, "_verify_gpu_trace", return_value={"status": "fail", "reason": "mismatch"}),
            redirect_stdout(output),
        ):
            status = bench._demo(make_args(mode="summary", verify_gpu_trace=True, include_tail=False))
        self.assertEqual(status, 1)
        self.assertIn('"status": "fail"', output.getvalue())

    def test_bench_propagates_worker_gpu_verification_failure(self):
        fingerprint = {key: "same" for key in ("samples", "losses", "gradients", "weights")}

        def fake_run(command, **kwargs):
            mode = command[command.index("--mode") + 1]
            payload = {"mode": mode, "environment": {}, "fingerprint": fingerprint}
            if mode == "trace":
                payload["gpu_trace_verification"] = {"status": "fail", "reason": "mismatch"}
                return SimpleNamespace(returncode=1, stdout=json.dumps(payload), stderr="")
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

        args = bench._parse_args(
            ["bench", "--steps", "1", "--repeats", "1", "--modes", "trace", "--verify-gpu-trace"]
        )
        with patch.object(bench.subprocess, "run", side_effect=fake_run):
            with self.assertRaisesRegex(SystemExit, "GPU trace verification"):
                bench._bench(args)


class BenchmarkMathTests(unittest.TestCase):
    def test_overhead_uses_same_repeat_off_baseline(self):
        walls = {"off": [10.0, 11.0, 12.0], "summary": [10.2, 11.0, 13.0]}
        calls = {"off": 0, "summary": 0}
        fingerprint = {key: "same" for key in ("samples", "losses", "gradients", "weights")}

        def fake_run(command, **kwargs):
            mode = command[command.index("--mode") + 1]
            index = calls[mode]
            calls[mode] += 1
            payload = {
                "mode": mode,
                "environment": {},
                "fingerprint": fingerprint,
                "wall_seconds": walls[mode][index],
                "finalization_seconds": 0.0,
                "periodic_summaries": 1,
                "report_interval": 1,
                "fingerprint_coverage": {},
                "peak_rss_mib": 100.0,
            }
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "report.json"
            args = bench._parse_args(
                [
                    "bench",
                    "--steps",
                    "1",
                    "--repeats",
                    "3",
                    "--modes",
                    "off,summary",
                    "--report-interval",
                    "1",
                    "--json",
                    str(report_path),
                ]
            )
            with patch.object(bench.subprocess, "run", side_effect=fake_run), redirect_stdout(io.StringIO()):
                status = bench._bench(args)
            report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(status, 0)
        summary_row = next(row for row in report["rows"] if row["mode"] == "summary")
        self.assertAlmostEqual(summary_row["overhead_ms"], 200.0)
        self.assertAlmostEqual(summary_row["overhead_percent"], 2.0)
        for actual, expected in zip(summary_row["paired_overhead_ms_samples"], [200.0, 0.0, 1000.0]):
            self.assertAlmostEqual(actual, expected)


@unittest.skipIf(torch is None, "PyTorch is required for real-update parity tests")
class RealUpdateAcceptanceTests(unittest.TestCase):
    def test_partial_tail_update_parity_and_nonvacuous_fingerprints(self):
        args = make_args()
        off = bench._run_training(torch, args, "off")
        measured = bench._run_training(torch, args, "summary")
        traced = bench._run_training(torch, args, "trace")
        self.assertEqual(off["fingerprint"], measured["fingerprint"])
        self.assertEqual(off["fingerprint"], traced["fingerprint"])
        self.assertIn("validation", measured["fingerprint"])
        self.assertIn("checkpoint", measured["fingerprint"])
        self.assertEqual(measured["fingerprint_coverage"]["gradient_parameters"], 4)
        self.assertEqual(measured["fingerprint_coverage"]["validation_losses"], 1)
        self.assertEqual(measured["fingerprint_coverage"]["checkpoint_tensors"], 4)
        self.assertEqual(measured["periodic_summaries"], args.steps)
        self.assertGreaterEqual(measured["finalization_seconds"], 0.0)
        # Warmup step 0 is not sampled; the sampled tail has 3*5 real tokens.
        self.assertEqual(measured["summary"]["throughput"]["effective_tokens"], 35)

        workload = bench.Workload(
            steps=args.steps,
            batch_size=args.batch_size,
            sequence_length=args.sequence_length,
            features=args.features,
            hidden=args.hidden,
            vocabulary=args.vocabulary,
            data_wait_ms=args.data_wait_ms,
            seed=args.seed,
            include_tail=True,
        )
        batches = bench._make_batches(torch, workload)
        self.assertEqual(tuple(batches[-1][0].shape), (3, 5, 4))
        self.assertEqual(tuple(batches[-1][1].shape), (3, 5))


if __name__ == "__main__":
    unittest.main()
