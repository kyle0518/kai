"""Deterministic unit tests for the bounded training step profiler."""

from contextlib import nullcontext
import json
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

from training.step_profiler import (
    BACKWARD,
    COMMUNICATION,
    DATA_WAIT,
    MODEL_FORWARD,
    PROJECTION_CE,
    StepProfiler,
    StepProfilerConfig,
    TokenCounts,
    aggregate_summaries,
    format_terminal,
)


class FakeClock:
    def __init__(self):
        self.seconds = 0.0
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.seconds

    def advance_ms(self, milliseconds):
        self.seconds += milliseconds / 1000.0


class FakeEvent:
    def __init__(self, cuda, device):
        self.cuda = cuda
        self.device = device
        self.stream = None
        self.timestamp_ms = None
        self.ready = cuda.events_ready
        self.cuda.events.append(self)

    def record(self, stream):
        if self.cuda.synchronize_calls:
            raise AssertionError("profiler must not synchronize")
        self.stream = stream
        if isinstance(stream, tuple) and stream and stream[0] == "stream":
            self.device = stream[1]
        else:
            self.device = self.cuda.current_device()
        self.timestamp_ms = self.cuda.clock() * 1000.0
        self.cuda.record_calls.append((self.device, stream))

    def query(self):
        self.cuda.query_calls += 1
        return self.ready

    def elapsed_time(self, start_event):
        if self.device != start_event.device:
            raise AssertionError("cross-device event subtraction is forbidden")
        return max(0.0, self.timestamp_ms - start_event.timestamp_ms)


class FakeCUDA:
    def __init__(self, clock, *, events_ready=True, devices=2):
        self.clock = clock
        self.events_ready = events_ready
        self.devices = devices
        self.events = []
        self.record_calls = []
        self.query_calls = 0
        self.current_device_calls = 0
        self.synchronize_calls = 0
        self.reset_calls = 0

    def is_available(self):
        return True

    def current_device(self):
        self.current_device_calls += 1
        return 1

    def current_stream(self, device):
        return ("stream", device)

    def Event(self, *, enable_timing):
        if not enable_timing:
            raise AssertionError("timing must be enabled")
        return FakeEvent(self, None)

    def device_count(self):
        return self.devices

    def max_memory_allocated(self, device):
        return (device + 1) * 1024**2

    def max_memory_reserved(self, device):
        return (device + 2) * 1024**2

    def synchronize(self):
        self.synchronize_calls += 1
        raise AssertionError("profiler must not synchronize")

    def reset_peak_memory_stats(self, device=None):
        self.reset_calls += 1
        raise AssertionError("profiler must not reset training peak statistics")


class FakeRow:
    def __init__(self, key, count, cpu_ms, device_ms):
        self.key = key
        self.count = count
        self.self_cpu_time_total = cpu_ms * 1000.0
        self.self_device_time_total = device_ms * 1000.0


class FakeTorchProfiler:
    def __init__(self, rows=None):
        self.entered = False
        self.exited = False
        self.rows = rows if rows is not None else [
            FakeRow("aten::mm", 2, 1.0, 3.0),
            FakeRow("aten::add", 1, 2.0, 1.0),
        ]

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.exited = True
        return False

    def key_averages(self):
        return self.rows


def make_profiler(clock, cuda=None, *, rank=0, world_size=1, **kwargs):
    options = dict(mode="summary", warmup_steps=0, sample_interval=1, max_steps=100)
    options.update(kwargs)
    config = StepProfilerConfig(**options)
    return StepProfiler(config, rank=rank, world_size=world_size, clock=clock, cuda=cuda)


class StepProfilerTests(unittest.TestCase):
    def test_off_path_has_no_clock_cuda_event_or_collective(self):
        class ForbiddenClock:
            def __call__(self):
                raise AssertionError("off mode must not read the clock")

        class ForbiddenCUDA(FakeCUDA):
            def is_available(self):
                raise AssertionError("off mode must not probe CUDA")

            def Event(self, **kwargs):
                raise AssertionError("off mode must not create events")

        def forbidden_gather(*args, **kwargs):
            raise AssertionError("off mode must not collective")

        clock = ForbiddenClock()
        cuda = ForbiddenCUDA(clock)
        profiler = StepProfiler(
            StepProfilerConfig(mode="off"),
            clock=clock,
            cuda=cuda,
            gather=forbidden_gather,
        )
        profiler.begin_step()
        with profiler.span("model_forward", device=0):
            pass
        profiler.end_step(tokens=TokenCounts(4, 3, 2))
        self.assertEqual(profiler.summary(distributed=True)["enabled"], False)
        profiler.close()
        self.assertEqual(cuda.events, [])
        self.assertEqual(cuda.synchronize_calls, 0)
        self.assertEqual(cuda.reset_calls, 0)

    def test_cpu_summary_works_when_torch_is_unavailable(self):
        clock = FakeClock()
        real_import = __import__

        def without_torch(name, *args, **kwargs):
            if name == "torch":
                raise ImportError("torch intentionally unavailable")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=without_torch):
            profiler = StepProfiler(
                StepProfilerConfig(mode="summary", warmup_steps=0, sample_interval=1, max_steps=1),
                clock=clock,
            )
        profiler.begin_step()
        with profiler.span(DATA_WAIT):
            clock.advance_ms(2)
        profiler.end_step(tokens=TokenCounts(2, 1, 1))
        summary = profiler.summary()
        self.assertEqual(summary["spans"][DATA_WAIT]["wall"]["p50_ms"], 2.0)
        self.assertEqual(summary["throughput"]["supervised_tokens_per_s"], 500.0)
        self.assertIn("torch unavailable", summary["warnings"][0])

    def test_warmup_interval_step_cap_and_token_accounting(self):
        clock = FakeClock()
        profiler = StepProfiler(
            StepProfilerConfig(
                mode="summary",
                warmup_steps=1,
                sample_interval=2,
                max_steps=2,
                max_events=0,
            ),
            clock=clock,
            cuda=FakeCUDA(clock),
        )
        for step in range(6):
            profiler.begin_step(step)
            with profiler.span(DATA_WAIT):
                clock.advance_ms(1)
            profiler.end_step(tokens=TokenCounts(8, 6, 4))

        summary = profiler.summary()
        self.assertEqual(summary["counts"]["observed_steps"], 6)
        self.assertEqual(summary["counts"]["sampled_steps"], 2)
        self.assertEqual([record["step"] for record in summary["steps"]], [1, 3])
        self.assertEqual(summary["counts"]["ok"], 6)
        self.assertEqual(summary["throughput"]["padded_tokens"], 16)
        self.assertEqual(summary["throughput"]["effective_tokens"], 12)
        self.assertEqual(summary["throughput"]["supervised_tokens"], 8)
        self.assertAlmostEqual(summary["throughput"]["effective_tokens_per_s"], 6000.0)
        self.assertEqual(summary["tokens_by_status"]["ok"]["padded"], 48)
        json.dumps(summary)

    def test_falsy_invalid_token_values_are_rejected(self):
        clock = FakeClock()
        for value in (0, False, "", []):
            with self.subTest(value=value):
                profiler = make_profiler(clock, FakeCUDA(clock), max_steps=1)
                profiler.begin_step()
                with self.assertRaises(TypeError):
                    profiler.end_step(tokens=value)
                profiler.end_step(tokens=TokenCounts(2, 2, 2))

    def test_nested_projection_ce_is_not_added_to_workload(self):
        clock = FakeClock()
        profiler = make_profiler(clock, FakeCUDA(clock), max_steps=1)
        profiler.begin_step()
        with profiler.span(MODEL_FORWARD):
            clock.advance_ms(6)
            with profiler.span(PROJECTION_CE):
                clock.advance_ms(4)
        profiler.end_step(tokens=TokenCounts(10, 10, 10))

        summary = profiler.summary()
        self.assertEqual(summary["step_ms"]["p50_ms"], 10.0)
        self.assertEqual(summary["spans"][MODEL_FORWARD]["wall"]["p50_ms"], 10.0)
        self.assertEqual(summary["spans"][PROJECTION_CE]["wall"]["p50_ms"], 4.0)
        self.assertTrue(summary["spans"][PROJECTION_CE]["nested"])
        self.assertFalse(summary["spans"][MODEL_FORWARD]["nested"])
        self.assertEqual(summary["throughput"]["effective_tokens"], 10)
        self.assertIn("nested", format_terminal(summary))

    def test_overlapping_communication_and_backward_are_not_summed(self):
        clock = FakeClock()
        profiler = make_profiler(clock, FakeCUDA(clock), max_steps=1)
        profiler.begin_step()
        with profiler.span(COMMUNICATION):
            clock.advance_ms(2)
            with profiler.span(BACKWARD, nested=False):
                clock.advance_ms(5)
            clock.advance_ms(1)
        profiler.end_step(tokens=TokenCounts(8, 8, 8))

        summary = profiler.summary()
        self.assertEqual(summary["step_ms"]["p50_ms"], 8.0)
        self.assertEqual(summary["spans"][COMMUNICATION]["wall"]["p50_ms"], 8.0)
        self.assertEqual(summary["spans"][BACKWARD]["wall"]["p50_ms"], 5.0)
        self.assertFalse(summary["spans"][BACKWARD]["nested"])
        self.assertGreater(summary["spans"][COMMUNICATION]["wall_overlap_count"], 0)
        self.assertGreater(summary["spans"][BACKWARD]["wall_overlap_count"], 0)

    def test_span_record_limit_is_bounded_and_dropped_spans_still_run(self):
        clock = FakeClock()
        profiler = make_profiler(clock, max_steps=1, max_spans=2)
        profiler.begin_step()
        executed = []
        for index in range(5):
            with profiler.span("limited"):
                executed.append(index)
                clock.advance_ms(1)
        with self.assertRaises(RuntimeError):
            with profiler.span("dropped_failure"):
                raise RuntimeError("still propagated")
        profiler.end_step(tokens=TokenCounts(2, 2, 2))
        summary = profiler.summary()
        self.assertEqual(executed, list(range(5)))
        self.assertEqual(summary["counts"]["span_records"], 2)
        self.assertEqual(summary["counts"]["span_records_dropped"], 4)
        self.assertEqual(summary["counts"]["failed"], 1)
        self.assertIn("span records dropped at limit: 4", format_terminal(summary))

    def test_many_sequential_spans_have_no_quadratic_overlap_work(self):
        clock = FakeClock()
        profiler = make_profiler(clock, max_steps=1, max_spans=3000)
        profiler.begin_step()
        for _ in range(3000):
            with profiler.span("sequential"):
                clock.advance_ms(1)
        profiler.end_step(tokens=TokenCounts(2, 2, 2))
        summary = profiler.summary()
        self.assertEqual(summary["counts"]["span_records"], 3000)
        self.assertEqual(summary["spans"]["sequential"]["wall_overlap_count"], 0)

    def test_gpu_events_use_device_and_stream_without_sync(self):
        clock = FakeClock()
        cuda = FakeCUDA(clock)
        profiler = make_profiler(clock, cuda, max_steps=1, max_events=4)
        profiler.begin_step()
        with profiler.span("h2d", device=1, stream="explicit-stream"):
            clock.advance_ms(3)
        with profiler.span(MODEL_FORWARD, device="cuda"):
            clock.advance_ms(7)
        profiler.end_step(tokens=TokenCounts(8, 8, 8))

        summary = profiler.summary()
        self.assertEqual(summary["spans"]["h2d"]["gpu"]["p50_ms"], 3.0)
        self.assertEqual(summary["spans"][MODEL_FORWARD]["gpu"]["p50_ms"], 7.0)
        self.assertIn((1, "explicit-stream"), cuda.record_calls)
        self.assertIn((1, ("stream", 1)), cuda.record_calls)
        self.assertEqual(cuda.current_device_calls >= 1, True)
        self.assertEqual(cuda.synchronize_calls, 0)
        self.assertEqual(cuda.reset_calls, 0)
        self.assertEqual(summary["peak_memory"]["cuda:0"]["allocated_bytes"], 1024**2)
        self.assertEqual(summary["peak_memory"]["cuda:1"]["reserved_bytes"], 3 * 1024**2)

    def test_gpu_reads_are_deferred_until_events_are_ready(self):
        clock = FakeClock()
        cuda = FakeCUDA(clock, events_ready=False)
        profiler = make_profiler(clock, cuda, max_steps=1)
        profiler.begin_step()
        with profiler.span(MODEL_FORWARD, device=0):
            clock.advance_ms(4)
        profiler.end_step(tokens=TokenCounts(4, 4, 4))

        pending = profiler.summary()
        self.assertEqual(pending["spans"][MODEL_FORWARD]["gpu"]["samples"], 0)
        self.assertEqual(pending["counts"]["pending_gpu_events"], 1)
        self.assertIn("pending/unmeasured=1", format_terminal(pending))
        for event in cuda.events:
            event.ready = True
        measured = profiler.summary()
        self.assertEqual(measured["spans"][MODEL_FORWARD]["gpu"]["p50_ms"], 4.0)
        self.assertEqual(measured["counts"]["pending_gpu_events"], 0)
        self.assertEqual(cuda.synchronize_calls, 0)

    def test_cross_device_spans_never_subtract_foreign_events(self):
        clock = FakeClock()
        cuda = FakeCUDA(clock)
        profiler = make_profiler(clock, cuda, max_steps=1, max_events=4)
        profiler.begin_step()
        with profiler.span("h2d", device=0):
            clock.advance_ms(2)
        with profiler.span(MODEL_FORWARD, device=1):
            clock.advance_ms(3)
        profiler.end_step(tokens=TokenCounts(4, 4, 4))
        summary = profiler.summary()
        self.assertEqual(summary["spans"]["h2d"]["gpu"]["p50_ms"], 2.0)
        self.assertEqual(summary["spans"][MODEL_FORWARD]["gpu"]["p50_ms"], 3.0)
        self.assertEqual({event.device for event in cuda.events}, {0, 1})
        self.assertEqual(cuda.synchronize_calls, 0)

    def test_cpu_only_cuda_device_keeps_body_runnable_and_unmeasured(self):
        clock = FakeClock()

        class CPUOnlyCUDA(FakeCUDA):
            def is_available(self):
                return False

            def current_device(self):
                raise AssertionError("CPU-only runtime must not resolve current CUDA device")

        cuda = CPUOnlyCUDA(clock)
        profiler = make_profiler(clock, cuda, max_steps=1)
        profiler.begin_step()
        executed = []
        with profiler.span("cuda_string", device="cuda"):
            executed.append("string")
            clock.advance_ms(2)
        device_object = type("CudaDevice", (), {"type": "cuda", "index": None})()
        with profiler.span("cuda_object", device=device_object):
            executed.append("object")
            clock.advance_ms(3)
        profiler.end_step(tokens=TokenCounts(4, 4, 4))
        summary = profiler.summary()
        self.assertEqual(executed, ["string", "object"])
        self.assertEqual(cuda.events, [])
        self.assertEqual(cuda.current_device_calls, 0)
        self.assertEqual(summary["spans"]["cuda_string"]["wall"]["p50_ms"], 2.0)
        self.assertEqual(summary["spans"]["cuda_object"]["wall"]["p50_ms"], 3.0)
        self.assertEqual(
            summary["spans"]["cuda_string"]["gpu_unmeasured_reasons"], {"cuda_unavailable": 1}
        )

    def test_cuda_device_probe_failure_keeps_body_runnable_and_unmeasured(self):
        for error_type in (RuntimeError, ValueError):
            with self.subTest(error_type=error_type):
                clock = FakeClock()

                class BrokenDeviceCUDA(FakeCUDA):
                    def current_device(self):
                        raise error_type("device probe failed")

                cuda = BrokenDeviceCUDA(clock)
                profiler = make_profiler(clock, cuda, max_steps=1)
                profiler.begin_step()
                executed = []
                with profiler.span("cuda_string", device="cuda"):
                    executed.append("string")
                    clock.advance_ms(2)
                device_object = type("CudaDevice", (), {"type": "cuda", "index": None})()
                with profiler.span("cuda_object", device=device_object):
                    executed.append("object")
                    clock.advance_ms(3)
                profiler.end_step(tokens=TokenCounts(4, 4, 4))
                summary = profiler.summary()
                self.assertEqual(executed, ["string", "object"])
                self.assertEqual(cuda.events, [])
                self.assertEqual(summary["spans"]["cuda_string"]["wall"]["p50_ms"], 2.0)
                self.assertEqual(summary["spans"]["cuda_object"]["wall"]["p50_ms"], 3.0)
                self.assertEqual(
                    summary["spans"]["cuda_string"]["gpu_unmeasured_reasons"],
                    {f"device_error:{error_type.__name__}": 1},
                )
                self.assertIn("GPU device probe failed", summary["warnings"][0])

    def test_event_queue_limit_marks_later_gpu_spans_unmeasured(self):
        clock = FakeClock()
        cuda = FakeCUDA(clock)
        profiler = make_profiler(clock, cuda, max_steps=1, max_events=2)
        profiler.begin_step()
        with profiler.span("h2d", device=0):
            clock.advance_ms(1)
        with profiler.span(MODEL_FORWARD, device=0):
            clock.advance_ms(2)
        profiler.end_step(tokens=TokenCounts(4, 4, 4))

        summary = profiler.summary()
        self.assertEqual(summary["counts"]["gpu_event_objects"], 2)
        self.assertEqual(summary["spans"]["h2d"]["gpu"]["samples"], 1)
        self.assertEqual(summary["spans"][MODEL_FORWARD]["gpu"]["samples"], 0)
        self.assertEqual(
            summary["spans"][MODEL_FORWARD]["gpu_unmeasured_reasons"]["event_queue_limit"], 1
        )

    def test_warmup_does_not_allocate_gpu_events(self):
        clock = FakeClock()
        cuda = FakeCUDA(clock)
        profiler = StepProfiler(
            StepProfilerConfig(mode="summary", warmup_steps=2, sample_interval=1, max_steps=1),
            clock=clock,
            cuda=cuda,
        )
        profiler.begin_step(0)
        with profiler.span(MODEL_FORWARD, device=0):
            clock.advance_ms(1)
        profiler.end_step(tokens=TokenCounts(2, 2, 2))
        self.assertEqual(cuda.events, [])
        self.assertEqual(profiler.summary()["counts"]["sampled_steps"], 0)

    def test_exception_marks_failed_step_and_span(self):
        clock = FakeClock()
        profiler = make_profiler(clock, FakeCUDA(clock), max_steps=1)
        profiler.begin_step()
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with profiler.span(MODEL_FORWARD):
                clock.advance_ms(2)
                raise RuntimeError("boom")
        profiler.end_step(tokens=TokenCounts(4, 4, 4))

        summary = profiler.summary()
        self.assertEqual(summary["counts"]["failed"], 1)
        self.assertEqual(summary["counts"]["ok"], 0)
        self.assertEqual(summary["spans"][MODEL_FORWARD]["errors"], 1)
        self.assertEqual(summary["throughput"]["valid_steps"], 0)
        self.assertIsNone(summary["throughput"]["effective_tokens_per_s"])

    def test_exception_in_unsampled_step_still_marks_failure(self):
        clock = FakeClock()
        profiler = StepProfiler(
            StepProfilerConfig(mode="summary", warmup_steps=1, sample_interval=1, max_steps=1),
            clock=clock,
            cuda=FakeCUDA(clock),
        )
        profiler.begin_step(0)
        with self.assertRaises(RuntimeError):
            with profiler.span(MODEL_FORWARD, device=0):
                raise RuntimeError("unsampled failure")
        profiler.end_step(tokens=TokenCounts(2, 2, 2))
        summary = profiler.summary()
        self.assertEqual(summary["counts"]["failed"], 1)
        self.assertEqual(summary["counts"]["sampled_steps"], 0)

    def test_end_step_finalizes_unclosed_span_once(self):
        clock = FakeClock()
        profiler = make_profiler(clock, FakeCUDA(clock), max_steps=1)
        profiler.begin_step()
        context = profiler.span(MODEL_FORWARD)
        context.__enter__()
        clock.advance_ms(3)
        profiler.end_step(status="failed", error="training_error")
        context.__exit__(None, None, None)

        summary = profiler.summary()
        self.assertEqual(summary["counts"]["sampled_steps"], 1)
        self.assertEqual(summary["spans"][MODEL_FORWARD]["unclosed"], 1)
        self.assertEqual(summary["spans"][MODEL_FORWARD]["wall"]["samples"], 1)
        self.assertEqual(summary["steps"][0]["error"], "training_error")

    def test_close_active_step_is_idempotent_and_rejects_new_steps(self):
        clock = FakeClock()
        profiler = make_profiler(clock, FakeCUDA(clock), max_steps=1)
        profiler.begin_step()
        with profiler.span(MODEL_FORWARD):
            clock.advance_ms(1)
            profiler.close()
        profiler.close()
        summary = profiler.summary()
        self.assertTrue(summary["closed"])
        self.assertEqual(summary["counts"]["failed"], 1)
        self.assertEqual(summary["spans"][MODEL_FORWARD]["wall"]["samples"], 1)
        with self.assertRaises(RuntimeError):
            profiler.begin_step()

    def test_zero_denominator_and_zero_tokens_are_readable(self):
        clock = FakeClock()
        profiler = make_profiler(clock, FakeCUDA(clock), max_steps=1)
        profiler.begin_step()
        profiler.end_step(tokens=TokenCounts())
        summary = profiler.summary()
        self.assertEqual(summary["throughput"]["wall_seconds"], 0.0)
        self.assertIsNone(summary["throughput"]["effective_tokens_per_s"])
        self.assertIsNone(summary["throughput"]["supervised_tokens_per_s"])
        self.assertIn("n/a", format_terminal(summary))

    def test_skipped_and_failed_updates_are_separate_and_not_throughput(self):
        clock = FakeClock()
        profiler = make_profiler(clock, FakeCUDA(clock), max_steps=3)
        for status in ("skipped", "failed", "ok"):
            profiler.begin_step()
            clock.advance_ms(1)
            profiler.end_step(
                status=status,
                tokens=TokenCounts(8, 6, 4),
                skip_reason="oom" if status == "skipped" else None,
                error="nan" if status == "failed" else None,
            )
        summary = profiler.summary()
        self.assertEqual(summary["counts"]["skipped"], 1)
        self.assertEqual(summary["counts"]["failed"], 1)
        self.assertEqual(summary["counts"]["ok"], 1)
        self.assertEqual(summary["throughput"]["valid_steps"], 1)
        self.assertEqual(summary["throughput"]["effective_tokens"], 6)
        self.assertEqual(summary["throughput"]["supervised_tokens"], 4)
        self.assertEqual(summary["steps"][0]["skip_reason"], "oom")

    def test_unknown_padded_and_effective_counts_stay_unmeasured(self):
        clock = FakeClock()
        profiler = make_profiler(clock, FakeCUDA(clock), max_steps=1)
        profiler.begin_step()
        clock.advance_ms(2)
        profiler.end_step(tokens=TokenCounts(supervised=3))
        summary = profiler.summary()
        self.assertIsNone(summary["throughput"]["padded_tokens"])
        self.assertIsNone(summary["throughput"]["effective_tokens"])
        self.assertIsNone(summary["throughput"]["effective_tokens_per_s"])
        self.assertEqual(summary["throughput"]["supervised_tokens_per_s"], 1500.0)
        self.assertIn("padded=n/a", format_terminal(summary))

    def test_last_partial_batch_uses_actual_counts(self):
        clock = FakeClock()
        profiler = make_profiler(clock, FakeCUDA(clock), max_steps=1)
        profiler.begin_step()
        clock.advance_ms(2)
        profiler.end_step(tokens=TokenCounts(padded=3, effective=2, supervised=1))
        summary = profiler.summary()
        self.assertEqual(summary["throughput"]["padded_tokens"], 3)
        self.assertEqual(summary["throughput"]["effective_tokens"], 2)
        self.assertEqual(summary["throughput"]["supervised_tokens"], 1)
        self.assertEqual(summary["throughput"]["supervised_tokens_per_s"], 500.0)

    def test_distributed_uses_max_wall_deduplicated_tokens_and_slow_rank(self):
        clock0 = FakeClock()
        clock1 = FakeClock()
        rank0 = StepProfiler(
            StepProfilerConfig(mode="summary", warmup_steps=0, sample_interval=1, max_steps=1),
            rank=0,
            world_size=2,
            clock=clock0,
            cuda=FakeCUDA(clock0),
        )
        rank1 = StepProfiler(
            StepProfilerConfig(mode="summary", warmup_steps=0, sample_interval=1, max_steps=1),
            rank=1,
            world_size=2,
            clock=clock1,
            cuda=FakeCUDA(clock1),
        )
        for profiler, clock, wall in ((rank0, clock0, 2.0), (rank1, clock1, 5.0)):
            profiler.begin_step(0)
            clock.advance_ms(wall)
            profiler.end_step(tokens=TokenCounts(10, 8, 6), global_tokens=TokenCounts(10, 8, 6))

        combined = aggregate_summaries([rank0.summary(), rank1.summary()])
        self.assertTrue(combined["distributed"]["window_consistent"])
        self.assertEqual(combined["step_ms"]["p50_ms"], 5.0)
        self.assertEqual(combined["throughput"]["effective_tokens"], 8)
        self.assertEqual(combined["throughput"]["supervised_tokens"], 6)
        self.assertEqual(combined["throughput"]["effective_tokens_per_s"], 1600.0)
        self.assertEqual(combined["distributed"]["slow_ranks"][0], 1)
        self.assertEqual(combined["distributed"]["slow_ranks"], [1])
        self.assertIn("slow ranks: r1", format_terminal(combined))
        self.assertNotIn("slow ranks: r1, r0", format_terminal(combined))

    def test_distributed_mismatched_windows_do_not_report_throughput(self):
        clock = FakeClock()
        rank0 = make_profiler(clock, FakeCUDA(clock), rank=0, world_size=2, max_steps=2)
        rank1 = make_profiler(clock, FakeCUDA(clock), rank=1, world_size=2, max_steps=2)
        rank0.begin_step(0)
        clock.advance_ms(1)
        rank0.end_step(tokens=TokenCounts(2, 2, 2))
        rank0.begin_step(1)
        clock.advance_ms(1)
        rank0.end_step(tokens=TokenCounts(2, 2, 2))
        rank1.begin_step(0)
        clock.advance_ms(1)
        rank1.end_step(tokens=TokenCounts(2, 2, 2))

        combined = aggregate_summaries([rank0.summary(), rank1.summary()])
        self.assertFalse(combined["distributed"]["window_consistent"])
        self.assertIsNone(combined["step_ms"])
        self.assertIsNone(combined["throughput"]["wall_seconds"])
        self.assertIsNone(combined["throughput"]["effective_tokens"])
        self.assertIsNone(combined["throughput"]["effective_tokens_per_s"])
        self.assertIn("window inconsistent", format_terminal(combined))

    def test_distributed_mismatched_sampling_config_is_inconsistent(self):
        clock = FakeClock()
        rank0 = make_profiler(clock, FakeCUDA(clock), rank=0, world_size=2, max_steps=1, sample_interval=1)
        rank1 = make_profiler(clock, FakeCUDA(clock), rank=1, world_size=2, max_steps=1, sample_interval=2)
        for profiler in (rank0, rank1):
            profiler.begin_step(0)
            profiler.end_step(tokens=TokenCounts(2, 2, 2))
        combined = aggregate_summaries([rank0.summary(), rank1.summary()])
        self.assertFalse(combined["distributed"]["config_consistent"])
        self.assertFalse(combined["distributed"]["window_consistent"])
        self.assertIsNone(combined["throughput"]["effective_tokens_per_s"])

    def test_distributed_mixed_global_token_reporting_is_unmeasured(self):
        clock = FakeClock()
        rank0 = make_profiler(clock, FakeCUDA(clock), rank=0, world_size=2, max_steps=1)
        rank1 = make_profiler(clock, FakeCUDA(clock), rank=1, world_size=2, max_steps=1)
        rank0.begin_step(0)
        rank0.end_step(tokens=TokenCounts(4, 4, 4), global_tokens=TokenCounts(4, 4, 4))
        rank1.begin_step(0)
        rank1.end_step(tokens=TokenCounts(4, 4, 4))
        combined = aggregate_summaries([rank0.summary(), rank1.summary()])
        self.assertEqual(combined["distributed"]["token_window_errors"], 1)
        self.assertFalse(combined["distributed"]["throughput_reliable"])
        self.assertIsNone(combined["throughput"]["wall_seconds"])
        self.assertIsNone(combined["throughput"]["effective_tokens"])
        self.assertIsNone(combined["throughput"]["effective_tokens_per_s"])

    def test_distributed_one_token_error_suppresses_all_global_throughput(self):
        clock = FakeClock()
        rank0 = make_profiler(clock, FakeCUDA(clock), rank=0, world_size=2, max_steps=2)
        rank1 = make_profiler(clock, FakeCUDA(clock), rank=1, world_size=2, max_steps=2)
        for step in range(2):
            for index, profiler in enumerate((rank0, rank1)):
                profiler.begin_step(step)
                clock.advance_ms(1)
                reported_tokens = 4 + index if step else 4
                profiler.end_step(
                    tokens=TokenCounts(4, 4, 4),
                    global_tokens=TokenCounts(reported_tokens, reported_tokens, reported_tokens),
                )
        combined = aggregate_summaries([rank0.summary(), rank1.summary()])
        self.assertEqual(combined["distributed"]["token_window_errors"], 1)
        self.assertEqual(combined["throughput"]["valid_steps"], 1)
        self.assertIsNone(combined["throughput"]["wall_seconds"])
        self.assertIsNone(combined["throughput"]["effective_tokens"])
        self.assertIsNone(combined["throughput"]["supervised_tokens_per_s"])
        self.assertIn("token windows inconsistent", format_terminal(combined))

    def test_distributed_mixed_token_methods_suppress_global_throughput(self):
        clock = FakeClock()
        rank0 = make_profiler(clock, FakeCUDA(clock), rank=0, world_size=2, max_steps=2)
        rank1 = make_profiler(clock, FakeCUDA(clock), rank=1, world_size=2, max_steps=2)
        for step in range(2):
            for profiler in (rank0, rank1):
                profiler.begin_step(step)
                clock.advance_ms(1)
                profiler.end_step(
                    tokens=TokenCounts(4, 4, 4),
                    global_tokens=TokenCounts(4, 4, 4) if step == 0 else None,
                )
        combined = aggregate_summaries([rank0.summary(), rank1.summary()])
        self.assertEqual(combined["distributed"]["token_window_errors"], 0)
        self.assertFalse(combined["distributed"]["token_method_consistent"])
        self.assertFalse(combined["distributed"]["throughput_reliable"])
        self.assertIsNone(combined["throughput"]["wall_seconds"])
        self.assertIsNone(combined["throughput"]["effective_tokens"])
        self.assertIsNone(combined["throughput"]["effective_tokens_per_s"])
        self.assertIn("token count methods mixed", format_terminal(combined))

    def test_local_mixed_token_methods_suppress_throughput(self):
        clock = FakeClock()
        profiler = make_profiler(clock, FakeCUDA(clock), max_steps=2)
        for step in range(2):
            profiler.begin_step(step)
            clock.advance_ms(1)
            profiler.end_step(
                tokens=TokenCounts(2, 2, 2),
                global_tokens=TokenCounts(10, 10, 10) if step == 0 else None,
            )
        summary = profiler.summary()
        self.assertEqual(summary["throughput"]["valid_steps"], 2)
        self.assertEqual(summary["throughput"]["token_count_method"], "unmeasured")
        self.assertIsNone(summary["throughput"]["wall_seconds"])
        self.assertIsNone(summary["throughput"]["effective_tokens"])
        self.assertIsNone(summary["throughput"]["supervised_tokens_per_s"])
        self.assertIn("token count methods mixed", format_terminal(summary))

    def test_distributed_incomplete_rank_set_is_rejected(self):
        clock = FakeClock()
        rank0 = make_profiler(clock, FakeCUDA(clock), rank=0, world_size=3, max_steps=1)
        rank0.begin_step(0)
        rank0.end_step(tokens=TokenCounts(2, 2, 2))
        rank1 = make_profiler(clock, FakeCUDA(clock), rank=1, world_size=3, max_steps=1)
        rank1.begin_step(0)
        rank1.end_step(tokens=TokenCounts(2, 2, 2))
        with self.assertRaisesRegex(ValueError, "complete contiguous rank set"):
            aggregate_summaries([rank0.summary(), rank1.summary()])

    def test_distributed_local_tokens_are_summed_once_per_rank(self):
        clock = FakeClock()
        rank0 = make_profiler(clock, FakeCUDA(clock), rank=0, world_size=2, max_steps=1)
        rank1 = make_profiler(clock, FakeCUDA(clock), rank=1, world_size=2, max_steps=1)
        for profiler in (rank0, rank1):
            profiler.begin_step(0)
            profiler.end_step(tokens=TokenCounts(4, 3, 2))
        combined = aggregate_summaries([rank0.summary(), rank1.summary()])
        self.assertEqual(combined["throughput"]["token_count_method"], "sum_local")
        self.assertEqual(combined["throughput"]["effective_tokens"], 6)

    def test_explicit_distributed_summary_uses_injected_gather_once(self):
        clock = FakeClock()
        calls = []

        def gather(local, process_group):
            calls.append((local["rank"], process_group))
            return [local]

        profiler = StepProfiler(
            StepProfilerConfig(mode="summary", warmup_steps=0, sample_interval=1, max_steps=1),
            clock=clock,
            cuda=FakeCUDA(clock),
            gather=gather,
        )
        profiler.begin_step(0)
        profiler.end_step(tokens=TokenCounts(2, 2, 2))
        summary = profiler.summary(distributed=True, process_group="group")
        self.assertEqual(calls, [(0, "group")])
        self.assertTrue(summary["distributed"]["aggregated"])

    def test_distributed_subgroup_uses_group_local_rank_and_world_size(self):
        clock = FakeClock()
        other = make_profiler(clock, FakeCUDA(clock), rank=0, world_size=2, max_steps=1)
        other.begin_step(0)
        other.end_step(tokens=TokenCounts(2, 2, 2))
        other_summary = other.summary()
        other_summary["global_rank"] = 0
        profiler = StepProfiler(
            StepProfilerConfig(mode="summary", warmup_steps=0, sample_interval=1, max_steps=1),
            rank=3,
            world_size=4,
            clock=clock,
            cuda=FakeCUDA(clock),
        )
        profiler.begin_step(0)
        profiler.end_step(tokens=TokenCounts(2, 2, 2))
        gathered_payloads = []

        class FakeDist:
            def is_available(self):
                return True

            def is_initialized(self):
                return True

            def get_rank(self, group):
                return 1

            def get_world_size(self, group):
                return 2

            def all_gather_object(self, output, local, group):
                gathered_payloads.append(local)
                output[0] = other_summary
                output[1] = local

        torch_module = ModuleType("torch")
        torch_module.__path__ = []
        torch_module.distributed = FakeDist()
        dist_module = ModuleType("torch.distributed")
        with patch.dict(sys.modules, {"torch": torch_module, "torch.distributed": dist_module}):
            summary = profiler.summary(distributed=True, process_group="subgroup")
        self.assertEqual(gathered_payloads[0]["rank"], 1)
        self.assertEqual(gathered_payloads[0]["world_size"], 2)
        self.assertEqual(gathered_payloads[0]["global_rank"], 3)
        self.assertEqual(summary["world_size"], 2)
        self.assertEqual([rank["global_rank"] for rank in summary["ranks"]], [0, 3])
        self.assertTrue(summary["distributed"]["window_consistent"])

    def test_trace_is_short_bounded_and_aggregated_only(self):
        clock = FakeClock()
        created = []

        def factory(**kwargs):
            profiler = FakeTorchProfiler()
            created.append((profiler, kwargs))
            return profiler

        profiler = StepProfiler(
            StepProfilerConfig(
                mode="trace",
                warmup_steps=0,
                sample_interval=1,
                max_steps=2,
                trace_steps=3,
                trace_topk=1,
            ),
            clock=clock,
            cuda=FakeCUDA(clock),
            profiler_factory=factory,
            record_function_factory=lambda name: nullcontext(),
        )
        for _ in range(2):
            profiler.begin_step()
            with profiler.span(MODEL_FORWARD):
                clock.advance_ms(1)
            profiler.end_step(tokens=TokenCounts(2, 2, 2))

        summary = profiler.summary()
        self.assertEqual(len(created), 2)
        self.assertTrue(all(item[0].entered and item[0].exited for item in created))
        self.assertFalse(created[0][1]["record_shapes"])
        self.assertFalse(created[0][1]["profile_memory"])
        self.assertFalse(created[0][1]["with_stack"])
        self.assertEqual(summary["trace"]["steps_completed"], 2)
        self.assertEqual(summary["trace"]["steps_remaining"], 1)
        self.assertEqual(len(summary["trace"]["top_operators"]), 1)
        self.assertEqual(summary["trace"]["top_operators"][0]["operator"], "aten::mm")
        self.assertEqual(summary["trace"]["top_operators"][0]["count"], 4)
        json.dumps(summary)

    def test_trace_topk_is_applied_only_after_all_windows_are_aggregated(self):
        clock = FakeClock()
        windows = [
            [FakeRow("aten::mm", 1, 1.0, 100.0), FakeRow("aten::add", 1, 1.0, 90.0)],
            [FakeRow("aten::mm", 1, 1.0, 0.0), FakeRow("aten::add", 1, 1.0, 200.0)],
        ]
        created = []

        def factory(**kwargs):
            profiler = FakeTorchProfiler(windows[len(created)])
            created.append(profiler)
            return profiler

        profiler = StepProfiler(
            StepProfilerConfig(
                mode="trace", warmup_steps=0, sample_interval=1, max_steps=2, trace_steps=2, trace_topk=1
            ),
            clock=clock,
            cuda=FakeCUDA(clock),
            profiler_factory=factory,
            record_function_factory=lambda name: nullcontext(),
        )
        for index in range(2):
            profiler.begin_step()
            profiler.end_step(tokens=TokenCounts(2, 2, 2))
            if index == 0:
                first_summary = profiler.summary()
        top = profiler.summary()["trace"]["top_operators"]
        self.assertEqual(len(created), 2)
        self.assertEqual(first_summary["trace"]["top_operators"][0]["count"], 1)
        self.assertEqual(len(top), 1)
        self.assertEqual(top[0]["operator"], "aten::add")
        self.assertEqual(top[0]["count"], 2)
        self.assertEqual(top[0]["self_device_ms"], 290.0)

    def test_trace_record_function_enter_and_exit_fail_open(self):
        class BrokenTraceContext:
            def __init__(self, *, fail_enter=False, fail_exit=False):
                self.fail_enter = fail_enter
                self.fail_exit = fail_exit

            def __enter__(self):
                if self.fail_enter:
                    raise RuntimeError("enter failed")
                return None

            def __exit__(self, exc_type, exc, traceback):
                if self.fail_exit:
                    raise RuntimeError("exit failed")
                return False

        for failure_phase in ("enter", "exit"):
            with self.subTest(failure_phase=failure_phase):
                clock = FakeClock()
                profiler = StepProfiler(
                    StepProfilerConfig(
                        mode="trace", warmup_steps=0, sample_interval=1, max_steps=1, trace_steps=1
                    ),
                    clock=clock,
                    cuda=FakeCUDA(clock),
                    profiler_factory=lambda **kwargs: FakeTorchProfiler(),
                    record_function_factory=lambda name: BrokenTraceContext(
                        fail_enter=failure_phase == "enter",
                        fail_exit=failure_phase == "exit",
                    ),
                )
                executed = []
                profiler.begin_step()
                with profiler.span(MODEL_FORWARD):
                    executed.append(True)
                profiler.end_step(tokens=TokenCounts(2, 2, 2))
                summary = profiler.summary()
                self.assertEqual(executed, [True])
                self.assertEqual(summary["counts"]["ok"], 1)
                self.assertIn(f"record_function {failure_phase} failed", summary["warnings"][0])

    def test_trace_record_function_cannot_suppress_body_exception(self):
        class SuppressingTraceContext:
            def __enter__(self):
                return None

            def __exit__(self, exc_type, exc, traceback):
                return True

        clock = FakeClock()
        profiler = StepProfiler(
            StepProfilerConfig(mode="trace", warmup_steps=0, sample_interval=1, max_steps=1, trace_steps=1),
            clock=clock,
            cuda=FakeCUDA(clock),
            profiler_factory=lambda **kwargs: FakeTorchProfiler(),
            record_function_factory=lambda name: SuppressingTraceContext(),
        )
        profiler.begin_step()
        with self.assertRaisesRegex(RuntimeError, "training body failed"):
            with profiler.span(MODEL_FORWARD):
                raise RuntimeError("training body failed")
        profiler.end_step(tokens=TokenCounts(2, 2, 2))
        summary = profiler.summary()
        self.assertEqual(summary["counts"]["failed"], 1)
        self.assertEqual(summary["spans"][MODEL_FORWARD]["errors"], 1)

    def test_trace_step_wall_includes_start_and_stop(self):
        class TimedTraceProfiler(FakeTorchProfiler):
            def __init__(self, clock):
                super().__init__()
                self.clock = clock

            def __enter__(self):
                super().__enter__()
                self.clock.advance_ms(100)
                return self

            def __exit__(self, exc_type, exc, traceback):
                result = super().__exit__(exc_type, exc, traceback)
                self.clock.advance_ms(200)
                return result

        for close_active in (False, True):
            with self.subTest(close_active=close_active):
                clock = FakeClock()
                profiler = StepProfiler(
                    StepProfilerConfig(
                        mode="trace", warmup_steps=0, sample_interval=1, max_steps=1, trace_steps=1
                    ),
                    clock=clock,
                    cuda=FakeCUDA(clock),
                    profiler_factory=lambda **kwargs: TimedTraceProfiler(clock),
                    record_function_factory=lambda name: nullcontext(),
                )
                profiler.begin_step()
                clock.advance_ms(10)
                if close_active:
                    profiler.close()
                else:
                    profiler.end_step(tokens=TokenCounts(2, 2, 2))
                self.assertAlmostEqual(profiler.summary()["steps"][0]["wall_ms"], 310.0)

    def test_distributed_trace_terminal_reports_per_rank_completion(self):
        clock = FakeClock()
        summaries = []
        for rank in range(2):
            profiler = StepProfiler(
                StepProfilerConfig(
                    mode="trace", warmup_steps=0, sample_interval=1, max_steps=1, trace_steps=1, trace_topk=2
                ),
                rank=rank,
                world_size=2,
                clock=clock,
                cuda=FakeCUDA(clock),
                profiler_factory=lambda **kwargs: FakeTorchProfiler(),
                record_function_factory=lambda name: nullcontext(),
            )
            profiler.begin_step(0)
            profiler.end_step(tokens=TokenCounts(2, 2, 2))
            summaries.append(profiler.summary())
        combined = aggregate_summaries(summaries)
        self.assertEqual(combined["trace"]["steps_completed"], 1)
        self.assertEqual(combined["trace"]["rank_steps_completed"], {"0": 1, "1": 1})
        terminal = format_terminal(combined)
        self.assertIn("trace: steps=1", terminal)
        self.assertIn("r0:1", terminal)
        self.assertIn("r1:1", terminal)
        self.assertNotIn("trace: steps=0", terminal)

    def test_missing_communication_is_explicitly_unmeasured(self):
        clock = FakeClock()
        profiler = make_profiler(clock, FakeCUDA(clock), rank=0, world_size=2, max_steps=1)
        profiler.begin_step()
        profiler.end_step(tokens=TokenCounts(2, 2, 2))
        summary = profiler.summary()
        self.assertFalse(summary["coverage"]["communication_measured"])
        self.assertIn("communication: not measured", format_terminal(summary))

    def test_percentiles_and_config_validation(self):
        clock = FakeClock()
        profiler = make_profiler(clock, FakeCUDA(clock), max_steps=5)
        for value in range(1, 6):
            profiler.begin_step()
            clock.advance_ms(value)
            profiler.end_step(tokens=TokenCounts(1, 1, 1))
        summary = profiler.summary()
        self.assertEqual(summary["step_ms"]["p50_ms"], 3.0)
        self.assertAlmostEqual(summary["step_ms"]["p95_ms"], 4.8)
        with self.assertRaises(ValueError):
            StepProfilerConfig(mode="bad")
        with self.assertRaises(ValueError):
            StepProfilerConfig(sample_interval=0)
        with self.assertRaises(ValueError):
            TokenCounts(padded=2, effective=3, supervised=1)


if __name__ == "__main__":
    unittest.main()
