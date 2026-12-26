"""Focused tests for benchmark commands, contamination checks, and reconciliation."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from training.validation.benchmark import (CapabilityBenchmark, contamination_check,
                                           load_benchmark_status, reconcile_final_benchmark)
from training.validation.config import BenchmarkConfig


class BenchmarkCommandTests(unittest.TestCase):
    def test_command_placeholders_expand_inside_argv_items(self):
        checkpoint = Path("/models/checkpoint with spaces.pt")
        output = Path("/tmp/benchmark output")
        command = ('runner --checkpoint={checkpoint} --output={output} '
                   '"pair={checkpoint}|{output}|{checkpoint}"')
        config = BenchmarkConfig(backend="command", tasks=("task",))
        benchmark = CapabilityBenchmark(config, checkpoint, output)

        with patch.dict(os.environ, {"KAI_BENCHMARK_COMMAND": command}):
            argv = benchmark.command(checkpoint)

        self.assertEqual(argv, [
            "runner",
            f"--checkpoint={checkpoint}",
            f"--output={output}",
            f"pair={checkpoint}|{output}|{checkpoint}",
        ])

    def test_command_requires_both_placeholders(self):
        config = BenchmarkConfig(backend="command", tasks=("task",))
        benchmark = CapabilityBenchmark(config, Path("checkpoint.pt"), Path("output"))
        for command in ("runner {checkpoint}", "runner {output}"):
            with self.subTest(command=command), patch.dict(os.environ, {"KAI_BENCHMARK_COMMAND": command}):
                with self.assertRaisesRegex(ValueError, "placeholders"):
                    benchmark.command(Path("checkpoint.pt"))


class ContaminationCheckTests(unittest.TestCase):
    def setUp(self):
        self.temporary = self.enterContext(TemporaryDirectory())
        self.root = Path(self.temporary)
        self.benchmark = self.root / "benchmark.jsonl"
        self.training = self.root / "training.jsonl"
        self.benchmark.write_text(json.dumps({"text": "benchmark text"}) + "\n", encoding="utf-8")
        self.training.write_text(json.dumps({"text": "training text"}) + "\n", encoding="utf-8")
        self.empty = self.root / "empty"
        self.empty.mkdir()

    def test_missing_training_paths_are_rejected(self):
        with self.assertRaises(FileNotFoundError):
            contamination_check([self.benchmark], [self.root / "missing-training.jsonl"])

    def test_empty_inputs_are_unchecked_not_passed(self):
        cases = (
            ([], [self.training]),
            ([self.benchmark], []),
            ([], []),
            ([self.empty], [self.training]),
            ([self.benchmark], [self.empty]),
        )
        for benchmark_paths, training_paths in cases:
            with self.subTest(benchmark=benchmark_paths, training=training_paths):
                status = contamination_check(benchmark_paths, training_paths)
                self.assertEqual(status["status"], "unchecked")
                self.assertNotEqual(status["status"], "passed")

    def test_instruction_output_schema_matches_sft_messages(self):
        self.benchmark.write_text(json.dumps({"instruction": "hello", "input": "context",
                                              "output": "world"}) + "\n", encoding="utf-8")
        self.training.write_text(json.dumps({"messages": [
            {"role": "user", "content": "hello\ncontext"},
            {"role": "assistant", "content": "world"},
        ]}) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "overlaps"):
            contamination_check([self.benchmark], [self.training])

    def test_unextractable_benchmark_text_is_unchecked(self):
        self.benchmark.write_text(json.dumps({"messages": []}) + "\n", encoding="utf-8")
        status = contamination_check([self.benchmark], [self.training])
        self.assertEqual(status["status"], "unchecked")
        self.assertIn("benchmark text", status["reason"])

    def test_pretty_printed_json_duplicates_are_detected_in_both_directions(self):
        pretty = self.root / "pretty.json"
        jsonl = self.root / "records.jsonl"
        pretty.write_text(json.dumps([{"text": "  Alpha   beta gamma  "}], indent=2), encoding="utf-8")
        jsonl.write_text(json.dumps({"text": "Alpha beta gamma"}) + "\n", encoding="utf-8")

        for benchmark_path, training_path in ((pretty, jsonl), (jsonl, pretty)):
            with self.subTest(benchmark=benchmark_path.name, training=training_path.name):
                with self.assertRaisesRegex(ValueError, "duplicates|overlaps"):
                    contamination_check([benchmark_path], [training_path])


class BenchmarkPersistenceTests(unittest.TestCase):
    def write_metadata(self, output, metadata):
        output.mkdir(parents=True, exist_ok=True)
        (output / "benchmark.json").write_text(json.dumps(metadata), encoding="utf-8")

    def write_results(self, output, payload, *, mtime):
        output.mkdir(parents=True, exist_ok=True)
        path = output / "results.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        os.utime(path, (mtime, mtime))

    def assert_persisted(self, output, status):
        persisted = json.loads((output / "benchmark.json").read_text(encoding="utf-8"))
        self.assertEqual(persisted, status)

    def test_fresh_non_object_results_are_marked_failed_and_persisted(self):
        for payload in ([], 42, "not-an-object", None):
            with self.subTest(payload=payload), TemporaryDirectory() as temporary:
                output = Path(temporary)
                started = time.time() - 100
                self.write_metadata(output, {"status": "running", "pid": 99999999,
                                             "process_identity": None, "started_at": started})
                self.write_results(output, payload, mtime=time.time())

                with patch("training.validation.benchmark._process_alive", return_value=False):
                    status = load_benchmark_status(output)

                self.assertEqual(status["status"], "failed")
                self.assertIn("results.json", status["error"])
                self.assert_persisted(output, status)

    def test_running_worker_with_stale_results_is_marked_failed_and_persisted(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            started = time.time() - 100
            self.write_metadata(output, {"status": "running", "pid": 99999999,
                                         "process_identity": None, "started_at": started})
            self.write_results(output, {"results": {"score": 1.0}}, mtime=started - 10)

            with patch("training.validation.benchmark._process_alive", return_value=False):
                status = load_benchmark_status(output)

            self.assertEqual(status["status"], "failed")
            self.assertTrue(status["error"])
            self.assert_persisted(output, status)

    def test_completed_worker_with_stale_results_is_marked_failed_and_persisted(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            started = time.time() - 100
            self.write_metadata(output, {"status": "completed", "started_at": started})
            self.write_results(output, {"results": {"score": 1.0}}, mtime=started - 10)

            status = load_benchmark_status(output)

            self.assertEqual(status["status"], "failed")
            self.assertIn("stale", status["error"])
            self.assert_persisted(output, status)

    def test_finish_marks_non_object_results_failed_and_persisted(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            checkpoint = output / "checkpoint.pt"
            checkpoint.write_bytes(b"checkpoint")
            benchmark = CapabilityBenchmark(BenchmarkConfig(backend="command", tasks=("task",)),
                                            checkpoint, output / "benchmark")
            benchmark.metadata = {"status": "running", "started_at": time.time() - 10}
            self.write_results(benchmark.output, ["not", "an", "object"], mtime=time.time())

            benchmark._finish(0)

            status = json.loads((benchmark.output / "benchmark.json").read_text(encoding="utf-8"))
            self.assertEqual(status["status"], "failed")
            self.assertIn("results.json", status["error"])
            self.assertNotIn("results", status)


class FinalBenchmarkReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.root / "run" / "benchmark"
        self.checkpoint = self.root / "run" / "checkpoint.pt"
        self.config = BenchmarkConfig(backend="command", tasks=("task",), asynchronous=False)

    def test_malformed_metadata_becomes_failed_status(self):
        directory = self.output
        directory.mkdir(parents=True)
        (directory / "benchmark.json").write_text("{", encoding="utf-8")
        status = reconcile_final_benchmark(self.config, self.checkpoint, directory)
        self.assertEqual(status["status"], "failed")
        self.assertIn("Invalid benchmark metadata", status["error"])
        self.assertEqual(status["output"], str(directory))

    def test_invalid_stored_status_becomes_failed_status(self):
        status = reconcile_final_benchmark(self.config, self.checkpoint, self.output,
                                           stored_status=["not", "a", "mapping"])
        self.assertEqual(status["status"], "failed")
        self.assertIn("stored benchmark status", status["error"])

    def test_copy_failure_becomes_failed_status(self):
        resume = self.root / "resume" / "checkpoint.pt"
        source = resume.parent / self.config.output_name
        source.mkdir(parents=True)
        (source / "benchmark.json").write_text(json.dumps({
            "status": "completed", "results": {"score": 1.0}, "started_at": time.time() - 10,
        }), encoding="utf-8")
        with patch("shutil.copytree", side_effect=OSError("copy failed")):
            status = reconcile_final_benchmark(self.config, self.checkpoint, self.output, resume=resume)
        self.assertEqual(status["status"], "failed")
        self.assertIn("copy failed", status["error"])
        self.assertEqual(status["output"], str(self.output))


if __name__ == "__main__":
    unittest.main()
