"""Focused CPU/fake-object tests for validation execution and sharding."""
from dataclasses import dataclass
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training.validation.config import DatasetSpec, ValidationConfig
from training.validation.datasets import ValidationDataset
from training.validation.distributed import (ValidationDistribution, align_batches, chunk_rows,
                                             shard_indices)
from training.validation.engine import ValidationEngine
from training.validation.executor import ValidationExecutor, ValidationInterrupted
from training.validation.sampling import select_validation


HAS_TORCH = find_spec("torch") is not None


@dataclass
class Example:
    prompt: list
    target: list

    @property
    def length(self):
        return len(self.prompt) + len(self.target)


def example(target_length, *, marker=0, prompt_length=2):
    return Example(prompt=[marker + 10] * prompt_length,
                   target=[marker + 1 + index for index in range(target_length)])


def tiny_dataset(name="target", lengths=(1, 3), *, role="target"):
    rows = [example(length, marker=index) for index, length in enumerate(lengths)]
    return ValidationDataset(name, rows, kind="cpt", source_fingerprint=f"source-{name}", role=role)


def validation_config(**overrides):
    values = dict(
        datasets=(DatasetSpec("target", Path("unused.jsonl"), role="target"),),
        batch_size=2,
        token_budget=None,
        inference_mode=False,
        length_bucketing=False,
        padding_free=False,
        chunked_ce=False,
        selective_logits=False,
    )
    values.update(overrides)
    return ValidationConfig(**values)


class FakeModel:
    def __init__(self, training=True):
        self.training = training
        self.modes = []

    def eval(self):
        self.training = False
        self.modes.append("eval")
        return self

    def train(self, mode=True):
        self.training = mode
        self.modes.append(mode)
        return self


class FakeBudget:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.calls = 0

    def requested(self, group, device):
        self.calls += 1
        return next(self.answers)


@unittest.skipUnless(HAS_TORCH, "install PyTorch")
class ValidationExecutorTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.device = torch.device("cpu")
        self.model = FakeModel()
        self.loss_calls = []

    def loss_fn(self, model, rows, pad, device, **kwargs):
        self.assertFalse(model.training)
        self.assertFalse(self.torch.is_grad_enabled())
        self.loss_calls.append((list(rows), kwargs))
        return self.torch.tensor(sum(len(row.target) for row in rows), dtype=self.torch.float64)

    def executor(self, config, *, loss_fn=None, model=None):
        return ValidationExecutor(model or self.model, pad=0, device=self.device, config=config,
                                  loss_fn=loss_fn or self.loss_fn)

    def test_no_grad_and_inference_mode_contexts_restore_model_mode(self):
        for inference_mode in (False, True):
            with self.subTest(inference_mode=inference_mode):
                self.model = FakeModel()
                self.loss_calls = []
                observed = []

                def loss_fn(model, rows, pad, device, **kwargs):
                    self.assertFalse(model.training)
                    observed.append((self.torch.is_grad_enabled(),
                                     self.torch.is_inference_mode_enabled()))
                    self.loss_calls.append((list(rows), kwargs))
                    return self.torch.tensor(sum(len(row.target) for row in rows),
                                             dtype=self.torch.float64)

                dataset = tiny_dataset()
                selection = select_validation(dataset, cap=len(dataset), seed=1, kind="unit")
                result = self.executor(
                    validation_config(inference_mode=inference_mode), loss_fn=loss_fn).run(
                        dataset, selection, level="full", step=1, tokens_seen=10)

                self.assertEqual(observed, [(False, inference_mode)])
                self.assertEqual(result.metrics.valid_tokens, 4)
                self.assertTrue(self.model.training)
                self.assertEqual(self.model.modes, ["eval", True])

    def test_metrics_are_weighted_by_supervised_tokens_not_examples(self):
        dataset = tiny_dataset(lengths=(1, 3))
        selection = select_validation(dataset, cap=len(dataset), seed=2, kind="unit")

        def weighted_loss(model, rows, pad, device, **kwargs):
            return self.torch.tensor(sum(10 * len(row.target) + 1 for row in rows),
                                     dtype=self.torch.float64)

        result = self.executor(validation_config(batch_size=2), loss_fn=weighted_loss).run(
            dataset, selection, level="full", step=7, tokens_seen=70)

        self.assertEqual(result.metrics.examples, 2)
        self.assertEqual(result.metrics.valid_tokens, 4)
        self.assertEqual(result.metrics.loss_sum, 42)
        self.assertAlmostEqual(result.metrics.loss, 10.5)
        self.assertEqual((result.step, result.tokens_seen), (7, 70))

    def test_padding_free_packs_samples_and_disables_selective_logits(self):
        from training.variable import VariableLengthBatch

        dataset = tiny_dataset(lengths=(2, 3, 4))
        selection = select_validation(dataset, cap=len(dataset), seed=3, kind="unit")

        def packed_loss(model, batch, pad, device, **kwargs):
            self.assertFalse(model.training)
            self.assertFalse(self.torch.is_grad_enabled())
            self.loss_calls.append((batch, kwargs))
            return self.torch.tensor(batch.supervised_tokens, dtype=self.torch.float64)

        result = self.executor(
            validation_config(batch_size=3, padding_free=True, selective_logits=False),
            loss_fn=packed_loss).run(dataset, selection, level="quick", step=2, tokens_seen=20)

        self.assertEqual(len(self.loss_calls), 1)
        batch, kwargs = self.loss_calls[0]
        self.assertIsInstance(batch, VariableLengthBatch)
        self.assertEqual(batch.num_samples, 3)
        self.assertTrue(kwargs == {"selective_logits": False})
        self.assertEqual(result.metrics.examples, 3)
        self.assertEqual(result.metrics.valid_tokens, 9)
        self.assertEqual(result.metrics.loss_sum, 9)
        self.assertTrue(self.model.training)

    def test_chunked_ce_preserves_target_tokens_and_prefix_context(self):
        rows = [example(5, marker=0, prompt_length=2), example(2, marker=1, prompt_length=1)]
        dataset = ValidationDataset("target", rows, kind="cpt", source_fingerprint="chunk-source",
                                    role="target")
        selection = select_validation(dataset, cap=len(dataset), seed=4, kind="unit")
        result = self.executor(validation_config(
            batch_size=8, chunked_ce=True, chunked_ce_tokens=3)).run(
                dataset, selection, level="full", step=3, tokens_seen=30)

        executed = [row for rows, _ in self.loss_calls for row in rows]
        self.assertEqual([row.target for row in executed],
                         [[1, 2, 3], [4, 5], [2, 3]])
        self.assertEqual(executed[1].prompt, [10, 10, 1, 2, 3])
        self.assertEqual(result.metrics.examples, 2)
        self.assertEqual(result.metrics.valid_tokens, 7)
        self.assertEqual(result.metrics.loss_sum, 7)
        self.assertAlmostEqual(result.metrics.loss, 1.0)

    def test_auto_probe_uses_chunked_rows(self):
        dataset = tiny_dataset(lengths=(10, 10))
        selection = select_validation(dataset, cap=len(dataset), seed=5, kind="unit")

        def chunk_only_loss(model, rows, pad, device, **kwargs):
            if any(len(row.target) > 3 for row in rows):
                raise RuntimeError("CUDA out of memory in unc chunked probe")
            self.loss_calls.append((list(rows), kwargs))
            return self.torch.tensor(sum(len(row.target) for row in rows), dtype=self.torch.float64)

        result = self.executor(validation_config(
            batch_size="auto", chunked_ce=True, chunked_ce_tokens=3),
            loss_fn=chunk_only_loss).run(dataset, selection, level="full", step=4, tokens_seen=40)

        self.assertGreater(len(self.loss_calls), 1)
        self.assertTrue(any(len(rows) > 1 for rows, _ in self.loss_calls))
        self.assertTrue(all(len(row.target) <= 3 for rows, _ in self.loss_calls for row in rows))
        self.assertEqual(result.metrics.valid_tokens, 20)
        self.assertEqual(result.metrics.loss_sum, 20)

    def test_auto_probe_peak_accounting_starts_before_probe_and_is_not_reset(self):
        dataset = tiny_dataset(lengths=(1, 2))
        selection = select_validation(dataset, cap=len(dataset), seed=41, kind="unit")
        executor = self.executor(validation_config(batch_size="auto"))
        events = []
        reset = executor._reset_peak

        def record_reset():
            events.append("reset")
            return reset()

        def loss_fn(model, rows, pad, device, **kwargs):
            events.append("loss")
            return self.torch.tensor(sum(len(row.target) for row in rows), dtype=self.torch.float64)

        executor.loss_fn = loss_fn
        with patch.object(executor, "_reset_peak", side_effect=record_reset):
            executor.run(dataset, selection, level="full", step=1, tokens_seen=10)

        self.assertEqual(events[0], "reset")
        self.assertEqual(events.count("reset"), 1)
        self.assertGreater(events.count("loss"), 1)

    def test_auto_probe_cache_is_keyed_by_dataset_level_and_selection(self):
        dataset = tiny_dataset(lengths=(1, 2, 3))
        other = tiny_dataset("retention", lengths=(1, 2), role="retention")
        full = select_validation(dataset, cap=len(dataset), seed=6, kind="unit")
        subset = select_validation(dataset, cap=2, seed=6, kind="unit")
        other_full = select_validation(other, cap=len(other), seed=6, kind="unit")
        executor = self.executor(validation_config(batch_size="auto"))

        with patch.object(executor, "_probe_batch_size", wraps=executor._probe_batch_size) as probe:
            executor.run(dataset, full, level="full", step=1, tokens_seen=10)
            self.assertEqual(probe.call_count, 1)
            executor.run(dataset, full, level="full", step=2, tokens_seen=20)
            self.assertEqual(probe.call_count, 1)
            executor.run(dataset, full, level="quick", step=3, tokens_seen=30)
            self.assertEqual(probe.call_count, 2)
            executor.run(dataset, subset, level="full", step=4, tokens_seen=40)
            self.assertEqual(probe.call_count, 3)
            executor.run(other, other_full, level="full", step=5, tokens_seen=50)
            self.assertEqual(probe.call_count, 4)

    def test_real_run_oom_retries_at_one_for_auto_and_explicit_batch_sizes(self):
        for requested in ("auto", 3):
            with self.subTest(batch_size=requested):
                dataset = tiny_dataset(lengths=(1, 1, 1, 1, 1, 1))
                selection = select_validation(dataset, cap=len(dataset), seed=7, kind="unit")
                attempts = []
                state = {"failed": False}

                def flaky_loss(model, rows, pad, device, **kwargs):
                    attempts.append(len(rows))
                    if len(rows) > 1 and not state["failed"]:
                        state["failed"] = True
                        raise RuntimeError("CUDA out of memory during real validation")
                    return self.torch.tensor(sum(len(row.target) for row in rows),
                                             dtype=self.torch.float64)

                executor = self.executor(validation_config(batch_size=requested),
                                         loss_fn=flaky_loss)
                if requested == "auto":
                    # Exercise the real-run fallback rather than the probe's own
                    # largest-safe-size search.
                    executor._probe_batch_size = lambda *args, **kwargs: 3

                result = executor.run(dataset, selection, level="full", step=8, tokens_seen=80)

                self.assertEqual(attempts, [3, 1, 1, 1, 1, 1, 1])
                self.assertEqual(result.metrics.examples, 6)
                self.assertEqual(result.metrics.valid_tokens, 6)
                self.assertEqual(result.metrics.loss_sum, 6)
                if requested == "auto":
                    self.assertEqual(executor._resolved_batch_sizes[
                        (dataset.name, "full", selection.digest)], 1)

    def test_interruption_does_not_publish_or_mutate_engine_state(self):
        config = validation_config(batch_size=1)
        datasets = {
            "target": tiny_dataset("target", (2,), role="target"),
            "retention": tiny_dataset("retention", (2, 2), role="retention"),
        }
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            engine = ValidationEngine(config, datasets, model=self.model, pad=0,
                                      device=self.device, loss_fn=self.loss_fn, output=output)
            engine.run("full", step=1)
            before_state = engine.state_dict()
            before_files = {path.name: path.read_bytes() for path in output.iterdir()}
            engine.advance(10)
            budget = FakeBudget([False, False, True])

            with self.assertRaises(ValidationInterrupted):
                engine.run("full", step=2, budget=budget)

            after_state = engine.state_dict()
            for key in ("history", "baselines", "scheduler", "best_score", "best_step", "best_result"):
                self.assertEqual(after_state[key], before_state[key], key)
            self.assertEqual({path.name: path.read_bytes() for path in output.iterdir()}, before_files)
            self.assertEqual(budget.calls, 3)
            self.assertEqual(len(self.loss_calls), 5)
            self.assertTrue(self.model.training)


class DistributedHelperTests(unittest.TestCase):
    def test_shards_cover_every_selected_index_exactly_once(self):
        rows = [example(length) for length in (9, 1, 4, 2, 8, 3, 7, 5, 6, 0)]
        for world_size in (1, 2, 3, 4, 8):
            with self.subTest(world_size=world_size):
                shards = [shard_indices(rows, rank=rank, world_size=world_size)
                          for rank in range(world_size)]
                flattened = [index for shard in shards for index in shard]
                self.assertEqual(sorted(flattened), list(range(len(rows))))
                self.assertEqual(len(flattened), len(set(flattened)))
                self.assertTrue(all(list(shard) == sorted(shard) for shard in shards))
                self.assertEqual(shards, [shard_indices(rows, rank=rank, world_size=world_size)
                                          for rank in range(world_size)])

    def test_align_batches_pads_uneven_tails_without_counting_dummies(self):
        first = [["row-0"], ["row-1"]]
        second = [["row-2"]]
        fallback = ["fallback"]

        class TwoRankMaximum:
            def collective(self, value, op):
                assert op == "MAX"
                assert value in (1, 2)
                return 2

        distribution = TwoRankMaximum()
        aligned, returned_fallback, real_count = align_batches(first, distribution, fallback)
        self.assertEqual(aligned, [["row-0"], ["row-1"]])
        self.assertIs(returned_fallback, fallback)
        self.assertEqual(real_count, 2)
        aligned, returned_fallback, real_count = align_batches(second, distribution, fallback)
        self.assertEqual(aligned, [["row-2"], None])
        self.assertIs(returned_fallback, fallback)
        self.assertEqual(real_count, 1)
        self.assertEqual(second, [["row-2"]])

    def test_chunk_rows_supports_example_dict_and_tuple_rows(self):
        class Example:
            def __init__(self, prompt, target):
                self.prompt = list(prompt)
                self.target = list(target)

        rows = [
            Example([10, 11], [1, 2, 3, 4, 5]),
            {"prompt": [20], "target": [6, 7]},
            ([30], [8, 9, 10]),
        ]
        chunks = chunk_rows(rows, max_tokens=3)
        normalized = []
        for row in chunks:
            if hasattr(row, "prompt"):
                normalized.append((list(row.prompt), list(row.target)))
            elif isinstance(row, dict):
                normalized.append((list(row["prompt"]), list(row["target"])))
            else:
                normalized.append((list(row[0]), list(row[1])))

        self.assertEqual(normalized, [
            ([10, 11], [1, 2, 3]),
            ([10, 11, 1, 2, 3], [4, 5]),
            ([20], [6, 7]),
            ([30], [8, 9, 10]),
        ])
        self.assertEqual(rows[0].target, [1, 2, 3, 4, 5])
        self.assertEqual(rows[1]["target"], [6, 7])
        self.assertEqual(rows[2][1], [8, 9, 10])


@unittest.skipUnless(HAS_TORCH, "install PyTorch")
class RealDistributedExecutionTests(unittest.TestCase):
    def test_two_rank_gloo_retries_collectively_at_batch_size_one(self):
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("Gloo is unavailable")
        root = Path(__file__).resolve().parents[1]
        worker = r'''
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from training.validation.config import DatasetSpec, ValidationConfig
from training.validation.distributed import ValidationDistribution
from training.validation.executor import ValidationExecutor
from training.validation.sampling import select_validation


class Model:
    def __init__(self):
        self.training = True

    def eval(self):
        self.training = False
        return self

    def train(self, mode=True):
        self.training = mode
        return self


dist.init_process_group("gloo")
rank = dist.get_rank()
rows = [SimpleNamespace(prompt=[index], target=[index + 1], length=2) for index in range(6)]
dataset = SimpleNamespace(name="target", role="target", fingerprint="fingerprint",
                          source_fingerprint="source")
selection = select_validation(rows, cap=len(rows), seed=1, kind="unit")
attempts = []
state = {"failed": False}


def loss_fn(model, rows, pad, device, **kwargs):
    assert not model.training
    assert not torch.is_grad_enabled()
    assert torch.is_inference_mode_enabled()
    attempts.append(len(rows))
    if rank == 1 and len(rows) > 1 and not state["failed"]:
        state["failed"] = True
        raise RuntimeError("CUDA out of memory on rank 1")
    return torch.tensor(sum(len(row.target) for row in rows), dtype=torch.float64)


config = ValidationConfig(
    datasets=(DatasetSpec("target", Path("unused.jsonl"), role="target"),),
    batch_size=3, inference_mode=True, length_bucketing=False, selective_logits=False)
distribution = ValidationDistribution(rank=rank, world_size=2, data_world_size=2,
                                      group=dist.group.WORLD, device=torch.device("cpu"))
result = ValidationExecutor(Model(), pad=0, device=torch.device("cpu"), config=config,
                            distribution=distribution, loss_fn=loss_fn).run(
    dataset, selection, level="full", step=9, tokens_seen=90)
gathered = [None, None]
dist.all_gather_object(gathered, attempts)
assert gathered == [[3, 1, 1, 1], [3, 1, 1, 1]], gathered
assert result.metrics.examples == 6, result.metrics
assert result.metrics.valid_tokens == 6, result.metrics
assert result.metrics.loss_sum == 6, result.metrics
if rank == 0:
    print("VALIDATION_RESULT=" + json.dumps(result.metrics.to_dict()), flush=True)
dist.destroy_process_group()
'''
        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            script = work / "worker.py"
            script.write_text(worker, encoding="utf-8")
            from .process_utils import run_command

            env = {**os.environ, "PYTHONPATH": str(root) + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            result = run_command(
                [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                 str(script)], cwd=work, env=env, text=True, capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-8000:])
            self.assertIn("VALIDATION_RESULT=", result.stdout)


if __name__ == "__main__":
    unittest.main()
