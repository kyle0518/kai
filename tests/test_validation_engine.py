"""Focused CPU/fake-object tests for the multi-dataset validation engine."""
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from training.validation.benchmark import CapabilityBenchmark, load_benchmark_status
from training.validation.config import (BenchmarkConfig, DatasetSpec, QuickConfig, SchedulerConfig,
                                       SelectionConfig, ValidationConfig, load_validation_config)
from training.validation.datasets import ValidationDataset
from training.validation.engine import ValidationEngine
from training.validation.executor import ValidationExecutor, ValidationInterrupted
from training.validation.metrics import SCORING_VERSION, DatasetResult, Metrics, ValidationResult
from training.validation.monitoring import assess
from training.validation.report import publish_result, training_report
from training.validation.scheduler import DEFAULT_INTERVAL, AdaptiveValidationScheduler
from training.validation.selection import evaluate
from training.validation.sampling import select_validation, select_validation_tokens


HAS_TORCH = find_spec("torch") is not None


def example(length, marker=0, prompt=2):
    return SimpleNamespace(prompt=[marker + 10] * prompt, target=[1] * length,
                           length=prompt + length)


def tiny_dataset(name="target", lengths=(1, 2, 3, 4), *, role="target"):
    rows = [example(length, marker=index) for index, length in enumerate(lengths)]
    return ValidationDataset(name, rows, kind="cpt", source_fingerprint=f"source-{name}", role=role)


def validation_config(**overrides):
    values = dict(
        datasets=(DatasetSpec("target", Path("target.jsonl"), role="target"),
                  DatasetSpec("retention", Path("retention.jsonl"), role="retention")),
        quick=QuickConfig(max_rows=8),
        batch_size=2,
        token_budget=8,
        inference_mode=False,
        length_bucketing=False,
        padding_free=False,
        selective_logits=False,
        selection=SelectionConfig(objective="target"),
    )
    values.update(overrides)
    return ValidationConfig(**values)


def dataset_result(name, loss, *, level="full", step=1, role="target", digest="selection",
                   fingerprint="fingerprint", source_fingerprint="source", tokens=1):
    return DatasetResult(
        name=name, role=role, level=level, step=step, tokens_seen=step * 10,
        fingerprint=fingerprint, source_fingerprint=source_fingerprint,
        selection_digest=digest, scoring_version=SCORING_VERSION,
        metrics=Metrics(loss_sum=loss * tokens, valid_tokens=tokens, examples=1, seconds=.25),
    )


def validation_result(losses, *, level="full", complete=True, step=1, digest="selection"):
    datasets = {
        name: dataset_result(name, loss, level=level, step=step, digest=digest,
                             role="target" if name == "target" else "retention")
        for name, loss in losses.items()
    }
    return ValidationResult(level=level, step=step, tokens_seen=step * 10, datasets=datasets,
                            seconds=.5, complete=complete)


class FakeBudget:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.calls = 0

    def requested(self, group, device):
        self.calls += 1
        return next(self.answers)


class FakeModel:
    def __init__(self):
        self.training = True
        self.modes = []

    def eval(self):
        self.training = False
        self.modes.append("eval")
        return self

    def train(self, mode=True):
        self.training = mode
        self.modes.append(mode)
        return self


class FakeProcess:
    pid = 4321

    def __init__(self, returncode=0):
        self.returncode = returncode

    def poll(self):
        return self.returncode

    def wait(self):
        return self.returncode


class TokenBudgetSamplingTests(unittest.TestCase):
    def test_selection_is_deterministic_and_honors_hard_supervised_token_cap(self):
        rows = [example(length, prompt=11) for length in (3, 1, 4, 1, 5, 9, 2, 6)]
        with patch("builtins.hash", side_effect=AssertionError("Python hash must not select rows")):
            first = select_validation_tokens(rows, max_tokens=8, seed=23, kind="unit")
            second = select_validation_tokens(rows, max_tokens=8, seed=23, kind="unit")

        self.assertEqual(first.indices, second.indices)
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.spec, second.spec)
        self.assertLessEqual(first.supervised, 8)
        self.assertEqual(first.spec["selected_supervised_tokens"], first.supervised)
        self.assertEqual(first.spec["selected_count"], len(first))
        self.assertTrue(all(len(rows[index].target) <= 8 for index in first.indices))
        self.assertEqual(list(first), [rows[index] for index in first.indices])
        self.assertEqual(first.indices, tuple(sorted(first.indices)))
        # Prompt tokens do not consume the supervised-token validation budget.
        self.assertTrue(any(len(row.prompt) > 8 for row in first))

    def test_stratified_budget_represents_each_quartile_when_one_row_per_quartile_fits(self):
        rows = [example(length) for length in range(1, 13)]
        selected = select_validation_tokens(rows, max_tokens=22, seed=7, kind="unit")
        quartiles = (set(range(0, 3)), set(range(3, 6)),
                     set(range(6, 9)), set(range(9, 12)))

        self.assertEqual(selected.supervised, 22)
        for quartile in quartiles:
            self.assertTrue(set(selected.indices) & quartile,
                            f"no row selected from length quartile {sorted(quartile)}")

    def test_oversized_rows_are_skipped_without_truncation(self):
        rows = [example(2), example(100), example(3)]
        for method in ("stratified", "prefix"):
            with self.subTest(method=method):
                selected = select_validation_tokens(
                    rows, max_tokens=5, seed=11, kind="unit", method=method)
                self.assertEqual(selected.indices, (0, 2))
                self.assertEqual([len(row.target) for row in selected], [2, 3])
                self.assertEqual(len(rows[1].target), 100)

    def test_prefix_row_cap_is_applied_before_skipping_oversized_rows(self):
        rows = [example(100), example(2), example(3), example(4)]
        selected = select_validation_tokens(
            rows, max_tokens=5, cap=3, seed=11, kind="unit", method="prefix")
        self.assertEqual(selected.indices, (1, 2))
        self.assertEqual(selected.supervised, 5)

    def test_row_and_token_caps_are_both_enforced_through_public_wrapper(self):
        rows = [example(length) for length in range(1, 13)]
        selected = select_validation(rows, cap=5, max_tokens=8, seed=5, kind="unit")
        self.assertLessEqual(len(selected), 5)
        self.assertLessEqual(selected.supervised, 8)
        self.assertEqual(sum(selected.spec["strata_allocations"]), 5)

    def test_reserved_quartile_rows_cannot_exceed_the_global_token_budget(self):
        rows = [example(length) for length in (4, 1, 4, 3, 3)]
        selected = select_validation_tokens(rows, max_tokens=14, seed=0, kind="unit")
        self.assertLessEqual(selected.supervised, 14)
        self.assertEqual(selected.spec["selected_supervised_tokens"], selected.supervised)

    def test_zero_budget_and_invalid_budgets(self):
        rows = [example(1), example(2)]
        empty = select_validation_tokens(rows, max_tokens=0, seed=1, kind="unit")
        self.assertEqual(empty.indices, ())
        self.assertEqual(empty.digest, sha256(b"[]").hexdigest())
        self.assertEqual(empty.supervised, 0)
        for value in (True, 1.5, -1):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                select_validation_tokens(rows, max_tokens=value, seed=1, kind="unit")


@unittest.skipUnless(HAS_TORCH, "install PyTorch")
class ValidationExecutorTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.model = FakeModel()
        self.loss_calls = []

        def loss_fn(model, rows, pad, device, **kwargs):
            self.assertFalse(model.training)
            self.assertFalse(torch.is_grad_enabled())
            self.loss_calls.append((list(rows), kwargs))
            # Two units per supervised token plus one half unit per example.
            return torch.tensor(sum(2 * len(row.target) + .5 for row in rows), dtype=torch.float64)

        self.loss_fn = loss_fn
        self.device = torch.device("cpu")

    def executor(self, config, dataset):
        return ValidationExecutor(self.model, pad=0, device=self.device, config=config,
                                  loss_fn=self.loss_fn)

    def test_metrics_are_token_weighted_and_batches_obey_token_budget(self):
        dataset = tiny_dataset()
        selection = select_validation(dataset, cap=len(dataset), seed=1, kind="unit")
        config = validation_config(batch_size=3, token_budget=8, length_bucketing=False)
        result = self.executor(config, dataset).run(
            dataset, selection, level="full", step=3, tokens_seen=99)

        self.assertEqual([len(rows) for rows, _ in self.loss_calls], [2, 1, 1])
        self.assertTrue(all(sum(row.length for row in rows) <= 8 for rows, _ in self.loss_calls))
        self.assertTrue(all(kwargs == {"selective_logits": False} for _, kwargs in self.loss_calls))
        self.assertEqual(result.metrics.valid_tokens, 10)
        self.assertEqual(result.metrics.examples, 4)
        self.assertEqual(result.metrics.loss_sum, 22)
        self.assertAlmostEqual(result.metrics.loss, 2.2)
        self.assertEqual(result.selection_digest, selection.digest)
        self.assertEqual(result.scoring_version, SCORING_VERSION)
        self.assertEqual((result.step, result.tokens_seen), (3, 99))
        self.assertTrue(self.model.training)

    def test_mid_run_interruption_discards_partial_metrics_and_restores_model_mode(self):
        dataset = tiny_dataset()
        selection = select_validation(dataset, cap=len(dataset), seed=1, kind="unit")
        config = validation_config(batch_size=1, token_budget=None, length_bucketing=False)
        budget = FakeBudget([False, False, True, False])

        with self.assertRaisesRegex(ValidationInterrupted, "target full validation was interrupted"):
            self.executor(config, dataset).run(
                dataset, selection, level="full", step=4, tokens_seen=40, budget=budget)

        self.assertEqual(len(self.loss_calls), 2)
        self.assertEqual(budget.calls, 3)
        self.assertTrue(self.model.training)

    def test_interrupted_second_dataset_does_not_publish_or_mutate_engine_state(self):
        config = validation_config()
        datasets = {
            "target": tiny_dataset("target", (2, 2), role="target"),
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
            budget = FakeBudget([False, True])

            with self.assertRaises(ValidationInterrupted):
                engine.run("full", step=2, budget=budget)

            after_state = engine.state_dict()
            for key in ("history", "baselines", "scheduler", "best_score", "best_step", "best_result"):
                self.assertEqual(after_state[key], before_state[key], key)
            self.assertEqual({path.name: path.read_bytes() for path in output.iterdir()}, before_files)
            self.assertEqual(budget.calls, 2)
            self.assertEqual(len(self.loss_calls), 3)  # Two baseline datasets, then one before interruption.
            self.assertTrue(self.model.training)


class ValidationPublicationTests(unittest.TestCase):
    def test_report_history_counts_validation_tokens_not_training_tokens(self):
        result = validation_result({"target": 1.0}, step=2)
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            text = training_report(output, {"step": 2}, [result])
            self.assertIn("Validation tokens", text)
            self.assertIn(f"| full | 2 | {result.total_tokens} |", text)
            self.assertNotIn(f"| full | 2 | {result.tokens_seen} |", text)

    def test_zero_baseline_delta_is_json_safe(self):
        config = validation_config()
        baseline = validation_result({"target": 0.0, "retention": 1.0}, step=1)
        current = validation_result({"target": 1.0, "retention": 1.0}, step=2)
        issues = assess(config, baseline, current)
        target_issue = next(issue for issue in issues if issue.code == "target_change")
        self.assertIsNone(target_issue.value)
        self.assertIn("n/a", target_issue.message)
        json.dumps([issue.to_dict() for issue in issues], allow_nan=False)

    def test_stagnation_ignores_incomparable_levels(self):
        config = validation_config(monitoring=SimpleNamespace(
            degradation_warn=.05, degradation_info=.01, overfit_gap=.1,
            stagnation_window=3, stagnation_relative=.15))
        baseline = validation_result({"target": 1.0}, level="quick")
        current = validation_result({"target": 1.4}, level="quick", step=5)
        history = [baseline,
                   validation_result({"target": 1.2}, level="quick", step=2),
                   validation_result({"target": 1.4}, level="full", step=3),
                   validation_result({"target": 1.4}, level="quick", step=4)]
        issues = assess(config, baseline, current, history=history)
        self.assertNotIn("convergence_stagnation", {issue.code for issue in issues})

    def test_incomplete_result_cannot_be_published_or_restored(self):
        incomplete = validation_result({"target": 1.0}, complete=False)
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                publish_result(output, incomplete)
            self.assertEqual(list(output.iterdir()), [])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            ValidationResult.from_dict(incomplete.to_dict())


class BestSelectionTests(unittest.TestCase):
    def test_only_complete_full_results_are_eligible(self):
        config = SelectionConfig("target")
        for candidate in (validation_result({"target": 1.0}, level="quick"),
                          validation_result({"target": 1.0}, complete=False)):
            with self.subTest(level=candidate.level, complete=candidate.complete):
                decision = evaluate(config, None, candidate)
                self.assertFalse(decision.eligible)
                self.assertEqual(decision.reason, "missing_complete_full_result")
        self.assertTrue(evaluate(config, None, validation_result({"target": 1.0})).eligible)

    def test_unconstrained_first_full_can_follow_a_quick_baseline(self):
        baseline = validation_result({"target": 3.0}, level="quick")
        current = validation_result({"target": 2.0}, level="full")
        decision = evaluate(SelectionConfig("target"), baseline, current)
        self.assertTrue(decision.eligible)
        self.assertTrue(decision.improved)
        self.assertEqual(decision.reason, "first_eligible")

    def test_retention_constraints_require_a_complete_full_baseline(self):
        config = SelectionConfig("target", constraints={"retention": {"max_relative_increase": .1}})
        current = validation_result({"target": 1.5, "retention": 1.0})
        baselines = (None,
                     validation_result({"target": 2.0, "retention": 1.0}, level="quick"),
                     validation_result({"target": 2.0, "retention": 1.0}, complete=False))
        for baseline in baselines:
            with self.subTest(baseline=baseline):
                decision = evaluate(config, baseline, current)
                self.assertFalse(decision.eligible)
                self.assertEqual(decision.reason, "missing_complete_baseline")

    def test_retention_regression_violates_relative_and_absolute_constraints(self):
        baseline = validation_result({"target": 2.0, "retention": 1.0})
        current = validation_result({"target": 1.5, "retention": 1.2})
        config = SelectionConfig("target", constraints={"retention": {
            "max_relative_increase": .1, "max_absolute_increase": .1}})
        decision = evaluate(config, baseline, current)
        self.assertFalse(decision.eligible)
        self.assertEqual(decision.reason, "quality_constraints")
        self.assertAlmostEqual(decision.violations["retention"], .2)

    def test_retention_limits_are_inclusive_at_the_boundary(self):
        baseline = validation_result({"target": 2.0, "retention": 1.0})
        cases = (
            (1.05, {"max_relative_increase": .05}),
            (1.10, {"max_absolute_increase": .10}),
        )
        for retention, constraint in cases:
            with self.subTest(constraint=constraint):
                current = validation_result({"target": 1.5, "retention": retention})
                decision = evaluate(SelectionConfig("target", constraints={"retention": constraint}),
                                    baseline, current)
                self.assertTrue(decision.eligible, decision)
                self.assertTrue(decision.improved)

    def test_missing_datasets_and_changed_protocols_are_ineligible(self):
        baseline = validation_result({"target": 2.0, "retention": 1.0})
        config = SelectionConfig("target")
        missing = evaluate(config, baseline, validation_result({"target": 1.5}))
        changed = evaluate(config, baseline,
                           validation_result({"target": 1.5, "retention": 1.0}, digest="changed"))
        self.assertEqual(missing.reason, "missing_dataset")
        self.assertEqual(changed.reason, "incomparable_protocol")
        self.assertFalse(missing.eligible)
        self.assertFalse(changed.eligible)

    def test_best_score_and_mode_control_improvement(self):
        current = validation_result({"target": 2.0})
        minimum = SelectionConfig("target", mode="min")
        maximum = SelectionConfig("target", mode="max")
        self.assertTrue(evaluate(minimum, None, current, best_score=3.0).improved)
        self.assertFalse(evaluate(minimum, None, current, best_score=2.0).improved)
        self.assertTrue(evaluate(maximum, None, current, best_score=1.0).improved)
        self.assertFalse(evaluate(minimum, None, current, best_score=float("nan")).eligible)

    def test_commit_best_requires_complete_full_finite_result_and_round_trips(self):
        config = ValidationConfig(datasets=(DatasetSpec("target", Path("target.jsonl"), role="target"),),
                                  selection=SelectionConfig("target"))
        datasets = {"target": tiny_dataset("target", (1,))}
        engine = ValidationEngine(config, datasets)
        quick = validation_result({"target": 1.0}, level="quick")
        incomplete = validation_result({"target": 1.0}, complete=False)
        full = validation_result({"target": 1.25}, step=4)
        for candidate, score in ((quick, 1.0), (incomplete, 1.0), (full, float("nan"))):
            with self.subTest(level=candidate.level, complete=candidate.complete, score=score):
                with self.assertRaises(ValueError):
                    engine.commit_best(candidate, score)
                self.assertIsNone(engine.best_score)

        engine.commit_best(full, 1.25)
        for invalid_score in (True, "1.25", float("inf")):
            with self.subTest(score=invalid_score), self.assertRaises(ValueError):
                engine.commit_best(full, invalid_score)
        empty_retention = validation_result({"target": 1.0, "retention": 0.0}, step=4)
        empty_retention.datasets["retention"] = dataset_result(
            "retention", 0.0, role="retention", step=4, tokens=0)
        with self.assertRaisesRegex(ValueError, "finite, aligned"):
            engine.commit_best(empty_retention, 1.0)
        restored = ValidationEngine(config, datasets, state=engine.state_dict())
        self.assertEqual(restored.best_score, 1.25)
        self.assertEqual(restored.best_step, 4)
        self.assertEqual(restored.best_result.level, "full")
        self.assertEqual(restored.best_result.to_dict(), full.to_dict())

        invalid_state = engine.state_dict()
        invalid_state["best_result"] = quick.to_dict()
        with self.assertRaisesRegex(ValueError, "Full"):
            ValidationEngine(config, datasets, state=invalid_state)


class AdaptiveSchedulerTests(unittest.TestCase):
    def test_defaults_use_token_basis_and_fifty_step_fallback(self):
        scheduler = AdaptiveValidationScheduler()
        self.assertEqual((scheduler.quick_budget, scheduler.full_budget), (.03, .02))
        self.assertEqual((scheduler.basis, scheduler.mode), ("tokens", "auto"))
        self.assertEqual((scheduler.min_quick_tokens, scheduler.min_full_tokens), (1, 1))
        self.assertTrue(scheduler.checkpoint_aware)
        self.assertFalse(scheduler.due("quick", step=DEFAULT_INTERVAL - 1, tokens_seen=49))
        self.assertTrue(scheduler.due("quick", step=DEFAULT_INTERVAL, tokens_seen=50))
        self.assertFalse(scheduler.due("full", step=DEFAULT_INTERVAL - 1, tokens_seen=49))
        self.assertTrue(scheduler.due("full", step=DEFAULT_INTERVAL, tokens_seen=50))

    def test_from_config_preserves_policy_and_explicit_step_overrides(self):
        config = SimpleNamespace(scheduler=SchedulerConfig(
            quick_budget=.04, full_budget=.03, min_quick_tokens=5,
            min_full_tokens=7, checkpoint_aware=False))
        scheduler = AdaptiveValidationScheduler.from_config(config, quick_steps=7, full_steps=0)
        self.assertEqual((scheduler.quick_budget, scheduler.full_budget), (.04, .03))
        self.assertEqual((scheduler.min_quick_tokens, scheduler.min_full_tokens), (5, 7))
        self.assertFalse(scheduler.checkpoint_aware)
        self.assertFalse(scheduler.due("quick", step=6, tokens_seen=600))
        self.assertTrue(scheduler.due("quick", step=7, tokens_seen=700))
        self.assertFalse(scheduler.due("full", step=100, tokens_seen=10000))

    def test_observed_costs_produce_budgeted_token_intervals(self):
        scheduler = AdaptiveValidationScheduler(quick_budget=.05, full_budget=.02)
        scheduler.observe_update(8.0, 100)
        scheduler.observe_validation("quick", 1.0, 100)
        scheduler.observe_validation("full", 1.0, 100)
        scheduler.mark("quick", step=0, tokens_seen=0)
        scheduler.mark("full", step=0, tokens_seen=0)

        # quick: ceil((1 * .95 / .05) / 8 * 100) == 238
        # full:  ceil((1 * .98 / .02) / 8 * 100) == 613
        self.assertFalse(scheduler.due("quick", step=1000, tokens_seen=237))
        self.assertTrue(scheduler.due("quick", step=1000, tokens_seen=238))
        self.assertFalse(scheduler.due("full", step=1000, tokens_seen=612))
        self.assertTrue(scheduler.due("full", step=1000, tokens_seen=613))

    def test_step_basis_urgency_and_minimum_token_interval(self):
        steps = AdaptiveValidationScheduler(quick_budget=.05, full_budget=.02, basis="steps")
        steps.observe_update(8.0, 100)
        steps.observe_validation("quick", 1.0, 100)
        steps.observe_validation("full", 1.0, 100)
        self.assertFalse(steps.due("quick", step=2, tokens_seen=0))
        self.assertTrue(steps.due("quick", step=3, tokens_seen=0))
        self.assertFalse(steps.due("full", step=6, tokens_seen=0))
        self.assertTrue(steps.due("full", step=7, tokens_seen=0))

        adjusted = AdaptiveValidationScheduler(quick_budget=.05, full_budget=.02,
                                                urgency=.5, min_full_tokens=1000)
        adjusted.observe_update(8.0, 100)
        adjusted.observe_validation("quick", 1.0, 100)
        adjusted.observe_validation("full", 1.0, 100)
        self.assertFalse(adjusted.due("quick", step=1000, tokens_seen=474))
        self.assertTrue(adjusted.due("quick", step=1000, tokens_seen=475))
        self.assertFalse(adjusted.due("full", step=1000, tokens_seen=999))
        self.assertTrue(adjusted.due("full", step=1000, tokens_seen=1000))

    def test_mark_remaining_budget_and_checkpoint_awareness(self):
        scheduler = AdaptiveValidationScheduler(quick_budget=.05)
        scheduler.observe_update(8.0, 100)
        scheduler.observe_validation("quick", 1.0, 100)
        scheduler.mark("quick", step=4, tokens_seen=400)
        self.assertFalse(scheduler.due("quick", step=100, tokens_seen=637))
        self.assertTrue(scheduler.due("quick", step=100, tokens_seen=638))
        # A recent quality signal is not forced into an extra end-game run.
        self.assertFalse(scheduler.due("quick", step=5, tokens_seen=500, remaining_tokens=238))
        self.assertFalse(scheduler.due("quick", step=5, tokens_seen=500, tokens_to_checkpoint=1))
        self.assertTrue(scheduler.due("quick", step=5, tokens_seen=579, tokens_to_checkpoint=59))
        scheduler.mark("quick", step=5, tokens_seen=579)
        self.assertFalse(scheduler.due("quick", step=6, tokens_seen=580, tokens_to_checkpoint=1))
        scheduler.checkpoint_aware = False
        self.assertFalse(scheduler.due("quick", step=6, tokens_seen=580, tokens_to_checkpoint=1))

    def test_zero_budget_disables_recurring_validation(self):
        scheduler = AdaptiveValidationScheduler(quick_budget=0, full_budget=0)
        self.assertFalse(scheduler.due("quick", step=DEFAULT_INTERVAL, tokens_seen=100000))
        self.assertFalse(scheduler.due("full", step=DEFAULT_INTERVAL, tokens_seen=100000))
        scheduler.observe_update(8.0, 100)
        scheduler.observe_validation("quick", 1.0, 100)
        scheduler.observe_validation("full", 1.0, 100)
        self.assertFalse(scheduler.due("quick", step=1000, tokens_seen=100000))
        self.assertFalse(scheduler.due("full", step=1000, tokens_seen=100000))

    def test_checkpoint_boundary_cannot_repeat_after_mark(self):
        scheduler = AdaptiveValidationScheduler(quick_budget=.05)
        scheduler.observe_update(8.0, 42)
        scheduler.observe_validation("quick", 1.0, 100)
        scheduler.mark("quick", step=10, tokens_seen=1000)
        self.assertTrue(scheduler.due("quick", step=11, tokens_seen=1075, tokens_to_checkpoint=25))
        scheduler.mark("quick", step=11, tokens_seen=1075)
        self.assertFalse(scheduler.due("quick", step=12, tokens_seen=1100, tokens_to_checkpoint=0))
        self.assertFalse(scheduler.due("quick", step=13, tokens_seen=1150, remaining_tokens=50))
        self.assertTrue(scheduler.due("quick", step=14, tokens_seen=1175, remaining_tokens=25))

    def test_invalid_persisted_fields_are_rejected(self):
        valid = AdaptiveValidationScheduler().to_dict()
        cases = (
            ("urgency", -4), ("update_seconds_ema", float("nan")),
            ("last_quick_step", "x"), ("last_full_tokens", -1),
            ("explicit_quick_steps", True), ("quick_budget", float("inf")),
            ("checkpoint_aware", 1),
        )
        for key, value in cases:
            with self.subTest(key=key, value=value):
                state = dict(valid)
                state[key] = value
                with self.assertRaises(ValueError):
                    AdaptiveValidationScheduler.from_dict(state)

    def test_scheduler_state_round_trips_through_json(self):
        scheduler = AdaptiveValidationScheduler(quick_budget=.05)
        scheduler.observe_update(8.0, 100)
        scheduler.observe_validation("quick", 1.0, 100)
        scheduler.mark("quick", step=4, tokens_seen=400)
        scheduler.urgency = .5
        scheduler.state["note"] = "persist-me"
        restored = AdaptiveValidationScheduler.from_dict(json.loads(json.dumps(scheduler.to_dict())))
        self.assertEqual(restored.to_dict(), scheduler.to_dict())
        self.assertFalse(restored.due("quick", step=100, tokens_seen=874))
        self.assertTrue(restored.due("quick", step=100, tokens_seen=875))


class BenchmarkPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def write_json(self, directory, name, value):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text(json.dumps(value), encoding="utf-8")

    def test_missing_and_invalid_metadata(self):
        self.assertIsNone(load_benchmark_status(self.root))
        (self.root / "benchmark.json").write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid benchmark metadata"):
            load_benchmark_status(self.root)
        self.write_json(self.root, "benchmark.json", [])
        with self.assertRaisesRegex(ValueError, "Invalid benchmark metadata"):
            load_benchmark_status(self.root)

    def test_live_running_worker_is_left_untouched(self):
        metadata = {"status": "running", "pid": 123}
        self.write_json(self.root, "benchmark.json", metadata)
        before = (self.root / "benchmark.json").read_bytes()
        with patch("training.validation.benchmark._process_alive", return_value=True):
            self.assertEqual(load_benchmark_status(self.root), metadata)
        self.assertEqual((self.root / "benchmark.json").read_bytes(), before)

    def test_dead_worker_with_results_is_reconciled_and_persisted(self):
        output = self.root / "dead-with-results"
        self.write_json(output, "benchmark.json", {"status": "running", "pid": 123})
        self.write_json(output, "results.json", {"results": {"accuracy": .75, "bad": float("nan")}})
        with patch("training.validation.benchmark._process_alive", return_value=False):
            metadata = load_benchmark_status(output)
        self.assertEqual(metadata["status"], "completed")
        self.assertEqual(metadata["results"]["accuracy"], .75)
        self.assertIsNone(metadata["results"]["bad"])
        self.assertIn("finished_at", metadata)
        persisted = json.loads((output / "benchmark.json").read_text(encoding="utf-8"))
        self.assertEqual(persisted, metadata)
        self.assertNotIn("NaN", (output / "benchmark.json").read_text(encoding="utf-8"))

    def test_dead_worker_without_results_is_marked_failed(self):
        output = self.root / "dead-without-results"
        self.write_json(output, "benchmark.json", {"status": "running", "pid": 123})
        with patch("training.validation.benchmark._process_alive", return_value=False):
            metadata = load_benchmark_status(output)
        self.assertEqual(metadata["status"], "failed")
        self.assertIn("no longer running", metadata["error"])
        self.assertEqual(json.loads((output / "benchmark.json").read_text()), metadata)

    def test_completed_metadata_recovers_results_sidecar(self):
        self.write_json(self.root, "benchmark.json", {"status": "completed", "pid": 123})
        self.write_json(self.root, "results.json", {"results": {"accuracy": .5}})
        metadata = load_benchmark_status(self.root)
        self.assertEqual(metadata["status"], "completed")
        self.assertEqual(metadata["results"], {"accuracy": .5})

    def test_non_object_results_are_reported_as_failed_instead_of_crashing(self):
        for status in ("running", "completed"):
            with self.subTest(status=status):
                output = self.root / status
                self.write_json(output, "benchmark.json", {"status": status, "pid": 123})
                self.write_json(output, "results.json", [])
                with patch("training.validation.benchmark._process_alive", return_value=False):
                    metadata = load_benchmark_status(output)
                self.assertEqual(metadata["status"], "failed")
                self.assertIn("invalid results.json", metadata["error"])

    def test_start_and_wait_persist_running_then_completed_metadata(self):
        config = BenchmarkConfig(backend="command", tasks=())
        benchmark = CapabilityBenchmark(config, self.root / "checkpoint.pt", self.root / "benchmark",
                                        device="cpu")
        process = FakeProcess()
        with (patch.object(benchmark, "command", return_value=["fake-benchmark"]),
              patch("training.validation.benchmark.subprocess.Popen", return_value=process)):
            benchmark.start()
        running = json.loads((benchmark.output / "benchmark.json").read_text())
        self.assertEqual((running["status"], running["pid"]), ("running", process.pid))
        self.write_json(benchmark.output, "results.json", {"results": {"accuracy": .9}})

        finished = benchmark.wait()
        self.assertEqual(finished["status"], "completed")
        self.assertEqual(finished["returncode"], 0)
        self.assertEqual(finished["results"], {"accuracy": .9})
        self.assertIsNone(benchmark.log_handle)
        self.assertEqual(json.loads((benchmark.output / "benchmark.json").read_text()), finished)


class ValidationConfigYAMLTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.config_dir = self.root / "configs"

    def write_config(self, value, name="validation.yaml"):
        self.config_dir.mkdir(parents=True, exist_ok=True)
        path = self.config_dir / name
        path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
        return path

    def test_relative_paths_resolve_against_yaml_parent_for_bare_and_wrapped_configs(self):
        absolute = self.root / "absolute" / "retention.jsonl"
        value = {"validation": {
            "datasets": [
                {"name": "target", "path": "../data/target.jsonl", "role": "target", "kind": "cpt"},
                {"name": "retention", "path": str(absolute), "role": "retention"},
            ],
            "quick": {"max_tokens": 128},
            "benchmark": {
                "backend": "command",
                "training_paths": ["../data/train"],
                "dataset_paths": ["../data/benchmark"],
            },
        }}
        wrapped_path = self.write_config(value)
        bare_path = self.write_config(value["validation"], name="bare.yaml")
        wrapped = load_validation_config(wrapped_path)
        bare = load_validation_config(bare_path)

        self.assertEqual(wrapped.to_dict(), bare.to_dict())
        self.assertEqual(wrapped.datasets[0].path.resolve(), (self.root / "data/target.jsonl").resolve())
        self.assertEqual(wrapped.datasets[1].path, absolute)
        self.assertEqual(wrapped.benchmark.training_paths[0].resolve(),
                         (self.root / "data/train").resolve())
        self.assertEqual(wrapped.benchmark.dataset_paths[0].resolve(),
                         (self.root / "data/benchmark").resolve())

    def test_relative_config_path_is_stored_as_absolute_effective_paths(self):
        path = self.write_config({
            "datasets": [{"name": "target", "path": "../data/target.jsonl", "role": "target"}],
            "benchmark": {"backend": "command", "training_paths": ["../data/train"]},
        })
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            config = load_validation_config(Path("configs") / path.name)
        finally:
            os.chdir(previous)
        self.assertTrue(config.datasets[0].path.is_absolute())
        self.assertEqual(config.datasets[0].path, (self.root / "data/target.jsonl").resolve())
        self.assertEqual(config.benchmark.training_paths[0], (self.root / "data/train").resolve())

    def test_max_length_is_part_of_dataset_identity(self):
        rows = [example(2)]
        first = ValidationDataset("target", rows, kind="cpt", source_fingerprint="source",
                                  role="target", max_length=8)
        second = ValidationDataset("target", rows, kind="cpt", source_fingerprint="source",
                                   role="target", max_length=16)
        self.assertNotEqual(first.fingerprint, second.fingerprint)

    def test_benchmark_path_fields_reject_scalar_strings(self):
        for key in ("training_paths", "dataset_paths"):
            with self.subTest(key=key):
                path = self.write_config({
                    "datasets": [{"name": "target", "path": "target.jsonl", "role": "target"}],
                    "benchmark": {"backend": "command", key: "../data/train"},
                }, name=f"{key}.yaml")
                with self.assertRaisesRegex(ValueError, "must be a list of paths"):
                    load_validation_config(path)


if __name__ == "__main__":
    unittest.main()
