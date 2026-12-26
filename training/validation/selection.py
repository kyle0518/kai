"""Multi-objective best-checkpoint selection with retention constraints."""
from __future__ import annotations

from dataclasses import dataclass
import math

from .metrics import comparable, relative_delta


@dataclass(frozen=True)
class SelectionDecision:
    eligible: bool
    improved: bool
    score: float | None
    reason: str
    violations: dict[str, float]


def metric_value(result, metric):
    return result.loss if metric == "loss" else result.perplexity


def _exceeds(value, limit):
    return value > limit and not math.isclose(value, limit, rel_tol=1e-12, abs_tol=1e-12)


def evaluate(config, baseline, current, best_score=None):
    """Evaluate only complete, protocol-comparable Full validation results.

    A candidate must contain the same datasets as its Full baseline. Missing,
    incomplete, NaN/Inf or changed-protocol results are ineligible. A Quick-only
    baseline can still select an unconstrained first Full result; retention
    constraints always require a complete Full baseline.
    """
    if not current.complete or current.level != "full":
        return SelectionDecision(False, False, None, "missing_complete_full_result", {})
    if baseline is not None and baseline.level != "full":
        if config.constraints:
            return SelectionDecision(False, False, None, "missing_complete_baseline", {})
        baseline = None
    names = set(current.datasets)
    required = {config.objective, *config.constraints}
    if not required <= names:
        return SelectionDecision(False, False, None, "missing_dataset", {})
    if baseline is None:
        if config.constraints:
            return SelectionDecision(False, False, None, "missing_complete_baseline", {})
        score = metric_value(current.datasets[config.objective], config.metric)
        if not math.isfinite(score):
            return SelectionDecision(False, False, None, "non_finite_metric", {})
        if best_score is None:
            return SelectionDecision(True, True, score, "first_eligible", {})
        if not math.isfinite(best_score):
            return SelectionDecision(False, False, None, "non_finite_metric", {})
        improved = score < best_score if config.mode == "min" else score > best_score
        return SelectionDecision(True, improved, score, "improved" if improved else "not_improved", {})
    if not baseline.complete or baseline.level != "full":
        return SelectionDecision(False, False, None, "missing_complete_baseline", {})
    if names != set(baseline.datasets):
        return SelectionDecision(False, False, None, "missing_dataset", {})
    for name in required:
        item, previous = current.datasets[name], baseline.datasets.get(name)
        if previous is None or not comparable(previous, item):
            return SelectionDecision(False, False, None, "incomparable_protocol", {})
        if not math.isfinite(item.loss) or not math.isfinite(previous.loss):
            return SelectionDecision(False, False, None, "non_finite_metric", {})

    violations = {}
    for name, constraint in config.constraints.items():
        item, previous = current.datasets[name], baseline.datasets[name]
        increase = relative_delta(previous.loss, item.loss)
        limit = constraint.get("max_relative_increase")
        if limit is not None and _exceeds(increase, limit):
            violations[name] = increase
        absolute = constraint.get("max_absolute_increase")
        if absolute is not None and _exceeds(item.loss - previous.loss, absolute):
            violations[name] = max(violations.get(name, -math.inf), item.loss - previous.loss)
    if violations:
        return SelectionDecision(False, False, None, "quality_constraints", violations)

    score = metric_value(current.datasets[config.objective], config.metric)
    if not math.isfinite(score):
        return SelectionDecision(False, False, None, "non_finite_metric", {})
    if best_score is None:
        return SelectionDecision(True, True, score, "first_eligible", {})
    if not math.isfinite(best_score):
        return SelectionDecision(False, False, None, "non_finite_metric", {})
    improved = score < best_score if config.mode == "min" else score > best_score
    return SelectionDecision(True, improved, score, "improved" if improved else "not_improved", {})


__all__ = ["SelectionDecision", "metric_value", "evaluate"]
