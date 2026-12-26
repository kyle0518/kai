"""Stateful orchestration for baseline, quick, full and final validation."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

from .distributed import ValidationDistribution
from .executor import ValidationExecutor
from .metrics import SCORING_VERSION, ValidationResult, comparable, relative_delta
from .monitoring import assess
from .report import publish_result, render_validation
from .sampling import select_validation
from .scheduler import AdaptiveValidationScheduler
from .selection import evaluate as select_checkpoint
from .selection import metric_value


@dataclass
class ValidationRun:
    result: ValidationResult
    issues: list
    text: str


class ValidationEngine:
    def __init__(self, config, datasets, *, model=None, pad=None, device=None, loss_fn=None,
                 distribution=None, output=None, state=None, quick_steps=None, full_steps=None,
                 batch_size=None, schedule_explicit=False):
        self.config = config
        self.datasets = datasets
        self.output = Path(output) if output is not None else None
        self.distribution = distribution or ValidationDistribution(device=device)
        self.executor = ValidationExecutor(model, pad, device, config, distribution=self.distribution,
                                           loss_fn=loss_fn) if model is not None else None
        self.batch_size = batch_size
        self.quick_selections = {name: self._selection(dataset, "quick") for name, dataset in datasets.items()}
        self.full_selections = {name: self._selection(dataset, "full") for name, dataset in datasets.items()}
        self.fingerprint = self._fingerprint()
        state = state or {}
        if state.get("fingerprint") and state["fingerprint"] != self.fingerprint:
            raise ValueError("Validation configuration or dataset fingerprint changed; cannot compare or resume")
        self.baselines = {level: ValidationResult.from_dict(value) if value else None
                          for level, value in state.get("baselines", {}).items()
                          if level in ("quick", "full")}
        self.history = [ValidationResult.from_dict(value) for value in state.get("history", [])]
        self.last_quick = next((item for item in reversed(self.history) if item.level == "quick"), None)
        self.benchmarks = dict(state.get("benchmarks", {}))
        saved_scheduler = state.get("scheduler")
        if saved_scheduler is None:
            self.scheduler = AdaptiveValidationScheduler.from_config(
                config, quick_steps=quick_steps, full_steps=full_steps)
        else:
            self.scheduler = AdaptiveValidationScheduler.from_dict(saved_scheduler)
            if schedule_explicit:
                # Omitting --eval-every on resume preserves the saved cadence.
                # An explicit N/auto/0 is a deliberate policy override; auto
                # clears old fixed intervals and restores adaptive scheduling.
                self.scheduler.explicit_quick_steps = quick_steps
                self.scheduler.explicit_full_steps = full_steps
        raw_tokens_seen = state.get("tokens_seen", 0)
        if type(raw_tokens_seen) is not int or raw_tokens_seen < 0:
            raise ValueError("Invalid validation tokens_seen state")
        self.tokens_seen = raw_tokens_seen
        self.best_score = state.get("best_score")
        self.best_step = state.get("best_step")
        if self.best_score is not None and (isinstance(self.best_score, bool)
                or not isinstance(self.best_score, (int, float)) or not math.isfinite(self.best_score)):
            raise ValueError("Invalid validation best_score state")
        if self.best_step is not None and (type(self.best_step) is not int or self.best_step < 0):
            raise ValueError("Invalid validation best_step state")
        self.best_result = ValidationResult.from_dict(state["best_result"]) if state.get("best_result") else None
        if self.best_result is not None and self.best_result.level != "full":
            raise ValueError("Best validation result must be Full")
        if (self.best_score is None) != (self.best_step is None) \
                or (self.best_result is None) != (self.best_score is None):
            raise ValueError("Incomplete validation best-checkpoint state")
        if self.best_result is not None:
            if self.best_result.step != self.best_step:
                raise ValueError("Best validation result step does not match best_step")
            if self.config.selection is None:
                raise ValueError("Best validation state requires validation.selection")
            try:
                expected_score = metric_value(
                    self.best_result.datasets[self.config.selection.objective], self.config.selection.metric)
            except (KeyError, ValueError) as error:
                raise ValueError("Best validation result is missing its selection objective") from error
            if not math.isfinite(expected_score) or expected_score != self.best_score:
                raise ValueError("Best validation result score does not match best_score")

    def _selection(self, dataset, level):
        if level == "full":
            return select_validation(dataset, cap=len(dataset), seed=self.config.quick.seed,
                                     kind=f"validation:{dataset.name}:full", method="stratified")
        return select_validation(dataset, cap=self.config.quick.max_rows,
                                 max_tokens=self.config.quick.max_tokens,
                                 seed=self.config.quick.seed,
                                 kind=f"validation:{dataset.name}:quick",
                                 method=self.config.quick.method)

    def _fingerprint(self):
        value = {"config": self.config.to_dict(), "scoring": SCORING_VERSION,
                 "datasets": {name: {"fingerprint": dataset.fingerprint,
                                     "source": dataset.source_fingerprint,
                                     "role": dataset.role}
                              for name, dataset in self.datasets.items()}}
        return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def state_dict(self):
        return {"format": "kai-validation-state-v1", "fingerprint": self.fingerprint,
                "tokens_seen": self.tokens_seen,
                "baselines": {level: value.to_dict() if value else None
                              for level, value in self.baselines.items()},
                "history": [value.to_dict() for value in self.history],
                "scheduler": self.scheduler.to_dict(), "benchmarks": self.benchmarks,
                "best_score": self.best_score, "best_step": self.best_step,
                "best_result": self.best_result.to_dict() if self.best_result else None}

    def advance(self, tokens):
        if type(tokens) is not int or tokens < 0:
            raise ValueError("tokens_seen increment must be a non-negative integer")
        self.tokens_seen += tokens

    def observe_update(self, seconds, tokens):
        self.scheduler.observe_update(seconds, tokens)

    def run(self, level, *, step, budget=None, train_loss=None, publish=True):
        if level not in ("quick", "full"):
            raise ValueError("validation level must be quick or full")
        if self.executor is None:
            raise RuntimeError("ValidationEngine has no model executor")
        selections = self.quick_selections if level == "quick" else self.full_selections
        results = self.executor.run_all(self.datasets, selections, level=level, step=step,
                                        tokens_seen=self.tokens_seen, batch_size=self.batch_size,
                                        budget=budget)
        seconds = sum(item.metrics.seconds for item in results.values())
        result = ValidationResult(level, step, self.tokens_seen, results, seconds, True)
        baseline = self.baselines.get(level)
        issues = assess(self.config, baseline, result, history=self.history, train_loss=train_loss)
        # Only a complete result reaches history, reports, scheduler or best selection.
        self.history.append(result)
        if baseline is None:
            self.baselines[level] = result
            # The baseline is the scheduling origin; without this, a resumed
            # absolute tokens_seen value could make the first update look due.
            self.scheduler.mark(level, step, self.tokens_seen)
        self.scheduler.observe_validation(level, seconds, result.total_tokens)
        if level == "quick":
            self.last_quick = result
            if any(issue.severity == "WARN" for issue in issues):
                # Urgency above one shortens the Quick interval. Decay after a
                # clean run instead of leaving monitoring permanently sparse.
                self.scheduler.urgency = min(2., max(1., self.scheduler.urgency) * 1.25)
            else:
                self.scheduler.urgency = 1. + .5 * (self.scheduler.urgency - 1.)
        text = render_validation(result, baseline, retention_warn=self.config.monitoring.degradation_warn)
        if publish and self.output is not None:
            publication_error = None
            try:
                if self.distribution.rank == 0:
                    publish_result(self.output, result, baseline,
                                   retention_warn=self.config.monitoring.degradation_warn)
                    from .report import atomic_json

                    atomic_json(self.output / "validation-history.json",
                                [item.to_dict() for item in self.history])
            except Exception as error:
                publication_error = error
            # Rank 0 owns the files, but every rank must leave run() together.
            # Otherwise peers can enter the next training/checkpoint collective
            # while rank 0 is aborting, turning a disk error into a hang.
            message = self.distribution.synchronize_error(publication_error)
            if message is not None:
                if publication_error is not None and self.distribution.world_size <= 1:
                    raise publication_error
                raise RuntimeError(f"Validation publication failed: {message}")
        return ValidationRun(result, issues, text)

    def baseline(self, *, step, budget=None, train_loss=None):
        level = "full" if self.config.baseline_full else "quick"
        return self.run(level, step=step, budget=budget, train_loss=train_loss)

    def due(self, level, *, step, remaining_tokens=None, tokens_to_checkpoint=None):
        return self.scheduler.due(level, step, self.tokens_seen,
                                  remaining_tokens=remaining_tokens,
                                  tokens_to_checkpoint=tokens_to_checkpoint)

    def mark(self, level, *, step):
        self.scheduler.mark(level, step, self.tokens_seen)

    def quick_requests_full(self):
        """Trigger an early full run from comparable quick-loss movement."""
        if self.last_quick is None or self.config.quick.full_after_improvement is None \
                and self.config.quick.full_after_degradation is None:
            return False
        baseline = self.baselines.get("quick")
        if baseline is None or baseline.step == self.last_quick.step:
            return False
        target = self.config.target
        current, previous = self.last_quick.datasets[target], baseline.datasets[target]
        if not comparable(previous, current):
            return False
        delta = relative_delta(previous.loss, current.loss)
        improvement = self.config.quick.full_after_improvement
        degradation = self.config.quick.full_after_degradation
        return bool((improvement is not None and delta <= -improvement)
                    or (degradation is not None and delta >= degradation))

    def latest(self, level):
        return next((item for item in reversed(self.history) if item.level == level), None)

    def result_at(self, level, step):
        return next((item for item in reversed(self.history)
                     if item.level == level and item.step == step), None)

    def selection_decision(self, result, best_score=None):
        if self.config.selection is None:
            raise ValueError("validation.selection is required for best-checkpoint selection")
        return select_checkpoint(self.config.selection, self.baselines.get("full"), result,
                                 self.best_score if best_score is None else best_score)

    def commit_best(self, result, score):
        if self.config.selection is None:
            raise ValueError("Best checkpoint requires validation.selection")
        if result.level != "full" or not result.complete or isinstance(score, bool) \
                or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError("Best checkpoint requires a complete Full result and finite score")
        if type(result.step) is not int or result.step < 0 or not result.datasets \
                or any(item.level != "full" or item.step != result.step or item.metrics.valid_tokens <= 0
                       or not math.isfinite(item.loss) for item in result.datasets.values()):
            raise ValueError("Best checkpoint requires finite, aligned Full dataset metrics")
        self.best_score, self.best_step, self.best_result = float(score), result.step, result

    def record_benchmark(self, name, value):
        if not isinstance(value, dict) or not math.isfinite(float(value.get("score", math.nan))):
            raise ValueError("Benchmark results need a finite score")
        self.benchmarks[name] = value


__all__ = ["ValidationEngine", "ValidationRun"]
