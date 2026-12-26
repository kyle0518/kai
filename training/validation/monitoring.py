"""Read-only training quality monitoring.

Monitoring never changes LR, early-stops training, or rejects a checkpoint.
Those actions require explicit user policy outside this module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from .metrics import comparable, loss_trend, relative_delta


@dataclass(frozen=True)
class Issue:
    severity: str
    code: str
    message: str
    dataset: str | None = None
    value: float | None = None

    def to_dict(self):
        return asdict(self)


def assess(config, baseline, current, *, history=(), train_loss=None):
    issues = []
    if current is None or not current.complete:
        return [Issue("CRITICAL", "invalid_validation", "Validation did not complete; no score was published")]
    if baseline is None:
        return issues
    for name, item in current.datasets.items():
        previous = baseline.datasets.get(name)
        if previous is None or not comparable(previous, item):
            issues.append(Issue("INFO", "baseline_unavailable",
                                f"No comparable baseline for {name}; delta was not computed", name))
            continue
        if not math.isfinite(item.loss) or not math.isfinite(previous.loss):
            issues.append(Issue("CRITICAL", "non_finite_loss", f"Non-finite validation loss for {name}", name))
            continue
        threshold = config.monitoring
        if train_loss is not None and math.isfinite(train_loss):
            gap = (item.loss - train_loss) / max(abs(train_loss), 1e-12)
            if gap > threshold.overfit_gap:
                issues.append(Issue("WARN", "train_validation_gap",
                                    f"{name} train-validation gap is {gap:.1%}", name, gap))
        delta = relative_delta(previous.loss, item.loss)
        if delta > threshold.degradation_warn:
            severity = "WARN"
        elif delta > threshold.degradation_info:
            severity = "INFO"
        elif delta < -threshold.degradation_info:
            severity = "INFO"
        else:
            continue
        code = "retention_degradation" if item.role == "retention" else "target_change"
        change = f"{delta:+.1%}" if math.isfinite(delta) else "n/a"
        issues.append(Issue(severity, code,
                            f"{name} validation loss {change} versus baseline", name,
                            delta if math.isfinite(delta) else None))
    target = current.datasets.get(config.target)
    values = [row.datasets[config.target].loss for row in history
              if row.complete and row.level == current.level and config.target in row.datasets
              and target is not None and comparable(target, row.datasets[config.target])
              and math.isfinite(row.datasets[config.target].loss)]
    window = config.monitoring.stagnation_window
    if len(values) >= window:
        trend = loss_trend(values[-window:])
        if trend is not None and abs(trend) <= config.monitoring.stagnation_relative:
            issues.append(Issue("WARN", "convergence_stagnation",
                                f"Target validation loss trend is flat over {window} runs",
                                config.target, trend))
    return issues


__all__ = ["Issue", "assess"]
