"""Token-weighted validation metrics and comparable baseline deltas."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from statistics import linear_regression


SCORING_VERSION = "token-weighted-cross-entropy-v1"


@dataclass
class Metrics:
    loss_sum: float = 0.0
    valid_tokens: int = 0
    examples: int = 0
    seconds: float = 0.0
    peak_bytes: int = 0

    def __post_init__(self):
        if not math.isfinite(self.loss_sum):
            raise FloatingPointError("Non-finite validation loss sum")
        if type(self.valid_tokens) is not int or self.valid_tokens < 0:
            raise ValueError("valid_tokens must be a non-negative integer")
        if type(self.examples) is not int or self.examples < 0:
            raise ValueError("examples must be a non-negative integer")
        if not math.isfinite(self.seconds) or self.seconds < 0:
            raise ValueError("seconds must be finite and non-negative")
        if type(self.peak_bytes) is not int or self.peak_bytes < 0:
            raise ValueError("peak_bytes must be a non-negative integer")

    @property
    def loss(self):
        if self.valid_tokens <= 0:
            raise ValueError("Validation result has no supervised tokens")
        return self.loss_sum / self.valid_tokens

    @property
    def perplexity(self):
        value = self.loss
        return math.exp(value) if value < 709 else math.inf

    @property
    def tokens_per_second(self):
        return self.valid_tokens / self.seconds if self.seconds > 0 else None

    def add(self, other):
        return Metrics(self.loss_sum + other.loss_sum, self.valid_tokens + other.valid_tokens,
                       self.examples + other.examples, self.seconds + other.seconds,
                       max(self.peak_bytes, other.peak_bytes))

    def to_dict(self):
        result = {"loss_sum": self.loss_sum, "valid_tokens": self.valid_tokens,
                  "examples": self.examples, "seconds": self.seconds, "peak_bytes": self.peak_bytes}
        if self.valid_tokens:
            perplexity = self.perplexity
            result.update(loss=self.loss, perplexity=perplexity if math.isfinite(perplexity) else None)
        if self.seconds > 0:
            rate = self.tokens_per_second
            result["tokens_per_second"] = rate if rate is not None and math.isfinite(rate) else None
        return result

    @classmethod
    def from_dict(cls, value):
        return cls(loss_sum=value["loss_sum"], valid_tokens=value["valid_tokens"],
                   examples=value.get("examples", 0), seconds=value.get("seconds", 0.),
                   peak_bytes=value.get("peak_bytes", 0))


@dataclass(frozen=True)
class DatasetResult:
    name: str
    role: str
    level: str
    step: int
    tokens_seen: int
    fingerprint: str
    source_fingerprint: str
    selection_digest: str
    scoring_version: str
    metrics: Metrics
    selection: dict = field(default_factory=dict)

    @property
    def loss(self):
        return self.metrics.loss

    @property
    def perplexity(self):
        return self.metrics.perplexity

    def to_dict(self):
        return {"name": self.name, "role": self.role, "level": self.level, "step": self.step,
                "tokens_seen": self.tokens_seen, "fingerprint": self.fingerprint,
                "source_fingerprint": self.source_fingerprint, "selection_digest": self.selection_digest,
                "scoring_version": self.scoring_version, "metrics": self.metrics.to_dict(),
                "selection": dict(self.selection)}

    @classmethod
    def from_dict(cls, value):
        return cls(name=value["name"], role=value["role"], level=value["level"], step=value["step"],
                   tokens_seen=value.get("tokens_seen", 0), fingerprint=value["fingerprint"],
                   source_fingerprint=value["source_fingerprint"],
                   selection_digest=value["selection_digest"], scoring_version=value["scoring_version"],
                   metrics=Metrics.from_dict(value["metrics"]), selection=value.get("selection", {}))


@dataclass(frozen=True)
class ValidationResult:
    level: str
    step: int
    tokens_seen: int
    datasets: dict[str, DatasetResult]
    seconds: float
    complete: bool = True

    @property
    def target(self):
        return next((item for item in self.datasets.values() if item.role == "target"), None)

    @property
    def total_tokens(self):
        return sum(item.metrics.valid_tokens for item in self.datasets.values())

    @property
    def tokens_per_second(self):
        return self.total_tokens / self.seconds if self.seconds > 0 else None

    @property
    def peak_bytes(self):
        return max((item.metrics.peak_bytes for item in self.datasets.values()), default=0)

    def to_dict(self):
        return {"level": self.level, "step": self.step, "tokens_seen": self.tokens_seen,
                "datasets": {name: item.to_dict() for name, item in self.datasets.items()},
                "seconds": self.seconds, "complete": self.complete,
                "total_tokens": self.total_tokens,
                **({"tokens_per_second": self.tokens_per_second} if self.tokens_per_second else {}),
                "peak_bytes": self.peak_bytes}

    @classmethod
    def from_dict(cls, value):
        if not value.get("complete", False):
            raise ValueError("Incomplete validation results cannot be restored or published")
        return cls(level=value["level"], step=value["step"], tokens_seen=value.get("tokens_seen", 0),
                   datasets={name: DatasetResult.from_dict(item) for name, item in value["datasets"].items()},
                   seconds=value.get("seconds", 0.), complete=True)


def comparable(baseline, current):
    return (baseline is not None and baseline.level == current.level
            and baseline.role == current.role
            and baseline.fingerprint == current.fingerprint
            and baseline.source_fingerprint == current.source_fingerprint
            and baseline.selection_digest == current.selection_digest
            and baseline.scoring_version == current.scoring_version)


def relative_delta(baseline, current):
    if baseline == 0:
        return 0.0 if current == 0 else math.inf
    return (current - baseline) / abs(baseline)


def compare(baseline, current):
    """Return comparable per-dataset deltas; incomparable rows are omitted."""
    rows = {}
    for name, item in current.datasets.items():
        previous = baseline.datasets.get(name) if baseline else None
        if previous is None or not comparable(previous, item):
            continue
        rows[name] = {"baseline": previous.loss, "current": item.loss,
                      "delta": relative_delta(previous.loss, item.loss),
                      "baseline_perplexity": previous.perplexity,
                      "current_perplexity": item.perplexity}
    return rows


def loss_trend(values):
    """Least-squares relative change per observation over a finite loss history."""
    values = [float(value) for value in values if math.isfinite(value)]
    if len(values) < 2:
        return None
    slope = linear_regression(range(len(values)), values).slope
    scale = max(abs(sum(values) / len(values)), 1e-12)
    return slope / scale


def reduce_metrics(local, *, group=None, device=None):
    """All-reduce sums, never rank means: global loss = sum(loss sums)/sum(tokens)."""
    if group is None:
        return local
    import torch
    import torch.distributed as dist

    values = torch.tensor([local.loss_sum, local.valid_tokens, local.examples, local.seconds,
                           local.peak_bytes], dtype=torch.float64, device=device)
    dist.all_reduce(values, op=dist.ReduceOp.SUM, group=group)
    # Duration and peak memory describe the slowest/largest worker, not their sum.
    timing = torch.tensor([local.seconds, local.peak_bytes], dtype=torch.float64, device=device)
    dist.all_reduce(timing, op=dist.ReduceOp.MAX, group=group)
    return Metrics(float(values[0]), int(values[1].item()), int(values[2].item()),
                   float(timing[0]), int(timing[1].item()))


__all__ = ["SCORING_VERSION", "Metrics", "DatasetResult", "ValidationResult", "comparable",
           "relative_delta", "compare", "loss_trend", "reduce_metrics"]
