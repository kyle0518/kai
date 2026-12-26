"""Configuration for opt-in multi-level and multi-dataset validation.

The legacy trainer flags (``--validation-windows`` and ``--eval-every``) remain
valid.  This module only describes the richer, YAML-driven validation flow.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Mapping


LEVELS = ("quick", "full")
ROLES = ("target", "retention")


def _mapping(value, name):
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return dict(value)


def _positive_int(value, name, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _ratio(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return float(value)


def _boolean(value, name):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _batch_size(value, name="validation.batch_size"):
    if value == "auto":
        return value
    return _positive_int(value, name)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    path: Path
    role: str = "retention"
    kind: str | None = None
    file: str | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("validation dataset name must be a non-empty string")
        if self.role not in ROLES:
            raise ValueError(f"validation dataset role must be one of {', '.join(ROLES)}")
        if self.kind not in (None, "cpt", "sft"):
            raise ValueError("validation dataset kind must be cpt or sft")
        if self.file is not None and (not isinstance(self.file, str) or Path(self.file).name != self.file):
            raise ValueError("validation dataset file must be a file name, not a path")
        object.__setattr__(self, "path", Path(self.path).expanduser())

    @classmethod
    def from_mapping(cls, value):
        value = _mapping(value, "validation dataset")
        unknown = set(value) - {"name", "path", "role", "kind", "file"}
        if unknown:
            raise ValueError(f"unknown validation dataset fields: {', '.join(sorted(unknown))}")
        if not value.get("name") or not value.get("path"):
            raise ValueError("validation datasets require name and path")
        return cls(name=value["name"], path=Path(value["path"]), role=value.get("role", "retention"),
                   kind=value.get("kind"), file=value.get("file"))


@dataclass(frozen=True)
class QuickConfig:
    max_rows: int | None = 128
    max_tokens: int | None = None
    method: str = "stratified"
    seed: int | str = 42
    full_after_improvement: float | None = None
    full_after_degradation: float | None = None

    def __post_init__(self):
        if self.max_rows is not None:
            _positive_int(self.max_rows, "validation.quick.max_rows")
        if self.max_tokens is not None:
            _positive_int(self.max_tokens, "validation.quick.max_tokens")
        if self.max_rows is None and self.max_tokens is None:
            raise ValueError("validation.quick needs max_rows or max_tokens")
        if self.method not in ("stratified", "prefix"):
            raise ValueError("validation.quick.method must be stratified or prefix")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, str)):
            raise ValueError("validation.quick.seed must be an integer or string")
        for name in ("full_after_improvement", "full_after_degradation"):
            value = getattr(self, name)
            if value is not None:
                _ratio(value, f"validation.quick.{name}")

    @classmethod
    def from_mapping(cls, value):
        value = _mapping(value, "validation.quick")
        unknown = set(value) - {"max_rows", "max_tokens", "method", "seed",
                                "full_after_improvement", "full_after_degradation"}
        if unknown:
            raise ValueError(f"unknown validation.quick fields: {', '.join(sorted(unknown))}")
        return cls(**value)


@dataclass(frozen=True)
class SchedulerConfig:
    mode: str = "auto"
    basis: str = "tokens"
    quick_budget: float = .03
    full_budget: float = .02
    min_quick_tokens: int = 1
    min_full_tokens: int = 1
    checkpoint_aware: bool = True

    def __post_init__(self):
        if self.mode not in ("auto", "off"):
            raise ValueError("validation.scheduler.mode must be auto or off")
        if self.basis not in ("steps", "tokens"):
            raise ValueError("validation.scheduler.basis must be steps or tokens")
        _ratio(self.quick_budget, "validation.scheduler.quick_budget")
        _ratio(self.full_budget, "validation.scheduler.full_budget")
        _positive_int(self.min_quick_tokens, "validation.scheduler.min_quick_tokens")
        _positive_int(self.min_full_tokens, "validation.scheduler.min_full_tokens")
        _boolean(self.checkpoint_aware, "validation.scheduler.checkpoint_aware")

    @classmethod
    def from_mapping(cls, value):
        value = _mapping(value, "validation.scheduler")
        unknown = set(value) - {"mode", "basis", "quick_budget", "full_budget", "min_quick_tokens",
                                "min_full_tokens", "checkpoint_aware"}
        if unknown:
            raise ValueError(f"unknown validation.scheduler fields: {', '.join(sorted(unknown))}")
        return cls(**value)


@dataclass(frozen=True)
class SelectionConfig:
    objective: str
    metric: str = "loss"
    mode: str = "min"
    constraints: Mapping[str, Mapping[str, float]] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.objective, str) or not self.objective:
            raise ValueError("validation.selection.objective must name a dataset")
        if self.metric not in ("loss", "perplexity"):
            raise ValueError("validation.selection.metric must be loss or perplexity")
        if self.mode not in ("min", "max"):
            raise ValueError("validation.selection.mode must be min or max")
        normalized = {}
        for name, constraint in _mapping(self.constraints, "validation.selection.constraints").items():
            constraint = _mapping(constraint, f"selection constraint {name}")
            unknown = set(constraint) - {"max_relative_increase", "max_absolute_increase"}
            if unknown:
                raise ValueError(f"unknown selection constraint fields: {', '.join(sorted(unknown))}")
            if not constraint:
                raise ValueError(f"selection constraint {name} is empty")
            checked = {}
            for key, value in constraint.items():
                if key == "max_relative_increase":
                    _ratio(value, f"selection.constraints.{name}.{key}")
                else:
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                        raise ValueError(f"selection.constraints.{name}.{key} must be finite")
                    if value < 0:
                        raise ValueError(f"selection.constraints.{name}.{key} must be non-negative")
                checked[key] = float(value)
            normalized[name] = checked
        object.__setattr__(self, "constraints", normalized)

    @classmethod
    def from_mapping(cls, value):
        value = _mapping(value, "validation.selection")
        unknown = set(value) - {"objective", "metric", "mode", "constraints"}
        if unknown:
            raise ValueError(f"unknown validation.selection fields: {', '.join(sorted(unknown))}")
        if not value.get("objective"):
            raise ValueError("validation.selection.objective is required")
        return cls(**value)


@dataclass(frozen=True)
class MonitoringConfig:
    degradation_warn: float = .05
    degradation_info: float = .01
    overfit_gap: float = .10
    stagnation_window: int = 5
    stagnation_relative: float = .005

    def __post_init__(self):
        for name in ("degradation_warn", "degradation_info", "overfit_gap", "stagnation_relative"):
            _ratio(getattr(self, name), f"validation.monitoring.{name}")
        _positive_int(self.stagnation_window, "validation.monitoring.stagnation_window")

    @classmethod
    def from_mapping(cls, value):
        value = _mapping(value, "validation.monitoring")
        unknown = set(value) - {"degradation_warn", "degradation_info", "overfit_gap",
                                "stagnation_window", "stagnation_relative"}
        if unknown:
            raise ValueError(f"unknown validation.monitoring fields: {', '.join(sorted(unknown))}")
        return cls(**value)


@dataclass(frozen=True)
class BenchmarkConfig:
    backend: str = "lm_eval"
    tasks: tuple[str, ...] = ()
    batch_size: int | str = "auto"
    run_at_end: bool = True
    asynchronous: bool = True
    gpu: int | None = None
    training_paths: tuple[Path, ...] = ()
    dataset_paths: tuple[Path, ...] = ()
    num_fewshot: int = 0
    output_name: str = "benchmark"

    def __post_init__(self):
        if self.backend not in ("lm_eval", "command"):
            raise ValueError("validation.benchmark.backend must be lm_eval or command")
        if not isinstance(self.tasks, (list, tuple)) or any(not isinstance(x, str) or not x for x in self.tasks):
            raise ValueError("validation.benchmark.tasks must be a list of non-empty strings")
        object.__setattr__(self, "tasks", tuple(self.tasks))
        _batch_size(self.batch_size, "validation.benchmark.batch_size")
        _boolean(self.run_at_end, "validation.benchmark.run_at_end")
        _boolean(self.asynchronous, "validation.benchmark.asynchronous")
        if self.gpu is not None:
            _positive_int(self.gpu, "validation.benchmark.gpu", allow_zero=True)
        if isinstance(self.num_fewshot, bool) or not isinstance(self.num_fewshot, int) or self.num_fewshot < 0:
            raise ValueError("validation.benchmark.num_fewshot must be non-negative")
        if not isinstance(self.output_name, str) or self.output_name in (".", "..") \
                or Path(self.output_name).name != self.output_name:
            raise ValueError("validation.benchmark.output_name must be a directory name")
        object.__setattr__(self, "training_paths", tuple(Path(p).expanduser() for p in self.training_paths))
        object.__setattr__(self, "dataset_paths", tuple(Path(p).expanduser() for p in self.dataset_paths))

    @classmethod
    def from_mapping(cls, value):
        value = _mapping(value, "validation.benchmark")
        unknown = set(value) - {"backend", "tasks", "batch_size", "run_at_end", "asynchronous", "gpu",
                                "training_paths", "dataset_paths", "num_fewshot", "output_name"}
        if unknown:
            raise ValueError(f"unknown validation.benchmark fields: {', '.join(sorted(unknown))}")
        if "tasks" in value:
            if not isinstance(value["tasks"], (list, tuple)):
                raise ValueError("validation.benchmark.tasks must be a list of non-empty strings")
            value["tasks"] = tuple(value["tasks"])
        for key in ("training_paths", "dataset_paths"):
            if key in value:
                if isinstance(value[key], (str, bytes)) or not isinstance(value[key], (list, tuple)):
                    raise ValueError(f"validation.benchmark.{key} must be a list of paths")
                value[key] = tuple(Path(p) for p in value[key])
        return cls(**value)


@dataclass(frozen=True)
class ValidationConfig:
    datasets: tuple[DatasetSpec, ...]
    quick: QuickConfig = field(default_factory=QuickConfig)
    batch_size: int | str = "auto"
    token_budget: int | None = None
    inference_mode: bool = True
    length_bucketing: bool = True
    padding_free: bool = False
    chunked_ce: bool = False
    chunked_ce_tokens: int = 512
    selective_logits: bool = True
    token_cache: bool = True
    baseline_full: bool = True
    final_full: bool = True
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    selection: SelectionConfig | None = None
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    benchmark: BenchmarkConfig | None = None

    def __post_init__(self):
        if not self.datasets or any(not isinstance(item, DatasetSpec) for item in self.datasets):
            raise ValueError("validation.datasets must contain at least one dataset")
        names = [item.name for item in self.datasets]
        if len(names) != len(set(names)):
            raise ValueError("validation dataset names must be unique")
        if not any(item.role == "target" for item in self.datasets):
            raise ValueError("validation.datasets needs at least one target dataset")
        _batch_size(self.batch_size)
        if self.token_budget is not None:
            _positive_int(self.token_budget, "validation.token_budget")
        for name in ("inference_mode", "length_bucketing", "padding_free", "chunked_ce",
                     "selective_logits", "token_cache", "baseline_full", "final_full"):
            _boolean(getattr(self, name), f"validation.{name}")
        _positive_int(self.chunked_ce_tokens, "validation.chunked_ce_tokens")
        if self.selection is not None and self.selection.objective not in names:
            raise ValueError("validation.selection.objective is not a configured dataset")
        if self.selection is not None and any(name not in names for name in self.selection.constraints):
            raise ValueError("validation.selection constraint names an unconfigured dataset")
        if not self.baseline_full and self.selection is not None and self.selection.constraints:
            raise ValueError("retention constraints require validation.baseline_full: true")
        if self.benchmark is not None and self.benchmark.backend == "lm_eval" and not self.benchmark.tasks:
            raise ValueError("lm_eval benchmark requires at least one task")

    @property
    def target(self):
        return next(item.name for item in self.datasets if item.role == "target")

    @classmethod
    def from_mapping(cls, value):
        value = _mapping(value, "validation")
        unknown = set(value) - {"datasets", "quick", "batch_size", "token_budget", "inference_mode",
                                "length_bucketing", "padding_free", "chunked_ce", "chunked_ce_tokens",
                                "selective_logits", "token_cache", "baseline_full", "final_full",
                                "scheduler", "selection", "monitoring", "benchmark", "default_kind"}
        if unknown:
            raise ValueError(f"unknown validation fields: {', '.join(sorted(unknown))}")
        raw_datasets = value.get("datasets")
        if not isinstance(raw_datasets, list) or not raw_datasets:
            raise ValueError("validation.datasets must be a non-empty list")
        datasets = []
        default_kind = value.get("default_kind")
        if default_kind not in (None, "cpt", "sft"):
            raise ValueError("validation.default_kind must be cpt or sft")
        for raw in raw_datasets:
            spec = DatasetSpec.from_mapping(raw)
            if spec.kind is None and default_kind is not None:
                spec = DatasetSpec(spec.name, spec.path, spec.role, default_kind, spec.file)
            datasets.append(spec)
        if "selection" not in value:
            target = next(item.name for item in datasets if item.role == "target")
            value["selection"] = {"objective": target}
        return cls(datasets=tuple(datasets),
                   quick=QuickConfig.from_mapping(value.get("quick")),
                   batch_size=value.get("batch_size", "auto"),
                   token_budget=value.get("token_budget"),
                   inference_mode=value.get("inference_mode", True),
                   length_bucketing=value.get("length_bucketing", True),
                   padding_free=value.get("padding_free", False),
                   chunked_ce=value.get("chunked_ce", False),
                   chunked_ce_tokens=value.get("chunked_ce_tokens", 512),
                   selective_logits=value.get("selective_logits", True),
                   token_cache=value.get("token_cache", True),
                   baseline_full=value.get("baseline_full", True),
                   final_full=value.get("final_full", True),
                   scheduler=SchedulerConfig.from_mapping(value.get("scheduler")),
                   selection=SelectionConfig.from_mapping(value["selection"]) if value.get("selection") else None,
                   monitoring=MonitoringConfig.from_mapping(value.get("monitoring")),
                   benchmark=BenchmarkConfig.from_mapping(value["benchmark"]) if value.get("benchmark") else None)

    def to_dict(self):
        def dataset(item):
            return {"name": item.name, "path": str(item.path), "role": item.role,
                    **({"kind": item.kind} if item.kind else {}),
                    **({"file": item.file} if item.file else {})}
        result = {"datasets": [dataset(item) for item in self.datasets],
                  "quick": {"max_rows": self.quick.max_rows, "max_tokens": self.quick.max_tokens,
                            "method": self.quick.method, "seed": self.quick.seed,
                            "full_after_improvement": self.quick.full_after_improvement,
                            "full_after_degradation": self.quick.full_after_degradation},
                  "batch_size": self.batch_size, "token_budget": self.token_budget,
                  "inference_mode": self.inference_mode, "length_bucketing": self.length_bucketing,
                  "padding_free": self.padding_free, "chunked_ce": self.chunked_ce,
                  "chunked_ce_tokens": self.chunked_ce_tokens,
                  "selective_logits": self.selective_logits, "token_cache": self.token_cache,
                  "baseline_full": self.baseline_full, "final_full": self.final_full,
                  "scheduler": dict(mode=self.scheduler.mode, basis=self.scheduler.basis,
                                    quick_budget=self.scheduler.quick_budget, full_budget=self.scheduler.full_budget,
                                    min_quick_tokens=self.scheduler.min_quick_tokens,
                                    min_full_tokens=self.scheduler.min_full_tokens,
                                    checkpoint_aware=self.scheduler.checkpoint_aware),
                  "monitoring": dict(degradation_warn=self.monitoring.degradation_warn,
                                     degradation_info=self.monitoring.degradation_info,
                                     overfit_gap=self.monitoring.overfit_gap,
                                     stagnation_window=self.monitoring.stagnation_window,
                                     stagnation_relative=self.monitoring.stagnation_relative)}
        if self.selection:
            result["selection"] = {"objective": self.selection.objective, "metric": self.selection.metric,
                                   "mode": self.selection.mode,
                                   "constraints": {k: dict(v) for k, v in self.selection.constraints.items()}}
        if self.benchmark:
            result["benchmark"] = {"backend": self.benchmark.backend, "tasks": list(self.benchmark.tasks),
                                   "batch_size": self.benchmark.batch_size, "run_at_end": self.benchmark.run_at_end,
                                   "asynchronous": self.benchmark.asynchronous, "gpu": self.benchmark.gpu,
                                   "training_paths": [str(p) for p in self.benchmark.training_paths],
                                   "dataset_paths": [str(p) for p in self.benchmark.dataset_paths],
                                   "num_fewshot": self.benchmark.num_fewshot, "output_name": self.benchmark.output_name}
        return result


def load_validation_config(path):
    """Load a YAML file, accepting either a bare mapping or ``validation:``."""
    import yaml

    path = Path(path).expanduser().resolve()
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    value = _mapping(value, "validation config")
    if set(value) == {"validation"}:
        value = _mapping(value["validation"], "validation")
    value = dict(value)
    # YAML paths are relative to the configuration file, not the caller's cwd.
    datasets = []
    raw_datasets = value.get("datasets")
    if isinstance(raw_datasets, list):
        for raw in raw_datasets:
            raw = _mapping(raw, "validation dataset")
            if raw.get("path") is not None:
                raw["path"] = Path(raw["path"]).expanduser()
                if not raw["path"].is_absolute():
                    raw["path"] = path.parent / raw["path"]
                raw["path"] = raw["path"].resolve()
            datasets.append(raw)
        value["datasets"] = datasets
    benchmark = value.get("benchmark")
    if isinstance(benchmark, Mapping):
        benchmark = dict(benchmark)
        for key in ("training_paths", "dataset_paths"):
            if key in benchmark:
                paths = benchmark[key]
                if isinstance(paths, (str, bytes)) or not isinstance(paths, (list, tuple)):
                    raise ValueError(f"validation.benchmark.{key} must be a list of paths")
                resolved = []
                for item in paths:
                    item = Path(item).expanduser()
                    resolved.append((item if item.is_absolute() else path.parent / item).resolve())
                benchmark[key] = resolved
        value["benchmark"] = benchmark
    return ValidationConfig.from_mapping(value)


__all__ = ["DatasetSpec", "QuickConfig", "SchedulerConfig", "SelectionConfig", "MonitoringConfig",
           "BenchmarkConfig", "ValidationConfig", "load_validation_config"]
