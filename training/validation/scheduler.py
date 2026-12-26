"""Token-aware adaptive validation scheduling with explicit cost budgets."""
from __future__ import annotations

from dataclasses import dataclass, field
import math


DEFAULT_INTERVAL = 50


def _positive(value, default):
    return value if isinstance(value, (int, float)) and math.isfinite(value) and value > 0 else default


@dataclass
class AdaptiveValidationScheduler:
    quick_budget: float = .03
    full_budget: float = .02
    basis: str = "tokens"
    mode: str = "auto"
    min_quick_tokens: int = 1
    min_full_tokens: int = 1
    checkpoint_aware: bool = True
    explicit_quick_steps: int | None = None
    explicit_full_steps: int | None = None
    last_quick_step: int = 0
    last_full_step: int = 0
    last_quick_tokens: int = 0
    last_full_tokens: int = 0
    update_seconds_ema: float | None = None
    update_tokens_ema: float | None = None
    quick_seconds_ema: float | None = None
    full_seconds_ema: float | None = None
    urgency: float = 1.0
    state: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.basis not in ("steps", "tokens"):
            raise ValueError("scheduler basis must be steps or tokens")
        if self.mode not in ("auto", "off"):
            raise ValueError("scheduler mode must be auto or off")
        for name in ("quick_budget", "full_budget"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"scheduler {name} must be finite and in [0, 1]")
        for name in ("min_quick_tokens", "min_full_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"scheduler {name} must be a positive integer")
        if not isinstance(self.checkpoint_aware, bool):
            raise ValueError("scheduler checkpoint_aware must be a boolean")
        for name in ("explicit_quick_steps", "explicit_full_steps"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"scheduler {name} must be a non-negative integer or None")
        for name in ("last_quick_step", "last_full_step", "last_quick_tokens", "last_full_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"scheduler {name} must be a non-negative integer")
        for name in ("update_seconds_ema", "update_tokens_ema", "quick_seconds_ema", "full_seconds_ema"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value) or value < 0):
                raise ValueError(f"scheduler {name} must be finite and non-negative or None")
        if isinstance(self.urgency, bool) or not isinstance(self.urgency, (int, float)) \
                or not math.isfinite(self.urgency) or self.urgency < 0:
            raise ValueError("scheduler urgency must be finite and non-negative")
        if not isinstance(self.state, dict):
            raise ValueError("scheduler state must be a mapping")

    @classmethod
    def from_config(cls, config, *, quick_steps=None, full_steps=None):
        return cls(quick_budget=config.scheduler.quick_budget, full_budget=config.scheduler.full_budget,
                   basis=config.scheduler.basis, mode=config.scheduler.mode,
                   min_quick_tokens=config.scheduler.min_quick_tokens,
                   min_full_tokens=config.scheduler.min_full_tokens,
                   checkpoint_aware=config.scheduler.checkpoint_aware,
                   explicit_quick_steps=quick_steps, explicit_full_steps=full_steps)

    def observe_update(self, seconds, tokens):
        seconds = _positive(seconds, 0.)
        tokens = _positive(tokens, 0.)
        if seconds <= 0:
            return
        self.update_seconds_ema = seconds if self.update_seconds_ema is None else .5 * seconds + .5 * self.update_seconds_ema
        if tokens > 0:
            self.update_tokens_ema = tokens if self.update_tokens_ema is None else .5 * tokens + .5 * self.update_tokens_ema

    def observe_validation(self, level, seconds, tokens):
        seconds = _positive(seconds, 0.)
        if seconds <= 0:
            return
        attribute = "quick_seconds_ema" if level == "quick" else "full_seconds_ema"
        previous = getattr(self, attribute)
        setattr(self, attribute, seconds if previous is None else .5 * seconds + .5 * previous)
        self.state[level] = {"seconds": seconds, "tokens": tokens}

    def _interval(self, level, step, tokens_seen):
        explicit = self.explicit_quick_steps if level == "quick" else self.explicit_full_steps
        if explicit is not None:
            return ("steps", explicit) if explicit > 0 else None
        if self.mode == "off":
            return None
        validation_seconds = getattr(self, f"{level}_seconds_ema")
        budget = self.quick_budget if level == "quick" else self.full_budget
        if budget <= 0:
            return None
        if validation_seconds is None or self.update_seconds_ema is None:
            return ("steps", DEFAULT_INTERVAL)
        # validation / (training + validation) ~= budget
        training_seconds = validation_seconds * (1 - budget) / budget
        interval_updates = max(1., training_seconds / max(self.update_seconds_ema, 1e-12))
        if level == "quick":
            interval_updates /= max(self.urgency, .05)
        if self.basis == "steps" or not self.update_tokens_ema:
            return ("steps", max(1, math.ceil(interval_updates)))
        interval_tokens = max(1, math.ceil(interval_updates * self.update_tokens_ema))
        minimum = self.min_quick_tokens if level == "quick" else self.min_full_tokens
        return ("tokens", max(minimum, interval_tokens))

    def due(self, level, step, tokens_seen, *, remaining_tokens=None, tokens_to_checkpoint=None):
        if type(step) is not int or step < 0 or type(tokens_seen) is not int or tokens_seen < 0:
            raise ValueError("scheduler step and tokens_seen must be non-negative integers")
        interval = self._interval(level, step, tokens_seen)
        if interval is None:
            return False
        basis, distance = interval
        if basis == "steps":
            previous = self.last_quick_step if level == "quick" else self.last_full_step
            due = step - previous >= distance
            remaining = None if remaining_tokens is None else remaining_tokens / max(self.update_tokens_ema or 1, 1)
        else:
            previous = self.last_quick_tokens if level == "quick" else self.last_full_tokens
            due = tokens_seen - previous >= distance
            remaining = remaining_tokens
        # Do not force an end-game run when a recent validation already supplies
        # a quality signal. Final Full remains mandatory and the normal interval
        # still brings a stale level up to date.
        if self.checkpoint_aware and tokens_to_checkpoint is not None and basis == "tokens":
            # Trigger once on entry into the pre-checkpoint window. Requiring
            # progress since the last run avoids repeating on every update after
            # the checkpoint-aware run marks this level complete.
            window = max(distance // 4, 1)
            previous_tokens = self.last_quick_tokens if level == "quick" else self.last_full_tokens
            due = due or (tokens_to_checkpoint <= window
                          and tokens_seen - previous_tokens >= max(0, distance - window))
        return bool(due)

    def mark(self, level, step, tokens_seen):
        if type(step) is not int or step < 0 or type(tokens_seen) is not int or tokens_seen < 0:
            raise ValueError("scheduler step and tokens_seen must be non-negative integers")
        if level == "quick":
            self.last_quick_step, self.last_quick_tokens = step, tokens_seen
        elif level == "full":
            self.last_full_step, self.last_full_tokens = step, tokens_seen
        else:
            raise ValueError("level must be quick or full")

    def to_dict(self):
        return {key: getattr(self, key) for key in (
            "quick_budget", "full_budget", "basis", "mode", "min_quick_tokens", "min_full_tokens",
            "checkpoint_aware", "explicit_quick_steps", "explicit_full_steps", "last_quick_step",
            "last_full_step", "last_quick_tokens", "last_full_tokens", "update_seconds_ema",
            "update_tokens_ema", "quick_seconds_ema", "full_seconds_ema", "urgency", "state")}

    @classmethod
    def from_dict(cls, value):
        from collections.abc import Mapping

        if not isinstance(value, Mapping):
            raise ValueError("Invalid scheduler state")
        allowed = {name for name in cls.__dataclass_fields__}
        return cls(**{key: item for key, item in value.items() if key in allowed})


__all__ = ["AdaptiveValidationScheduler", "DEFAULT_INTERVAL"]
