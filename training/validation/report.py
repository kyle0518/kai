"""Terminal tables and atomically published validation/training reports."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from .metrics import compare


def _delta(value):
    return f"{value:+.1%}" if value not in (float("inf"), float("-inf")) else "n/a"


def render_validation(result, baseline=None, *, retention_warn=.05):
    if result is None or not result.complete:
        return "Validation | incomplete (no result published)"
    lines = [f"Validation | Step {result.step:,} | {result.level.title()}", "",
             f"{'Dataset':<22} {'Baseline':>10} {'Current':>10} {'Delta':>9}"]
    lines.append("─" * 54)
    deltas = compare(baseline, result)
    for name, item in result.datasets.items():
        row = deltas.get(name)
        before = f"{row['baseline']:.3f}" if row else "—"
        delta = _delta(row["delta"]) if row else "—"
        marker = "  WARN" if row and item.role == "retention" and row["delta"] > retention_warn else ""
        lines.append(f"{name:<22} {before:>10} {item.loss:>10.3f} {delta:>9}{marker}")
    lines.append("")
    lines.append("Loss is a proxy for capability; confirm changes with a capability benchmark.")
    if result.seconds > 0:
        rate = result.tokens_per_second
        lines.append(f"Tokens/s: {rate:,.0f} | Peak VRAM: {result.peak_bytes / 2**30:.2f} GiB"
                     if rate else f"Peak VRAM: {result.peak_bytes / 2**30:.2f} GiB")
    return "\n".join(lines)


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def publish_result(output, result, baseline=None, *, history_name="validation.json", retention_warn=.05):
    """Publish only a complete result; interrupted validations never call this."""
    if result is None or not result.complete:
        raise ValueError("Refusing to publish an incomplete validation result")
    output = Path(output)
    atomic_json(output / history_name, result.to_dict())
    text = render_validation(result, baseline, retention_warn=retention_warn) + "\n"
    atomic_text(output / "validation.md", text)
    return text


def training_report(output, summary, history, benchmarks=None, issues=()):
    output = Path(output)
    lines = ["# KAI Training Report", "", f"- Steps: {summary.get('step', 0):,}",
             f"- Supervised tokens this run: {summary.get('supervised_tokens_this_run', 0):,}",
             f"- Training tokens/s: {summary.get('supervised_tokens_per_second') or 0:,.0f}",
             f"- Validation tokens/s: {summary.get('validation_tokens_per_second') or 0:,.0f}",
             f"- Validation peak VRAM: {summary.get('validation_peak_bytes', 0) / 2**30:.2f} GiB",
             f"- Validation overhead: {summary.get('validation_overhead_fraction', 0):.2%}",
             f"- Best step: {summary.get('best_step')}", ""]
    if history:
        lines += ["## Validation History", "", "| Level | Step | Validation tokens | Seconds | Target loss |",
                  "|---|---:|---:|---:|---:|"]
        for result in history:
            target = result.target
            lines.append(f"| {result.level} | {result.step} | {result.total_tokens} | "
                         f"{result.seconds:.2f} | {target.loss:.4f} |" if target else
                         f"| {result.level} | {result.step} | {result.total_tokens} | {result.seconds:.2f} | — |")
        lines.append("")
    if benchmarks:
        lines += ["## Capability Benchmarks", "", "Loss is only a proxy; these scores measure task capability.", ""]
        for name, score in benchmarks.items():
            lines.append(f"- {name}: {score}")
        lines.append("")
    if issues:
        lines += ["## Quality Monitoring", ""]
        lines += [f"- **{issue.severity}** {issue.code}: {issue.message}" for issue in issues]
        lines.append("")
    text = "\n".join(lines) + "\n"
    atomic_text(output / "training-report.md", text)
    atomic_json(output / "validation-history.json", [item.to_dict() for item in history])
    return text


__all__ = ["render_validation", "atomic_text", "atomic_json", "publish_result", "training_report"]
