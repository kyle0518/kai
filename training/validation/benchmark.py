"""Independent capability benchmarks and train/evaluation contamination checks."""
from __future__ import annotations

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from .datasets import fingerprint_path, file_digest
from .report import atomic_json


def _json_safe(value):
    """Convert benchmark payloads to strict JSON (lm-eval may report NaN)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _process_identity(pid):
    """Linux process start time, when available, to detect PID reuse."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    return fields[19] if len(fields) > 19 else None


def _process_alive(pid, identity=None):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    if identity is not None:
        current = _process_identity(pid)
        if current is not None and current != identity:
            return False
    return True


def _results_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("benchmark results.json must contain a JSON object")
    return payload.get("results", payload)


def _fresh_results(output, metadata):
    path = output / "results.json"
    if not path.is_file():
        return False
    started = metadata.get("started_at")
    try:
        return started is None or path.stat().st_mtime >= float(started)
    except (OSError, TypeError, ValueError):
        return False


def _record_texts(row):
    if isinstance(row, dict):
        for key in ("text", "prompt", "question"):
            if isinstance(row.get(key), str):
                yield row[key]
                return
        # training.prepare_sft also accepts instruction/input/output records.
        if isinstance(row.get("instruction"), str):
            parts = [row["instruction"]]
            for key in ("input", "output"):
                if isinstance(row.get(key), str):
                    parts.append(row[key])
            yield "\n".join(parts)
            return
        if isinstance(row.get("input"), str):
            yield row["input"]
            return
        messages = row.get("messages")
        if isinstance(messages, list):
            yield "\n".join(str(item.get("content", "")) for item in messages
                            if isinstance(item, dict))
            return
        # Structured records still need an identity for exact-duplicate checks.
        yield json.dumps(row, ensure_ascii=False, sort_keys=True)
    elif isinstance(row, list):
        for item in row:
            yield from _record_texts(item)
    else:
        yield str(row)


def _texts(path):
    path = Path(path)
    if path.suffix in (".txt", ".md"):
        yield path.read_text(encoding="utf-8", errors="replace")
        return
    if path.suffix == ".json":
        # Pretty-printed JSON is one document, not one record per line.
        yield from _record_texts(json.loads(path.read_text(encoding="utf-8")))
        return
    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                yield raw
                continue
            yield from _record_texts(row)


def _normalized(row):
    return " ".join(row.split())


def _contamination_files(paths, *, label):
    files = []
    for path in paths:
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(sorted(candidate for candidate in path.rglob("*")
                                if candidate.is_file() and candidate.suffix in (".json", ".jsonl", ".txt", ".md")))
        else:
            raise FileNotFoundError(f"{label} does not exist: {path}")
    return files


def contamination_check(benchmark_paths, training_paths):
    """Reject exact duplicates and normalized text overlap before inference."""
    benchmark_paths = [Path(path) for path in benchmark_paths]
    training_paths = [Path(path) for path in training_paths]
    if not benchmark_paths:
        return {"status": "unchecked", "reason": "no local benchmark dataset paths configured"}
    # Validate configured training paths even when the benchmark side is empty;
    # silently ignoring a missing path would falsely imply a completed check.
    training_files = _contamination_files(training_paths, label="Training dataset")
    benchmark_files = _contamination_files(benchmark_paths, label="Benchmark dataset")
    if not benchmark_files:
        return {"status": "unchecked", "reason": "no local benchmark dataset files found"}
    if not training_paths:
        return {"status": "unchecked", "reason": "no training dataset paths configured"}
    if not training_files:
        return {"status": "unchecked", "reason": "no training dataset files found"}
    benchmark_hashes = {file_digest(path) for path in benchmark_files}
    overlaps = []
    for path in training_files:
        if file_digest(path) in benchmark_hashes:
            overlaps.append(str(path))
    if overlaps:
        raise ValueError("Benchmark data duplicates training files: " + ", ".join(overlaps))
    benchmark_texts = set()
    for path in benchmark_files:
        for text in _texts(path):
            normalized = _normalized(text)
            if normalized:
                benchmark_texts.add(sha256(normalized.encode("utf-8")).hexdigest())
    if not benchmark_texts:
        return {"status": "unchecked", "reason": "no extractable benchmark text found"}
    training_texts = set()
    text_overlaps = []
    for path in training_files:
        for text in _texts(path):
            normalized = _normalized(text)
            if not normalized:
                continue
            digest = sha256(normalized.encode("utf-8")).hexdigest()
            training_texts.add(digest)
            if digest in benchmark_texts:
                text_overlaps.append(str(path))
                break
    if not training_texts:
        return {"status": "unchecked", "reason": "no extractable training text found"}
    if text_overlaps:
        raise ValueError("Benchmark text overlaps training data: " + ", ".join(text_overlaps))
    return {"status": "passed", "benchmark_files": len(benchmark_files),
            "training_files": len(training_files), "normalized_texts": len(benchmark_texts)}


def export_hf_checkpoint(checkpoint, output):
    """Export a stock Dense Qwen checkpoint for lm-evaluation-harness."""
    import torch
    from .. import qwen

    checkpoint = Path(checkpoint)
    output = Path(output)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    signature = state.get("signature", {})
    architecture = signature.get("architecture") or {}
    if architecture.get("architecture") != "dense" or any(
            architecture.get(key) for key in ("gated_residual", "loop_lora", "s0", "block_attnres", "esc",
                                              "lastkv_chunk_size")):
        raise ValueError("lm_eval HF export currently requires a stock Dense checkpoint; "
                         "use benchmark.backend=command for custom KAI architectures")
    model = qwen.load_model(signature["model"], signature.get("revision"), dtype=torch.float32,
                            attention_backend="eager")
    weights = state.get("full")
    if not isinstance(weights, dict):
        raise ValueError("Checkpoint has no full-parameter weights")
    current = model.state_dict()
    unexpected = set(weights) - set(current)
    missing = set(current) - set(weights)
    if unexpected or missing:
        raise ValueError(f"Checkpoint is not a stock Dense HF model (missing={len(missing)}, unexpected={len(unexpected)})")
    model.load_state_dict(weights, strict=True)
    model.config.use_cache = True
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer = qwen.load_tokenizer(signature["model"], signature.get("revision"))
    tokenizer.save_pretrained(output)
    return output


class CapabilityBenchmark:
    def __init__(self, config, checkpoint, output, *, model_path=None, device="cuda"):
        self.config = config
        self.checkpoint = Path(checkpoint)
        self.output = Path(output)
        self.model_path = Path(model_path) if model_path else None
        self.device = device
        self.process = None
        self.log_handle = None
        self.metadata = None

    def command(self, model_path):
        if self.config.backend == "command":
            command = shlex.split(os.environ.get("KAI_BENCHMARK_COMMAND", ""))
            if not command:
                raise ValueError("command benchmarks require KAI_BENCHMARK_COMMAND with {checkpoint} and {output} placeholders")
            if not any("{checkpoint}" in part for part in command) or not any("{output}" in part for part in command):
                raise ValueError("KAI_BENCHMARK_COMMAND must contain {checkpoint} and {output} placeholders")
            replacements = {"{checkpoint}": str(model_path), "{output}": str(self.output)}

            def expand(part):
                for placeholder, value in replacements.items():
                    part = part.replace(placeholder, value)
                return part

            return [expand(part) for part in command]
        batch = self.config.batch_size
        if batch == "auto":
            batch = 1
        if self.model_path is None:
            return [sys.executable, "-m", "training.validation.benchmark_worker",
                    "--checkpoint", str(self.checkpoint), "--output", str(self.output),
                    "--tasks", ",".join(self.config.tasks), "--batch-size", str(batch),
                    "--num-fewshot", str(self.config.num_fewshot), "--device", self.device]
        args = [sys.executable, "-m", "lm_eval", "--model", "hf",
                "--model_args", f"pretrained={model_path},dtype=bfloat16",
                "--tasks", ",".join(self.config.tasks), "--batch_size", str(batch),
                "--num_fewshot", str(self.config.num_fewshot), "--output_path", str(self.output)]
        if self.device == "cpu":
            args.extend(["--device", "cpu"])
        return args

    def start(self):
        if self.process is not None:
            raise RuntimeError("Benchmark already started")
        self.output.mkdir(parents=True, exist_ok=True)
        local_tasks = [Path(task) for task in self.config.tasks if Path(task).exists()]
        if not local_tasks:
            configured = getattr(self.config, "dataset_paths", ())
            local_tasks = [Path(path) for path in configured]
        contamination = contamination_check(local_tasks, self.config.training_paths)
        model_path = self.model_path or self.checkpoint
        self.metadata = {"checkpoint": str(self.checkpoint), "tasks": list(self.config.tasks),
                         "backend": self.config.backend, "contamination": contamination,
                         "started_at": time.time(), "status": "running"}
        atomic_json(self.output / "benchmark.json", self.metadata)
        self.log_handle = (self.output / "benchmark.log").open("w", encoding="utf-8")
        env = dict(os.environ)
        if self.config.gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.config.gpu)
        try:
            self.process = subprocess.Popen(self.command(model_path), stdout=self.log_handle,
                                            stderr=subprocess.STDOUT, env=env,
                                            start_new_session=os.name == "posix")
        except Exception as error:
            self.log_handle.close()
            self.log_handle = None
            self.metadata.update(status="failed", error=f"{type(error).__name__}: {error}",
                                 finished_at=time.time())
            atomic_json(self.output / "benchmark.json", self.metadata)
            raise
        self.metadata["pid"] = self.process.pid
        self.metadata["process_identity"] = _process_identity(self.process.pid)
        atomic_json(self.output / "benchmark.json", self.metadata)
        return self

    def poll(self):
        if self.process is None:
            return {"status": "not_started"}
        code = self.process.poll()
        if code is None:
            return {"status": "running", "pid": self.process.pid}
        self._finish(code)
        return self.metadata

    def wait(self):
        if self.process is None:
            raise RuntimeError("Benchmark has not started")
        code = self.process.wait()
        self._finish(code)
        return self.metadata

    def _finish(self, code):
        if self.log_handle is not None:
            self.log_handle.close()
            self.log_handle = None
        if self.metadata is None:
            return
        self.metadata.update(status="completed" if code == 0 else "failed", returncode=code,
                             finished_at=time.time())
        results = self.output / "results.json"
        if code == 0:
            if not _fresh_results(self.output, self.metadata):
                self.metadata.update(status="failed", error="benchmark exited without fresh results.json")
            else:
                try:
                    payload = json.loads(results.read_text(encoding="utf-8"))
                    parsed = _results_payload(payload)
                except (OSError, ValueError) as error:
                    self.metadata.update(status="failed", error=f"invalid results.json: {error}")
                else:
                    self.metadata["results"] = _json_safe(parsed)
        atomic_json(self.output / "benchmark.json", _json_safe(self.metadata))


def load_benchmark_status(output):
    """Reconcile persisted worker state after a trainer crash or resume."""
    output = Path(output)
    path = output / "benchmark.json"
    if not path.is_file():
        return None
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Invalid benchmark metadata: {path}") from error
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid benchmark metadata: {path}")
    if metadata.get("status") == "running":
        if _process_alive(metadata.get("pid"), metadata.get("process_identity")):
            return metadata
        results = output / "results.json"
        if _fresh_results(output, metadata):
            try:
                payload = json.loads(results.read_text(encoding="utf-8"))
                parsed = _results_payload(payload)
            except (OSError, ValueError) as error:
                metadata.update(status="failed", error=f"invalid results.json: {error}",
                                finished_at=time.time())
            else:
                metadata.update(status="completed", finished_at=time.time(),
                                results=_json_safe(parsed))
        else:
            metadata.update(status="failed", error="benchmark worker is no longer running",
                            finished_at=time.time())
        atomic_json(path, _json_safe(metadata))
    if metadata.get("status") == "completed" and "results" not in metadata:
        results = output / "results.json"
        if _fresh_results(output, metadata):
            try:
                payload = json.loads(results.read_text(encoding="utf-8"))
                parsed = _results_payload(payload)
            except (OSError, ValueError) as error:
                metadata.update(status="failed", error=f"invalid results.json: {error}")
            else:
                metadata["results"] = _json_safe(parsed)
            atomic_json(path, _json_safe(metadata))
        else:
            metadata.update(status="failed", error="benchmark results.json is missing or stale",
                            finished_at=time.time())
            atomic_json(path, _json_safe(metadata))
    return metadata


def run_benchmark(config, checkpoint, output, *, model_path=None, device="cuda", asynchronous=False):
    benchmark = CapabilityBenchmark(config, checkpoint, output, model_path=model_path, device=device).start()
    return benchmark if asynchronous else benchmark.wait()


def reconcile_final_benchmark(config, checkpoint, output, *, stored_status=None, resume=None, device="cuda"):
    """Return a serializable terminal status without stranding distributed peers.

    Benchmark metadata and copied artifacts are optional rank-0 resources. Any
    reconciliation failure becomes a failed status that can be broadcast and
    checkpointed by every rank instead of aborting before the collective.
    """
    output = Path(output)
    status_source = None
    try:
        candidates = [output]
        if resume is not None:
            candidates.append(Path(resume).parent / config.output_name)
        if stored_status is not None and not isinstance(stored_status, dict):
            raise ValueError("Invalid stored benchmark status")
        if isinstance(stored_status, dict) and stored_status.get("output"):
            candidates.append(Path(stored_status["output"]))
        status = None
        for candidate in candidates:
            if not (candidate / "benchmark.json").is_file():
                continue
            status = load_benchmark_status(candidate)
            status_source = candidate
            if status is not None:
                break
        if status is None and stored_status is not None:
            status = stored_status
        if status is None:
            started = run_benchmark(config, checkpoint, output, device=device,
                                    asynchronous=config.asynchronous)
            status = started.poll() if config.asynchronous else started
            status_source = output
        if not isinstance(status, dict):
            raise ValueError("Invalid benchmark status")
        if status.get("status") == "completed" and status_source is not None \
                and status_source != output and status_source.is_dir():
            import shutil

            shutil.copytree(status_source, output, dirs_exist_ok=True)
            status_source = output
        status = dict(status)
        status["output"] = str(status_source or output)
        return _json_safe(status)
    except Exception as error:  # noqa: BLE001 - terminal status must cross the rank collective
        return {"status": "failed", "error": f"{type(error).__name__}: {error}",
                "finished_at": time.time(), "output": str(output)}


__all__ = ["CapabilityBenchmark", "contamination_check", "export_hf_checkpoint", "load_benchmark_status",
           "reconcile_final_benchmark", "run_benchmark"]
