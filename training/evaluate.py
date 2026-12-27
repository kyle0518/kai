"""Run quick or full multi-dataset validation against a saved KAI checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle


def parse_batch_size(value):
    if value == "auto":
        return value
    try:
        size = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("--batch-size must be a positive integer or auto") from error
    if size < 1:
        raise argparse.ArgumentTypeError("--batch-size must be a positive integer or auto")
    return size


def parse_positive_int(value):
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("expected a positive integer") from error
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def resolve_checkpoint(value):
    """Accept a checkpoint file or a run directory without changing either."""
    path = Path(value).expanduser()
    if path.is_dir():
        for name in ("checkpoint.pt", "checkpoint.best.pt"):
            candidate = path / name
            if candidate.is_file():
                path = candidate
                break
    if not path.is_file():
        raise ValueError(f"Checkpoint does not exist or is not a file: {path}")
    return path


def load_checkpoint(path):
    import torch

    try:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except (OSError, EOFError, RuntimeError, ValueError, pickle.UnpicklingError) as error:
        raise ValueError(f"Could not read KAI checkpoint {path}: {error}") from error
    if not isinstance(state, dict) or not isinstance(state.get("signature"), dict):
        raise ValueError("Expected a KAI full-parameter checkpoint with a signature")
    if state["signature"].get("method") != "full":
        raise ValueError("Expected a full-parameter KAI checkpoint")
    if not isinstance(state.get("full"), dict):
        raise ValueError("Checkpoint has no full-parameter weights")
    step = state.get("step")
    if type(step) is not int or step < 0:
        raise ValueError("Checkpoint step must be a non-negative integer")
    return state


def checkpoint_tokens_seen(state):
    extra = state.get("extra")
    if extra is None:
        extra = {}
    if not isinstance(extra, dict):
        raise ValueError("Checkpoint extra state must be a mapping")
    validation = extra.get("validation")
    if validation is None:
        validation = {}
    if not isinstance(validation, dict):
        raise ValueError("Checkpoint validation state must be a mapping")
    value = extra.get("tokens_seen", validation.get("tokens_seen", 0))
    if type(value) is not int or value < 0:
        raise ValueError("Checkpoint tokens_seen must be a non-negative integer")
    return value


def load_evaluation_model(state, device):
    """Reconstruct only inference modules; never create an optimizer or write state."""
    import torch
    from kai_model import ple_config
    from kai_model.architecture import compose_model
    from kai_model.architecture_config import RECURRENT

    from . import full, qwen

    try:
        from kai_model import varlen
    except ImportError:
        varlen = None

    signature = state["signature"]
    model_id = signature.get("model")
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("Checkpoint signature is missing its model identity")
    revision = signature.get("revision")
    architecture = signature.get("architecture")
    if not isinstance(architecture, dict):
        raise ValueError("Checkpoint signature is missing its architecture")
    quantized = signature.get("quantization") is not None or signature.get("stage") == "qat"
    # Training checkpoints always store FP32 masters. Rebuild those masters and
    # reuse the recorded CUDA autocast policy instead of rounding saved weights.
    dtype = torch.float32
    model = qwen.load_model(model_id, revision, dtype=dtype, attention_backend="eager")
    ple_index = ple_config.from_checkpoint(state)
    mtp = signature.get("mtp")
    mtp_setup = None
    if mtp is not None:
        if not isinstance(mtp, dict) or type(mtp.get("depth")) is not int \
                or mtp["depth"] not in (1, 2, 3) \
                or isinstance(mtp.get("weight"), bool) \
                or not isinstance(mtp.get("weight"), (int, float)) \
                or not 0 < mtp["weight"] < float("inf"):
            raise ValueError("Checkpoint has invalid MTP metadata")
        mtp_setup = (model_id, revision, mtp["weight"], mtp["depth"])
    compose_model(model, architecture, ple_index=ple_index, mtp_setup=mtp_setup)
    if varlen is not None:
        varlen.attach(model)
    elif signature.get("packed_execution"):
        raise ValueError("Checkpoint uses padding-free execution but kai_model.varlen is unavailable")
    model.config.use_cache = False
    model._kai_no_cache = (ple_index is not None or architecture.get("architecture") in RECURRENT
                           or any(architecture.get(key) for key in
                                  ("gated_residual", "s0", "esc", "block_attnres", "loop_lora", "lastkv_chunk_size")))
    model._kai_full = True
    if quantized:
        from . import qat

        scheme = qat.enable_full(model)
        if signature.get("quantization") is not None and scheme != signature["quantization"]:
            raise ValueError("Checkpoint quantization metadata does not match this model")
    parameters = full.weights(model)
    saved = state["full"]
    if parameters.keys() != saved.keys():
        missing = sorted(set(parameters) - set(saved))
        unexpected = sorted(set(saved) - set(parameters))
        raise ValueError(f"Checkpoint parameters do not match the model (missing={len(missing)}, "
                         f"unexpected={len(unexpected)})")
    with torch.no_grad():
        for name, parameter in parameters.items():
            value = saved[name]
            if not torch.is_tensor(value) or parameter.shape != value.shape:
                raise ValueError(f"Checkpoint parameter shape mismatch: {name}")
            if value.dtype != torch.float32:
                raise ValueError(f"Checkpoint parameter is not FP32: {name}")
            parameter.copy_(value)
    model.to(device)
    if device.type == "cuda" and not quantized:
        recorded = str(signature.get("dtype", "torch.float32"))
        if recorded == "torch.bfloat16":
            model._kai_amp = torch.bfloat16
        elif recorded == "torch.float16":
            model._kai_amp = torch.float16
    model.requires_grad_(False)
    model.eval()
    return model


def validation_max_length(signature, model, requested=None):
    if requested is not None:
        value = requested
    else:
        validation = signature.get("validation")
        validation = validation if isinstance(validation, dict) else {}
        value = validation.get("max_length")
        if value is None:
            value = signature.get("max_length")
        if value is None:
            value = getattr(model.config, "max_position_embeddings", None)
    if type(value) is not int or value < 2:
        raise ValueError("Validation max length must be an integer of at least two")
    limit = getattr(model.config, "max_position_embeddings", None)
    if limit is not None and value > limit:
        raise ValueError(f"Validation max length exceeds the model context ({limit:,})")
    return value


def default_output(checkpoint, mode):
    checkpoint = checkpoint.resolve()
    parent = checkpoint.parent.name or "checkpoint"
    base = Path.cwd().resolve()
    if base.is_relative_to(checkpoint.parent):
        base = checkpoint.parent.parent
    return base / "validation-reports" / f"{parent}-{checkpoint.stem}-{mode}"


def resolve_device(value):
    import torch

    if value == "cpu":
        return torch.device("cpu")
    if value == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable; use --device cpu")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run(args, *, checkpoint, config, output):
    from . import data_cache, qwen
    from .validation.datasets import load_datasets
    from .validation.distributed import ValidationDistribution
    from .validation.engine import ValidationEngine
    from .validation.report import atomic_json

    state = load_checkpoint(checkpoint)
    signature = state["signature"]
    device = resolve_device(args.device)
    model = load_evaluation_model(state, device)
    tokenizer = qwen.load_tokenizer(signature["model"], signature.get("revision"))

    max_length = validation_max_length(signature, model, args.max_length)
    cache_root = data_cache.location(args)
    cache_dir = cache_root / "validation" if cache_root is not None else None
    datasets = load_datasets(config, tokenizer, max_length, cache_dir=cache_dir)
    engine = ValidationEngine(
        config, datasets, model=model, pad=tokenizer.pad_token_id, device=device,
        distribution=ValidationDistribution(device=device), output=output,
        batch_size=None if args.batch_size == "auto" else args.batch_size)
    # Reuse a checkpoint baseline only when it describes exactly the requested
    # datasets and selection. A different YAML remains a valid standalone run,
    # but incomparable deltas are never shown.
    extra = state.get("extra") if isinstance(state.get("extra"), dict) else {}
    prior_state = extra.get("validation") if isinstance(extra.get("validation"), dict) else {}
    prior = prior_state.get("baselines", {}).get(args.mode)
    if prior:
        from .validation.metrics import ValidationResult

        baseline = ValidationResult.from_dict(prior)
        selections = engine.quick_selections if args.mode == "quick" else engine.full_selections
        if set(baseline.datasets) == set(datasets) and all(
                baseline.datasets[name].fingerprint == dataset.fingerprint
                and baseline.datasets[name].role == dataset.role
                and baseline.datasets[name].selection_digest == selections[name].digest
                for name, dataset in datasets.items()):
            engine.baselines[args.mode] = baseline
    engine.advance(checkpoint_tokens_seen(state))
    validation = engine.run(args.mode, step=state["step"])
    print(validation.text, flush=True)
    benchmark = None
    if args.benchmark:
        from .validation.benchmark import run_benchmark

        benchmark = run_benchmark(
            config.benchmark, checkpoint, output / config.benchmark.output_name,
            device=device.type, asynchronous=False)
    summary = dict(checkpoint=str(checkpoint), step=state["step"], mode=args.mode,
                   model=signature["model"], revision=signature.get("revision"),
                   device=device.type, output=str(output), batch_size=args.batch_size,
                   total_tokens=validation.result.total_tokens, benchmark=benchmark)
    atomic_json(output / "evaluation.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="kai evaluate",
        description="Run quick or full multi-dataset validation on a saved KAI checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="checkpoint.pt, checkpoint.best.pt, or a run directory")
    parser.add_argument("--validation-config", type=Path, required=True,
                        help="YAML multi-dataset validation config")
    parser.add_argument("--mode", choices=("quick", "full"), required=True)
    parser.add_argument("--output", type=Path,
                        help="report directory; default: validation-reports/<run>-<checkpoint>-<mode>")
    parser.add_argument("--batch-size", type=parse_batch_size, default="auto", metavar="N|auto",
                        help="auto honors validation.batch_size; YAML auto probes a safe size (default: auto)")
    parser.add_argument("--max-length", type=parse_positive_int, metavar="N",
                        help="override the checkpoint CPT window or model context for validation tokenization")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="evaluation device (default: auto)")
    from .data_cache import add_options as add_data_cache_options

    add_data_cache_options(parser)
    parser.add_argument("--benchmark", action="store_true",
                        help="also run the capability benchmark configured in the YAML")
    args = parser.parse_args(argv)
    try:
        from yaml import YAMLError
    except ImportError:
        YAMLError = ValueError
    try:
        from .validation import load_validation_config

        checkpoint = resolve_checkpoint(args.checkpoint)
        config = load_validation_config(args.validation_config)
        if args.benchmark and config.benchmark is None:
            raise ValueError("--benchmark requires validation.benchmark in the YAML config")
        output = (args.output.expanduser() if args.output is not None
                  else default_output(checkpoint, args.mode))
        if output.is_symlink() or (output.exists() and not output.is_dir()):
            raise ValueError(f"Output exists but is not a directory: {output}")
        if args.max_length is not None and args.max_length < 2:
            raise ValueError("--max-length must be at least two")
    except (OSError, ValueError, TypeError, ImportError, YAMLError) as error:
        parser.error(str(error))
    try:
        return run(args, checkpoint=checkpoint, config=config, output=output)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError,
            FloatingPointError, EOFError) as error:
        parser.exit(1, f"kai evaluate: {error}\n")


if __name__ == "__main__":
    main()
