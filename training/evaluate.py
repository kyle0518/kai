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


def verify_snapshot_metadata(signature):
    """Only configuration/tokenizer files are inputs to checkpoint reconstruction."""
    expected = signature.get('snapshots')
    if not expected:
        return
    source = Path(signature['model']).expanduser()
    # Hub revisions are immutable; local checkpoints still pin their metadata.
    if not source.is_dir():
        return
    from .prepare_sft import file_hash

    def metadata(name):
        return (Path(name).suffix in {'.json', '.jinja'}
                and not name.endswith(('.safetensors.index.json', '.bin.index.json')))

    actual = {path.name: file_hash(path) for path in source.iterdir() if metadata(path.name)}
    if actual != {name: digest for name, digest in expected.items() if metadata(name)}:
        raise ValueError('Checkpoint was trained with a different local model snapshot')


def verify_tokenizer(signature, tokenizer):
    expected = signature.get('template_sha256')
    if expected:
        from .lineage import template_hash

        if template_hash(tokenizer) != expected:
            raise ValueError('Checkpoint was trained with a different chat template')


def inference_dtype(device, requested='fp32'):
    """Choose storage precision; FP32 remains the validation default."""
    import torch

    if requested not in ('auto', 'fp32', 'fp16', 'bf16'):
        raise ValueError('Inference dtype must be auto, fp32, fp16 or bf16')
    if requested == 'auto':
        requested = ('bf16' if torch.cuda.get_device_capability(device)[0] >= 8 else 'fp16') \
            if device.type == 'cuda' else 'fp32'
    if requested != 'fp32' and device.type != 'cuda':
        raise ValueError('Reduced-precision inference requires CUDA; use --dtype fp32 on CPU')
    if requested == 'bf16' and torch.cuda.get_device_capability(device)[0] < 8:
        raise ValueError('Native BF16 is unavailable on this GPU; choose --dtype fp16 or auto')
    return {'fp32': torch.float32, 'fp16': torch.float16, 'bf16': torch.bfloat16}[requested]


def _materialize_weights(model, saved, device, dtype):
    """Load unique parameters directly to their final device, never a second full replica."""
    import torch
    from torch import nn

    parameters = dict(model.named_parameters())
    if parameters.keys() != saved.keys():
        missing = sorted(set(parameters) - set(saved))
        unexpected = sorted(set(saved) - set(parameters))
        raise ValueError(f'Checkpoint parameters do not match the model (missing={len(missing)}, '
                         f'unexpected={len(unexpected)})')
    for name, parameter in parameters.items():
        value = saved[name]
        if not torch.is_tensor(value) or parameter.shape != value.shape:
            raise ValueError(f'Checkpoint parameter shape mismatch: {name}')
        if value.dtype != torch.float32:
            raise ValueError(f'Checkpoint parameter is not FP32: {name}')
    if device.type == 'cuda':
        need = sum(p.numel() for p in parameters.values()) * torch.empty((), dtype=dtype).element_size()
        free, _ = torch.cuda.mem_get_info(device)
        if need >= free:
            raise RuntimeError(f'KAI weights alone need {need / 2**30:.2f} GiB; only {free / 2**30:.2f} GiB '
                               'is free. Choose a lower --dtype or a GPU with more memory.')
    with torch.no_grad():
        for name in parameters:
            owner, _, attr = name.rpartition('.')
            module = model.get_submodule(owner) if owner else model
            # On CPU FP32, mmap-backed weights are already the requested dtype
            # and device. Inference never mutates them. CUDA copies each tensor
            # exactly once, immediately into its chosen storage precision.
            setattr(module, attr, nn.Parameter(saved[name].to(device=device, dtype=dtype), requires_grad=False))
    model.tie_weights()
    if model.config.tie_word_embeddings and model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError('Checkpoint inference lost the input/output weight tie')


def _materialize_buffers(model, ple_index, device):
    """Recompute known non-persistent RoPE and PLE buffers, never read uninitialized meta storage."""
    import torch

    decoder = model.model
    rotary = decoder.rotary_emb
    decoder.rotary_emb = type(rotary)(rotary.config).to(device=device)
    if ple_index is not None:
        for name in ('excluded', 'bigram', 'trigram'):
            setattr(decoder.kai_ple, 'keys_' + name, torch.as_tensor(ple_index[name], dtype=torch.long, device=device))
    unknown = [name for name, tensor in model.named_buffers() if tensor.is_meta]
    if unknown:
        raise ValueError('Checkpoint reconstruction cannot initialize model buffers: ' + ', '.join(unknown))
    for module in model.modules():
        for name, buffer in module.named_buffers(recurse=False):
            if buffer.device != device:
                setattr(module, name, buffer.to(device=device))


def load_evaluation_model(state, device, *, dtype='fp32', attention_backend='eager'):
    """Reconstruct inference modules from the checkpoint and pinned config, without base weights."""
    import torch
    from kai_model import mtp as mtp_module, ple_config, varlen
    from kai_model.architecture import compose_model
    from kai_model.architecture_config import RECURRENT
    from . import qwen

    signature, saved = state['signature'], state['full']
    model_id = signature.get('model')
    if not isinstance(model_id, str) or not model_id:
        raise ValueError('Checkpoint signature is missing its model identity')
    revision = signature.get('revision')
    architecture = signature.get('architecture')
    if not isinstance(architecture, dict):
        raise ValueError('Checkpoint signature is missing its architecture')
    quantized = signature.get('quantization') is not None or signature.get('stage') == 'qat'
    storage = inference_dtype(device, 'fp32' if quantized and dtype == 'auto' else dtype)
    if quantized and storage != torch.float32:
        raise ValueError('QAT grid evaluation requires FP32 weights; use --dtype fp32')
    if attention_backend not in ('eager', 'sdpa'):
        raise ValueError('Inference attention backend must be eager or sdpa')
    verify_snapshot_metadata(signature)
    pin = qwen.revision_for(model_id, revision)
    config = qwen.text_config(model_id, pin)  # Config only, no safetensors downloads.
    config._attn_implementation = attention_backend
    _, causal_lm = qwen.text_classes(config.model_type)
    ple_index = ple_config.from_checkpoint(state)
    mtp = signature.get('mtp')
    if mtp is not None and (not isinstance(mtp, dict) or type(mtp.get('depth')) is not int
                           or mtp['depth'] not in (1, 2, 3) or isinstance(mtp.get('weight'), bool)
                           or not isinstance(mtp.get('weight'), (int, float))
                           or not 0 < mtp['weight'] < float('inf')):
        raise ValueError('Checkpoint has invalid MTP metadata')
    # Every original and KAI-added parameter starts as meta. Official MTP
    # weights are already present in a complete training checkpoint, too.
    with torch.device('meta'):
        model = causal_lm(config)
        model.tie_weights()
        from kai_model.hf_compat import attach_batched_logits

        attach_batched_logits(model)
        if mtp is not None:
            mtp_module.attach(model, mtp_module.Predictor(config), mtp['weight'], mtp['depth'])
        compose_model(model, architecture, ple_index=ple_index)
    if not all(p.is_meta for p in model.parameters()):
        raise RuntimeError('Checkpoint architecture unexpectedly allocated model weights during reconstruction')
    _materialize_weights(model, saved, device, storage)
    _materialize_buffers(model, ple_index, device)
    varlen.attach(model)
    model.config.use_cache = False
    model._kai_no_cache = (ple_index is not None or architecture.get('architecture') in RECURRENT
                           or any(architecture.get(key) for key in
                                  ('gated_residual', 's0', 'esc', 'block_attnres', 'loop_lora', 'lastkv_chunk_size')))
    model._kai_full = True
    model._kai_inference_dtype = storage
    if quantized:
        from . import qat

        # QAT's simulation requires trainable FP32 masters at attachment time;
        # freeze immediately afterwards. Nothing is updated during evaluation.
        model.requires_grad_(True)
        scheme = qat.enable_full(model)
        if signature.get('quantization') is not None and scheme != signature['quantization']:
            raise ValueError('Checkpoint quantization metadata does not match this model')
    elif device.type == 'cuda':
        if storage != torch.float32:
            model._kai_amp = storage
        else:
            recorded = str(signature.get('dtype', 'torch.float32'))
            if recorded == 'torch.bfloat16':
                model._kai_amp = torch.bfloat16
            elif recorded == 'torch.float16':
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
    model = load_evaluation_model(state, device, dtype=args.dtype, attention_backend=args.attention_backend)
    tokenizer = qwen.load_tokenizer(signature["model"], signature.get("revision"))
    verify_tokenizer(signature, tokenizer)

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
    # An explicit non-default numeric path must not be treated as the same
    # held-out baseline protocol merely because its dataset fingerprint matches.
    if prior and args.dtype == 'fp32' and args.attention_backend == 'eager':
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
                   storage_dtype=str(model._kai_inference_dtype).removeprefix('torch.'),
                   compute_dtype=str(getattr(model, '_kai_amp', None) or model._kai_inference_dtype).removeprefix('torch.'),
                   attention_backend=args.attention_backend,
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
    parser.add_argument('--dtype', choices=('auto', 'fp32', 'fp16', 'bf16'), default='fp32',
                        help='weight storage precision (default: fp32; use auto for fitting on CUDA)')
    parser.add_argument('--attention-backend', choices=('eager', 'sdpa'), default='eager',
                        help='attention implementation (default: eager; sdpa lowers attention workspace)')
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
        if args.benchmark and (args.dtype != 'fp32' or args.attention_backend != 'eager'):
            raise ValueError('The separate capability benchmark does not inherit evaluation precision/attention; '
                             'run it separately with the default --dtype fp32 --attention-backend eager')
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
