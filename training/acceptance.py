"""Portable offline training acceptance checks for ``kai doctor``.

The checks deliberately use a tiny locally constructed Qwen3.5 model. They do
not download weights, read datasets, require credentials, or start distributed
workers. The production loss, optimizer, checkpoint and resume primitives are
used so a failure points at the same paths a real training run would take.
"""
from datetime import datetime, timezone
import math
from pathlib import Path
from time import perf_counter

from .diagnostics import backbone


SCHEMA = "kai-doctor-acceptance-v1"
SEED = 1729


def _now():
    return datetime.now(timezone.utc).isoformat()


def new_report(args, argv=()):
    """Create the JSON-safe report skeleton before any probe can fail."""
    return {
        "schema": SCHEMA,
        "status": "running",
        "started_at": _now(),
        "finished_at": None,
        "duration_seconds": None,
        "command": ["kai", "doctor", *map(str, argv)],
        "options": {
            "device": getattr(args, "device", "cuda"),
            "gpu_smoke": getattr(args, "gpu_smoke", None),
            "mixed_precision": getattr(args, "mixed_precision", "auto"),
            "check_ce": bool(getattr(args, "check_ce", False)),
            "loss_backend": getattr(args, "loss_backend", None),
            "logit_chunk_size": getattr(args, "logit_chunk_size", None),
        },
        "environment": {},
        "checks": [],
        "error": None,
    }


def set_environment(report, environment):
    report["environment"] = environment


def environment_passed(report):
    report["checks"].append({"name": "environment", "status": "passed"})


def record_failure(report, error):
    report["error"] = {"type": type(error).__name__, "message": str(error)}
    if not report["checks"] or report["checks"][-1].get("status") != "failed":
        report["checks"].append({
            "name": "doctor",
            "status": "failed",
            "error": report["error"],
        })


def finish(report, status):
    report["status"] = status
    report["finished_at"] = _now()
    started = datetime.fromisoformat(report["started_at"])
    finished = datetime.fromisoformat(report["finished_at"])
    report["duration_seconds"] = max(0., (finished - started).total_seconds())
    return report


def write_report(path, report):
    """Atomically publish both successful and failed acceptance reports."""
    from .validation.report import atomic_json

    atomic_json(Path(path), report)


def tiny_config():
    """Return a small real hybrid Qwen3.5 text config without any Hub access."""
    from . import qwen

    config_cls, _ = qwen.text_classes("qwen3_5_text")
    return config_cls(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=112,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_hidden_layers=backbone.DEPTH,
        mtp_num_hidden_layers=1,
        tie_word_embeddings=True,
        use_cache=False,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * (backbone.DEPTH // 4),
        attn_implementation="sdpa",
        attention_dropout=0.,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000,
            "mrope_section": [1, 1, 0],
            "partial_rotary_factor": .25,
        },
    )


def _dtype_from_name(torch, name):
    return {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[str(name).removeprefix("torch.")]


def _build(torch, device, dtype):
    from . import full

    torch.manual_seed(SEED)
    # FP32 master weights match full-parameter training. CUDA compute precision
    # is selected by Doctor and applied through the production autocast helper.
    model = backbone.build(torch, tiny_config(), device, dtype)
    optimizer = full.optimizer(model, full.default_lr('cpt', 'mix'), kind='mix', stage='cpt')
    scaler = torch.amp.GradScaler(
        "cuda" if device.type == "cuda" else "cpu",
        enabled=device.type == "cuda" and dtype == torch.float16,
    )
    return model, optimizer, scaler


def _synchronize(torch, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _weights_snapshot(torch, model):
    from . import full

    return {name: parameter.detach().clone() for name, parameter in full.weights(model).items()}


def _parameter_delta(torch, before, model):
    from . import full

    maximum = 0.
    changed = 0
    for name, parameter in full.weights(model).items():
        if not parameter.numel():
            continue
        delta = (parameter.detach() - before[name]).abs().max().item()
        maximum = max(maximum, delta)
        changed += int(delta > 0)
    return maximum, changed


def _update(torch, device, dtype, model, optimizer, scaler, examples):
    from . import train

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _synchronize(torch, device)
    started = perf_counter()
    objectives = {}
    loss, gradient_norm = train.update(
        model, optimizer, scaler, examples, batch_size=2, pad=0, device=device, loss_metrics=objectives)
    _synchronize(torch, device)
    seconds = perf_counter() - started
    if not math.isfinite(loss) or not math.isfinite(gradient_norm) or gradient_norm <= 0:
        raise RuntimeError(
            f"invalid update metrics: loss={loss!r}, gradient_norm={gradient_norm!r}")
    result = {
        "loss": loss,
        "gradient_norm": gradient_norm,
        "objectives": objectives,
        "seconds": seconds,
    }
    if device.type == "cuda":
        result["peak_memory_bytes"] = torch.cuda.max_memory_allocated(device)
    return result


def _cpu_tree(torch, value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(torch, item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(torch, item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(torch, item) for item in value)
    return value


def _state_snapshot(torch, model, optimizer, scaler):
    from . import full

    return {
        "full": _cpu_tree(torch, {name: parameter.detach()
                                  for name, parameter in full.weights(model).items()}),
        "optimizer": _cpu_tree(torch, optimizer.state_dict()),
        "scaler": _cpu_tree(torch, scaler.state_dict()),
    }


def _tolerance(torch, dtype, device):
    if dtype == torch.float64:
        return 1e-12, 1e-12
    if dtype == torch.float16:
        return 2e-3, 2e-3
    if dtype == torch.bfloat16:
        return 2e-2, 2e-2
    return (1e-6, 1e-6) if device.type == "cpu" else (1e-5, 1e-5)


def _compare_tree(torch, expected, actual, *, exact, device, path="state"):
    """Compare nested checkpoint state and return per-section max deltas."""
    maxima = {}

    def compare(left, right, location):
        if torch.is_tensor(left) or torch.is_tensor(right):
            if not torch.is_tensor(left) or not torch.is_tensor(right):
                raise AssertionError(f"{location}: tensor/non-tensor mismatch")
            if left.shape != right.shape or left.dtype != right.dtype:
                raise AssertionError(f"{location}: shape or dtype mismatch")
            if left.is_floating_point() and left.numel():
                delta = (left.float() - right.float()).abs().max().item()
                section = location.split(".", 1)[0]
                maxima[section] = max(maxima.get(section, 0.), delta)
            if exact or not left.is_floating_point():
                if not torch.equal(left, right):
                    raise AssertionError(f"{location}: tensors differ")
                return
            atol, rtol = _tolerance(torch, left.dtype, device)
            if not torch.allclose(left, right, atol=atol, rtol=rtol):
                raise AssertionError(
                    f"{location}: tensors exceed atol={atol}, rtol={rtol}; "
                    f"max_abs_delta={maxima.get(location.split('.', 1)[0], 0.)}")
            return
        if isinstance(left, dict) or isinstance(right, dict):
            if not isinstance(left, dict) or not isinstance(right, dict) or left.keys() != right.keys():
                raise AssertionError(f"{location}: dictionary keys differ")
            for key in left:
                compare(left[key], right[key], f"{location}.{key}")
            return
        if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
            if type(left) is not type(right) or len(left) != len(right):
                raise AssertionError(f"{location}: sequence mismatch")
            for index, (a, b) in enumerate(zip(left, right)):
                compare(a, b, f"{location}[{index}]")
            return
        if isinstance(left, float) or isinstance(right, float):
            if exact:
                if left != right:
                    raise AssertionError(f"{location}: {left!r} != {right!r}")
            elif not math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-7):
                raise AssertionError(f"{location}: {left!r} != {right!r}")
            return
        if left != right:
            raise AssertionError(f"{location}: {left!r} != {right!r}")

    compare(expected, actual, path)
    return maxima


def _close_metrics(torch, expected, actual, *, device, dtype):
    atol, rtol = _tolerance(torch, dtype, device)
    for name in ("loss", "gradient_norm"):
        if not math.isclose(expected[name], actual[name], rel_tol=rtol, abs_tol=atol):
            raise AssertionError(
                f"{name} diverged after resume: {expected[name]!r} != {actual[name]!r} "
                f"(atol={atol}, rtol={rtol})")
    return {
        "loss_abs_delta": abs(expected["loss"] - actual["loss"]),
        "gradient_norm_abs_delta": abs(expected["gradient_norm"] - actual["gradient_norm"]),
    }


def _resume_check(torch, device, dtype, first_update, reference_second, reference, reference_optimizer,
                  reference_scaler, examples):
    from .engine.checkpoints import checkpoint, resume
    from tempfile import TemporaryDirectory

    reference_state = _state_snapshot(torch, reference, reference_optimizer, reference_scaler)

    variant, variant_optimizer, variant_scaler = _build(torch, device, dtype)
    variant_first = _update(
        torch, device, dtype, variant, variant_optimizer, variant_scaler, examples)
    first_deltas = _close_metrics(
        torch, first_update, variant_first, device=device, dtype=dtype)
    signature = {
        "format": SCHEMA,
        "device": device.type,
        "dtype": str(dtype).removeprefix("torch."),
        "seed": SEED,
        **backbone.signature(variant),
    }
    with TemporaryDirectory(prefix="kai-doctor-") as scratch:
        path = Path(scratch) / "checkpoint.pt"
        checkpoint(path, signature, 1, variant, variant_optimizer, variant_scaler)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        round_trip_maxima = _compare_tree(
            torch, _state_snapshot(torch, variant, variant_optimizer, variant_scaler),
            {key: saved[key] for key in ("full", "optimizer", "scaler")},
            exact=True, device=device)
        del saved, variant, variant_optimizer, variant_scaler

        resumed, resumed_optimizer, resumed_scaler = _build(torch, device, dtype)
        step = resume(path, signature, resumed, resumed_optimizer, resumed_scaler)
        if step != 1:
            raise AssertionError(f"resume restored step {step}, expected 1")
        resumed_second = _update(
            torch, device, dtype, resumed, resumed_optimizer, resumed_scaler, examples)
        continuation_deltas = _close_metrics(
            torch, reference_second, resumed_second, device=device, dtype=dtype)
        continuation_maxima = _compare_tree(
            torch, reference_state,
            _state_snapshot(torch, resumed, resumed_optimizer, resumed_scaler),
            exact=False, device=device)

    return {
        "status": "passed",
        "restored_step": step,
        "first_update": first_deltas,
        "checkpoint_round_trip_max_abs_delta": round_trip_maxima,
        "continuation": continuation_deltas,
        "continuation_max_abs_delta": continuation_maxima,
        "reference_second_update": reference_second,
        "resumed_second_update": resumed_second,
    }


def _run_device(torch, args, progress, device, dtype, index, count):
    from . import train

    label = "cpu" if device.type == "cpu" else f"cuda:{device.index}"
    running = None if device.type == "cpu" else (index, count, "GPUs")
    progress.update(f"{label}: Running tiny-model training acceptance", count=running)
    try:
        model, optimizer, scaler = _build(torch, device, dtype)
        examples = backbone.examples()
        validation_loss = train.validate(model, examples, batch_size=2, pad=0, device=device)
        if not math.isfinite(validation_loss):
            raise RuntimeError(f"non-finite validation loss: {validation_loss!r}")
        before = _weights_snapshot(torch, model)
        first_update = _update(torch, device, dtype, model, optimizer, scaler, examples)
        maximum, changed = _parameter_delta(torch, before, model)
        del before
        if maximum <= 0 or changed == 0:
            raise RuntimeError("optimizer step did not change any model parameters")
        # The zero-initialized Loop gate learns on update one. Its second-pass
        # adapters and separate norms can only receive signal on update two.
        second_update = _update(torch, device, dtype, model, optimizer, scaler, examples)
        gradients = backbone.gradient_norms(torch, model)
        check = {
            "name": f"{label}.tiny_update",
            "status": "passed",
            "device": label,
            "dtype": str(dtype).removeprefix("torch."),
            "validation_loss": validation_loss,
            "model": backbone.signature(model),
            "gdn": "torch",
            "feature_gradient_norms": gradients,
            "second_update": second_update,
            "max_parameter_delta": maximum,
            "changed_parameters": changed,
            **first_update,
        }
        if args.gpu_smoke == "resume":
            check["resume"] = _resume_check(
                torch, device, dtype, first_update, second_update, model, optimizer, scaler, examples)
        return check
    except Exception as error:
        progress.clear()
        raise RuntimeError(f"{label} acceptance failed: {error}") from error
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run(args, environment, progress, report):
    """Run tiny updates, optionally including checkpoint/resume, on each device."""
    import torch

    mode = args.gpu_smoke
    if mode not in ("tiny", "resume"):
        raise ValueError(f"Unknown GPU smoke mode: {mode!r}")
    if environment.get("device") == "cpu":
        devices = [torch.device("cpu")]
        dtypes = [torch.float32]
    else:
        devices = [torch.device("cuda", index) for index in range(torch.cuda.device_count())]
        dtypes = [_dtype_from_name(torch, row["dtype"]) for row in environment["gpus"]]
    if not devices or len(devices) != len(dtypes):
        raise RuntimeError("Doctor did not report a usable device for acceptance")

    print("Doctor | tiny KAI CPT | Loop + Loop LoRA + S0 + Block AttnRes + ESC + "
          "Gated Residual + PLE + MTP + LastKV | mix | reference GDN", flush=True)
    for index, (device, dtype) in enumerate(zip(devices, dtypes)):
        label = "cpu" if device.type == "cpu" else f"cuda:{device.index}"
        try:
            with backbone.reference_kernels(device):
                check = _run_device(torch, args, progress, device, dtype, index, len(devices))
        except Exception as error:
            report["checks"].append({
                "name": f"{label}.training_acceptance",
                "status": "failed",
                "error": {"type": type(error).__name__, "message": str(error)},
            })
            raise
        report["checks"].append(check)
        label = check["device"]
        print(
            f"{label}: tiny update OK | loss {check['loss']:.4f} | "
            f"gradient norm {check['gradient_norm']:.4f} | "
            f"max parameter delta {check['max_parameter_delta']:.3g} | "
            f"{len(check['feature_gradient_norms'])} KAI gradient groups OK",
            flush=True,
        )
        if mode == "resume":
            print(f"{label}: checkpoint save/load/resume parity OK", flush=True)

    progress.finish(
        "Training acceptance checks passed.",
        count=(len(devices), len(devices), "GPUs") if devices[0].type == "cuda" else None,
    )
    return report
