"""Small offline KAI fixture. Exercise the real modules, including the shared PLE tables."""
from contextlib import contextmanager
from types import SimpleNamespace

from .. import model_preset


DEPTH = 24
CHUNK = 4


@contextmanager
def reference_kernels(device):
    """Avoid autotuning FLA for a diagnostic head width absent from real Qwen."""
    if device.type != 'cuda':
        yield
        return
    from transformers.models.qwen3_5 import modeling_qwen3_5
    from .. import acceleration

    previous = {name: getattr(modeling_qwen3_5, name) for name in acceleration._FUNCTIONS}
    try:
        acceleration.route_gdn(modeling_qwen3_5, [dict(device=str(device), backend='torch')])
        yield
    finally:
        for name, function in previous.items():
            setattr(modeling_qwen3_5, name, function)


def examples():
    from ..engine.examples import Example

    # 12 decoder positions per sample. At least three chunks are needed to test
    # the LastKV blend. Reuse tuples so both PLE tables receive actual hits.
    return [Example([1], [2, 3, 4, 5, 6, 7, 2, 3, 4, 8, 9, end]) for end in (10, 11)]


def build(torch, config, device, dtype):
    from kai_model import mtp, mtp_config, ple_config, varlen
    from kai_model.architecture import compose_model
    from .. import plan_benchmark
    from ..planning.hardware import architecture_for

    options = model_preset.enable(SimpleNamespace(lastkv_chunk_size=CHUNK))
    settings = architecture_for(options, DEPTH)
    groups = ple_config.default_for_model(DEPTH, config.model_type, layers=settings['layers'])
    tokenizer = SimpleNamespace(all_special_ids=[], eos_token_id=None, pad_token_id=0)
    index = ple_config.build(examples(), tokenizer, groups)
    model = plan_benchmark.random_model(config, torch.float32, 'sdpa')
    mtp.attach(model, mtp.Predictor(config), mtp_config.DEFAULT_WEIGHT, mtp_config.DEFAULT_DEPTH)
    compose_model(model, settings, ple_index=index)
    varlen.attach(model)
    model.to(device)
    model.tie_weights()
    model.train()
    model._kai_amp = dtype if device.type == 'cuda' and dtype != torch.float32 else None
    model._kai_muon_compute_dtype = 'bf16' if dtype == torch.bfloat16 else 'fp32'
    return model


def signature(model):
    return dict(architecture=model._kai_architecture, ple=model.model.kai_ple.settings,
                mtp=dict(depth=model._kai_mtp_depth, weight=model._kai_mtp_weight), optimizer='mix')


def gradient_norms(torch, model):
    """Detect disconnected features even if the main vocabulary loss still moves."""
    names = {'loop': '.loop_gates.', 'loop_lora': '.kai_lora_b.', 'loop_norm': '.kai_second_norm.',
             's0': '.kai_s0', 'block_attnres': '.kai_block_attnres.', 'esc': '.kai_esc',
             'gated_residual': '.kai_attn_residual.', 'ple': '.kai_ple.readers.',
             'mtp': 'mtp.', 'lastkv': '.kai_lastkv_gate'}
    # First-step zero-initialized projections can mask upstream gradients. Check
    # each feature as a group, including the reader and LoRA output projections.
    params = list(model.named_parameters())
    values = []
    for feature, marker in names.items():
        group = [p.grad for key, p in params if marker in key and p.requires_grad]
        if not group or any(g is None for g in group):
            raise RuntimeError(f'Missing {feature} parameters or gradients')
        values.append(torch.linalg.vector_norm(torch.stack([g.detach().float().norm() for g in group])))
    norms = torch.stack(values)
    if not (torch.isfinite(norms) & (norms > 0)).all().item():
        raise RuntimeError(f'Invalid KAI gradient norms: {dict(zip(names, norms.tolist(), strict=True))}')
    return dict(zip(names, norms.tolist(), strict=True))
