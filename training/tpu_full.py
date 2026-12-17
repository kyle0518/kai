"""Single-chip TorchTPU training: BF16 compute and FP32 host-owned full weights.

Use the same mechanism on CPU only in tests. No runtime accelerator fallbacks.
"""
import torch


def place(model, device, hardware):
    """Retain the exact loaded FP32 state on the host, before rounding the replica."""
    original = dict(model.named_parameters())
    if any(p.device.type != 'cpu' or p.dtype != torch.float32 or not p.requires_grad
           for p in original.values()):
        raise ValueError('Host Adafactor requires a fresh, entirely trainable FP32 CPU model')
    lower_bound = 4 * sum(p.numel() for p in original.values())  # BF16 weights + BF16 gradients
    if lower_bound >= hardware.get('free_bytes', hardware.get('total_bytes', float('inf'))):
        raise RuntimeError('BF16 full weights and gradients alone exceed this single chip; no fallback')
    # A separate Parameter retains the original CPU storage when .to() replaces the model storage.
    masters = {name: torch.nn.Parameter(p.detach()) for name, p in original.items()}
    model.to(device=device, dtype=torch.bfloat16)
    if model.config.tie_word_embeddings:
        model.tie_weights()
    if dict(model.named_parameters()).keys() != masters.keys():
        raise RuntimeError('Full parameter names or input/output tying changed on the compute replica')
    model._kai_host_weights = masters  # ordinary dict: never register duplicate module/parameter paths
    hardware.update(compute_dtype='bfloat16', optimizer_device='cpu', master_dtype='float32',
                    compute_weight_gradient_bytes=lower_bound, execution='single-chip-host-adafactor')


@torch.no_grad()
def take_gradients(model):
    """Called once per optimizer update, after accumulating all microbatches on the chip."""
    masters = model._kai_host_weights
    for name, replica in model.named_parameters():
        if replica.grad is None:
            raise RuntimeError(f'Disconnected full weight: {name}')
        masters[name].grad = replica.grad.detach().cpu().float()
        replica.grad = None
    return list(masters.values())


@torch.no_grad()
def refresh(model):
    """Publish an optimizer update, stage transfer, or resume back to the compute replica."""
    masters = model._kai_host_weights
    projections = getattr(model, '_kai_host_quantized', ())
    if projections:
        from .qat import q4_0
    for name, replica in model.named_parameters():
        src = masters[name]
        if name in projections:
            # Q4_0 rounds the *master* on CPU, including its F16 scale; TPU need not support F16.
            # Forward sees exactly these values rounded to BF16. Backward treats it as identity (STE).
            for target, rows in zip(replica.split(512), src.split(512), strict=True):
                target.copy_(q4_0(rows).to(torch.bfloat16))
        else:
            replica.copy_(src.to(torch.bfloat16))


def record_qat(model):
    projections = {id(layer.weight) for layer in model.model.modules()
                   if isinstance(layer, torch.nn.Linear) and layer.in_features % 32 == 0}
    names = {name for name, param in model.named_parameters() if id(param) in projections}
    if len(names) != len(projections) or not names:
        raise ValueError('Failed to map QAT projections to the full-precision master weights')
    model._kai_host_quantized = names
    refresh(model)

