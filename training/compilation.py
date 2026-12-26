"""Regional Inductor compilation. Keep module identities, state keys and hooks intact."""
from functools import partial
from math import ceil
import os
from statistics import median


def _training_forward(module, backend):
    import torch

    eager = module.forward
    compiled = torch.compile(eager, backend=backend, dynamic=True)

    def forward(*args, **kwargs):
        if module.training and torch.is_grad_enabled():
            return compiled(*args, **kwargs)
        return eager(*args, **kwargs)

    return forward


def _checkpointed_forward(checkpoint, backend):
    """Transformers calls checkpoint(partial(layer_body, layer, **kwargs), *inputs).
    Compile the body so activation replay and distributed hooks stay outside Dynamo.
    """
    import torch

    compiled = {}

    def run(function, *inputs, **options):
        if not isinstance(function, partial):
            raise RuntimeError('Unsupported checkpoint wrapper for --compile block. Try --compile mlp.')
        body = function.func
        if body not in compiled:
            compiled[body] = torch.compile(body, backend=backend, dynamic=True)
        call = partial(compiled[body], *function.args, **function.keywords)
        return checkpoint(call, *inputs, **options)

    return run


def configure(model, mode, hardware):
    import torch
    from torch._dynamo.backends.registry import lookup_backend
    from torch._inductor import config
    from .triton_warmup import available_workers

    if os.environ.get('TORCH_COMPILE_DISABLE') == '1' or torch._dynamo.config.disable:
        raise RuntimeError('torch.compile is disabled by the environment')
    if 'TORCHINDUCTOR_COMPILE_THREADS' not in os.environ:
        config.compile_threads = min(config.compile_threads or 32, available_workers())

    layers = list(model.model.layers)
    if mode not in ('block', 'mlp') or not layers:
        raise ValueError('Compilation needs decoder blocks and --compile block or mlp')
    if mode == 'mlp':
        if not all(hasattr(layer, 'mlp') for layer in layers):
            raise ValueError('This architecture does not expose an MLP on every decoder block')
        layers = [layer.mlp for layer in layers]
    targets = list(dict.fromkeys(layers))
    stats = dict(mode=mode, dynamic=True, modules=len(targets), backend='inductor',
                 compile_threads=config.compile_threads)
    inductor = lookup_backend('inductor')

    def backend(graph, inputs):
        result = inductor(graph, inputs)
        stats['graphs'] = stats.get('graphs', 0) + 1
        return result

    for target in targets:
        if mode == 'block':
            # Keep KAI's method dispatch, sequence boundaries and external kernels opaque.
            for name in ('linear_attn', 'self_attn'):
                mixer = getattr(target, name, None)
                if mixer is not None and getattr(mixer, '_kai_varlen_attached', False):
                    mixer.forward = torch.compiler.disable(mixer.forward)
        if getattr(target, 'gradient_checkpointing', False):
            target._gradient_checkpointing_func = _checkpointed_forward(target._gradient_checkpointing_func, backend)
        else:
            target.forward = _training_forward(target, backend)
    hardware['compile'] = stats


def break_even(reference, candidate):
    """Estimate how many timed updates amortize extra first-update time."""
    saving = median(reference['step_seconds']) - median(candidate['step_seconds'])
    if saving <= 0:
        return None
    extra = candidate['warmup_seconds'] - reference['warmup_seconds']
    return ceil(max(0, extra) / saving)
