"""Compose KAI's independently selected model features without renaming weights."""
from .architecture_config import RECURRENT, architecture_settings


def compose_model(base, settings, *, ple_index=None, mtp_setup=None):
    """Add the optional output head, backbone, and lookup memory to stock Qwen.

    mtp_setup is (model snapshot, revision, auxiliary loss weight, depth).
    Training owns data and placement; the model package owns execution.
    """
    if mtp_setup is not None:
        from .mtp import enable

        enable(base, *mtp_setup)
    if settings['architecture'] in RECURRENT or settings.get('gated_residual'):
        apply_architecture(base, **{key: value for key, value in settings.items() if key != 'version'})
    if ple_index is not None:
        from .ple import attach

        attach(base, ple_index)
    return base


def apply_architecture(base, architecture='dense', layers=None, repeats=None, experts=None, *,
                       gated_residual=False, loop_layers=None):
    """Apply a research architecture to a freshly loaded stock Qwen3.5 causal LM.

    ``layers`` is the serialized, authoritative interval when restoring a
    checkpoint. ``loop_layers`` is only a fresh-layout input.
    """
    settings = architecture_settings(architecture, layers, repeats, experts, gated_residual=gated_residual,
                                     depth=len(base.model.layers), loop_layers=loop_layers)
    if hasattr(base, '_kai_architecture'):
        raise ValueError('Architecture already applied; load a fresh stock base')
    architecture = settings['architecture']
    decoder = base.model
    if gated_residual:
        from .gated_residual import enable

        enable(decoder)
    if architecture == 'dense':
        if gated_residual:
            base._kai_architecture = settings
        return base
    layers = settings['layers']
    if layers[-1] >= len(decoder.layers):
        raise ValueError(f'architecture layer {layers[-1]} outside {len(decoder.layers)} decoder layers')
    from .dual_loop import DualLoopBackbone

    base.model = DualLoopBackbone(decoder, layers=layers)
    base.config.use_cache = False
    if base.generation_config is not None:
        base.generation_config.use_cache = False
    base._kai_architecture = settings
    return base
