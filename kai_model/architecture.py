"""Compose KAI's independently selected model features without renaming weights."""
from .architecture_config import RECURRENT, architecture_settings, stored_lora_version


def compose_model(base, settings, *, ple_index=None, mtp_setup=None):
    """Add the optional output head, backbone, and lookup memory to stock Qwen.

    mtp_setup is (model snapshot, revision, auxiliary loss weight, depth).
    Training owns data and placement; the model package owns execution.
    """
    if mtp_setup is not None:
        from .mtp import enable

        enable(base, *mtp_setup)
    if (settings['architecture'] in RECURRENT or settings.get('gated_residual')
            or settings.get('s0') or settings.get('esc') or settings.get('block_attnres') or settings.get('loop_lora')
            or 'lastkv_chunk_size' in settings):
        options = {key: value for key, value in settings.items() if key != 'version'}
        options['loop_lora_version'] = stored_lora_version(settings)
        apply_architecture(base, **options)
    if ple_index is not None:
        from .ple import attach

        attach(base, ple_index)
    return base


def apply_architecture(base, architecture='dense', layers=None, repeats=None, experts=None, *,
                       gated_residual=False, esc=False, loop_layers=None, loop_lora=False, loop_lora_rank=None,
                       loop_lora_version=None, block_attnres=False, s0=False, lastkv_chunk_size=None):
    """Apply a research architecture to a freshly loaded stock Qwen3.5 causal LM.

    ``layers`` is the serialized, authoritative interval when restoring a
    checkpoint. ``loop_layers`` is only a fresh-layout input.
    """
    settings = architecture_settings(architecture, layers, repeats, experts, gated_residual=gated_residual, esc=esc,
                                     s0=s0, block_attnres=block_attnres, depth=len(base.model.layers), loop_layers=loop_layers,
                                     loop_lora=loop_lora, loop_lora_rank=loop_lora_rank,
                                     loop_lora_version=loop_lora_version, lastkv_chunk_size=lastkv_chunk_size)
    if hasattr(base, '_kai_architecture'):
        raise ValueError('Architecture already applied; load a fresh stock base')
    architecture = settings['architecture']
    decoder = base.model
    if gated_residual:
        from .gated_residual import enable

        enable(decoder)
    if architecture in RECURRENT:
        from .dual_loop import DualLoopBackbone

        base.model = DualLoopBackbone(decoder, layers=settings['layers'])
        if loop_lora:
            from .loop_lora import enable

            enable(base.model, settings['loop_lora_rank'], stored_lora_version(settings))
        base.config.use_cache = False
        if base.generation_config is not None:
            base.generation_config.use_cache = False
    if esc:
        from .forward import enable_esc

        base.model = enable_esc(base.model)
    if block_attnres:
        from .block_attnres import enable

        base.model = enable(base.model)
    if s0:
        from .s0 import enable

        enable(base.model)
    if lastkv_chunk_size is not None:
        from .lastkv import enable

        base.model = enable(base.model, lastkv_chunk_size)
        base.config.use_cache = False
        if base.generation_config is not None:
            base.generation_config.use_cache = False
    if architecture in RECURRENT or gated_residual or esc or block_attnres or s0 or lastkv_chunk_size is not None:
        base._kai_architecture = settings
    return base
