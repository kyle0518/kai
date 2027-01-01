"""Full language-model updates, with one optimizer: CPU, split CUDA, or TorchTPU with FP32 CPU masters.

No PEFT wrappers, no detached device dispatch and no FP16 optimizer parameters.
One checkpoint is both the resumable training state and the next stage's input.
"""
from contextlib import nullcontext
import json
from pathlib import Path

from . import lineage, mp_layout, optimizer_mix, prepare_sft, qwen
from kai_model.architecture_config import DEFAULT_LOOP_LAYERS, RECURRENT, architecture_settings, stored_lora_version

# torch.optim.Adafactor uses a *relative* step size, not AdamW's absolute LR.
LR = {'cpt': 3e-4, 'sft': 2e-4, 'rl': 2e-5, 'qat': 5e-5}
OPTIMIZER = 'torch-adafactor-fp32-v1'
OPTIMIZER_IDS = {'adafactor': OPTIMIZER, 'adamw': 'torch-adamw-fp32-v1',
                 'muon': 'torch-muon-adamw-rms-fp32-v1', 'lion': 'kai-lion-fp32-v1',
                 'mix': optimizer_mix.ID}
# Starting points for continued training of a pretrained model, not pretraining from scratch.
ADAM_STYLE_LR = {'cpt': 2e-5, 'sft': 1e-5, 'qat': 5e-6}
LION_LR = {'cpt': 5e-6, 'sft': 3e-6, 'rl': 5e-6, 'qat': 1.5e-6}


def default_lr(stage, kind):
    rates = {'adafactor': LR, 'lion': LION_LR}
    return rates.get(kind, ADAM_STYLE_LR)[stage]


def restore_lion(args, saved):
    # A checkpoint records both the optimizer rule and its peak LR.
    if saved.get('optimizer') != OPTIMIZER_IDS['lion']:
        return
    if not getattr(args, '_optimizer_explicit', True):
        if args.device == 'tpu' or getattr(args, 'fsdp_cpu_offload', False):
            raise ValueError('Cannot resume Lion on TPU or with FSDP CPU offload')
        args.optimizer = 'lion'
    if args.optimizer == 'lion' and not getattr(args, '_lr_explicit', True):
        args.learning_rate = saved['lr']


FORMAT = 'kai-full-text-v1'


def cost(p):
    """FP32 weights, gradients and Adafactor state; 1D parameters are unfactored."""
    factors = p.numel() if p.ndim < 2 else p.numel() // p.shape[-1] + p.numel() // p.shape[-2]
    return 8 * p.numel() + 4 * factors


def layer_costs(model, optimizer_kind='adafactor', *, mix_config=None, muon_compute_dtype='bf16'):
    """Pick a contiguous split, counting tied input/output only once.

    Leave room for the largest single-tensor optimizer update on each device.
    This is a lower bound: activations, logits and library workspaces are extra.
    """
    layers = model.model.layers
    blocks = [list(layer.parameters()) for layer in layers]
    cores = tuple(getattr(model.model, 'cores', ()))
    if cores:
        # A gate follows the device of the final layer of its variable-length core.
        for core, gate in zip(cores, model.model.loop_gates, strict=True):
            blocks[core[-1]].extend(gate.parameters())
    memory = getattr(model.model, 'kai_ple', None)
    if memory is not None:
        for index, reader in memory.readers.items():
            blocks[int(index)].extend(reader.parameters())
    inside = {id(p) for group in blocks for p in group}
    shared = [p for p in model.parameters() if id(p) not in inside]
    muon_weights = set()
    if optimizer_kind == 'muon':
        from .optimizers import hidden_matrices
        muon_weights = hidden_matrices(model)

    mixed = optimizer_mix.methods_for(model, mix_config) if optimizer_kind == 'mix' else {}

    def optimizer_bytes(p):
        kind = mixed.get(id(p), optimizer_kind)
        if kind == 'adafactor':
            return cost(p), 4 * p.numel()
        if kind == 'lion':
            from .lion import scratch_bytes

            return 12 * p.numel(), scratch_bytes(p.shape)
        if mixed.get(id(p)) == 'muon' or id(p) in muon_weights:
            # FP32 param/grad/momentum; transient Newton-Schulz matrices and Gram products.
            factor = 16 if muon_compute_dtype == 'fp32' else 8
            return 12 * p.numel(), factor * (p.numel() + min(p.shape) ** 2)
        # FP32 param/grad and two AdamW moment tensors, with foreach explicitly off.
        return 16 * p.numel(), 8 * p.numel()

    def footprint(params):
        estimates = [optimizer_bytes(p) for p in params]
        return sum(static for static, _ in estimates), max(tmp for _, tmp in estimates)

    visits = [1] * len(layers)
    for core in cores:
        for i in core:
            visits[i] += 1
    work = tuple(sum(p.numel() for p in layer) * visits[i] for i, layer in enumerate(blocks))
    return mp_layout.Costs(footprint(shared), tuple(map(footprint, blocks)), work,
                           model.lm_head.weight.numel(), tuple(cores))


def plan(model, devices, settings, optimizer_kind='adafactor', *, mix_config=None, muon_compute_dtype='bf16',
         cuts=None):
    costs = layer_costs(model, optimizer_kind, mix_config=mix_config, muon_compute_dtype=muon_compute_dtype)
    cuts = costs.partition(devices) if cuts is None else tuple(cuts)
    if len(cuts) + 1 != devices:
        raise ValueError('MP device count and cuts disagree')
    boundary = len(costs.layers) if devices == 1 else cuts[0] if devices == 2 else cuts
    return boundary, list(costs.layout(cuts))


def placement_count(device, split_model=False, *, mp_size=None):
    """Legacy --split-model uses two cards. Public MP resolves its width before probing."""
    if not split_model:
        return 1
    if device.type != 'cuda' or device.index is not None:
        raise ValueError('--split-model requires a single CUDA process, not a DDP rank')
    import torch
    count = 2 if mp_size is None else mp_size
    if not 2 <= count <= torch.cuda.device_count():
        raise ValueError(f'MP requires at least two visible CUDA GPUs and {count} for this layout')
    return count


def _place_split(model, parts):
    """Move each decoder block directly to its owning GPU, then place the shared head."""
    backbone = model.model
    layers = backbone.layers
    owner = [part['device'] for part in parts for _ in range(part['first_layer'], part['end_layer'])]
    for i, layer in enumerate(layers):
        layer.to(owner[i])
    for core, gate in zip(getattr(backbone, 'cores', ()), getattr(backbone, 'loop_gates', ()), strict=True):
        gate.to(owner[core[-1]])
    memory = getattr(backbone, 'kai_ple', None)
    if memory is not None:
        for index, reader in memory.readers.items():
            reader.to(owner[int(index)])
    # Do not stage any of the distributed modules on GPU 0, even temporarily.
    separate = [(backbone, 'layers')]
    if hasattr(backbone, 'loop_gates'):
        separate.append((backbone, 'loop_gates'))
    if memory is not None:
        separate.append((memory, 'readers'))
    removed = [(parent, key, getattr(parent, key)) for parent, key in separate]
    try:
        for parent, key, _ in removed:
            setattr(parent, key, None)
        model.to(owner[0])
    finally:
        for parent, key, value in removed:
            setattr(parent, key, value)


def resolve_architecture(args, depth):
    """Resolve a fresh width once, or validate an exact saved layout.

    The non-serialized marker belongs to the runtime args, not the checkpoint
    schema. It prevents a second construction pass from recentering saved
    layers while still letting legacy synthetic callers learn model depth.
    """
    settings = args.architecture_config
    if settings['architecture'] not in RECURRENT:
        return settings
    if getattr(args, '_kai_architecture_resolved', False) or getattr(args, 'resume', None):
        # Even a direct full.create(resume=...) caller must not recenter a
        # checkpoint's interval before the resume signature is checked.
        layers, width = settings['layers'], None
    else:
        layers = None
        width = getattr(args, 'loop_layers', None)
        if width is None:
            width = len(settings.get('layers', ())) or DEFAULT_LOOP_LAYERS
    args.architecture_config = settings = architecture_settings(
        settings['architecture'], layers=layers, repeats=settings.get('repeats'),
        experts=settings.get('experts'), gated_residual=settings.get('gated_residual', False),
        s0=settings.get('s0', False), block_attnres=settings.get('block_attnres', False),
        lastkv_chunk_size=settings.get('lastkv_chunk_size'),
        esc=settings.get('esc', False), loop_lora=settings.get('loop_lora', False),
        loop_lora_version=stored_lora_version(settings),
        loop_lora_rank=settings.get('loop_lora_rank'), depth=depth, loop_layers=width)
    args._kai_architecture_resolved = True
    return settings


def create(args, dtype, device, hardware):
    import torch
    from kai_model.architecture import compose_model
    from kai_model.forward import CachelessBackbone

    sharded = getattr(args, 'fsdp2', False)
    count = placement_count(device, getattr(args, 'split_model', False), mp_size=getattr(args, 'mp_size', None))
    model = qwen.load_model(args.model, args.revision, dtype=torch.float32,
                            attention_backend=getattr(args, 'attention_backend', 'eager'))
    from kai_model.mtp_config import DEFAULT_DEPTH

    # Synthetic trials may only learn the selected model's depth here. An
    # already resolved/saved interval is validated and preserved exactly.
    settings = resolve_architecture(args, len(model.model.layers))
    ple_index = getattr(args, '_kai_ple_index', None)
    mtp_setup = ((args.model, args.revision, args.mtp_weight, getattr(args, 'mtp_depth', DEFAULT_DEPTH))
                 if getattr(args, 'mtp', False) else None)
    compose_model(model, settings, ple_index=ple_index, mtp_setup=mtp_setup)
    from kai_model import varlen

    varlen.attach(model)
    model.requires_grad_(True)
    optimizer_kind = getattr(args, 'optimizer', None) or 'adafactor'
    mix_config = getattr(args, 'optimizer_mix', None)
    muon_compute_dtype = hardware.get('muon_compute_dtype', 'bf16')
    split, memory = plan(model, count, settings, optimizer_kind, mix_config=mix_config,
                         muon_compute_dtype=muon_compute_dtype, cuts=getattr(args, 'mp_cuts', None))
    cuts = () if count == 1 else (split,) if count == 2 else split
    if count > 2:
        args.mp_cuts = cuts
    ranges = mp_layout.intervals(len(model.model.layers), cuts)
    parts = []
    for i, (static, temporary) in enumerate(memory):
        part = dict(first_layer=ranges[i][0], end_layer=ranges[i][1],
                    parameters_gradients_state_bytes=static, largest_update_bytes=temporary)
        if device.type == 'cuda' and not sharded:
            gpu = device.index if device.index is not None else i
            torch.cuda.reset_peak_memory_stats(gpu)
            free, total = torch.cuda.mem_get_info(gpu)
            part.update(device=f'cuda:{gpu}', free_bytes=free, total_bytes=total)
            if static + temporary >= free:
                advice = (
                    'DDP puts a full copy on each GPU; replace --nproc/--ddp with --split-model '
                    'to divide one model, or use a larger GPU.' if device.index is not None
                    else 'Reduce other GPU usage or use a larger GPU.' if count > 1
                    else 'Use a larger GPU or choose --parallelism mp to split across GPUs.')
                raise RuntimeError(
                    f'cuda:{gpu}: {free / 2**30:.2f} GiB free, need at least '
                    f'{(static + temporary) / 2**30:.2f} GiB for the FP32 full-training state and '
                    f'largest {optimizer_kind} update, before activations. {advice}')
        parts.append(part)
    if count > 1 and not isinstance(model.model, CachelessBackbone):
        model.model = CachelessBackbone(model.model)
    model.config.use_cache = False
    model._kai_no_cache = (count > 1 or ple_index is not None or settings['architecture'] in RECURRENT
                           or 'lastkv_chunk_size' in settings)
    model._kai_full = True
    model._kai_muon_compute_dtype = muon_compute_dtype
    model._kai_amp = dtype if device.type == 'cuda' and dtype != torch.float32 else None
    from kai_model.hf_compat import enable_checkpointing
    enable_checkpointing(model)
    if count > 1:
        _place_split(model, parts)
        torch.cuda.empty_cache()
    elif sharded:
        # FSDP2 moves per-unit shards to the rank device after any phase transfer.
        # Never materialize a full replica on CUDA even for a moment.
        parts = []
    elif args.device == 'tpu':
        from . import tpu_full
        tpu_full.place(model, device, hardware)
        parts = [dict(device=str(device), first_layer=0, end_layer=len(model.model.layers),
                      bf16_weight_gradient_bytes=hardware['compute_weight_gradient_bytes'])]
    else:
        model.to(device)
    if model.config.tie_word_embeddings:
        model.tie_weights()
        if model.lm_head.weight is not model.model.embed_tokens.weight:
            raise RuntimeError('Input/output weight tying was lost')
    params = list(weights(model).values())
    n = sum(p.numel() for p in params)
    if not n or any(not p.requires_grad or p.dtype != torch.float32 for p in params):
        raise RuntimeError('Every text parameter must be trainable and stored in FP32')
    hardware.update(total_parameters=n, trainable_parameters=n, storage_dtype='float32',
                    optimizer=OPTIMIZER_IDS[optimizer_kind], partitions=parts,
                    physical_layers=len(model.model.layers),
                    logical_layers=len(getattr(model.model, 'schedule', model.model.layers)),
                    parameter_and_optimizer_bytes=sum(pair[0] for pair in memory))
    if 'lastkv_chunk_size' in settings:
        hardware.update(lastkv_chunk_size=settings['lastkv_chunk_size'],
                        lastkv_gate_parameters=sum(p.numel() for name, p in weights(model).items()
                                                   if name.endswith('.kai_lastkv_gate')))
    if settings.get('loop_lora'):
        from kai_model.loop_lora import norm_sources, parameter_names

        named = weights(model)
        names = parameter_names(settings, moe=model.config.model_type == 'qwen3_5_moe_text')
        hardware.update(loop_lora_rank=settings['loop_lora_rank'], loop_lora_layers=list(model.model.loop_lora_layers),
                        loop_lora_parameters=sum(named[k].numel() for k in names),
                        loop_rmsnorm_parameters=sum(named[k].numel() for k in norm_sources(settings)))
    if settings.get('s0'):
        from kai_model.s0 import parameter_names

        states = parameter_names(model.model)
        hardware.update(s0_layers=len(states), s0_parameters=sum(p.numel() for k, p in weights(model).items()
                                                               if k in states))
    if settings.get('block_attnres'):
        hardware['block_attnres_parameters'] = sum(p.numel() for p in model.model.kai_block_attnres.parameters())
    if settings.get('esc'):
        hardware['esc_parameters'] = model.model.kai_esc.numel()
    if settings.get('gated_residual'):
        from kai_model.gated_residual import parameter_names

        names = parameter_names(weights(model))
        hardware.update(gated_residual_modules=2 * len(model.model.layers),
                        gated_residual_parameters=sum(p.numel() for name, p in weights(model).items() if name in names))
    if ple_index is not None:
        module = model.model.kai_ple
        hardware['ple'] = {**module.settings,
                           'added_parameters': sum(p.numel() for p in module.parameters())}
    if settings['architecture'] == 'dualloop':
        schedule = model.model.schedule
        hardware.update(loop_cores=[list(core) for core in model.model.cores],
                        loop_gate_parameters=sum(p.numel() for p in model.model.loop_gates.parameters()),
                        logical_attention_visits=sum(model.config.layer_types[i] == 'full_attention' for i in schedule),
                        partition_layer_visits=[sum(p['first_layer'] <= i < p['end_layer'] for i in schedule)
                                                for p in parts])
    return model


def precision(model):
    import torch
    dtype = getattr(model, '_kai_amp', None)
    return (torch.autocast('cuda', dtype=dtype, cache_enabled=False)
            if dtype is not None else nullcontext())


def weights(model):
    masters = getattr(model, '_kai_host_weights', None)
    return masters if masters is not None else dict(model.named_parameters())


def gradient_parameters(model):
    if hasattr(model, '_kai_host_weights'):
        from .tpu_full import take_gradients
        return take_gradients(model)
    return [p for p in model.parameters() if p.requires_grad]


def refreshed(model):
    if hasattr(model, '_kai_host_weights'):
        from .tpu_full import refresh
        refresh(model)


def zero_grad(model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    if hasattr(model, '_kai_host_weights'):
        model.zero_grad(set_to_none=True)


def optimizer(model, lr, kind='adafactor', *, mix_config=None, stage=None, pretrained_ple=False):
    import torch
    params = list(weights(model).values())
    sharded = getattr(model, '_kai_fsdp2', False)
    muon_compute_dtype = getattr(model, '_kai_muon_compute_dtype', 'bf16')
    if kind == 'mix':
        from .mixed_optimizer import MixedOptimizer

        return MixedOptimizer(model, lr=lr, stage=stage, reference_lr=default_lr(stage, kind) if stage else lr,
                              config=mix_config, sharded=sharded, pretrained_ple=pretrained_ple,
                              muon_compute_dtype=muon_compute_dtype)
    if kind == 'muon':
        from .optimizers import MuonAdamW, hidden_matrices
        matrices = hidden_matrices(model)
        return MuonAdamW([p for p in params if id(p) in matrices],
                        [p for p in params if id(p) not in matrices], lr=lr, sharded=sharded,
                        muon_compute_dtype=muon_compute_dtype)
    if kind == 'lion':
        from .lion import Lion

        return Lion(params, lr=lr)
    if kind == 'adamw':
        return torch.optim.AdamW(params, lr=lr, weight_decay=0., foreach=False)
    if kind != 'adafactor':
        raise ValueError(f'Unknown full-training optimizer: {kind}')
    # Use FP32 parameters and factored second moments (no parameter-sized momentum).
    cls = torch.optim.Adafactor
    if sharded:
        from .fsdp_optimizers import ShardedAdafactor

        cls = ShardedAdafactor
    return cls(params, lr=lr, eps=(1e-16, 1e-3), foreach=False)


def signature(args):
    from kai_model import mtp_config, ple_config

    ple = getattr(args, '_kai_ple_index', None)
    kind = getattr(args, 'optimizer', None) or 'adafactor'
    return dict(optimizer=OPTIMIZER_IDS[kind], storage_dtype='float32', architecture=args.architecture_config,
                **({'optimizer_mix': args.optimizer_mix, 'optimizer_mix_ple_pretrained': args.pretrained_ple}
                   if kind == 'mix' else {}),
                **({'placement': 'bf16-replica-fp32-host-v1'} if args.device == 'tpu' else {}),
                **mp_layout.signature(args),
                **({'mtp': mtp_config.from_args(args)} if getattr(args, 'mtp', False) else {}),
                **({'ple': ple_config.metadata(ple)} if ple is not None else {}),
                loop_init=None, targets=['all_text_parameters'])


def inspect(folder, stage, model, revision, tokenizer, snapshots, *, wandb_state=None):
    """Validate a complete run before transferring weights; never inherit optimizer state."""
    run = json.loads((folder / 'run.json').read_text(encoding='utf-8'))
    sig = run['signature']
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    if sig.get('method') != 'full' or summary.get('format') != FORMAT:
        raise ValueError('Expected a completed full text-model run, not an adapter')
    if stage != 'eval' and sig['stage'] not in lineage.PREVIOUS[stage]:
        raise ValueError(f"Cannot initialize {stage} from {sig['stage']}")
    if (sig['template_sha256'] != lineage.template_hash(tokenizer) or sig['snapshots'] != snapshots
            or (not snapshots and (sig['model'], sig['revision']) != (model, revision))):
        raise ValueError('Full run used a different model, revision or chat template')
    arch = sig['architecture']
    if (arch['architecture'] not in ('dense', *RECURRENT) or
            architecture_settings(arch['architecture'], arch['layers'], arch['repeats'], arch['experts'],
                                  s0=arch.get('s0', False),
                                  lastkv_chunk_size=arch.get('lastkv_chunk_size'),
                                  block_attnres=arch.get('block_attnres', False),
                                  loop_lora=arch.get('loop_lora', False),
                                  loop_lora_rank=arch.get('loop_lora_rank'),
                                  loop_lora_version=stored_lora_version(arch),
                                  gated_residual=arch.get('gated_residual', False), esc=arch.get('esc', False)) != arch):
        raise ValueError('Invalid full run architecture: choose Dense or Loop')
    if arch.get('lastkv_chunk_size') and stage not in ('cpt', 'sft', 'eval'):
        raise ValueError('LastKV supports full CPT/SFT and PyTorch evaluation only')
    if arch.get('s0') and stage not in ('cpt', 'sft', 'eval'):
        raise ValueError('S0 supports full CPT/SFT and PyTorch evaluation only')
    if arch.get('block_attnres') and stage not in ('cpt', 'sft', 'eval'):
        raise ValueError('Block AttnRes supports full CPT/SFT and unquantized evaluation, not GGUF/QAT/RL')
    if arch.get('esc') and stage not in ('cpt', 'sft', 'eval'):
        raise ValueError('ESC supports full CPT/SFT and unquantized evaluation, not GGUF/QAT/RL')
    if arch.get('gated_residual') and stage not in ('cpt', 'sft', 'eval'):
        raise ValueError('Gated Residual supports full CPT/SFT and unquantized evaluation only; '
                         'stock GGUF/QAT/RL is not supported')
    if arch['architecture'] in RECURRENT and stage not in ('cpt', 'sft', 'eval'):
        raise ValueError('Loop supports full CPT/SFT and unquantized evaluation only; stock GGUF/QAT/RL is not supported')
    if sig.get('ple') and (stage not in ('cpt', 'sft', 'eval') or arch['architecture'] not in ('dense', 'dualloop')):
        raise ValueError('PLE supports full Dense/Loop CPT/SFT and unquantized evaluation, not GGUF/QAT/RL')
    progress = summary['step'] - summary['start_step']
    recovery = summary.get('finalize_only') is True
    attempt_key = 'attempts' if sig['stage'] == 'rl' else 'attempt'
    finalized = (recovery and summary.get('training_complete') is True
                 and progress == 0 and summary['step'] > 0
                 and type(summary.get(attempt_key)) is int
                 and (summary.get('validation_loss_after') is not None
                      or summary.get('validation_after') is not None))
    if finalized:
        import torch
        state = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True, mmap=True)
        extra = state.get('extra') or {}
        finalized = (state.get('step') == summary['step'] and extra.get('phase') == 'publish'
                     and extra.get(attempt_key) == summary[attempt_key])
        del state
    if (progress < 0 or (recovery and not finalized) or (progress == 0 and not finalized)
            or summary['checkpoint_sha256'] != prepare_sft.file_hash(folder / 'checkpoint.pt')):
        raise ValueError('Previous full run is incomplete or its checkpoint changed')
    continuation = {}
    if stage == 'cpt':
        import torch
        from .hub_generation import completed_metadata

        state = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True, mmap=True)
        completed_metadata(state, run, summary, summary['checkpoint_sha256'])
        continuation['cpt_history'] = lineage.cpt_parent_record(folder, state, summary)
        if wandb_state is not None:
            # Monitoring offsets are not training lineage or optimizer state.
            wandb_state.update(wandb=state.get('wandb'), step=state['step'], attempt=summary['attempt'])
        del state
    from .runtime_identity import FIELD, parent_record
    return dict(stage=sig['stage'], architecture=arch, loop_init=sig['loop_init'],
                **{FIELD: parent_record(sig,run.get('versions'))},
                **continuation,
                **({'mtp': sig['mtp']} if 'mtp' in sig else {}),
                **({'ple': sig['ple']} if 'ple' in sig else {}),
                data_lineage=sig.get('data_lineage'),
                checkpoint_sha256=summary['checkpoint_sha256'], step=summary['step'])


def initialize(model, folder, parent):
    """Read only trusted KAI files; memory-map the CPU copy rather than loading two models."""
    import torch
    state = torch.load(folder / 'checkpoint.pt', map_location='cpu', mmap=True, weights_only=True)
    sig = json.loads((folder / 'run.json').read_text(encoding='utf-8'))['signature']
    if (state['signature'] != sig or state['step'] != parent['step'] or
            sig['architecture'] != parent['architecture'] or sig['loop_init'] != parent['loop_init'] or
            sig['method'] != 'full' or sig['stage'] != parent['stage']):
        raise ValueError('Checkpoint does not belong to the specified full run')
    from kai_model import ple, ple_config

    index = ple_config.from_checkpoint(state)
    if sig.get('ple') != parent.get('ple'):
        raise ValueError('Previous stage PLE metadata does not match')
    module = getattr(model.model, 'kai_ple', None)
    if parent.get('drops_ple'):
        if index is None or module is not None:
            raise ValueError('Invalid PLE stage transfer')
    elif index is not None:
        if module is None:
            ple.attach(model, index)
        elif module.settings != sig['ple']:
            raise ValueError('Previous stage PLE index or groups do not match')
    params = weights(model)
    saved = state['full']
    new_lora = set()
    new_norms = {}
    if sig['architecture'].get('loop_lora') or parent.get('initializes_loop_lora'):
        from kai_model.loop_lora import norm_sources, parameter_names

        moe = model.config.model_type == 'qwen3_5_moe_text'
        expected = parameter_names(sig['architecture'], moe=moe)
        expected_norms = norm_sources(sig['architecture'])
        if {k for k in saved if '.kai_second_norm.' in k} != expected_norms.keys():
            raise ValueError('Loop RMSNorm checkpoint metadata and tensors disagree')
        if {k for k in saved if '.kai_lora_' in k} != expected:
            raise ValueError('Loop LoRA checkpoint metadata and tensors disagree')
        if parent.get('drops_loop_lora'):
            saved = {k: v for k, v in saved.items() if k not in expected and k not in expected_norms}
        if parent.get('initializes_loop_lora'):
            new_lora = parameter_names(model._kai_architecture, moe=moe)
            new_norms = norm_sources(model._kai_architecture)
            if expected or not new_lora or not new_lora <= params.keys():
                raise ValueError('Invalid Loop LoRA stage transfer')
    new_states = set()
    if sig['architecture'].get('s0') or parent.get('initializes_s0') or parent.get('drops_s0'):
        from kai_model.s0 import parameter_names

        states = parameter_names(model.model)
        expected_states = states if sig['architecture'].get('s0') else set()
        if not states or {k for k in saved if k.endswith('.kai_s0')} != expected_states:
            raise ValueError('S0 checkpoint metadata and tensors disagree')
        if parent.get('drops_s0'):
            if not expected_states or states & params.keys():
                raise ValueError('Invalid S0 stage transfer')
            saved = {k: v for k, v in saved.items() if k not in states}
        if parent.get('initializes_s0'):
            if expected_states or not states <= params.keys():
                raise ValueError('Invalid S0 stage transfer')
            new_states = states
    block_keys = {'model.kai_block_attnres.query', 'model.kai_block_attnres.gate'}
    expected_block = block_keys if sig['architecture'].get('block_attnres') else set()
    if {k for k in saved if k.startswith('model.kai_block_attnres.')} != expected_block:
        raise ValueError('Block AttnRes checkpoint metadata and tensors disagree')
    if parent.get('drops_block_attnres'):
        if not expected_block or block_keys & params.keys():
            raise ValueError('Invalid Block AttnRes stage transfer')
        saved = {k: v for k, v in saved.items() if k not in block_keys}
    esc_key = 'model.kai_esc'
    if bool(sig['architecture'].get('esc')) != (esc_key in saved):
        raise ValueError('ESC checkpoint metadata and tensors disagree')
    if parent.get('drops_esc'):
        if esc_key not in saved or esc_key in params:
            raise ValueError('Invalid ESC stage transfer')
        saved = {name: value for name, value in saved.items() if name != esc_key}
    if parent.get('drops_ple'):
        saved = {name: param for name, param in saved.items() if not name.startswith('model.kai_ple.')}
    if parent.get('drops_loop'):
        removed = {name for name in saved if name.startswith('model.loop_gates.')}
        if sig['architecture']['architecture'] != 'dualloop' or len(removed) != 4:
            raise ValueError('Invalid Loop-to-Dense stage transfer')
        saved = {name: param for name, param in saved.items() if name not in removed}
    if parent.get('drops_gated_residual'):
        from kai_model.gated_residual import parameter_names

        removed = parameter_names(saved)
        if not sig['architecture'].get('gated_residual') or len(removed) != 4 * len(model.model.layers):
            raise ValueError('Invalid Gated Residual stage transfer')
        saved = {name: param for name, param in saved.items() if name not in removed}
    new_ple = ({name for name in params if name.startswith('model.kai_ple.')}
               if index is None and module is not None else set())
    # A stage can explicitly switch MTP on/off. The text trunk must always match.
    # Stock inference/export ignores auxiliary parameters; when enabling after a
    # non-MTP stage use the official pretrained auxiliary weights already loaded.
    new_gates = ({name for name in params if name.startswith('model.loop_gates.')}
                 if parent.get('initializes_dualloop') else set())
    if parent.get('initializes_dualloop') and (sig['architecture']['architecture'] != 'dense'
            or getattr(model, '_kai_architecture', {}).get('architecture') != 'dualloop'
            or len(new_gates) != 4):
        raise ValueError('Invalid Dense-to-Loop stage transfer')
    if parent.get('initializes_block_attnres'):
        if expected_block or not block_keys <= params.keys():
            raise ValueError('Invalid Block AttnRes stage transfer')
        new_gates |= block_keys
    if parent.get('initializes_esc'):
        if esc_key in saved or esc_key not in params:
            raise ValueError('Invalid ESC stage transfer')
        new_gates.add(esc_key)
    if parent.get('initializes_gated_residual'):
        from kai_model.gated_residual import parameter_names

        gated_names = parameter_names(params)
        if (sig['architecture'].get('gated_residual') or not
                getattr(model, '_kai_architecture', {}).get('gated_residual') or len(gated_names) != 4 * len(model.model.layers)):
            raise ValueError('Invalid Gated Residual stage transfer')
        new_gates |= gated_names
    # Preserve the fresh random down-projections and zero up-projections.
    initialized = new_gates | new_ple | new_lora | new_norms.keys() | new_states
    if ({k for k in params if not k.startswith('mtp.')} - initialized !=
            {k for k in saved if not k.startswith('mtp.')}):
        raise ValueError('Full model parameter names do not match')
    if bool(sig.get('mtp')) != any(k.startswith('mtp.') for k in saved):
        raise ValueError('MTP checkpoint metadata and tensors disagree')
    if any(k.startswith('mtp.') for k in params) and any(k.startswith('mtp.') for k in saved):
        if params.keys() - initialized != saved.keys():
            raise ValueError('MTP parameter names do not match')

    with torch.no_grad():
        for name, param in params.items():
            if name in new_gates or name in new_states:
                param.zero_()
                continue
            # New adapters must start from the trained parent, not the base snapshot.
            if name in new_norms:
                param.copy_(saved[new_norms[name]])
                continue
            if name in initialized or (name not in saved and name.startswith('mtp.')):
                continue
            value = saved[name]
            if value.dtype != torch.float32 or value.shape != param.shape:
                raise ValueError(f'Invalid full parameter: {name}')
            param.copy_(value)
    refreshed(model)
    return model


def result(out):
    return dict(format=FORMAT, checkpoint_sha256=prepare_sft.file_hash(out / 'checkpoint.pt'))


def resolve(args, tokenizer, snapshots):
    """Keep compatible trunk weights while honoring explicit switches on a new SFT stage."""
    if not args.init_full:
        return None
    if args.stage == 'cpt' and not getattr(args, 'resume', None):
        args._kai_cpt_parent_wandb = {}
        parent = inspect(args.init_full, args.stage, args.model, args.revision, tokenizer, snapshots,
                         wandb_state=args._kai_cpt_parent_wandb)
    else:
        parent = inspect(args.init_full, args.stage, args.model, args.revision, tokenizer, snapshots)
    prior, target = parent['architecture'], args.architecture_config
    if prior.get('lastkv_chunk_size') != target.get('lastkv_chunk_size'):
        raise ValueError('Stage transfer requires the same --lastkv-chunk-size as the previous full run')
    if prior['architecture'] == target['architecture'] and prior['architecture'] in RECURRENT:
        # Gates are tied to core boundaries even though their tensor shapes do
        # not change. Inherit the exact saved interval when width is omitted;
        # never silently reuse gates after an explicit width change.
        requested = getattr(args, 'loop_layers', None)
        saved_width = len(prior['layers'])
        if requested is not None and requested != saved_width:
            raise ValueError('Cannot change Loop width during stage transfer; initialize fresh gates explicitly')
        rank = target.get('loop_lora_rank')
        version = stored_lora_version(target)
        if prior.get('loop_lora') and target.get('loop_lora'):
            rank = prior['loop_lora_rank']
            version = stored_lora_version(prior)
            if getattr(args, 'loop_lora_rank', None) not in (None, rank):
                raise ValueError('Cannot change Loop LoRA rank during stage transfer')
        target = args.architecture_config = architecture_settings(
            prior['architecture'], layers=prior['layers'], repeats=prior['repeats'],
            loop_lora=target.get('loop_lora', False), loop_lora_rank=rank, loop_lora_version=version,
            s0=target.get('s0', False), block_attnres=target.get('block_attnres', False),
            lastkv_chunk_size=target.get('lastkv_chunk_size'),
            experts=prior['experts'], gated_residual=target.get('gated_residual', False), esc=target.get('esc', False),
            depth=getattr(args, '_kai_depth', None))
        args._kai_architecture_resolved = True
    if args.stage != 'sft':
        if prior != target:
            raise ValueError('Architecture mismatch with the previous full run')
        if args.stage == 'cpt':
            from kai_model import mtp_config
            if bool(parent.get('ple')) != bool(getattr(args, 'ple', False)):
                raise ValueError('CPT continuation requires the identical trained PLE index')
            mtp = mtp_config.from_args(args) if getattr(args, 'mtp', False) else None
            if mtp != parent.get('mtp'):
                raise ValueError('CPT continuation requires the identical trained MTP settings')
        return parent

    if prior['architecture'] != target['architecture']:
        parent['initializes_dualloop' if target['architecture'] == 'dualloop' else 'drops_loop'] = True
    if bool(prior.get('loop_lora')) != bool(target.get('loop_lora')):
        parent['initializes_loop_lora' if target.get('loop_lora') else 'drops_loop_lora'] = True
    if bool(prior.get('s0')) != bool(target.get('s0')):
        parent['initializes_s0' if target.get('s0') else 'drops_s0'] = True
    if bool(prior.get('block_attnres')) != bool(target.get('block_attnres')):
        parent['initializes_block_attnres' if target.get('block_attnres') else 'drops_block_attnres'] = True
    if bool(prior.get('esc')) != bool(target.get('esc')):
        parent['initializes_esc' if target.get('esc') else 'drops_esc'] = True
    if bool(prior.get('gated_residual')) != bool(target.get('gated_residual')):
        parent['initializes_gated_residual' if target.get('gated_residual') else 'drops_gated_residual'] = True
    if parent.get('ple') and not getattr(args, 'ple', False):
        parent['drops_ple'] = True
    return parent


def check_gradients(model):
    missing = [name for name, param in model.named_parameters() if param.grad is None]
    if missing:
        raise RuntimeError(f'Full training disconnected parameters: {missing}')


def peaks(hardware):
    import torch
    return [torch.cuda.max_memory_allocated(i) for i in range(len(hardware['partitions']))]
