"""Visible GPU inventory, model revision resolution and meta-device sizing."""
from dataclasses import dataclass
import gc
from pathlib import Path

from kai_model import loss_config, ple_config
from .. import float8_training, precision, qwen
from ..arguments import default_model_revision
from ..plan_memory import Shape


@dataclass(frozen=True)
class GPU:
    index: int
    name: str
    free: int
    total: int
    bf16: bool
    fp16: bool = True
    tf32: bool | None = None
    sms: int = 1
    peers: tuple = ()
    float8: bool = False

    def __post_init__(self):
        if self.tf32 is None:
            object.__setattr__(self, 'tf32', self.bf16)

    def capabilities(self):
        return precision.Capabilities(self.bf16, self.fp16, self.tf32)


def reclaim_unused_memory(torch, cuda_available):
    """Release only memory this process no longer uses, before taking the snapshot."""
    gc.collect()
    if cuda_available:
        torch.cuda.empty_cache()


def detect(torch):
    cards, errors = [], []
    cuda_available = torch.cuda.is_available()
    try:
        reclaim_unused_memory(torch, cuda_available)
    except (RuntimeError, OSError) as error:
        errors.append(f'Could not release unused memory in this process: {error}')
    count = torch.cuda.device_count() if cuda_available else 0
    for index in range(count):
        try:
            with torch.cuda.device(index):
                free, total = torch.cuda.mem_get_info()
                caps = precision.capable(torch, index)
                try:
                    sms = torch.cuda.get_device_properties(index).multi_processor_count
                    peers = tuple(j for j in range(count) if j != index and torch.cuda.can_device_access_peer(index, j))
                except (RuntimeError, AttributeError, OSError):
                    sms, peers = 1, ()
                cards.append(GPU(index, torch.cuda.get_device_name(index), free, total,
                                 caps.bf16, caps.fp16, caps.tf32, sms, peers,
                                 caps.bf16 and float8_training.supported(torch, index)))
        except (RuntimeError, OSError) as error:
            errors.append(f'cuda:{index}: unable to measure memory: {error}')
    nccl = bool(count and torch.distributed.is_available() and torch.distributed.is_nccl_available())
    return cards, count, nccl, errors


def pinned_text_config():
    return qwen.pinned_text_config()


def model_revision(model, requested):
    """Resolve the Hub default head for an unpinned model, then keep that SHA."""
    revision = requested or default_model_revision(model)
    if revision or Path(model).is_dir():
        return qwen.training_revision(model, revision)

    from huggingface_hub import HfApi
    from huggingface_hub.errors import HTTPError

    try:
        commit = HfApi().model_info(str(model), timeout=15).sha
    except (HTTPError, OSError) as exc:
        raise ValueError(f'Cannot resolve the latest commit for {model}. Check Hub access, '
                         'pass --revision with a commit SHA, or use a local snapshot.') from exc
    if not qwen.is_revision_commit(commit):
        raise ValueError(f'Cannot pin {model}: Hub did not return a commit SHA')
    return commit.lower()


def architecture_for(args, depth):
    from kai_model.architecture_config import architecture_settings

    return architecture_settings(getattr(args, 'architecture', 'dense'), depth=depth,
                                 block_attnres=getattr(args, 'block_attnres', False),
                                 s0=getattr(args, 's0', False),
                                 lastkv_chunk_size=getattr(args, 'lastkv_chunk_size', None),
                                 esc=getattr(args, 'esc', False), gated_residual=getattr(args, 'gated_residual', False),
                                 loop_lora=getattr(args, 'loop_lora', False),
                                 loop_lora_rank=getattr(args, 'loop_lora_rank', None),
                                 loop_layers=getattr(args, 'loop_layers', None))


def model_budget(args, torch):
    from .. import full, optimizer_mix
    from kai_model.architecture import compose_model

    revision = model_revision(args.model, args.revision)
    linear_ce = loss_config.resolve(args)
    config = qwen.config_for_model(args.model, revision)
    _, causal_lm = qwen.text_classes(config.model_type)
    if args.max_length is not None and args.max_length > config.max_position_embeddings:
        raise ValueError(f'--max-length exceeds the model context ({config.max_position_embeddings:,})')
    settings = architecture_for(args, config.num_hidden_layers)
    selected_groups = None
    # Meta tensors provide shapes only. Never read safetensors or allocate model weights.
    with torch.device('meta'):
        model = causal_lm(config)
        model.tie_weights()
        if getattr(args, 'mtp', False):
            from kai_model.mtp import Predictor

            model.mtp = Predictor(model.config)
        ple_index = None
        if getattr(args, 'ple', False):
            width = len(settings['layers']) if settings['architecture'] == 'dualloop' else 8
            default = ple_config.default_for_model(
                config.num_hidden_layers, config.model_type, width,
                settings['layers'] if settings['architecture'] == 'dualloop' else None)
            selected = ple_config.groups(args.ple_groups or default)
            selected_groups = selected
            ple_index = dict(version=ple_config.VERSION, groups=list(selected), excluded=[], bigram=[], trigram=[])
        compose_model(model, settings, ple_index=ple_index)
    if not all(p.is_meta for p in model.parameters()):
        raise RuntimeError('The model did not support allocation-free shape inspection')
    if config.tie_word_embeddings and model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError('Could not verify the input/output weight tie in the memory estimate')
    params = tuple(model.parameters())
    shape = Shape.from_model(model, config)
    fp8 = float8_training.inventory(model, getattr(args, 'float8', None))
    shapes = tuple(tuple(p.shape) for p in params)
    choices = getattr(args, 'optimizer_candidates', (args.optimizer,))
    matrices = set()
    if 'muon' in choices:
        from ..optimizers import hidden_matrices

        matrices = hidden_matrices(model)
    from ..host_memory import available_bytes
    host_available = available_bytes()
    by_optimizer = {}
    for kind in choices:
        mix_config = getattr(args, 'optimizer_mix', None)
        _, single = full.plan(model, 1, settings, kind, mix_config=mix_config)
        cut, split = (full.plan(model, 2, settings, kind, mix_config=mix_config)
                      if len(model.model.layers) > 1 else (None, ()))
        methods = optimizer_mix.methods_for(model, mix_config) if kind == 'mix' else None
        uses_muon = optimizer_mix.requires_muon(kind, mix_config)
        fp32 = None
        if uses_muon:
            _, fp32_single = full.plan(model, 1, settings, kind, mix_config=mix_config, muon_compute_dtype='fp32')
            fp32_cut, fp32_split = (
                full.plan(model, 2, settings, kind, mix_config=mix_config, muon_compute_dtype='fp32')
                if len(model.model.layers) > 1 else (None, ()))
            fp32 = dict(single=fp32_single[0], split=tuple(fp32_split), cut=fp32_cut,
                        mp_costs=full.layer_costs(model, kind, mix_config=mix_config, muon_compute_dtype='fp32'))
        muon_masks = tuple(id(p) in matrices for p in params) if kind == 'muon' else None
        by_optimizer[kind] = dict(single=single[0], split=tuple(split), cut=cut,
                                  mp_costs=full.layer_costs(model, kind, mix_config=mix_config),
                                  shapes=shapes, muon_masks=muon_masks, shape=shape,
                                  optimizer_methods=tuple(methods[id(p)] for p in params) if methods else None,
                                  requires_muon=uses_muon, fp32_muon=fp32,
                                  config=config.to_dict(), parameters=sum(p.numel() for p in params),
                                  host_available_bytes=host_available,
                                  context_limit=config.max_position_embeddings,
                                  architecture=settings, ple_groups=selected_groups,
                                  linear_ce=linear_ce, float8=fp8,
                                  mtp_depth=args.mtp_depth if getattr(args, 'mtp', False) else 0)
    return revision, dict(by_optimizer[choices[0]], by_optimizer=by_optimizer)


def selected_visibility(indices, count, original):
    if original is None and tuple(indices) == tuple(range(count)):
        return None
    mapping = original.split(',') if original is not None else list(map(str, range(count)))
    if len(mapping) < count:
        raise ValueError('Cannot preserve the original CUDA_VISIBLE_DEVICES mapping safely')
    return ','.join(mapping[i].strip() for i in indices)
