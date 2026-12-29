"""Opt-in torchao FP8 GEMMs for the dense CPT decoder. Keep FP32 master weights."""
from collections import Counter
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from types import SimpleNamespace


RECIPES = ('tensorwise', 'rowwise')
# Qwen3.5's q_proj includes its output gate. Keep that, all other gates,
# LoRA overrides, shared embeddings, MTP and the vocabulary head untouched.
_PROJECTIONS = ('mlp.up_proj', 'mlp.down_proj', 'linear_attn.in_proj_qkv',
                'linear_attn.out_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj')


def add_options(parser, *, planner=False):
    parser.add_argument('--float8', choices=(('auto',) if planner else ()) + ('off', *RECIPES), default='auto' if planner else None,
                        help='opt in to torchao FP8 decoder projections for dense CPT on NVIDIA SM90+ '
                             'with BF16 AMP (single GPU or DDP)'
                             + ('; auto compares eligible recipes' if planner else ', default off'))


def _require(args, recipe):
    if recipe in (None, 'off'):
        return
    if recipe not in RECIPES:
        raise ValueError('Unknown --float8 recipe')
    if getattr(args, 'stage', 'cpt') != 'cpt':
        raise ValueError('--float8 requires CPT')
    if getattr(args, 'device', 'cuda') != 'cuda':
        raise ValueError('--float8 requires NVIDIA CUDA SM90+')
    if getattr(args, 'mixed_precision', None) not in (None, 'auto', 'bf16'):
        raise ValueError('--float8 requires BF16 mixed precision')
    if (getattr(args, 'parallelism', None) not in (None, 'auto', 'single', 'ddp')
            or any(getattr(args, k, False) for k in ('fsdp2', 'split_model', 'mp_pipeline', 'context_parallel'))):
        raise ValueError('--float8 supports single GPU or DDP only')


def check(parser, args):
    try:
        _require(args, getattr(args, 'float8', None))
    except ValueError as error:
        parser.error(str(error))


def flags(args):
    recipe = getattr(args, 'float8', None)
    if recipe not in (None, 'off'):
        yield from ('--float8', recipe)


def resolve(args, saved=None):
    """Omission inherits the checkpoint. Legacy checkpoints always use the original GEMMs."""
    prior = (saved or {}).get('float8')
    if prior is not None and (not isinstance(prior, dict) or prior.get('recipe') not in RECIPES):
        raise ValueError('Invalid checkpoint float8 policy')
    previous = prior['recipe'] if prior else 'off'
    recipe = getattr(args, 'float8', None)
    if recipe is None:
        recipe = previous
    if saved is not None and previous != recipe:
        raise ValueError('Resume mismatch: --float8 recipe changed')
    _require(args, recipe)
    args.float8 = recipe
    if recipe == 'off':
        return None
    try:
        policy = dict(recipe=recipe, torchao_version=version('torchao'), pad_inner_dim=True)
    except PackageNotFoundError as error:
        raise ValueError('Install optional torchao for --float8 (tested with torchao 0.18.0)') from error
    if prior is not None and prior != policy:
        raise ValueError('Resume mismatch: float8 configuration or torchao version changed')
    return policy


def supported(torch, index):
    """Capability only. The worker tests the installed kernels before training."""
    build = getattr(torch, 'version', None)
    return bool(getattr(build, 'cuda', None) and not getattr(build, 'hip', None)
                and torch.cuda.is_available() and torch.cuda.get_device_capability(index)[0] >= 9)


def _large_enough(k, n, recipe):
    # H100 size heuristics from torchao.float8.float8_linear_utils. Keep
    # allocation-free planning independent of torchao's private filter API.
    if not k or not n or k % 16 or n % 16:
        return False
    if recipe == 'tensorwise':
        return k > 4096 or n > 1024
    return k > 1024 and n > 2048 and (k > 2048 or n > 4096)


def _require_dense(config, recipe):
    if recipe not in RECIPES:
        raise ValueError('Unknown --float8 recipe')
    if getattr(config, 'model_type', None) != 'qwen3_5_text':
        raise ValueError('--float8 requires a dense Qwen3.5 text model')


def _no_targets(recipe):
    return ValueError(f'--float8 {recipe} found no eligible large, 16-aligned decoder projections')


def validate_config(config, recipe):
    """Reject impossible plans without importing PyTorch or constructing a model."""
    if recipe in (None, 'off'):
        return
    if isinstance(config, dict):
        config = SimpleNamespace(**config)
    _require_dense(config, recipe)
    h, w = config.hidden_size, config.intermediate_size
    shapes = [(h, w), (w, h)]
    if 'linear_attention' in config.layer_types:
        values = config.linear_num_value_heads * config.linear_value_head_dim
        keys = config.linear_num_key_heads * config.linear_key_head_dim
        shapes.extend(((h, 2 * keys + values), (values, h)))
    if 'full_attention' in config.layer_types and not getattr(config, 'attention_bias', False):
        shapes.extend(((h, config.num_key_value_heads * config.head_dim),
                       (config.num_attention_heads * config.head_dim, h)))
    if not any(_large_enough(k, n, recipe) for k, n in shapes):
        raise _no_targets(recipe)


def _targets(model, recipe):
    from torch import nn

    _require_dense(model.config, recipe)
    targets = {}
    for name, module in model.named_modules():
        if type(module) is not nn.Linear or module.bias is not None or not name.startswith('model.layers.'):
            continue
        index, _, path = name.removeprefix('model.layers.').partition('.')
        if (index.isdecimal() and path in _PROJECTIONS
                and _large_enough(module.in_features, module.out_features, recipe)):
            targets[name] = module
    if not targets:
        raise _no_targets(recipe)
    return targets


def _summary(targets):
    return dict(modules=len(targets), parameters=sum(m.weight.numel() for m in targets.values()),
                projections=dict(Counter(name.split('.', 3)[-1] for name in targets)))


def inventory(model, recipe):
    """Count exactly the physical projections that configure() would replace, including on meta."""
    return _summary(_targets(model, recipe)) if recipe not in (None, 'off') else None


def workspace_bytes(shape, tokens):
    """Extra transient allowance for one large GEMM, without discounting any training state."""
    rows = (tokens + 15) // 16 * 16
    hidden = shape.hidden
    width = max(shape.intermediate, shape.attention_heads * shape.attention_head_dim,
                shape.kv_heads * shape.attention_head_dim,
                2 * (shape.delta_key_heads or shape.delta_heads) * shape.delta_key_dim
                + shape.delta_heads * shape.delta_value_dim)
    # FP32 scaling/clamp temporaries and FP8 padding, transposes and scales.
    return 8 * (hidden * width + rows * (hidden + width)) + 16 * (rows + hidden + width)


def _backend(recipe):
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        # The token count becomes the inner dimension of dW. Packed samples,
        # short tails and CPT windows after label shifting can all be unaligned.
        config = replace(Float8LinearConfig.from_recipe_name(recipe), pad_inner_dim=True,
                         enable_fsdp_float8_all_gather=False, emulate=False)
    except (ImportError, OSError, RuntimeError, TypeError, AttributeError, AssertionError) as error:
        raise RuntimeError('--float8 requires compatible torchao.float8 and PyTorch builds') from error
    return convert_to_float8_training, config


def _probe(convert, config, device):
    """Exercise all three scaled GEMMs with an odd token count without consuming RNG."""
    import torch

    layer = torch.nn.Linear(128, 128, bias=False, device='meta')
    layer.weight = torch.nn.Parameter(torch.full((128, 128), .125, device=device))
    layer = convert(layer, config=config)
    x = torch.full((1, 17, 128), .125, device=device, requires_grad=True)
    with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        y = layer(x)
    dx, dw = torch.autograd.grad(y.float().sum(), (x, layer.weight))
    if y.dtype != torch.bfloat16 or dx.dtype != torch.float32 or dw.dtype != torch.float32:
        raise RuntimeError('Unexpected float8 AMP output or gradient dtype')
    for actual, expected in ((y, 2.), (dx, 16.), (dw, 17 / 8)):
        if not torch.allclose(actual, torch.full_like(actual, expected), rtol=.05, atol=0):
            raise RuntimeError('Incorrect float8 forward or backward result')


def _convert(model, targets, convert, config):
    import torch

    def state():
        return tuple((name, id(tensor), tensor.dtype, tensor.requires_grad)
                     for name, tensor in model.state_dict(keep_vars=True).items())

    before = state()
    convert(model, config=config, module_filter_fn=lambda module, name: targets.get(name) is module)
    if state() != before:
        raise RuntimeError('Float8 conversion changed master parameters or checkpoint state')
    for name, original in targets.items():
        layer = model.get_submodule(name)
        if layer is original or not isinstance(layer, torch.nn.Linear):
            raise RuntimeError(f'Float8 conversion failed for {name}')
        layer.train(original.training)


def _require_runtime(model, device, hardware):
    import torch

    if device.type != 'cuda' or not supported(torch, device.index):
        raise ValueError('--float8 requires NVIDIA CUDA SM90+ (Hopper or newer)')
    if getattr(model, '_kai_amp', None) != torch.bfloat16 or hardware.get('mixed_precision') != 'bf16':
        raise ValueError('--float8 requires BF16 AMP on every rank')
    if any(p.dtype != torch.float32 or not p.requires_grad or not p.is_cuda for p in model.parameters()):
        raise ValueError('--float8 requires trainable FP32 CUDA master parameters')


def configure(model, args, device, hardware, *, group=None):
    """After model placement and before compilation, optimizer construction and DDP."""
    recipe = getattr(args, 'float8', None)
    if recipe in (None, 'off'):
        return

    error = None
    try:
        _require(args, recipe)
        _require_runtime(model, device, hardware)
        policy = resolve(args)
        targets = _targets(model, recipe)
        convert, config = _backend(recipe)
        try:
            _probe(convert, config, device)
        except Exception as exc:
            raise RuntimeError(f'--float8 {recipe} forward/backward probe failed on {device}: {exc}') from exc
        _convert(model, targets, convert, config)
    except Exception as exc:
        error = exc
    if group and not group.all_finite(error is None, device) and error is None:
        raise RuntimeError('Float8 setup failed on another rank')
    if error is not None:
        raise error
    hardware['float8'] = dict(policy, **_summary(targets))
