"""Configuration and deterministic parameter roles for --optimizer mix."""
import json
from math import isfinite
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).with_name('optimizer_mix.json')
LEGACY_MATRIX_ROLES = ('attention', 'mlp', 'mtp', 'ple_readers')
LEGACY_ROLES = (*LEGACY_MATRIX_ROLES, 'token_embedding_head', 'ple_ngrams', 'gates_norm_bias', 'conv1d')
MATRIX_ROLES = (*LEGACY_MATRIX_ROLES, 'loop_adapters')
ROLES = (*LEGACY_ROLES, 'loop_adapters', 'architecture_gates', 'lastkv_gates', 's0_state')
VERSION = 2
METHODS = ('muon', 'lion', 'adamw', 'adafactor')
ID = 'kai-mixed-optimizer-fp32-v1'


def add_option(parser):
    parser.add_argument('--optimizer-config', type=Path, metavar='JSON',
                        help='override the default training/optimizer_mix.json for --optimizer mix')


def check_args(parser, args):
    if args.optimizer_config is not None and args.optimizer != 'mix':
        parser.error('--optimizer-config requires --optimizer mix')
    if args.optimizer == 'mix':
        try:
            # Omitted on resume: read the saved config instead of today's defaults.
            if args.optimizer_config is not None or not getattr(args, 'resume', None):
                args.optimizer_mix = load(args.optimizer_config)
        except ValueError as error:
            parser.error(str(error))


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f'duplicate key {key!r}')
        result[key] = value
    return result


def _rates(value, location):
    if not isinstance(value, dict) or set(value) - {'cpt', 'sft', 'qat'}:
        raise ValueError(f'{location}: expected stage learning rates (cpt, sft, qat)')
    result = {}
    for stage, rate in value.items():
        try:
            good = type(rate) in (int, float) and isfinite(rate) and rate > 0
        except OverflowError:
            good = False
        if not good:
            raise ValueError(f'{location}.{stage}: learning rate must be positive and finite')
        result[stage] = float(rate)
    return result


def validate(config):
    if not isinstance(config, dict) or set(config) != {'version', 'groups'} or (
            type(config['version']) is not int or config['version'] not in (1, VERSION)):
        raise ValueError('expected an object with version 1 or 2 and groups')
    roles = roles_for(config)
    groups = config['groups']
    if not isinstance(groups, dict) or set(groups) != set(roles):
        raise ValueError('groups must contain exactly: ' + ', '.join(roles))
    normalized = {}
    for name in roles:
        group = groups[name]
        required = {'optimizer', 'weight_decay'}
        lr_fields = {'learning_rate'} | ({'trained_learning_rate'} if name == 'ple_ngrams' else set())
        if not isinstance(group, dict) or not required <= set(group) <= required | lr_fields:
            raise ValueError(f'{name}: expected optimizer, weight_decay and optional stage learning rates')
        method, decay = group['optimizer'], group['weight_decay']
        if method not in METHODS or (method == 'muon' and name not in MATRIX_ROLES):
            allowed = METHODS if name in MATRIX_ROLES else METHODS[1:]
            raise ValueError(f'{name}: optimizer must be one of {", ".join(allowed)}')
        try:
            good_decay = type(decay) in (int, float) and isfinite(decay) and decay >= 0
        except OverflowError:
            good_decay = False
        if not good_decay:
            raise ValueError(f'{name}: weight_decay must be a nonnegative finite number')
        normalized[name] = dict(optimizer=method, weight_decay=float(decay))
        for key in lr_fields & group.keys():
            rates = _rates(group[key], f'{name}.{key}')
            if rates:
                normalized[name][key] = rates
    return dict(version=config['version'], groups=normalized)


def roles_for(config):
    # The tuple order is part of the optimizer state-dict layout. A saved v1
    # config must preserve both its routes and the original group order.
    if config['version'] == 1:
        return LEGACY_ROLES
    if config['version'] == VERSION:
        return ROLES
    raise ValueError('Unknown mixed optimizer config version')


def load(path=None):
    path = DEFAULT_CONFIG if path is None else Path(path)
    try:
        return validate(json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique))
    except (OSError, ValueError) as error:
        raise ValueError(f'Invalid mixed optimizer config {path}: {error}') from error


def requires_muon(kind, config=None):
    if kind != 'mix':
        return kind == 'muon'
    config = load() if config is None else config
    return any(rule['optimizer'] == 'muon' for rule in config['groups'].values())


def resolve_training(args, saved):
    kind = args.optimizer
    if saved is not None and saved.get('optimizer') == ID:
        if getattr(args, '_optimizer_explicit', False) and kind != 'mix':
            raise ValueError('This checkpoint requires --optimizer mix')
        saved_config = validate(saved.get('optimizer_mix'))
        requested = getattr(args, 'optimizer_mix', None)
        if requested is not None and requested != saved_config:
            raise ValueError('--optimizer-config does not match the checkpoint')
        args.optimizer = 'mix'
        args.optimizer_mix = saved_config
        if not getattr(args, '_lr_explicit', False):
            args.learning_rate = saved['lr']
    elif kind == 'mix':
        if saved is not None:
            raise ValueError('--optimizer mix cannot replace the optimizer of a resumed run')
        if getattr(args, 'optimizer_mix', None) is None:
            args.optimizer_mix = load(getattr(args, 'optimizer_config', None))
    if args.optimizer == 'mix' and (args.device == 'tpu' or getattr(args, 'fsdp_cpu_offload', False)):
        raise ValueError('Mixed optimizer supports CPU/CUDA without FSDP CPU offload')


def peak_rate(rule, stage, lr, reference_lr, *, pretrained_ple=False):
    rates = rule.get('trained_learning_rate', {}) if pretrained_ple else {}
    configured = rates.get(stage, rule.get('learning_rate', {}).get(stage))
    peak = lr if configured is None else configured * (lr / reference_lr)
    if not isfinite(peak) or peak <= 0:
        raise ValueError('Scaled mixed optimizer learning rate must be positive and finite')
    return peak


def apply_schedule(optimizer, target, schedule, completed):
    from . import wsd

    metrics = wsd.apply(optimizer, target, schedule, completed)
    if 'learning_rate' in metrics:
        multiplier = metrics['learning_rate'] / target
        for group in optimizer.param_groups:
            group['lr'] = group['kai_peak_lr'] * multiplier
    return metrics


def parameter_roles(model, *, version=VERSION):
    """One role per trainable parameter, including only one copy of tied weights."""
    if version not in (1, VERSION):
        raise ValueError('Unknown mixed optimizer config version')
    from torch import nn

    names = {id(p): name for name, p in model.named_parameters() if p.requires_grad}
    roles = dict.fromkeys(names, 'gates_norm_bias')
    for name, module in model.named_modules():
        weight = getattr(module, 'weight', None)
        key = id(weight)
        if key not in names:
            continue
        if isinstance(module, nn.Conv1d):
            roles[key] = 'conv1d'
        elif name in ('model.embed_tokens', 'lm_head'):
            roles[key] = 'token_embedding_head'
        elif name in ('model.kai_ple.bigram', 'model.kai_ple.trigram'):
            roles[key] = 'ple_ngrams'
        elif isinstance(module, nn.Linear) and weight.ndim == 2:
            if name.startswith('mtp.'):
                roles[key] = 'mtp'
            elif name.startswith('model.kai_ple.readers.'):
                roles[key] = 'ple_readers'
            elif name.startswith('model.layers.'):
                if '.self_attn.' in name or '.linear_attn.' in name:
                    roles[key] = 'attention'
                elif '.mlp.' in name:
                    roles[key] = 'mlp'
    if version == VERSION:
        # Only new, exactly named KAI parameters receive faster adaptation
        # rates. Pretrained Qwen A_log/dt_bias, norms/bias and cloned second-
        # visit RMSNorms keep their conservative original rate.
        for key, name in names.items():
            if name.endswith('.kai_lastkv_gate'):
                roles[key] = 'lastkv_gates'
            elif name.endswith('.linear_attn.kai_s0'):
                roles[key] = 's0_state'
            elif (name == 'model.kai_esc' or name.startswith(('model.loop_gates.', 'model.kai_block_attnres.'))
                  or name.endswith(('.kai_attn_residual.gain', '.kai_attn_residual.bias',
                                    '.kai_mlp_residual.gain', '.kai_mlp_residual.bias'))):
                roles[key] = 'architecture_gates'
            elif name.endswith(('.kai_lora_a.weight', '.kai_lora_b.weight')):
                roles[key] = 'loop_adapters'
    return roles


def methods_for(model, config):
    config = load() if config is None else config
    return {key: config['groups'][role]['optimizer'] for key, role in parameter_roles(model, version=config['version']).items()}
