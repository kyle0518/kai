"""Serializable Lai architecture settings. The Kaggle builder uses only the stdlib."""
import json
from pathlib import Path

ARCHITECTURES = ('dense', 'dualloop', 'loopres', 'moe')
ARCHITECTURE_FILE = 'lai_architecture.json'
DEFAULT_MOE_LAYERS = (8, 9, 10, 11)
LOOPRES_LAYERS = tuple(range(6, 18))
LOOPRES_STEPS = 3
DUAL_LOOP_CORES = (tuple(range(8, 12)), tuple(range(12, 16)))
DUAL_LOOP_LAYERS = (*DUAL_LOOP_CORES[0], *DUAL_LOOP_CORES[1])
DUAL_LOOP_STEPS = 2
RECURRENT = ('loopres', 'dualloop')


def architecture_settings(architecture='dense', layers=None, repeats=None, experts=None, *, gated_residual=False):
    if type(gated_residual) is not bool:
        raise ValueError('Invalid gated residual setting')
    if gated_residual and architecture not in ('dense', 'dualloop'):
        raise ValueError('--gated-residual works with Dense and DualLoop, not LoopRes or MoE')
    if architecture not in ARCHITECTURES:
        raise ValueError(f'architecture must be one of {ARCHITECTURES}')
    if layers is None:
        layers = {'dense': (), 'loopres': LOOPRES_LAYERS, 'dualloop': DUAL_LOOP_LAYERS,
                  'moe': DEFAULT_MOE_LAYERS}[architecture]
    elif isinstance(layers, str):
        fields = layers.split(',')
        if not all(field.strip().isdigit() and field.strip().isascii() for field in fields):
            raise ValueError('architecture layers must be comma-separated nonnegative indices')
        layers = [int(field) for field in fields]
    if not isinstance(layers, (tuple, list)) or any(type(x) is not int or x < 0 for x in layers):
        raise ValueError('architecture layers must be nonnegative integers')
    layers = list(layers)
    if layers != sorted(set(layers)):
        raise ValueError('architecture layers must be distinct and ascending')
    if architecture == 'dense' and layers:
        raise ValueError('dense does not take architecture layers')
    if architecture != 'dense' and not layers:
        raise ValueError(f'{architecture} needs at least one selected layer')
    if repeats is None:
        repeats = {'loopres': LOOPRES_STEPS, 'dualloop': DUAL_LOOP_STEPS}.get(architecture, 1)
    if experts is None:
        experts = 2 if architecture == 'moe' else 1
    if type(repeats) is not int or (architecture not in RECURRENT and repeats != 1):
        raise ValueError('Only recurrent architectures repeat layers; other architectures use one pass')
    if architecture == 'loopres' and (tuple(layers) != LOOPRES_LAYERS or repeats != LOOPRES_STEPS):
        raise ValueError('LoopRes fixes layers 6–17 and three passes (paper 2B setting)')
    if architecture == 'dualloop' and (tuple(layers), repeats) != (DUAL_LOOP_LAYERS, DUAL_LOOP_STEPS):
        raise ValueError('DualLoop fixes two independent cores 8–11 and 12–15, with two passes each')
    if type(experts) is not int or (architecture == 'moe' and not 2 <= experts <= 4) or (
            architecture != 'moe' and experts != 1):
        raise ValueError('moe requires 2–4 experts; other architectures use one')
    settings = dict(version=1, architecture=architecture, layers=layers, repeats=repeats, experts=experts)
    # Preserve exact metadata/signatures when disabled.
    if gated_residual:
        settings['gated_residual'] = True
    return settings


def add_gated_residual_option(parser):
    parser.add_argument('--gated-residual', action='store_true',
                        help='gate the Attention/GDN and MLP residual writebacks in all 24 Qwen3.5 layers')


def read_architecture(adapter_dir):
    path = Path(adapter_dir) / ARCHITECTURE_FILE
    if not path.is_file():
        return architecture_settings()
    obj = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(obj, dict) or set(obj) != {'version', 'architecture', 'layers', 'repeats', 'experts'}:
        raise ValueError('Invalid Lai adapter architecture metadata')
    if type(obj['version']) is not int or obj['version'] != 1:
        raise ValueError('Unsupported Lai adapter architecture schema')
    normalized = architecture_settings(obj['architecture'], obj['layers'], obj['repeats'], obj['experts'])
    if normalized != obj:
        raise ValueError('Invalid Lai adapter architecture metadata')
    return normalized
