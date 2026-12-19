"""Serializable Kai architecture settings. The Kaggle builder uses only the stdlib."""
import json
from pathlib import Path

ARCHITECTURES = ('dense', 'loop', 'loopres', 'moe')
ARCHITECTURE_FILE = 'kai_architecture.json'
DEFAULT_LAYERS = (8, 9, 10, 11)
LOOPRES_LAYERS = tuple(range(6, 18))
LOOPRES_STEPS = 3
RECURRENT = ('loop', 'loopres')


def architecture_settings(architecture='dense', layers=None, repeats=None, experts=None):
    if architecture not in ARCHITECTURES:
        raise ValueError(f'architecture must be one of {ARCHITECTURES}')
    if layers is None:
        layers = () if architecture == 'dense' else LOOPRES_LAYERS if architecture == 'loopres' else DEFAULT_LAYERS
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
    if architecture == 'loop' and any(b != a + 1 for a, b in zip(layers, layers[1:])):
        raise ValueError('loop layers must be one contiguous block')
    if repeats is None:
        repeats = LOOPRES_STEPS if architecture == 'loopres' else 2 if architecture == 'loop' else 1
    if experts is None:
        experts = 2 if architecture == 'moe' else 1
    if type(repeats) is not int or not 1 <= repeats <= 4 or (architecture not in RECURRENT and repeats != 1):
        raise ValueError('loop repeats must be 1–4 and may only change for a recurrent architecture')
    if architecture == 'loopres' and (tuple(layers) != LOOPRES_LAYERS or repeats != LOOPRES_STEPS):
        raise ValueError('LoopRes fixes layers 6–17 and three passes (paper 2B setting)')
    if type(experts) is not int or (architecture == 'moe' and not 2 <= experts <= 4) or (
            architecture != 'moe' and experts != 1):
        raise ValueError('moe requires 2–4 experts; other architectures use one')
    return dict(version=1, architecture=architecture, layers=layers, repeats=repeats, experts=experts)


def read_architecture(adapter_dir):
    path = Path(adapter_dir) / ARCHITECTURE_FILE
    if not path.is_file():
        return architecture_settings()
    obj = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(obj, dict) or set(obj) != {'version', 'architecture', 'layers', 'repeats', 'experts'}:
        raise ValueError('Invalid Kai adapter architecture metadata')
    if type(obj['version']) is not int or obj['version'] != 1:
        raise ValueError('Unsupported Kai adapter architecture schema')
    normalized = architecture_settings(obj['architecture'], obj['layers'], obj['repeats'], obj['experts'])
    if normalized != obj:
        raise ValueError('Invalid Kai adapter architecture metadata')
    return normalized
