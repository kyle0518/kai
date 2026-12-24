"""Public opt-in switches for the KAI model; checkpoint identities stay internal."""
from kai_model.architecture_config import RECURRENT, public_architecture, validate_loop_layers


def add_loop_option(parser, *, baseline=False, help=None):
    flag = '--baseline-loop' if baseline else '--loop'
    dest = 'baseline_architecture' if baseline else 'architecture'
    parser.add_argument(flag, dest=dest, action='store_const', const='loop', default='dense',
                        help=help or 'enable Loop Transformer (omit for the original Dense backbone)')


def add_loop_layers_option(parser, *, baseline=False):
    flag = '--baseline-loop-layers' if baseline else '--loop-layers'
    dest = 'baseline_loop_layers' if baseline else 'loop_layers'
    parser.add_argument(flag, dest=dest, type=int, default=None, metavar='N',
                        help='central Loop width in layers (default: 8; multiple of 4, at least 8)')


def check_loop_layers(parser, args, *, baseline=False):
    width = getattr(args, 'baseline_loop_layers' if baseline else 'loop_layers', None)
    if width is None:
        return
    architecture = getattr(args, 'baseline_architecture' if baseline else 'architecture', 'dense')
    if public_architecture(architecture) != 'loop':
        parser.error(('--baseline-loop-layers' if baseline else '--loop-layers') + ' requires Loop')
    try:
        validate_loop_layers(width)
    except ValueError as error:
        parser.error(str(error))


def loop_flags(architecture, loop_layers=None, *, baseline=False):
    loop_flag = '--baseline-loop' if baseline else '--loop'
    width_flag = '--baseline-loop-layers' if baseline else '--loop-layers'
    flags = [loop_flag] if public_architecture(architecture) == 'loop' else []
    if loop_layers is not None:
        if not flags:
            raise ValueError(f'{width_flag} requires Loop')
        flags += [width_flag, str(validate_loop_layers(loop_layers))]
    return flags


def feature_switches(signature):
    architecture = signature.get('architecture') or {}
    return [
        *(['--loop'] if architecture.get('architecture') in RECURRENT else []),
        *(['--ple'] if signature.get('ple') else []),
        *(['--gated-residual'] if architecture.get('gated_residual') else []),
        *(['--mtp'] if signature.get('mtp') else []),
    ]


def check_resume_switches(saved, requested):
    expected = feature_switches(saved)
    actual = feature_switches(requested) if isinstance(requested, dict) else [
        flag for flag in ('--loop', '--ple', '--gated-residual', '--mtp') if flag in requested]
    if actual != expected:
        flags = ' '.join(expected) or 'none (omit all four model switches)'
        raise ValueError(f'Resume requires the same model switches as the checkpoint: {flags}')
