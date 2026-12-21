"""Public opt-in switches for the Lai model; checkpoint identities stay internal."""
from lai_model.architecture_config import RECURRENT, public_architecture


def add_loop_option(parser, *, baseline=False, help=None):
    flag = '--baseline-loop' if baseline else '--loop'
    dest = 'baseline_architecture' if baseline else 'architecture'
    parser.add_argument(flag, dest=dest, action='store_const', const='loop', default='dense',
                        help=help or 'enable Loop Transformer (omit for the original Dense backbone)')


def loop_flags(architecture):
    return ['--loop'] if public_architecture(architecture) == 'loop' else []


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
