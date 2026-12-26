"""Public opt-in switches for the KAI model; checkpoint identities stay internal."""
from kai_model.architecture_config import RECURRENT, public_architecture, validate_loop_layers, validate_loop_lora_rank


def add_loop_option(parser, *, baseline=False, help=None):
    flag = '--baseline-loop' if baseline else '--loop'
    dest = 'baseline_architecture' if baseline else 'architecture'
    parser.add_argument(flag, dest=dest, action='store_const', const='loop', default='dense',
                        help=help or 'enable Loop Transformer (omit for the original Dense backbone)')


def add_loop_layers_option(parser, *, baseline=False, allow_lora=True):
    if allow_lora:
        parser.add_argument('--baseline-loop-lora' if baseline else '--loop-lora', action='store_true',
                            help='second-visit LoRA and independent input and post-attention RMSNorms in both Loop cores')
        parser.add_argument('--baseline-loop-lora-rank' if baseline else '--loop-lora-rank', type=int, metavar='R',
                            help='rank of each Loop LoRA projection (default: 8, inherit on resume)')
    flag = '--baseline-loop-layers' if baseline else '--loop-layers'
    dest = 'baseline_loop_layers' if baseline else 'loop_layers'
    parser.add_argument(flag, dest=dest, type=int, default=None, metavar='N',
                        help='central Loop width in layers (default: 8; multiple of 4, at least 8)')


def check_loop_layers(parser, args, *, baseline=False):
    width = getattr(args, 'baseline_loop_layers' if baseline else 'loop_layers', None)
    architecture = getattr(args, 'baseline_architecture' if baseline else 'architecture', 'dense')
    lora = getattr(args, 'baseline_loop_lora' if baseline else 'loop_lora', False)
    if lora and public_architecture(architecture) != 'loop':
        parser.error('--baseline-loop-lora requires --baseline-loop' if baseline else '--loop-lora requires --loop')
    rank = getattr(args, 'baseline_loop_lora_rank' if baseline else 'loop_lora_rank', None)
    if rank is not None:
        if not lora:
            parser.error('--baseline-loop-lora-rank requires --baseline-loop-lora' if baseline
                         else '--loop-lora-rank requires --loop-lora')
        try:
            validate_loop_lora_rank(rank)
        except ValueError as error:
            parser.error(str(error))
    if width is None:
        return
    if public_architecture(architecture) != 'loop':
        parser.error(('--baseline-loop-layers' if baseline else '--loop-layers') + ' requires Loop')
    try:
        validate_loop_layers(width)
    except ValueError as error:
        parser.error(str(error))


def loop_flags(architecture, loop_layers=None, *, baseline=False, loop_lora=False, loop_lora_rank=None):
    loop_flag = '--baseline-loop' if baseline else '--loop'
    width_flag = '--baseline-loop-layers' if baseline else '--loop-layers'
    flags = [loop_flag] if public_architecture(architecture) == 'loop' else []
    if loop_layers is not None:
        if not flags:
            raise ValueError(f'{width_flag} requires Loop')
        flags += [width_flag, str(validate_loop_layers(loop_layers))]
    if loop_lora:
        if not flags:
            raise ValueError('Loop LoRA requires Loop')
        flags.append('--baseline-loop-lora' if baseline else '--loop-lora')
    if loop_lora_rank is not None:
        if not loop_lora:
            raise ValueError('Loop LoRA rank requires Loop LoRA')
        flags += ['--baseline-loop-lora-rank' if baseline else '--loop-lora-rank',
                  str(validate_loop_lora_rank(loop_lora_rank))]
    return flags


def feature_switches(signature):
    architecture = signature.get('architecture') or {}
    return [
        *(['--loop'] if architecture.get('architecture') in RECURRENT else []),
        *(['--loop-lora'] if architecture.get('loop_lora') else []),
        *(['--ple'] if signature.get('ple') else []),
        *(['--gated-residual'] if architecture.get('gated_residual') else []),
        *(['--s0'] if architecture.get('s0') else []),
        *(['--block-attnres'] if architecture.get('block_attnres') else []),
        *(['--esc'] if architecture.get('esc') else []),
        *(['--mtp'] if signature.get('mtp') else []),
    ]


def check_resume_switches(saved, requested):
    expected = feature_switches(saved)
    actual = feature_switches(requested) if isinstance(requested, dict) else [
        flag for flag in ('--loop', '--loop-lora', '--ple', '--gated-residual', '--s0', '--block-attnres', '--esc', '--mtp')
        if flag in requested]
    if actual != expected:
        flags = ' '.join(expected) or 'none (omit all model switches)'
        raise ValueError(f'Resume requires the same model switches as the checkpoint: {flags}')
