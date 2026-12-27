"""CLI shorthand for the KAI backbone, resolved to ordinary checkpoint settings."""
import argparse


LASTKV_CHUNK_SIZE = 256
SWITCHES = ('loop_lora', 's0', 'block_attnres', 'esc', 'gated_residual', 'ple', 'mtp')
FLAGS = ('--loop', *('--' + key.replace('_', '-') for key in SWITCHES))


def enable(args):
    """Only explicit --kai or the diagnostic entry points opt into this model."""
    args.kai = True
    args.architecture = 'loop'
    for name in SWITCHES:
        setattr(args, name, True)
    if getattr(args, 'lastkv_chunk_size', None) is None:
        args.lastkv_chunk_size = LASTKV_CHUNK_SIZE
    return args


class _Kai(argparse.Action):
    def __call__(self, parser, args, values, option_string=None):
        enable(args)


def add_option(parser):
    parser.add_argument('--kai', action=_Kai, nargs=0, default=False,
                        help='KAI model with Loop, Loop LoRA, S0, Block AttnRes, ESC, gated residual, PLE, MTP '
                             f'and LastKV (default {LASTKV_CHUNK_SIZE} tokens per chunk)')


def resume_flags(argv):
    """The Hub resume check runs before the training parser sees these options."""
    if '--kai' not in argv:
        return argv
    expanded = [*argv, *FLAGS]
    if not any(arg == '--lastkv-chunk-size' or arg.startswith('--lastkv-chunk-size=') for arg in argv):
        expanded.extend(('--lastkv-chunk-size', str(LASTKV_CHUNK_SIZE)))
    return expanded


def command_flags(args, flags):
    """Only abbreviate the model switches. Keep explicit numeric overrides."""
    if not getattr(args, 'kai', False):
        return flags
    if not set(FLAGS).issubset(flags) or '--lastkv-chunk-size' not in flags:
        raise ValueError('Incomplete --kai architecture in the proposed training command')
    flags = [flag for flag in flags if flag not in FLAGS]
    if args.lastkv_chunk_size == LASTKV_CHUNK_SIZE:
        index = flags.index('--lastkv-chunk-size')
        del flags[index:index + 2]
    return ['--kai', *flags]
