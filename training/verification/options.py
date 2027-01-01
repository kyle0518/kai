"""Parse and validate the Verify command without importing PyTorch."""
import argparse
from pathlib import Path

from .. import activations, fsdp2, kernels
from ..arguments import CONTEXT_MODES
from ..sequence_length import DEFAULT_LOCAL_MAX_LENGTH
from .recipe import CHECKS, DEFAULT_CHECKS, FEATURES, GROUP_FOCUS, MP, SINGLE_SEQUENCE, fixed_layout, layout, modified_backbone


def add_options(parser):
    from kai_model import loss_config

    group = parser.add_argument_group('combined ablation (--focus combo); Liger workspace also applies to CE checks')
    loss_config.add_options(group)
    group.add_argument('--activation-checkpointing',
                       choices=('full', 'alternate', *activations.SELECTIVE, 'off', 'offload'),
                       help='compare against full recomputation (default alternate); legacy offload = full + CPU offload')
    group.add_argument('--activation-offload', choices=('off', 'on'), nargs='?', const='on',
                       help='compare CPU saved activation offload independently of recomputation')
    group.add_argument('--batch-size', type=int, help='fixed examples per microbatch per rank (default 1)')
    group.add_argument('--packing', choices=('off', 'bfd'), help='compare true BFD against physical-budget padded BFD on the same examples')
    group.add_argument('--h2d-prefetch', choices=('off', 'on'))
    group.add_argument('--attention-backend', choices=('sdpa', *kernels.FLASH))
    group.add_argument('--fused-ops', choices=('torch', 'liger'))
    group.add_argument('--ddp-batched-grad-copy', action='store_true', default=None)
    group.add_argument('--fsdp-policy', choices=fsdp2.POLICIES)
    group.add_argument('--fsdp-prefetch-depth', type=int, choices=(0, 1, 2))
    group.add_argument('--ablate', nargs='+', choices=FEATURES,
                       help='only measure these removals, in order (default all active, plus overall gain)')


def diagnostic_defaults(parser, args):
    """Leave Plan/Train opt-in. Bare CPT diagnostics use the whole KAI model."""
    from .. import model_preset

    explicit = modified_backbone(args) or args.kai or args.lastkv_chunk_size is not None
    if args.dense and explicit:
        parser.error('--dense cannot be combined with model additions')
    if args.stage == 'cpt' and args.focus == 'all' and not explicit and not args.dense:
        model_preset.enable(args)
    complete = (args.architecture == 'loop' and args.lastkv_chunk_size is not None
                and all(getattr(args, flag) for flag in model_preset.SWITCHES))
    args.sweep = args.focus == 'all' and (args.stage == 'cpt' or complete)
    args.optimizer = args.optimizer or ('mix' if args.sweep and complete else 'adafactor')
    # An explicit repeat count requests the old full measurement, including
    # the original synthetic workload. Quick is the default broad sweep only.
    args.quick_verify = args.sweep and args.repeats is None
    if args.repeats is None:
        args.repeats = 3 if args.sweep else 5
    if args.checks:
        if not args.sweep:
            parser.error('--checks selects verification groups with --focus all (CPT or full KAI SFT)')
        if len(set(args.checks)) != len(args.checks):
            parser.error('Choose each --checks group once')


def check_combination(parser, args):
    from kai_model import loss_config
    from .. import execution

    if args.focus != 'combo':
        if args.liger_ce_mode is not None:
            parser.error('Use --checks ce to compare both Liger modes, or --focus combo to pin one mode')
        if args.liger_chunk_mem_const is not None:
            if (args.sweep and args.checks and 'ce' not in args.checks
                    or not args.sweep and args.focus not in ('all', 'ce', 'long-ce')):
                parser.error('--liger-chunk-mem-const needs a CE comparison')
            if not args.sweep:
                args.fused = True
        if (not args.sweep and args.parallelism in (*MP, 'fsdp2') or
                any(getattr(args, name) is not None for name in (
                    'loss_backend', 'logit_chunk_size', 'activation_checkpointing', 'activation_offload', 'batch_size', 'packing',
                    'h2d_prefetch', 'attention_backend', 'fused_ops', 'ddp_batched_grad_copy', 'fsdp_policy',
                    'fsdp_prefetch_depth', 'ablate'))):
            parser.error('Combined recipe options require --focus combo')
        if not args.sweep:
            loss_config.check_args(parser, args, fused_candidate=True)
            return
        if args.compile_mode is not None:
            parser.error('Use --checks compile for both modes, or --focus compile for one scope')
        from .selection import workload_groups
        if args.token_budget is not None and not (args.data or 'packing' in workload_groups(args)):
            parser.error('Use --checks packing with --token-budget for mixed-length synthetic data')
        # A parallel-only request still prefers FSDP2 where it fits, but a
        # single visible GPU can report unsupported comparisons normally.
        args._prefer_parallel = args.checks == ['parallel'] and args.parallelism == 'auto'
        if args._prefer_parallel and args.nproc is not None:
            args.parallelism = 'fsdp2'  # Explicit rank count still means sharded verification.

    args._combo_auto = args.parallelism == 'auto'
    if args._combo_auto:
        args.parallelism = 'single'
    if args.parallelism in MP and args.device != 'cuda':
        parser.error('MP requires CUDA')
    if args.nproc is not None and args.parallelism not in ('ddp', 'fsdp2'):
        parser.error('--nproc needs --parallelism ddp or fsdp2 in combo mode')
    if args.parallelism == 'fsdp2' and args.mixed_precision == 'fp16':
        parser.error('FSDP2 requires FP32 or BF16')
    if args.packing == 'bfd' and (args.batch_size is not None or args.parallelism == 'mp-pipeline'):
        parser.error('--packing bfd fixes the groups and conflicts with --batch-size and mp-pipeline')
    if args.token_budget is not None and args.packing != 'bfd' and not args.sweep:
        parser.error('Use --packing bfd with --token-budget in combo mode')
    if args.batch_size is not None and args.batch_size < 1:
        parser.error('--batch-size must be positive')
    specified = [key for key in ('fused', 'streamed', 'cut') if getattr(args, key)]
    if args.sweep:
        if specified and args.checks and 'ce' not in args.checks:
            parser.error('Include ce in --checks for CE comparisons')
        specified = []  # Eligible CE backends are candidates. Keep the same control.
    if len(specified) > 1 or specified and args.loss_backend:
        parser.error('Choose exactly one CE backend for the combined recipe')
    args.loss_backend = specified[0] if specified else args.loss_backend or 'chunked'
    if args.logit_chunk_size is not None and args.chunk_size is not None:
        parser.error('Choose one of --chunk-size or --logit-chunk-size')
    if args.chunk_size is not None:
        args.logit_chunk_size = str(args.chunk_size)
    loss_config.check_args(parser, args, fused_candidate=args.sweep)
    args.chunk_size = args.logit_chunk_size if type(args.logit_chunk_size) is int else (128 if args.mtp else 256)
    args.batch_size = args.batch_size or 1
    args.activation_checkpointing = args.activation_checkpointing or ('full' if args.activation_offload == 'on' else 'alternate')
    args.compile_mode = args.compile_mode or 'off'
    args.attention_backend = args.attention_backend or 'sdpa'
    args.fused_ops = args.fused_ops or 'torch'
    args.h2d_prefetch = args.h2d_prefetch or 'off'
    execution.check(parser, args)
    if args.ablate and len(set(args.ablate)) != len(args.ablate):
        parser.error('--ablate contains duplicate features')


def add_model_options(parser):
    from kai_model import architecture_config, mtp_config, ple_config
    from .. import model_flags

    group = parser.add_argument_group('fixed model architecture (same for every training arm)')
    model_flags.add_loop_option(group)
    model_flags.add_loop_layers_option(group)
    architecture_config.add_residual_options(group)
    ple_config.add_options(group)
    mtp_config.add_options(group)


def check_model(parser, args):
    from kai_model import mtp_config, ple_config
    from .. import model_flags

    model_flags.check_loop_layers(parser, args)
    mtp_config.check_args(parser, args)
    if args.ple_groups is not None:
        if not args.ple:
            parser.error('--ple-groups requires --ple')
        try:
            args.ple_groups = ple_config.groups(args.ple_groups)
        except ValueError as error:
            parser.error(str(error))
    if modified_backbone(args) and args.focus in ('gdn', 'float8', 'cp', 'cp-fsdp2'):
        parser.error(f'--focus {args.focus} uses the original Dense backbone')
    if ((args.focus == 'mp' or args.parallelism == 'mp-pipeline')
            and (args.esc or args.block_attnres or args.ple or args.mtp)):
        parser.error('MP pipeline cannot run ESC, Block AttnRes, PLE or MTP. Use --focus combo --parallelism mp.')


def parse(argv, *, started, description):
    from ..arguments import add_compile_workers, check_compile_workers
    from .. import float8_training, optimizer_mix

    p = argparse.ArgumentParser(prog='kai verify', description=description)
    p.add_argument('stage', choices=['cpt', 'sft'], nargs='?', default='cpt')
    p.add_argument('--model', default='Qwen/Qwen3.5-0.8B')
    p.add_argument('--revision')
    p.add_argument('--data', help='prepared KAI data directory for real length and supervision shapes')
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--parallelism', choices=['auto', 'single', 'ddp', 'fsdp2', *MP], default='auto',
                   help='auto schedules independent sweep groups on fitting GPUs; combo keeps one common layout')
    from ..mp_layout import parse_cuts
    p.add_argument('--nproc', type=int)
    p.add_argument('--mp-size', type=int, help='number of visible stages for --focus mp')
    p.add_argument('--mp-cuts', type=parse_cuts, help='decoder boundaries from Plan for --focus mp')
    p.add_argument('--activation-offload-mib', type=int, default=1024)
    p.add_argument('--mixed-precision', choices=['auto', 'off', 'bf16', 'fp16'], default='auto')
    p.add_argument('--optimizer', choices=['adafactor', 'adamw', 'lion', 'muon', 'mix'],
                   help='default mix for full KAI, adafactor for Dense, custom and focused comparisons')
    optimizer_mix.add_option(p)
    float8_training.add_options(p)
    p.add_argument('--compile', dest='compile_mode', choices=('off', 'block', 'mlp'), help='scope for compile (block) or combo (off)')
    from ..model_flags import add_lastkv_option, check_lastkv
    from .. import model_preset
    model_preset.add_option(p)
    p.add_argument('--dense', action='store_true',
                   help='test the unmodified backbone. Default CPT --focus all uses full KAI')
    p.add_argument('--checks', nargs='+', choices=CHECKS,
                   help='optional verification groups in order (default excludes parallel; use --checks parallel to test distributed strategies)')
    filters = p.add_mutually_exclusive_group()
    filters.add_argument('--trials', nargs='+', metavar='NAME',
                         help='only these sweep trials, with required controls (see --list-trials)')
    filters.add_argument('--skip-trials', nargs='+', metavar='NAME',
                         help='exclude these sweep trials, except required controls')
    filters.add_argument('--list-trials', action='store_true', help='list exact trial names and dependencies; no GPU needed')
    add_lastkv_option(p)
    add_options(p)
    add_model_options(p)
    p.add_argument('--focus', choices=('all', 'combo', 'mp', 'fsdp2', 'execution', 'compile', 'ce', 'long-ce', 'lastkv',
                                       'packing', 'batching', 'gdn', 'packed-gdn', 'kernels', 'float8', 'ddp',
                                       *CONTEXT_MODES), default='all',
                   help='combo disables one optimization at a time, mp compares serial and pipelined MP, execution checks recomputation and transfers, '
                        'lastkv compares training cost and checks blending gradients, kernels compares decoder kernels, '
                        'cp and cp-fsdp2 split full sequences, ddp compares gradient copies, '
                        'float8 measures speed and drift against BF16, long-ce uses one full sequence, '
                        'fsdp2 compares communication policies, batching compares grouping policies, gdn diagnoses startup, packed-gdn compares GDN training')
    p.add_argument('--max-length', type=int,
                   help=f'default {DEFAULT_LOCAL_MAX_LENGTH} for broad or data-backed training verification; '
                        'focused synthetic tests: 512, 1024 with --kai, 2048 for long-ce, lastkv or cp-fsdp2')
    p.add_argument('--examples', type=int, help='default 4, fixed at 1 for --focus long-ce or lastkv')
    p.add_argument('--synthetic-shapes', choices=('fixed', 'mixed'),
                   help='choose uniform full-length or mixed-length synthetic rows (no --data)')
    p.add_argument('--warmup-updates', type=int, default=1,
                   help='matched untimed optimizer updates per arm (1–10; compiler startup excluded from throughput)')
    p.add_argument('--token-budget', type=int)
    p.add_argument('--chunk-size', type=int, help='logit rows per CE chunk (default 256)')
    p.add_argument('--fused', action='store_true')
    p.add_argument('--streamed', action='store_true', help='compare PyTorch CE with gradients computed per tile')
    p.add_argument('--cut', action='store_true', help='compare unfiltered Cut CE on CUDA BF16')
    p.add_argument('--budget-seconds', type=int, help='optional total verification budget in seconds (default: no total limit)')
    p.add_argument('--timeout', type=int,
                   help='maximum seconds without new worker progress (default 900); '
                        'separate from an optional total budget')
    add_compile_workers(p)
    p.add_argument('--gdn-kernels', choices=('auto', 'off'), default='auto',
                   help='use off to compare with PyTorch GDN without the local CUDA probe')
    p.add_argument('--gdn-probe-seconds', type=int,
                   help='optional hard CUDA GDN probe limit, separate from the progress watchdog')
    p.add_argument('--repeats', type=int, help='fixed timed updates per arm; omit for adaptive 2–3 update CPT sweep (otherwise 5)')
    p.add_argument('--json', type=Path, metavar='FILE', help='also save measurements to a new JSON file')
    args = p.parse_args(argv)
    args.started = started
    from . import selection
    if args.list_trials:
        return p, args
    diagnostic_defaults(p, args)
    selection.configure(p, args)
    check_compile_workers(p, args)
    optimizer_mix.check_args(p, args)
    check_combination(p, args)
    if not fixed_layout(args):
        if args.compile_mode and (args.focus != 'compile' or args.compile_mode == 'off'):
            p.error('--compile block or mlp requires --focus compile or combo')
        args.compile_mode = args.compile_mode or 'block'
        if args.chunk_size is None:
            args.chunk_size = 256
    gdn_focus = args.focus in ('gdn', 'packed-gdn')
    args._auto_timeout = args.timeout is None
    if args._auto_timeout:
        args.timeout = 900
    if gdn_focus and (args.device != 'cuda' or args.gdn_kernels == 'off'):
        p.error(f'--focus {args.focus} needs CUDA and enabled GDN kernels')
    if args.focus == 'gdn' and (args.data or args.token_budget is not None):
        p.error('--focus gdn only probes kernels and does not run training updates')
    long_ce = args.focus in SINGLE_SEQUENCE
    if args.focus == 'float8':
        if args.float8 == 'off':
            p.error('Select a float8 recipe to compare with BF16')
        args.float8 = args.float8 or 'tensorwise'
        float8_training.check(p, args)
        args.mixed_precision = 'bf16'
    elif args.float8 is not None:
        p.error('--float8 requires --focus float8')
    if args.focus == 'kernels' and args.device != 'cuda':
        p.error('--focus kernels requires CUDA')
    if layout(args) == 'mp':
        if args.focus == 'mp' and (args.device != 'cuda' or args.parallelism != 'auto' or args.token_budget is not None):
            p.error('--focus mp requires CUDA with no --parallelism or token budget')
        if args.mp_cuts:
            if args.mp_size not in (None, len(args.mp_cuts) + 1):
                p.error('--mp-size and --mp-cuts disagree')
            args.mp_size = len(args.mp_cuts) + 1
    elif args.mp_size is not None or args.mp_cuts:
        p.error('MP options require --focus mp or a combo MP layout')
    if args.focus in GROUP_FOCUS:
        if args.parallelism != 'auto' or args.token_budget is not None:
            p.error(f'--focus {args.focus} sets the parallel mode and requires a fixed batch')
        if args.focus in ('fsdp2', 'cp-fsdp2') and args.mixed_precision == 'fp16':
            p.error('FSDP2 supports BF16 or FP32')
        if args.focus in CONTEXT_MODES and (args.stage != 'cpt' or args.data or args.examples is not None):
            p.error(f'--focus {args.focus} uses synthetic fixed-length CPT only')
    if args.activation_offload_mib < 1:
        p.error('--activation-offload-mib must be positive')
    if args.focus in ('mp', 'execution', 'compile', 'long-ce', 'lastkv', 'packing', 'batching', 'gdn', 'packed-gdn', 'kernels', 'float8'):
        if args.parallelism == 'ddp' or args.nproc is not None:
            p.error('DDP requires --focus all or --focus ce')
        args.parallelism = 'single'
    if long_ce and (args.data or args.examples not in (None, 1) or args.token_budget is not None):
        p.error(f'--focus {args.focus} uses one synthetic sequence with --max-length')
    if args.fused and args.focus not in ('ce', 'long-ce', 'all', 'combo'):
        p.error('--fused requires a CE comparison')
    if (args.streamed or args.cut) and args.focus not in ('ce', 'long-ce', 'all', 'combo'):
        p.error('--streamed and --cut require --focus ce, long-ce or all')
    args._auto_length = args.max_length is None
    if args.max_length is None:
        if args.focus == 'all' or args.data:
            args.max_length = DEFAULT_LOCAL_MAX_LENGTH
        else:
            args.max_length = 2048 if long_ce or args.focus == 'cp-fsdp2' else 1024 if args.kai else 512
    if args.focus == 'lastkv' and args.lastkv_chunk_size is None:
        args.lastkv_chunk_size = model_preset.LASTKV_CHUNK_SIZE
    if args.lastkv_chunk_size is not None and args.focus not in (
            'lastkv', 'mp', 'fsdp2', 'execution', 'ce', 'long-ce', 'compile', 'combo', 'ddp',
            'all', 'packing', 'batching', 'kernels'):
        p.error('Use --focus lastkv to measure LastKV training cost')
    check_lastkv(p, args)
    check_model(p, args)
    if args.synthetic_shapes is not None and (args.data or args.focus in SINGLE_SEQUENCE
                                                or args.focus in (*CONTEXT_MODES, 'gdn')):
        p.error('--synthetic-shapes requires synthetic variable-length or fixed-layout comparisons')
    if not 1 <= args.warmup_updates <= 10:
        p.error('--warmup-updates must be between 1 and 10')
    if args.focus == 'lastkv' and args.max_length - 1 <= 2 * args.lastkv_chunk_size:
        p.error('LastKV comparison needs at least three chunks to exercise shared history. '
                'Increase --max-length or decrease --lastkv-chunk-size')
    if args.examples is None and not fixed_layout(args) and args.focus not in ('mp', *GROUP_FOCUS):
        args.examples = 1 if long_ce else 4
    if args.focus == 'cp':
        args.examples = 1
    min_examples = 1 if long_ce or fixed_layout(args) else 2
    if ((args.budget_seconds is not None and args.budget_seconds < 1) or args.max_length < 4 or (args.examples is not None and args.examples < min_examples)
            or args.repeats < 3 or args.timeout < 1
            or args.gdn_probe_seconds is not None and args.gdn_probe_seconds < 1
            or args.chunk_size < 1 or args.token_budget is not None and args.token_budget < 1):
        p.error(f'Use length >= 4, examples >= {min_examples}, repeats >= 3 and positive budgets, chunk size and timeout')
    if args.json and args.json.exists():
        p.error('Choose a new JSON filename')
    return p, args
