"""Parse the public Plan command. Only explicit model switches affect the architecture."""
import argparse
from pathlib import Path

from kai_model import loss_config, mtp_config, ple_config
from .. import execution, kernels, mp_layout, mp_pipeline, optimizer_mix, plan_eta, precision, qwen, wsd
from ..arguments import (CONTEXT_MODES, PROCESS_MODES, add_compile_workers, add_parallelism_option,
                         add_token_batching_options, check_compile_workers, check_token_batching_args)
from ..model_flags import add_loop_option, add_loop_layers_option, check_lastkv, check_loop_layers
from . import choices as plan_choices


def parser_for_plan():
    parser = argparse.ArgumentParser(
        prog='kai plan', description='Detect visible CUDA GPUs and recommend a command for fresh full CPT/SFT.')
    parser.add_argument('stage', nargs='?', choices=('cpt', 'sft'), default='cpt',
                        help='fresh full-weight training stage (default: cpt)')
    precision.add_options(parser, planner=True)
    add_compile_workers(parser)
    add_parallelism_option(parser, planner=True)
    mp_pipeline.add_option(parser, argparse)
    mtp_config.add_options(parser)
    loss_config.add_options(parser)
    from kai_model.architecture_config import add_residual_options
    from ..model_flags import add_lastkv_option

    from .. import model_preset
    model_preset.add_option(parser)
    add_lastkv_option(parser)
    add_residual_options(parser)
    ple_config.add_options(parser)
    parser.add_argument('--fsdp-cpu-offload', action=argparse.BooleanOptionalAction, default=None,
                        help='AdamW FSDP2 CPU state offload; compare when compatible and host RAM permits')
    parser.add_argument('--nproc', type=int, metavar='N',
                        help='fix the number of GPUs for --parallelism ddp, cp, cp-fsdp2 or fsdp2')
    parser.add_argument('--model', default=qwen.MODEL_ID, help='default: pinned Qwen3.5-0.8B (Instruct)')
    parser.add_argument('--revision', metavar='REF',
                        help='Hub commit, tag or branch; omitted: pinned built-ins, latest for other Hub models, '
                             'no revision for local folders')
    add_loop_option(parser)
    add_loop_layers_option(parser)
    parser.add_argument('--optimizer', choices=plan_choices.OPTIMIZERS, default='auto',
                        help='picks by stage and GPU fit (default: auto); any named optimizer is fixed')

    optimizer_mix.add_option(parser)
    parser.add_argument('--goal', choices=('auto', 'fit', 'throughput'), default='auto',
                        help='auto uses throughput with benchmarks, otherwise fit. '
                             'Fit favors fewer GPUs. Throughput compares eligible CE backends '
                             'across eligible GPU layouts by aggregate tokens/s')
    parser.add_argument('--search', choices=('quick','thorough'), default='quick',
                        help='throughput search policy: quick selects a few measured representatives (default); '
                             'thorough explores the wider staged shortlist')
    parser.add_argument('--compare-fused', action=argparse.BooleanOptionalAction, default=None,
                        help='include installed Liger fused CE and BF16 Cut CE in throughput trials '
                             '(default: automatic for unpinned CPT with BF16 or FP32)')
    parser.add_argument('--compare-hybrid', action='store_true',
                        help='opt in to comparing experimental shared FP32 Liger token CE with automatic CE candidates')
    parser.add_argument('--compare-streamed', action=argparse.BooleanOptionalAction, default=None,
                        help='time single-pass PyTorch CE when it changes the memory tradeoff (auto for CPT)')
    parser.add_argument('--max-length', type=int, metavar='N',
                        help=f'fixed context length; omit to try {plan_choices.CONTEXT_TARGET} and shorter windows as needed')
    parser.add_argument('--batch-size', type=int, metavar='N',
                        help='fix examples per device. Throughput tunes legal microbatch sizes when omitted')
    add_token_batching_options(parser)
    execution.add_options(parser, runtime=True, planner=True)
    parser.add_argument('--benchmark-cache', type=Path, metavar='DIR',
                        help='reuse matching timings after a successful live warmup and VRAM check')
    parser.add_argument('--gdn-kernels', choices=('auto', 'off'), default='auto')
    parser.add_argument('--require-gdn-kernels', action='store_true')
    parser.add_argument('--attention-backend', choices=kernels.ATTENTION, default='auto')
    parser.add_argument('--data', metavar='DIR',
                        help='prepared directory for trainee command and time estimate (default: data/<stage>)')
    parser.add_argument('--epochs', type=int, default=1, metavar='N', help='full passes in the estimate (default: 1)')
    parser.add_argument('--max-steps', type=int, metavar='N', help='cap optimizer updates in the estimate and command')
    parser.add_argument('--save-every', type=int, default=50, metavar='N',
                        help='periodic checkpoint interval for the training command and I/O trial')
    wsd.add_options(parser)
    batches = parser.add_mutually_exclusive_group()
    batches.add_argument('--gradient-accumulation', type=int, metavar='N',
                         help='fix microbatches per rank for trials and training (global batch can vary by layout)')
    batches.add_argument('--global-batch-size', type=int, metavar='N',
                         help='fix examples per update across layouts for trials and training')
    parser.add_argument('--seed', type=int, default=plan_eta.TRAIN_SEED, metavar='N',
                        help='training shuffle seed (default: 42)')
    from ..engine.policy import parse_eval_batch_size, parse_positive_int

    parser.add_argument('--keep-checkpoints', type=parse_positive_int, default=1, metavar='N',
                        help='ordinary completed checkpoints to retain, including checkpoint.pt (default: 1)')
    parser.add_argument('--save-best', action='store_true',
                        help='include the separate best-checkpoint files in disk capacity and the training command')
    parser.add_argument('--keep-best-previous', action='store_true',
                        help='with --save-best retain a previous best checkpoint as well')
    parser.add_argument('--validation-config', type=Path, metavar='PATH',
                        help='YAML multi-dataset validation config to forward to kai train')
    parser.add_argument('--validation-tokens', type=parse_positive_int, metavar='N',
                        help='hard supervised-token cap for Quick validation')
    parser.add_argument('--eval-batch-size', type=parse_eval_batch_size, default=None, metavar='N|auto',
                        help='validation-only batch size; auto probes a safe complete batch')
    parser.add_argument('--output', metavar='DIR',
                        help='exact output path, must not exist; omit for first free runs/<stage>-01, -02, etc.')
    parser.add_argument('--no-benchmark', action='store_true',
                        help='use VRAM estimates only; skip synthetic training trials')
    parser.add_argument('--budget-seconds', type=parse_positive_int, metavar='SECONDS',
                        help='optional total trial budget including worker startup, warm-up and rechecks (default: no total limit)')
    from ..plan_benchmark import TIMEOUT
    from .budget import STARTUP_IDLE_SECONDS
    parser.add_argument('--benchmark-startup-timeout', type=int, default=STARTUP_IDLE_SECONDS, metavar='SECONDS',
                        help=f'maximum seconds without setup/warm-up progress (default: {STARTUP_IDLE_SECONDS}s)')
    parser.add_argument('--benchmark-timeout', type=int, metavar='SECONDS',
                        help=f'maximum seconds without timed update progress (default: {TIMEOUT}s, scaled for accumulation)')
    parser.add_argument('--gdn-probe-seconds', type=parse_positive_int, metavar='SECONDS',
                        help='optional hard CUDA GDN probe limit, separate from the inactivity watchdog')
    display = parser.add_mutually_exclusive_group()
    display.add_argument('--details', action='store_true', help='show per-GPU estimates and notes after the summary')
    display.add_argument('--json', action='store_true', help='print a machine-readable plan')
    return parser


def parse(argv):
    parser = parser_for_plan()
    args = parser.parse_args(argv)
    args._compile_explicit = any(x == '--compile' or x.startswith('--compile=') for x in argv)
    if args.goal == 'auto':
        args.goal = 'fit' if args.no_benchmark else 'throughput'
    # An automatic FP8 request must not restrict ordinary BF16 layouts.
    # The two recipes become independent measured challengers.
    args._auto_float8 = args.float8 == 'auto' and args.goal == 'throughput' and not args.no_benchmark
    if args.float8 == 'auto':
        args.float8 = 'off'
    args._auto_cpu_prefetch = args.prefetch_depth is None and args.goal == 'throughput' and not args.no_benchmark
    args._auto_async_checkpoint = args.async_checkpoint_mib is None and args.goal == 'throughput' and not args.no_benchmark
    args.prefetch_depth = args.prefetch_depth or 0
    args.async_checkpoint_mib = args.async_checkpoint_mib or 0
    args._auto_fsdp_cpu_offload = (args.fsdp_cpu_offload is None and args.goal == 'throughput' and not args.no_benchmark)
    if args.fsdp_cpu_offload:
        if args.parallelism not in (None, 'fsdp2') or args.optimizer not in ('auto', 'adamw'):
            parser.error('--fsdp-cpu-offload requires --parallelism fsdp2 and --optimizer adamw')
        args.parallelism = 'fsdp2'
        if args.optimizer == 'auto':
            args.optimizer = 'adamw'
    args._auto_activations = args.activation_checkpointing == 'auto'
    if args._auto_activations:
        args.activation_checkpointing = 'full'
    from ..activations import policy_key, offload_enabled
    if offload_enabled(args.activation_checkpointing) and args.activation_offload == 'off':
        parser.error('--activation-checkpointing offload conflicts with --activation-offload off')
    args._auto_offload = args.activation_offload == 'auto' and not offload_enabled(args.activation_checkpointing)
    args.activation_checkpointing = policy_key(args.activation_checkpointing, args.activation_offload)
    if args.h2d_prefetch == 'on' and args.parallelism is None and args.mp_pipeline is None:
        args.mp_pipeline = False
    args._fixed_batch = args.batch_size is not None
    if not args._fixed_batch:
        args.batch_size = 1
    if args.save_best and args.validation_config is not None and args.keep_checkpoints > 2:
        parser.error('Validation-selected best recovery supports --keep-checkpoints up to 2')
    if args.keep_best_previous and not args.save_best:
        parser.error('--keep-best-previous requires --save-best')
    if args.validation_tokens is not None and args.validation_config is None:
        parser.error('--validation-tokens requires --validation-config')
    check_token_batching_args(parser, args)
    execution.check(parser, args)
    if args.require_gdn_kernels and args.gdn_kernels == 'off':
        parser.error('--require-gdn-kernels conflicts with --gdn-kernels off')
    if args.packing != 'bfd' and 'native' in (args.varlen_attention, args.varlen_gdn) and not args.validation_config:
        parser.error('native varlen requires --packing bfd or padding-free validation')
    check_loop_layers(parser, args)
    check_lastkv(parser, args)
    check_compile_workers(parser, args)
    wsd.check_args(parser, args)
    optimizer_mix.check_args(parser, args)
    mtp_config.check_args(parser, args)
    loss_config.check_args(parser, args)
    if args.compile_mode in ('block', 'mlp') and (args.goal != 'throughput' or args.no_benchmark):
        parser.error('Compile comparisons require --goal throughput with benchmarks enabled')
    mp_layout.check(parser, args)
    if args.compare_fused and args.goal != 'throughput':
        parser.error('--compare-fused requires --goal throughput')
    if args.compare_hybrid and (args.goal != 'throughput' or args.no_benchmark or args.mixed_precision != 'off'
                                or args.loss_backend not in (None, 'auto')
                                or args.logit_chunk_size not in (None, 'auto')):
        parser.error('--compare-hybrid requires timed throughput, --mixed-precision off and automatic CE')
    if args.compare_streamed and (args.goal != 'throughput' or args.no_benchmark or args.mixed_precision == 'fp16'
                                  or args.loss_backend not in (None, 'auto')
                                  or args.logit_chunk_size not in (None, 'auto')):
        parser.error('--compare-streamed requires timed throughput, FP32 or BF16 and automatic CE')
    if args.compare_fused and args.no_benchmark:
        parser.error('--compare-fused requires synthetic trials; omit --no-benchmark')
    if args.compare_fused and args.mixed_precision == 'fp16':
        parser.error('--compare-fused requires BF16 or FP32; fused CE does not support FP16')
    if args.ple_groups is not None:
        try:
            args.ple_groups = ','.join(map(str, ple_config.groups(args.ple_groups)))
        except ValueError as error:
            parser.error(str(error))
        if not args.ple:
            parser.error('--ple-groups requires --ple')
    if args.block_attnres and (args.parallelism == 'mp-pipeline' or args.mp_pipeline is True):
        parser.error('--block-attnres requires serial MP, use --parallelism mp')
    if (args.packing == 'bfd' or args.token_budget is not None) and (args.parallelism == 'mp-pipeline' or args.mp_pipeline is True):
        parser.error('token batching does not support --parallelism mp-pipeline; use single, DDP, FSDP2 or serial MP')
    if (args.packing == 'bfd' or args.token_budget is not None) and args.global_batch_size is not None:
        parser.error('token batching cannot be combined with --global-batch-size; use --gradient-accumulation')
    if args.esc and (args.parallelism == 'mp-pipeline' or args.mp_pipeline is True):
        parser.error('--esc requires serial MP, use --parallelism mp')
    if args.ple and (args.parallelism == 'mp-pipeline' or args.mp_pipeline is True):
        parser.error('PLE uses Dense or Loop, with serial MP rather than MP pipeline')
    if args.benchmark_startup_timeout < 1 or (args.benchmark_timeout is not None and args.benchmark_timeout < 1):
        parser.error('benchmark timeout settings must be at least one second')
    if any(x is not None and x < 1 for x in (args.epochs, args.max_steps, args.gradient_accumulation, args.save_every)):
        parser.error('--epochs, --max-steps, --gradient-accumulation and --save-every must be positive')
    if args.gradient_accumulation == 1 and (args.parallelism == 'mp-pipeline' or args.mp_pipeline is True):
        parser.error('MP pipeline requires at least two microbatches per update')
    if args.mtp and (args.parallelism == 'mp-pipeline' or args.mp_pipeline is True):
        parser.error('MTP can use serial MP, DDP or FSDP2, not --parallelism mp-pipeline')
    if args.parallelism is not None and args.mp_pipeline is not None:
        parser.error('--parallelism cannot be combined with the old --[no-]mp-pipeline flags')
    if args.nproc is not None and (args.parallelism not in PROCESS_MODES or args.nproc < 2):
        parser.error('--nproc needs --parallelism ddp, cp, cp-fsdp2 or fsdp2 and a value of at least 2')
    if (args.max_length is not None and args.max_length < 2) or args.batch_size < 1:
        parser.error('--max-length must be at least 2 and --batch-size must be positive')
    if args.global_batch_size is not None:
        if args.global_batch_size < 1 or args.global_batch_size % args.batch_size:
            parser.error('--global-batch-size must be a positive multiple of --batch-size')
        units = args.global_batch_size // args.batch_size
        if args.nproc and args.parallelism not in CONTEXT_MODES and units % args.nproc:
            parser.error('--global-batch-size must be divisible by --batch-size times --nproc')
        if units == 1 and (args.parallelism in ('ddp', 'fsdp2', 'mp-pipeline') or args.mp_pipeline):
            parser.error('the requested parallelism needs at least two batches per global update')
    return parser, args
