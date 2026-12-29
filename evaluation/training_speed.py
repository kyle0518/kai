"""Measure matched full-parameter optimizer updates on fixed synthetic batches."""
import argparse
import gc
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter
from types import SimpleNamespace

from kai_model import loss_config, mtp_config, ple_config
from kai_model.architecture_config import add_residual_options, architecture_settings
from training.model_flags import add_loop_option, add_loop_layers_option, add_lastkv_option, check_loop_layers, check_lastkv
from .benchmark_utils import benchmark_revision, nonnegative, positive, synthetic_ple_index, timing_summary


def parser():
    p = argparse.ArgumentParser(prog='kai bench-train', description=__doc__)
    p.add_argument('--model', required=True, help='Qwen3.5 Hub model or local snapshot to benchmark')
    p.add_argument('--revision', help='Hub commit, tag or branch (default: latest, or KAI pin for known CE sweep models)')
    add_loop_option(p)
    add_loop_layers_option(p)
    add_loop_option(p, baseline=True, help='enable Loop on the comparison baseline too')
    add_loop_layers_option(p, baseline=True)
    from training import model_preset
    model_preset.add_option(p)
    add_lastkv_option(p)
    p.add_argument('--baseline-lastkv-chunk-size', type=int, metavar='N', help='also use LastKV on the baseline')
    add_residual_options(p)
    ple_config.add_options(p)
    mtp_config.add_options(p)
    loss_config.add_options(p)
    loss_config.add_options(p, baseline=True)
    p.add_argument('--baseline-block-attnres', action='store_true', help='also use Block AttnRes on the baseline')
    p.add_argument('--baseline-s0', action='store_true', help='also train initial GDN states on the baseline')
    p.add_argument('--baseline-esc', action='store_true', help='also use embedding skips on the baseline')
    p.add_argument('--baseline-gated-residual', action='store_true', help='also gate the baseline writebacks')
    p.add_argument('--baseline-ple', action='store_true', help='also use PLE on the baseline, with the shared group option')
    p.add_argument('--baseline-mtp', action='store_true', help='also train MTP on the baseline, with the shared depth and weight options')
    p.add_argument('--parallelism', choices=('single', 'mp', 'mp-pipeline'),
                   help='default: single, or mp for CUDA CE sweeps')
    from training.mp_layout import parse_cuts
    p.add_argument('--mp-size', type=positive, help='visible GPU count to use for MP layouts')
    p.add_argument('--mp-cuts', type=parse_cuts, help='fixed shared decoder boundaries for both MP arms, from Plan')
    p.add_argument('--baseline-parallelism', choices=('single', 'mp', 'mp-pipeline'),
                   help='omit to use --parallelism for the baseline too')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--stage', choices=('cpt', 'sft'), default='cpt')
    from training import optimizer_mix

    p.add_argument('--optimizer', choices=('adafactor', 'adamw', 'muon', 'lion', 'mix'), default='adafactor')
    optimizer_mix.add_option(p)
    p.add_argument('--mixed-precision', choices=('off', 'auto', 'bf16', 'fp16'))
    p.add_argument('--tf32', choices=('auto', 'on', 'off'))
    p.add_argument('--batch-size', type=positive, default=1)
    p.add_argument('--gradient-accumulation', type=positive, help='default: 16, or 1 for CE sweeps')
    from training.cli import add_token_batching_options

    batching = p.add_argument_group(
        'token-budget batching plans',
        'Measure matched synthetic examples using the selected physical microbatches.')
    add_token_batching_options(batching)
    baseline_batching = p.add_argument_group('baseline token-budget batching plan')
    add_token_batching_options(baseline_batching, prefix='baseline-')
    lengths = p.add_mutually_exclusive_group()
    lengths.add_argument('--max-length', type=positive, help='single sequence length (default: 128 for paired runs)')
    lengths.add_argument('--lengths', type=positive, nargs='+', metavar='N',
                         help='sweep standard vs chunked CE at each length (default chunk: 256)')
    p.add_argument('--chunks', type=positive, nargs='+', metavar='N',
                   help='sweep CE chunk sizes against standard (default lengths: 1024 2048, FP32)')
    p.add_argument('--warmup', type=positive, default=2)
    p.add_argument('--repeats', type=positive, default=5)
    p.add_argument('--seed', type=nonnegative, default=42)
    p.add_argument('--cpu-threads', type=positive)
    p.add_argument('--json', type=Path, metavar='FILE', help='also save results to a JSON file')
    from training.arguments import add_attention_options
    add_attention_options(p)
    from training import execution
    execution.add_options(p)
    return p


def prompt_length(args):
    return 1 if args.stage == 'cpt' else max(1, args.max_length // 2)


def synthetic_rows(config, args, iteration):
    from training.train import Example

    rng = random.Random(args.seed + 12345 + iteration)
    # Fixed input/target counts. SFT is a synthetic half-supervised mask, not
    # a model-quality test or a claim about the user's real data distribution.
    prompt = prompt_length(args)
    rows = (tuple(rng.randrange(1, config.vocab_size) for _ in range(args.max_length))
            for _ in range(args.batch_size * args.gradient_accumulation))
    return [Example(list(seq[:prompt]), list(seq[prompt:])) for seq in rows]


def batching_report(args, config):
    """Return the policy and token-only epoch metrics for the synthetic workload."""
    from training.token_batching import build_epoch_plan, epoch_metrics, policy_from_args

    policy = policy_from_args(args, world=1)
    if policy is None:
        return None
    epoch = build_epoch_plan(synthetic_rows(config, args, 0), policy, world=1, epoch=0)
    return policy.record(), dict(epoch_metrics(epoch), optimizer_steps=len(epoch))


def candidate_ple_index(args, revision):
    from training import qwen

    config = qwen.config_for_model(args.model, revision)
    if args.max_length > config.max_position_embeddings:
        raise ValueError('--max-length exceeds the model context')
    rows = (row.prompt + row.target[:-1] for i in range(args.warmup + args.repeats)
            for row in synthetic_rows(config, args, i))
    width = args.loop_layers or 8
    default = ple_config.default_for_model(config.num_hidden_layers, config.model_type, width)
    return synthetic_ple_index(rows, config.vocab_size, args.seed, args.ple_groups or default)


def measure(torch, args, revision, architecture, parallelism, *, gated_residual=False, esc=False, ple_index=None, mtp=False,
            s0=False, block_attnres=False, loop_layers=None, loop_lora=False, loop_lora_rank=None):
    from training import full, mp_pipeline, precision, train

    split = parallelism != 'single'
    if split and args.device != 'cuda':
        raise ValueError('MP benchmark requires CUDA and at least two visible GPUs')
    if parallelism == 'mp-pipeline' and args.gradient_accumulation < 2:
        raise ValueError('MP pipeline needs at least two microbatches in an update')
    options = SimpleNamespace(**vars(args))
    options.revision = revision
    options.method = 'full'
    options.architecture = architecture
    options.gated_residual, options.esc, options.s0, options.block_attnres = gated_residual, esc, s0, block_attnres
    options.loop_lora, options.loop_lora_rank = loop_lora, loop_lora_rank
    options.ple = ple_index is not None
    options._kai_ple_index = ple_index
    options.mtp = mtp
    options.linear_ce = loss_config.resolve(options)
    options.parallelism = parallelism
    options.split_model = split
    options.mp_pipeline = parallelism == 'mp-pipeline'
    if not split:
        options.mp_cuts = None
    options.loop_layers = loop_layers
    options.architecture_config = architecture_settings(
        architecture, gated_residual=gated_residual, esc=esc, s0=s0, block_attnres=block_attnres, loop_layers=loop_layers,
        loop_lora=loop_lora, loop_lora_rank=loop_lora_rank,
        lastkv_chunk_size=getattr(options, 'lastkv_chunk_size', None))
    initializing = perf_counter()
    device, _, hw = train.configure_device(args.device)
    dtype = precision.runtime(torch, options, device, hw)
    torch.manual_seed(args.seed)
    print(f'Preparing {architecture}/{parallelism} on {device} (outside timing)', file=sys.stderr, flush=True)
    model = train.create_model(options, dtype, device, hw)
    from training import execution, token_batching

    report = execution.configure(model, options, dtype, device, hw)
    if report:
        print('Packed ' + execution.describe(report), file=sys.stderr, flush=True)
    policy = token_batching.policy_from_args(options, world=1)
    plan = (token_batching.build_epoch_plan(synthetic_rows(model.config, args, 0), policy, world=1, epoch=0)
            if policy else None)
    if args.max_length > model.config.max_position_embeddings:
        raise ValueError('--max-length exceeds the model context')
    mp_pipeline.configure(model, options, hw)
    lr = full.default_lr(args.stage, args.optimizer)
    opt = full.optimizer(model, lr, args.optimizer, mix_config=getattr(args, 'optimizer_mix', None), stage=args.stage)
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    cards = tuple(p['device'] for p in hw['partitions']) if device.type == 'cuda' else ()
    samples, loss, depths, peaks = [], [], [], dict.fromkeys(cards, 0)
    initial_loss = None
    setup_seconds = perf_counter() - initializing
    warmup_seconds = 0.
    for i in range(args.warmup + args.repeats):
        rows = synthetic_rows(model.config, args, i)
        tokens = train.token_count(rows)
        valid = sum(row.length - 1 for row in rows)
        if plan is not None:
            # Preserve exactly one optimizer update over the same global sample
            # set on both sides, even when the budget changes the bin count.
            rows = token_batching.materialize(rows, plan.bins, packing=plan.packing)
        timed = i >= args.warmup
        if i == 0:
            print(f'Model ready in {setup_seconds:.1f}s | Warmup ({args.warmup} steps)', file=sys.stderr, flush=True)
        elif i == args.warmup:
            print(f'Warmup done in {warmup_seconds:.1f}s | Measuring {args.repeats} steps', file=sys.stderr, flush=True)
        for dev in cards:
            torch.cuda.synchronize(dev)
            if timed:
                torch.cuda.reset_peak_memory_stats(dev)
        depth = mtp_config.sample_depth(options, i)
        start = perf_counter()
        value, norm = train.update(model, opt, scaler, rows, args.batch_size, 0, device, mtp_depth=depth)
        for dev in cards:
            torch.cuda.synchronize(dev)
        elapsed = (perf_counter() - start) * 1000
        if not timed:
            warmup_seconds += elapsed / 1000
        if i == 0:
            initial_loss = value
        if not math.isfinite(value) or not math.isfinite(norm):
            raise RuntimeError('non-finite benchmark update')
        if timed:
            samples.append(elapsed)
            loss.append(value)
            if depth is not None:
                depths.append(depth)
            for dev in cards:
                peaks[dev] = max(peaks[dev], torch.cuda.max_memory_allocated(dev))
    result = timing_summary(samples, valid)
    result['supervised_tokens_per_second'] = 1000 * tokens / result['median_ms']
    result['supervised_tokens_per_update'] = tokens
    result['physical_microbatches'] = len(plan.bins) if plan else args.gradient_accumulation
    result['effective_tokens_per_second'] = result.pop('input_tokens_per_second')
    if mtp:
        result['mtp_sampled_depths'] = depths
    batching = batching_report(options, model.config)
    return dict(result, architecture=architecture, linear_ce=options.linear_ce,
                loop_layers=(len(options.architecture_config['layers'])
                             if options.architecture_config['architecture'] == 'dualloop' else None),
                loop_lora_rank=options.architecture_config.get('loop_lora_rank'),
                gated_residual=gated_residual, esc=esc, s0=s0, block_attnres=block_attnres, loop_lora=loop_lora, ple=hw.get('ple'),
                mtp=mtp_config.from_args(args) if mtp else None,
                lastkv_chunk_size=getattr(options, 'lastkv_chunk_size', None),
                parallelism=parallelism, effective_tokens_per_update=valid,
                setup_seconds=setup_seconds, warmup_seconds=warmup_seconds,
                initial_loss=initial_loss, losses=loss, peak_allocated_bytes_by_device=peaks, hardware=hw,
                **({'batching': batching[0], 'batching_metrics': batching[1]} if batching else {}))


def measure_candidate(torch, args, revision, ple_index):
    return measure(torch, args, revision, args.architecture, args.parallelism,
                   s0=args.s0, block_attnres=args.block_attnres,
                   gated_residual=args.gated_residual, esc=args.esc, ple_index=ple_index, mtp=args.mtp,
                   loop_layers=args.loop_layers, loop_lora=args.loop_lora, loop_lora_rank=args.loop_lora_rank)


def run(args):
    import torch

    if getattr(args, 'mp_size', None) is not None and (args.mp_size < 2 or
            (args.parallelism == 'single' and args.baseline_parallelism in (None, 'single'))):
        raise ValueError('--mp-size needs an MP layout and at least two GPUs')
    if args.max_length < 2:
        raise ValueError('--max-length must be at least two')
    if args.cpu_threads:
        torch.set_num_threads(args.cpu_threads)
    revision = benchmark_revision(args.model, args.revision)
    ple_index = candidate_ple_index(args, revision) if args.ple else None
    baseline_width = args.baseline_loop_layers
    if args.baseline_architecture == 'loop' and baseline_width is None:
        # A baseline Loop defaults to the candidate width for a matched comparison.
        baseline_width = args.loop_layers if args.architecture == 'loop' else None
    baseline_args = SimpleNamespace(**vars(args))
    baseline_args.architecture = args.baseline_architecture
    baseline_args.loop_layers = baseline_width
    for name in ('ple', 'mtp', 'lastkv_chunk_size', 'packing', 'token_budget', 'token_budget_scope', 'packing_shuffle'):
        setattr(baseline_args, name, getattr(args, 'baseline_' + name))
    if baseline_args.packing != 'bfd':
        baseline_args.varlen_gdn = baseline_args.varlen_attention = None
    if (args.baseline_loss_backend is not None or args.baseline_logit_chunk_size is not None
            or getattr(args, 'baseline_liger_chunk_mem_const', None) is not None
            or getattr(args, 'baseline_liger_ce_mode', None) is not None):
        baseline_args.loss_backend = args.baseline_loss_backend
        baseline_args.logit_chunk_size = args.baseline_logit_chunk_size
        baseline_args.liger_chunk_mem_const = getattr(args, 'baseline_liger_chunk_mem_const', None)
        baseline_args.liger_ce_mode = getattr(args, 'baseline_liger_ce_mode', None)
    baseline_index = candidate_ple_index(baseline_args, revision) if baseline_args.ple else None
    baseline = measure(torch, baseline_args, revision, args.baseline_architecture,
                       args.baseline_parallelism or args.parallelism,
                       loop_lora=args.baseline_loop_lora, loop_lora_rank=args.baseline_loop_lora_rank,
                       s0=args.baseline_s0, block_attnres=args.baseline_block_attnres,
                       gated_residual=args.baseline_gated_residual, esc=args.baseline_esc, loop_layers=baseline_width,
                       ple_index=baseline_index, mtp=baseline_args.mtp)
    gc.collect()
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    candidate = measure_candidate(torch, args, revision, ple_index)
    for key in ('supervised_tokens_per_update', 'effective_tokens_per_update'):
        if baseline[key] != candidate[key]:
            raise RuntimeError(f'Unmatched {key}: cannot compare training costs')
    rate = candidate['effective_tokens_per_second'] / baseline['effective_tokens_per_second']
    ratio = candidate['median_ms'] / baseline['median_ms']
    differences = ('architecture', 'loop_layers', 'loop_lora_rank', 'gated_residual', 'esc', 's0',
                   'block_attnres', 'loop_lora', 'ple', 'mtp', 'lastkv_chunk_size')
    changed_model = any(baseline.get(k) != candidate.get(k) for k in differences)

    def placement(row):
        return [(part.get('device'), part['first_layer'], part['end_layer'])
                for part in row['hardware']['partitions']]
    def gdn(row):
        return [(part['device'], part['backend']) for part in row['hardware'].get('gdn_kernel_dispatch', ())]

    def execution_settings(row):
        hw = row['hardware']
        return ([row.get(k) for k in ('parallelism', 'linear_ce', 'batching')],
                [hw.get(k) for k in ('mixed_precision', 'tf32', 'attention_backend')],
                {k: v['backend'] for k, v in hw.get('varlen', {}).items()})

    same_placement = placement(baseline) == placement(candidate)
    same_gdn = gdn(baseline) == gdn(candidate)
    same_execution = execution_settings(baseline) == execution_settings(candidate)
    base_peak, candidate_peak = (max(row['peak_allocated_bytes_by_device'].values(), default=0)
                                 for row in (baseline, candidate))
    saving = 100 * (1 - candidate_peak / base_peak) if base_peak and candidate_peak else None
    return dict(schema_version=1, workload='full optimizer updates on matched synthetic batches; sequential sessions',
                comparison_scope='architecture-cost-only' if changed_model else 'training-cost-only',
                same_placement=same_placement, same_gdn_backend=same_gdn,
                same_execution_settings=same_execution,
                peak_vram_saving_percent=saving,
                model=args.model, revision=revision, stage=args.stage, optimizer=args.optimizer, seed=args.seed,
                **({'optimizer_mix': args.optimizer_mix} if args.optimizer == 'mix' else {}),
                torch=str(torch.__version__), cuda=torch.version.cuda, cpu_threads=torch.get_num_threads(),
                max_length=args.max_length, batch_size=args.batch_size, accumulation=args.gradient_accumulation,
                warmup_steps=args.warmup, measured_steps=args.repeats, baseline=baseline, candidate=candidate,
                candidate_over_baseline_step_time=ratio, step_time_delta_percent=(ratio - 1) * 100,
                candidate_over_baseline_throughput=rate, effective_tps_delta_percent=(rate - 1) * 100)


def parse_args(argv):
    from training.arguments import check_attention_options
    from training.cli import check_token_batching_args
    from training import optimizer_mix

    p = parser()
    args = p.parse_args(argv)
    if args.lengths or args.chunks:
        from .bench_ce import configure
        configure(p, args)
    else:
        args.max_length = args.max_length or (1024 if args.kai else 128)
        args.parallelism = args.parallelism or 'single'
        args.gradient_accumulation = args.gradient_accumulation or 16
    check_loop_layers(p, args)
    check_loop_layers(p, args, baseline=True)
    check_lastkv(p, args)
    base = SimpleNamespace(**vars(args))
    base.parallelism = args.baseline_parallelism or args.parallelism
    base.lastkv_chunk_size = args.baseline_lastkv_chunk_size
    base.packing = args.baseline_packing
    if base.packing != 'bfd':
        base.varlen_attention = base.varlen_gdn = None
    check_lastkv(p, base)
    from training import mp_layout, kernels
    kernels.check(p, base)
    if args.mp_cuts:
        mp = SimpleNamespace(parallelism=args.parallelism if args.parallelism != 'single' else base.parallelism,
                             mp_cuts=args.mp_cuts, mp_size=args.mp_size)
        mp_layout.check(p, mp)
        args.mp_size = mp.mp_size
    check_token_batching_args(p, args)
    check_token_batching_args(p, args, prefix='baseline-')
    if (args.lengths or args.chunks) and any(
            getattr(args, prefix + name) is not None
            for prefix in ('', 'baseline_')
            for name in ('packing', 'token_budget', 'token_budget_scope', 'packing_shuffle')):
        p.error('token batching plans require paired full updates; omit --lengths and --chunks')
    optimizer_mix.check_args(p, args)
    from training import execution
    execution.check(p, args)
    if (args.lengths or args.chunks) and (args.varlen_attention or args.varlen_gdn):
        p.error('Varlen options require paired full updates')
    if ((args.token_budget and args.parallelism == 'mp-pipeline') or
            (args.baseline_token_budget and (args.baseline_parallelism or args.parallelism) == 'mp-pipeline')):
        p.error('Token batching requires single or serial MP')
    check_attention_options(p, args)
    candidate_mtp = args.mtp
    args.mtp = candidate_mtp or args.baseline_mtp
    mtp_config.check_args(p, args)
    args.mtp = candidate_mtp
    loss_config.check_args(p, args)
    loss_config.check_args(p, args, baseline=True)
    if (not args.lengths and args.mtp != args.baseline_mtp
            and args.baseline_loss_backend is None and args.baseline_logit_chunk_size is None
            and getattr(args, 'baseline_liger_chunk_mem_const', None) is None
            and getattr(args, 'baseline_liger_ce_mode', None) is None
            and args.loss_backend in (None, 'auto', 'chunked', 'streamed')
            and args.logit_chunk_size in (None, 'auto')):
        # The trainer defaults to 128 with MTP and 256 without. Comparing the
        # model feature should not also change the NTP projection chunk size.
        args.logit_chunk_size = mtp_config.LOGIT_CHUNK
    if (args.mtp or args.baseline_mtp) and args.max_length - prompt_length(args) <= args.mtp_depth:
        p.error('--max-length must provide at least one supervised target at each MTP depth')
    if args.ple_groups is not None and not (args.ple or args.baseline_ple):
        p.error('--ple-groups requires --ple or --baseline-ple')
    if args.ple_groups is not None:
        try:
            args.ple_groups = ple_config.groups(args.ple_groups)
        except ValueError as error:
            p.error(str(error))
    if args.baseline_block_attnres and (args.baseline_parallelism or args.parallelism) == 'mp-pipeline':
        p.error('--baseline-block-attnres requires --baseline-parallelism single or mp')
    if args.parallelism == 'mp-pipeline' and args.block_attnres:
        p.error('--block-attnres requires --parallelism single or mp')
    if (args.baseline_esc or args.baseline_ple or args.baseline_mtp) and base.parallelism == 'mp-pipeline':
        p.error('--baseline-esc, --baseline-ple and --baseline-mtp need a single-device or serial MP baseline')
    if args.parallelism == 'mp-pipeline' and (args.ple or args.mtp or args.esc):
        p.error('--esc, --ple and --mtp need single-device or serial MP training; use --parallelism single or mp')
    return args


def print_results(report):
    for label in ('baseline', 'candidate'):
        row = report[label]
        features = ''.join(f'+{name}' for name in ('loop_lora', 'ple', 'gated_residual', 's0', 'block_attnres', 'esc', 'mtp') if row.get(name)).replace('_', '-')
        if size := row.get('lastkv_chunk_size'):
            features += f'+lastkv:{size}'
        ce = row['linear_ce']
        loss_name = ce['backend'] + (f"/{ce['chunk_size']}" if 'chunk_size' in ce else '')
        if ce['backend'] == 'fused':
            loss_name += f"/{ce.get('chunk_mem_const', 1)}/{ce.get('liger_mode', 'forward')}"
        print(f"{label}: {row['architecture']}{features}/{row['parallelism']}: CE={loss_name}, {row['median_ms']:.2f} ms/step, "
              f"{row['effective_tokens_per_second']:.1f} effective tokens/s; "
              f"peak bytes: {row['peak_allocated_bytes_by_device'] or 'not a CUDA run'}")
        if batching := row.get('batching'):
            metrics = row['batching_metrics']
            print(f"  batching plan: {batching['mode']}, requested budget {batching['requested_token_budget']:,} "
                  f"({batching['token_budget_scope']}), effective {batching['token_budget']:,}/microbatch; "
                  f"{metrics['packed_batches']:,} microbatches, padding {metrics['padding_ratio']:.1%}, "
                  f"packing utilization {metrics['packing_utilization']:.1%}.")
    if report['comparison_scope'] == 'architecture-cost-only':
        print('Architecture comparison | cost only; synthetic training loss (including MTP) is not quality evidence.')
    if not report['same_placement']:
        print('Placement differs between arms. For architecture attribution, use the same MP cuts and GPU count.')
    if not report['same_gdn_backend']:
        print('GDN backend differs between arms. The timing delta cannot be attributed to architecture alone.')
    if not report['same_execution_settings'] and report['comparison_scope'] == 'architecture-cost-only':
        print('Execution settings differ between arms. The timing delta cannot be attributed to architecture alone.')
    if report['peak_vram_saving_percent'] is not None:
        print(f"Maximum per-device peak VRAM saved: {report['peak_vram_saving_percent']:+.1f}%")
    print(f"Step time change: {report['step_time_delta_percent']:+.1f}% | "
          f"effective TPS change: {report['effective_tps_delta_percent']:+.1f}% (synthetic batches)")


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.lengths:
            from .bench_ce import sweep
            return sweep(args)
        report = run(args)
    except (RuntimeError, ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
    print_results(report)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    main()
