"""Leave one optimization out of a fixed execution recipe. All gains mean enabled vs disabled."""
from . import activations, fsdp2, kernels

MP = ('mp', 'mp-pipeline')
FEATURES = ('compile', 'checkpoint', 'ce', 'pipeline', 'packing', 'h2d', 'attention', 'fused-ops',
            'grad-copy', 'fsdp-keep', 'fsdp-accumulate', 'fsdp-prefetch')


def add_options(parser):
    from kai_model import loss_config

    group = parser.add_argument_group('combined ablation (--focus combo)')
    loss_config.add_options(group)
    group.add_argument('--activation-checkpointing',
                       choices=('full', 'alternate', *activations.SELECTIVE, 'off', 'offload'),
                       help='compare against full recomputation (default alternate)')
    group.add_argument('--batch-size', type=int, help='fixed examples per microbatch per rank (default 1)')
    group.add_argument('--packing', choices=('off', 'bfd'), help='compare padding-free against the same padded groups')
    group.add_argument('--h2d-prefetch', choices=('off', 'on'))
    group.add_argument('--attention-backend', choices=('sdpa', *kernels.FLASH))
    group.add_argument('--fused-ops', choices=('torch', 'liger'))
    group.add_argument('--ddp-batched-grad-copy', action='store_true', default=None)
    group.add_argument('--fsdp-policy', choices=fsdp2.POLICIES)
    group.add_argument('--fsdp-prefetch-depth', type=int, choices=(0, 1, 2))
    group.add_argument('--ablate', nargs='+', choices=FEATURES,
                       help='only measure these removals, in order (default all active, plus overall gain)')


def check(parser, args):
    from kai_model import loss_config
    from . import execution

    if args.focus != 'combo':
        if args.parallelism in (*MP, 'fsdp2') or any(getattr(args, name) is not None for name in (
                'loss_backend', 'logit_chunk_size', 'activation_checkpointing', 'batch_size', 'packing',
                'h2d_prefetch', 'attention_backend', 'fused_ops', 'ddp_batched_grad_copy', 'fsdp_policy',
                'fsdp_prefetch_depth', 'ablate')):
            parser.error('Combined recipe options require --focus combo')
        return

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
    if args.token_budget is not None and args.packing != 'bfd':
        parser.error('Use --packing bfd with --token-budget in combo mode')
    if args.batch_size is not None and args.batch_size < 1:
        parser.error('--batch-size must be positive')
    specified = [key for key in ('fused', 'streamed', 'cut') if getattr(args, key)]
    if len(specified) > 1 or specified and args.loss_backend:
        parser.error('Choose exactly one CE backend for the combined recipe')
    args.loss_backend = specified[0] if specified else args.loss_backend or 'chunked'
    if args.logit_chunk_size is not None and args.chunk_size is not None:
        parser.error('Choose one of --chunk-size or --logit-chunk-size')
    if args.chunk_size is not None:
        args.logit_chunk_size = str(args.chunk_size)
    loss_config.check_args(parser, args)
    args.chunk_size = args.logit_chunk_size if type(args.logit_chunk_size) is int else (128 if args.mtp else 256)
    args.batch_size = args.batch_size or 1
    args.activation_checkpointing = args.activation_checkpointing or 'alternate'
    args.compile_mode = args.compile_mode or 'off'
    args.attention_backend = args.attention_backend or 'sdpa'
    args.fused_ops = args.fused_ops or 'torch'
    args.h2d_prefetch = args.h2d_prefetch or 'off'
    execution.check(parser, args)
    if args.ablate and len(set(args.ablate)) != len(args.ablate):
        parser.error('--ablate contains duplicate features')


def layout(args):
    """Select the same GPU inventory and worker layout for every arm."""
    if getattr(args, 'focus', None) == 'combo':
        return 'mp' if args.parallelism in MP else args.parallelism
    return getattr(args, 'focus', 'all')


def recipes(args, devices, config, precision):
    from kai_model import loss_config

    policy = loss_config.resolve(args)
    if policy['backend'] == 'cut' and precision != 'bf16':
        raise ValueError('Cut CE needs a BF16 GPU. Choose --loss-backend streamed or chunked.')
    if args.fused_ops == 'liger' and not kernels.installed('liger-kernel'):
        raise ValueError('Install compatible liger-kernel for --fused-ops liger')
    if args.attention_backend in kernels.FLASH and args.attention_backend not in kernels.for_model(
            config, precision, devices):
        raise ValueError(f'{args.attention_backend} is unavailable for this model, precision or device')
    packed = args.packing == 'bfd'
    recipe = dict(policy=policy, compile_mode=args.compile_mode, checkpointing=args.activation_checkpointing,
                  pipeline=args.parallelism == 'mp-pipeline', packed=packed, grouped=packed,
                  h2d=args.h2d_prefetch, dense_attention=args.attention_backend, fused_ops=args.fused_ops,
                  world=len(devices) if args.parallelism in ('ddp', 'fsdp2') else 1,
                  batched_copy=bool(args.ddp_batched_grad_copy), fsdp_policy=args.fsdp_policy or 'full',
                  fsdp_depth=args.fsdp_prefetch_depth or 0)
    # The off state for "checkpoint" restores the trainer's full recomputation.
    # Keep BFD group membership even when switching back to padded execution.
    defaults = {'compile': ('compile_mode', 'off'), 'checkpoint': ('checkpointing', 'full'),
                'ce': ('policy', dict(backend='standard')), 'pipeline': ('pipeline', False),
                'packing': ('packed', False), 'h2d': ('h2d', 'off'), 'attention': ('dense_attention', 'sdpa'),
                'fused-ops': ('fused_ops', 'torch'), 'grad-copy': ('batched_copy', False),
                'fsdp-prefetch': ('fsdp_depth', 0)}
    disabled = {feature: {key: value} for feature, (key, value) in defaults.items() if recipe[key] != value}
    keep, delay = fsdp2.keep_weights(recipe['fsdp_policy']), fsdp2.delay_sync(recipe['fsdp_policy'])
    if keep:
        disabled['fsdp-keep'] = dict(fsdp_policy='accumulate' if delay else 'full')
    if delay:
        disabled['fsdp-accumulate'] = dict(fsdp_policy='keep' if keep else 'full')
    if not disabled:
        raise ValueError('No active optimization to ablate. Choose e.g. --activation-checkpointing alternate.')
    selected = args.ablate or [key for key in FEATURES if key in disabled]
    controls = {}
    for feature in selected:
        if feature not in disabled:
            raise ValueError(f'--ablate {feature} requires that feature in the combined recipe')
        controls[feature] = {**recipe, **disabled[feature]}
    if not args.ablate and len(controls) > 1:
        plain = recipe.copy()
        for change in disabled.values():
            plain.update(change)
        plain['fsdp_policy'] = 'full'
        controls['overall'] = plain
    return recipe, controls


def validate_batches(recipe, spec):
    ranks = spec['ranks']
    if not all(ranks):
        raise ValueError('Increase --examples to give each rank a microbatch')
    if (recipe['pipeline'] or recipe['h2d'] == 'on' or fsdp2.delay_sync(recipe['fsdp_policy'])
            or recipe['batched_copy']) and min(map(len, ranks)) < 2:
        raise ValueError('This combination needs at least two microbatches per rank. Increase --examples.')


def add_model_options(parser):
    from kai_model import architecture_config, mtp_config, ple_config
    from . import model_flags

    group = parser.add_argument_group('fixed model architecture (same for every training arm)')
    model_flags.add_loop_option(group)
    model_flags.add_loop_layers_option(group)
    architecture_config.add_residual_options(group)
    ple_config.add_options(group)
    mtp_config.add_options(group)


def modified_backbone(args):
    return (args.architecture != 'dense' or args.block_attnres or args.gated_residual or args.esc
            or args.s0 or args.ple or args.mtp)


def check_model(parser, args):
    from kai_model import mtp_config, ple_config
    from . import model_flags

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


def model_options(args, config):
    from .planning import hardware, recipes

    settings = hardware.architecture_for(args, config.get('num_hidden_layers'))
    return recipes.model_options(args, dict(architecture=settings, config=config))


def audit_worker(payload, model, hw):
    """Check actual paths on every participating rank, outside the timed region."""
    if (payload.get('architecture_config') or {}).get('lastkv_chunk_size') != getattr(
            getattr(model, 'model', None), 'kai_lastkv_chunk_size', None):
        raise RuntimeError('Combined trial did not install the selected LastKV architecture')
    if getattr(model, '_kai_linear_ce', None) != payload['linear_ce']:
        raise RuntimeError('Combined trial did not install the requested CE policy')
    if hw.get('activation_checkpointing') != payload['activation_checkpointing']:
        raise RuntimeError('Combined trial did not apply the requested activation policy')
    if (payload['h2d_prefetch'] == 'on') != hasattr(model, '_kai_copy_stream'):
        raise RuntimeError('Combined trial H2D prefetch differs from the requested recipe')
    if bool(payload.get('mp_pipeline')) != bool(getattr(model, '_kai_mp_pipeline', None)):
        raise RuntimeError('Combined trial MP pipeline differs from the requested recipe')
    if payload.get('fsdp_policy') and payload['fsdp_policy'] != hw.get('fsdp_policy'):
        raise RuntimeError('Combined trial FSDP communication policy differs from the request')
    if (hw.get('compile') or {}).get('mode', 'off') != payload['compile_mode']:
        raise RuntimeError('Combined trial compilation differs from the requested scope')


def _validate(row, report):
    """Require complete finite evidence before attributing any difference."""
    from math import isfinite

    for key in ('first_loss', 'first_grad_norm', 'tokens_per_second'):
        if not isfinite(row[key]) or key != 'first_loss' and row[key] <= 0:
            raise ValueError(f'invalid {key}')
    for key in ('effective_tokens', 'supervised_tokens'):
        if row[key] != report['workload'][key]:
            raise ValueError(f'unmatched {key}')
    if len(row['step_seconds']) != report['samples'] or not all(
            isfinite(x) and x > 0 for x in row['step_seconds']):
        raise ValueError('invalid step timings')
    if not row['gradients'] or not all(map(isfinite, row['gradients'])) or not any(row['gradients']):
        raise ValueError('invalid gradient samples')
    peaks = row['measured_peak_bytes']
    if len(peaks) != len(report['cuda_indices']) or not all(isfinite(x) and x > 0 for x in peaks):
        raise ValueError('invalid per-device VRAM peaks')


def _pair(off, on, precision, compare):
    if (off['cuda_indices'] != on['cuda_indices'] or off['world'] != on['world']
            or off['microbatches'] != on['microbatches'] or off.get('stage_ends') != on.get('stage_ends')):
        raise ValueError('unmatched device layout or microbatches')
    if off.get('gdn_dispatch') != on.get('gdn_dispatch'):
        raise ValueError('GDN backend changed between trials')
    result = compare(off, on, precision)
    if not result['parity']:
        raise ValueError(f"loss Δ {result['loss_abs']:.3g}, gradient rel-L2 {result['gradient_rel_l2']:.3g}, "
                         f"norm Δ {result['norm_relative_error']:.3g}")
    return result


def _print_summary(report):
    print('\nCombined ablation | positive = faster or less VRAM with the feature enabled')
    print('Feature             On tok/s   Off tok/s      Speed   Peak saved    Result')
    for item in report['effects']:
        label = item['feature']
        if not item.get('parity'):
            print(f"{label:<18} {'-':>9} {'-':>11} {'-':>10} {'-':>12}    {item['verdict']}")
            continue
        saved = '-' if item['peak_saving'] is None else f"{item['peak_saving']:+.1%}"
        print(f"{label:<18} {item['on_tokens_per_second']:>9.1f} {item['off_tokens_per_second']:>11.1f} "
              f"{item['speed_delta']:>+10.1%} {saved:>12}    {item['verdict']}")
    print(f"Coverage | {report['matched']}/{len(report['effects'])} matched | "
          "overall compares the whole recipe against defaults | individual effects do not add up")
    print('CONFIRMED and HARMFUL require the same result in reverse order. Other speed calls are provisional.')


def measure(report, recipe, controls, trial, skip, compare, failures, cost, remaining):
    """Run the combined configuration once, then change only the named feature."""
    from .compilation import break_even
    from .plan_search import label

    report.update(recipe=recipe, controls=controls, effects=[])
    print(f"Combined | CE {label(recipe['policy'])} | checkpoint {recipe['checkpointing']} | "
          f"compile {recipe['compile_mode']} | H2D {recipe['h2d']} | attention {recipe['dense_attention']} | "
          f"ops {recipe['fused_ops']} | tests {', '.join(controls)}", flush=True)
    precision = report['precision']

    def mismatch(name, reason):
        if name not in failures:
            failures.append(name)
        print(f'  MISMATCH | {name} | {reason}', flush=True)

    def run(name, options):
        row = trial(name, None, **options)
        if not row:
            return
        try:
            _validate(row, report)
            info = row.get('compile') or {}
            if options['compile_mode'] != 'off' and (info.get('mode') != options['compile_mode']
                                                     or not info.get('graphs')):
                raise ValueError('missing compiled graphs')
        except (KeyError, ValueError, TypeError) as error:
            row.update(status='mismatch', error=str(error))
            mismatch(name, error)
            return
        peak = ', '.join(f'{v / 2**30:.2f}' for v in row['measured_peak_bytes']) or 'n/a'
        extra = f" | {info['graphs']} graphs" if info else ''
        if allocated := row.get('post_warmup_allocated_bytes'):
            extra += ' | after warmup incl. grads GiB [' + ', '.join(f'{n / 2**30:.2f}' for n in allocated) + ']'
        print(f"  {row['tokens_per_second']:.1f} supervised tok/s | peak GiB [{peak}] "
              f"| warmup {row['warmup_seconds']:.2f}s{extra}", flush=True)
        return row

    full = run('combined', recipe)
    if not full and report['runs'][-1].get('status') == 'oom':
        print('  Combined run needs more VRAM. For fixed synthetic tests, omit --parallelism and '
              '--max-length to size the entire comparison, or use shorter inputs.', flush=True)
    repeatable = []
    for feature, options in controls.items():
        name = 'all-off' if feature == 'overall' else 'without-' + feature
        effect = dict(feature=feature, enabled='combined', control=name)
        report['effects'].append(effect)
        if not full:
            skip(name, 'no completed combined run')
            effect.update(verdict='UNMEASURED')
            continue
        control = run(name, options)
        if not control:
            last = report['runs'][-1]
            effect.update(verdict=last['status'].upper(), reason=last.get('reason') or last.get('error'))
            continue
        try:
            change = _pair(control, full, precision, compare)
        except ValueError as error:
            effect.update(verdict='MISMATCH', reason=str(error))
            mismatch(name, error)
            continue
        effect.update(change, on_tokens_per_second=full['tokens_per_second'],
                      off_tokens_per_second=control['tokens_per_second'])
        print(f"  With {feature} | {change['verdict']} {change['speed_delta']:+.1%} | "
              f"loss Δ {change['loss_abs']:.3g} | gradient sample rel-L2 {change['gradient_rel_l2']:.3g}", flush=True)
        if feature == 'compile':
            steps = effect['break_even_updates'] = break_even(control, full)
            print('  Compile break-even | ' + ('no saving' if steps is None else f'{steps} updates'), flush=True)
        if change['verdict'] in ('FASTER', 'SLOWER'):
            repeatable.append((effect, control))

    # Recheck one strong marginal effect, including a potential regression.
    # Both new arms must also agree numerically with their original measurements.
    if repeatable and not failures:
        ranked = sorted(repeatable, key=lambda pair: (pair[0]['feature'] == 'overall', -abs(pair[0]['speed_delta'])))
        for effect, control in ranked:
            if remaining() < 1.05 * (cost(full) + cost(control)):
                continue
            feature = effect['feature']
            print(f'Reverse pair | {feature} off then on', flush=True)
            off = run('repeat-' + effect['control'], controls[feature])
            on = run('repeat-combined', recipe) if off else None
            if on:
                try:
                    _pair(control, off, precision, compare)
                    _pair(full, on, precision, compare)
                    second = _pair(off, on, precision, compare)
                    effect['recheck'] = second
                    if second['verdict'] == effect['verdict']:
                        effect['verdict'] = 'CONFIRMED' if second['verdict'] == 'FASTER' else 'HARMFUL'
                    else:
                        effect['verdict'] = 'INCONCLUSIVE'
                    print(f"  Reverse | {second['speed_delta']:+.1%} | {second['verdict']}", flush=True)
                except ValueError as error:
                    effect.update(verdict='MISMATCH', parity=False, reason=str(error))
                    mismatch('repeat-' + feature, error)
            break
        else:
            skip('recheck', 'insufficient time for two more runs')

    for row in report['runs']:
        row.pop('gradients', None)
    matched = sum(bool(e.get('parity')) for e in report['effects'])
    report.update(matched=matched, failed=failures, ok=not failures and matched > 0)
    _print_summary(report)
    if failures:
        print('Verification failed | ' + ', '.join(failures))
    elif not matched:
        print('Insufficient evidence | no complete matched pair')
