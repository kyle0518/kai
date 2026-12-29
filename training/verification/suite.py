"""Describe which comparisons to run. The runner owns worker lifecycle and evidence."""
from ..arguments import CONTEXT_MODES
from . import combined, display, float8, lastkv, recipe
from .budget import cost
from .recipe import GROUP_FOCUS
from .request import Arm
from .runner import Runner


def _depths(exp, report):
    if exp.model_options.get('mtp_depth'):
        from kai_model import mtp_config
        model_options = exp.model_options
        high = model_options['mtp_depth']
        warmup = getattr(exp.args, 'warmup_updates', 1)
        if getattr(exp.args, 'quick_verify', False):
            from .screen import depths as quick_depths
            depths = quick_depths(model_options, warmup, exp.args.repeats)
        else:
            depths = [mtp_config.depth_at(model_options['seed'], step, model_options['mtp_min_depth'], high)
                      for step in range(warmup + exp.args.repeats)]
        report['mtp_depths'] = depths
        suffix = ' (quick screen may use the first two)' if getattr(exp.args, 'quick_verify', False) else ''
        print(f'MTP | warmup depths {depths[:warmup]} | timed depths {depths[warmup:]}{suffix}', flush=True)


def _combined(runner):
    exp, report = runner.experiment, runner.report
    args = exp.args
    enabled, controls = recipe.recipes(args, exp.indices, exp.config, exp.precision)
    spec = Arm(**enabled).workload(exp)
    recipe.validate_batches(enabled, spec)
    report.update(parallelism=args.parallelism, batch_size=args.batch_size, workload=spec)
    combined.measure(report, enabled, controls, runner.trial, runner.skip, runner.failures, cost, runner.remaining)
    report.update(elapsed_seconds=runner.clock() - args.started, gdn_kernels=runner.gdn_mode)
    print(f"Elapsed {report['elapsed_seconds']:.1f}s | GDN kernels {runner.gdn_mode}", flush=True)
    return report


def _layout(runner):
    exp, trial = runner.experiment, runner.trial
    args, focus, indices = exp.args, exp.focus, exp.indices
    if focus in CONTEXT_MODES:
        base = 'fsdp2' if focus == 'cp-fsdp2' else 'single'
        trial(base, None, world=len(indices) if base == 'fsdp2' else 1)
        trial(focus, base if base in runner.results else None, context=True, world=len(indices))
    elif focus == 'ddp':
        trial('ddp', None, world=len(indices))
        trial('batched-copy', 'ddp', world=len(indices), batched_copy=True)
    elif focus == 'fsdp2':
        from ..fsdp2 import POLICIES
        for policy in POLICIES:
            trial(policy, None if policy == 'full' else 'full', world=len(indices), fsdp_policy=policy)
        if not getattr(args, 'lastkv_chunk_size', None):
            trial('prefetch-2', 'full', world=len(indices), fsdp_depth=2)
    elif focus == 'mp':
        trial('mp', None)
        trial('mp-pipeline', 'mp', pipeline=True)


def _execution(runner):
    trial = runner.trial
    trial('full', None)
    trial('alternate', 'full', checkpointing='alternate')
    trial('mixer', 'full', checkpointing='mixer')
    trial('mlp', 'full', checkpointing='mlp')
    trial('no-recompute', 'full', checkpointing='off')
    if not runner.experiment.cpu:
        trial('h2d-prefetch', 'full', h2d='on')
        trial('offload', 'full', checkpointing='offload')
        trial('offload-no-recompute', 'no-recompute', checkpointing='off+offload')


def _kernels(runner):
    from .. import kernels
    exp = runner.experiment
    args, indices, config, precision = exp.args, exp.indices, exp.config, exp.precision
    trial, skip = runner.trial, runner.skip
    available = kernels.for_model(config, precision, indices[:1], lastkv=bool(getattr(args, 'lastkv_chunk_size', None)))
    liger = kernels.installed('liger-kernel')
    if available or liger:
        trial('sdpa', None, dense_attention='sdpa')
    for attention in kernels.FLASH:
        if attention in available:
            trial(attention, 'sdpa', dense_attention=attention)
        else:
            skip(attention, 'requires local compatible FlashAttention and BF16/FP16')
    if liger:
        trial('liger-ops', 'sdpa', dense_attention='sdpa', fused_ops='liger')
    else:
        skip('liger-ops', 'liger-kernel is not installed')


def _loss(runner):
    from kai_model import ce, loss_config

    exp, results = runner.experiment, runner.results
    trial, skip = runner.trial, runner.skip
    args, focus, cpu, precision = exp.args, exp.focus, exp.cpu, exp.precision
    standard = dict(backend='standard')
    if focus not in ('packing', 'batching'):
        trial('standard', None, policy=standard)
    trial('chunked', 'standard' if 'standard' in results else None)
    if getattr(args, 'streamed', False):
        if precision == 'fp16':
            skip('streamed', 'Streamed CE requires FP32 or BF16')
        else:
            trial('streamed', 'standard' if 'standard' in results else 'chunked',
                  policy=loss_config.streamed_policy(args.chunk_size, mtp=getattr(args, 'mtp', False)))
    if getattr(args, 'cut', False):
        inventory = ce.cut_availability()
        if not inventory['installed'] or cpu or precision != 'bf16':
            skip('cut', inventory['reason'] or 'Cut CE requires CUDA SM80+ and BF16')
        else:
            trial('cut', 'standard' if 'standard' in results else 'chunked',
                  policy=dict(backend='cut', cce_version=inventory['version']))
    world = len(exp.indices)
    if world > 1 and focus in ('all', 'ce'):
        if len(exp.rows) < 2 * world:
            for name in ('ddp-standard', 'ddp'):
                skip(name, 'increase --examples to supply at least one full microbatch per rank')
        else:
            trial('ddp-standard', 'standard', policy=standard, world=world)
            trial('ddp', 'chunked', world=world)
    elif args.parallelism == 'auto' and exp.count > 1 and focus in ('ce', 'all'):
        for name in ('ddp-standard', 'ddp'):
            skip(name, 'not enough free memory on a second GPU for a full replica')
    if args.fused:
        avail = ce.fused_availability()
        constant = getattr(args, 'liger_chunk_mem_const', None)
        choices = [('fused', 'auto', 'forward'), ('fused-deferred', 'auto', 'deferred')]
        if constant not in (None, 'auto'):
            choices.append((f'fused-{constant}', constant, 'forward'))
        for name, value, mode in choices:
            if not avail['installed'] or cpu or precision == 'fp16':
                skip(name, avail['reason'] or 'Liger requires CUDA and BF16 or FP32')
            elif mode == 'deferred' and not loss_config.supports_liger_deferred(avail['version']):
                skip(name, 'requires Liger >=0.8.7')
            else:
                trial(name, 'standard' if 'standard' in results else 'chunked',
                      policy=loss_config.liger_policy(avail['version'], value, mode=mode))
        if cpu or precision != 'off' or not avail['installed'] or not loss_config.supports_liger_deferred(avail['version']):
            skip('fused-hybrid', avail['reason'] or 'Hybrid CE requires CUDA, FP32 and Liger >=0.8.7')
        else:
            trial('fused-hybrid', 'standard' if 'standard' in results else 'chunked',
                  policy=loss_config.hybrid_policy(avail['version'], args.chunk_size))


def _packing(runner):
    exp, results = runner.experiment, runner.results
    args, focus, cpu, precision = exp.args, exp.focus, exp.cpu, exp.precision
    trial, skip = runner.trial, runner.skip
    if focus == 'batching':
        trial('bucket', 'chunked', bucket=True)
        trial('padding-free', 'chunked', packed=True)
        trial('bfd-padded', 'chunked', grouped=True)
    if focus in ('all', 'packing'):
        trial('bfd-padded', 'chunked', grouped=True)
        trial('padding-free', 'chunked', packed=True)
        trial('padding-free-matched', 'bfd-padded', packed=True, grouped=True)
        # The native probes run before each worker loads timed updates. A
        # capability miss is never evidence for a kernel speedup.
        if getattr(args, 'lastkv_chunk_size', None):
            skip('attention', 'LastKV uses segmented packed attention')
        elif cpu or precision == 'off':
            skip('attention', 'FlashAttention requires CUDA FP16/BF16')
        else:
            trial('attention', 'padding-free', packed=True, attention='auto')
        if getattr(args, 'lastkv_chunk_size', None):
            skip('gdn', 'LastKV uses segmented packed GDN')
        elif cpu:
            skip('gdn', 'native packed GDN requires CUDA')
        elif runner.gdn_mode == 'off':
            skip('gdn', 'using PyTorch GDN for this comparison')
        elif 'torch' in results.get('padding-free', {}).get('gdn_dispatch', ()):
            skip('gdn', 'local GDN operators unavailable in the packed control')
        else:
            trial('gdn', 'padding-free', packed=True, gdn='auto')
        if all(key in results and results[key]['varlen'][key]['backend'] == 'native'
               for key in ('attention', 'gdn')):
            trial('both', 'attention', packed=True, attention='native', gdn='native')


def run(runner: Runner):
    exp, report = runner.experiment, runner.report
    args, focus, trial = exp.args, exp.focus, runner.trial
    display.header(exp, report)
    _depths(exp, report)
    if focus == 'combo':
        return _combined(runner)
    if focus == 'lastkv':
        # Each architecture is independent, including after a dense OOM.
        report['lastkv_control'] = 'without-lastkv' if recipe.modified_backbone(args) else 'dense'
        trial(report['lastkv_control'], None)
        trial('lastkv', None)
        return lastkv.finish(report, runner.results, runner.failures, args.started, runner.gdn_mode)
    if focus == 'float8':
        trial('bf16', None)
        trial('float8', 'bf16', fp8=args.float8)
        report.update(failed=runner.failures, elapsed_seconds=runner.clock() - args.started,
                      gdn_kernels=runner.gdn_mode, float8=args.float8)
        return float8.finish(report, runner.results.get('bf16'), runner.results.get('float8'))
    if getattr(args, 'sweep', False):
        from . import sweep
        sweep.measure(runner)
    elif focus in (*GROUP_FOCUS, 'mp'):
        _layout(runner)
    elif focus == 'execution':
        _execution(runner)
    elif focus == 'kernels':
        _kernels(runner)
    elif focus == 'compile':
        trial('eager', None)
        trial(args.compile_mode, 'eager', compile_mode=args.compile_mode)
    elif focus == 'packed-gdn':
        trial('padding-free', None, packed=True)
        trial('gdn', 'padding-free', packed=True, gdn='auto')
    else:
        _loss(runner)
        _packing(runner)
    runner.recheck()
    for row in report['runs']:
        from .evidence import strip_samples
        strip_samples(row)
    report.update(elapsed_seconds=runner.clock() - args.started, gdn_kernels=runner.gdn_mode,
                  failed=runner.failures, ok=not runner.failures and any(
                      row.get('control') and row.get('comparison', {}).get('parity') for row in report['runs']))
    if getattr(args, 'sweep', False):
        sweep.coverage(report)
    display.summary(exp, report)
    return report
