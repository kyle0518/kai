"""Resolve packed kernels once per run, before wrapping the model for distributed training."""
import argparse


def add_options(parser, *, runtime=False, planner=False):
    for kind in ('attention', 'gdn'):
        parser.add_argument('--varlen-' + kind, choices=('auto', 'native', 'segmented'),
                            help='packed ' + kind + ' backend, default auto. Native requires a successful probe')
    if runtime:
        from . import activations, float8_training, fsdp2
        float8_training.add_options(parser, planner=planner)
        parser.add_argument('--ddp-batched-grad-copy', action=argparse.BooleanOptionalAction,
                            default=None, help='group gradient copies into DDP reduction buckets')
        parser.add_argument('--fsdp-prefetch-depth', type=int, choices=(0, 1, 2),
                            help='explicit FSDP2 layer lookahead, 0 keeps PyTorch defaults')
        activations.add_options(parser, planner=planner)
        parser.add_argument('--fused-ops', choices=(('auto',) if planner else ()) + ('torch', 'liger'),
                            default='auto' if planner else None,
                            help='Qwen3.5 decoder RMSNorm and SwiGLU kernels')
        parser.add_argument('--fsdp-policy', choices=fsdp2.POLICIES,
                            help='FSDP2 communication: keep weights through backward and/or accumulate gradients '
                                 'before synchronizing' + (' (default: benchmark when eligible)' if planner
                                                           else ' (default: full sharding)'))
        parser.add_argument('--compile', dest='compile_mode', choices=(('auto',) if planner else ()) + ('off', 'mlp', 'block'),
                            default='auto' if planner else 'off',
                            help='torch.compile training forwards with dynamic shapes'
                                 + (' (auto benchmarks throughput finalists)' if planner else ' (default off)'))
        parser.add_argument('--prefetch-depth', type=int, default=None if planner else 0, choices=range(0, 9),
                            help='ordered CPU updates to prepare ahead (0 disables the worker)')
        parser.add_argument('--prefetch-mib', type=int, default=256, help='CPU queue budget in MiB')
        parser.add_argument('--async-checkpoint-mib', type=int, default=None if planner else 0, metavar='N',
                            help='host tensor budget for one background periodic checkpoint (0 disables)')
        parser.add_argument('--profile', choices=('off', 'summary', 'trace'), default='off',
                            help='sample training phases and print a bounded terminal summary')
        parser.add_argument('--profile-interval', type=int, default=10, help='sample every N attempts')


def check(parser, args):
    from . import activations, float8_training, kernels
    activations.check(parser, args)
    kernels.check(parser, args)
    float8_training.check(parser, args)
    from .arguments import CONTEXT_MODES
    if getattr(args, 'parallelism', None) in CONTEXT_MODES:
        if args.parallelism == 'cp-fsdp2' and (getattr(args, 'fsdp_cpu_offload', False) or
                                               getattr(args, 'mixed_precision', None) == 'fp16'):
            parser.error('cp-fsdp2 requires FP32 or BF16 training without CPU offload')
        if not supports_context(args):
            parser.error('Context parallelism needs dense CPT, fixed batches, compile off or auto, '
                         'no PLE, MTP or LastKV, and built-in validation')
    if getattr(args, 'ddp_batched_grad_copy', None) and not (
            getattr(args, 'parallelism', None) in ('ddp', 'cp') or getattr(args, 'ddp', False)
            or (getattr(args, 'parallelism', None) is None and getattr(args, 'nproc', None)
                and not getattr(args, 'fsdp2', False))):
        parser.error('--ddp-batched-grad-copy requires --parallelism ddp or cp')
    if getattr(args, 'fsdp_prefetch_depth', None):
        if getattr(args, 'parallelism', None) != 'fsdp2' and not getattr(args, 'fsdp2', False):
            parser.error('--fsdp-prefetch-depth requires --parallelism fsdp2')
        if (getattr(args, 'architecture', None) not in (None, 'dense') or getattr(args, 'lastkv_chunk_size', None)
                or getattr(args, 'fsdp_cpu_offload', False)):
            parser.error('--fsdp-prefetch-depth requires a single decoder pass without CPU offload')
    if getattr(args, 'fsdp_policy', None):
        if getattr(args, 'parallelism', None) != 'fsdp2' and not getattr(args, 'fsdp2', False):
            parser.error('--fsdp-policy requires --parallelism fsdp2')
        if args.fsdp_policy != 'full' and getattr(args, 'fsdp_cpu_offload', False):
            parser.error('--fsdp-cpu-offload requires --fsdp-policy full')
    if getattr(args, 'compile_mode', 'off') != 'off' and getattr(args, 'device', None) == 'tpu':
        parser.error('--compile uses Inductor and requires CPU or CUDA')
    for key in ('prefetch_mib', 'profile_interval'):
        if getattr(args, key, 1) < 1:
            parser.error('--' + key.replace('_', '-') + ' must be positive')
    staging = getattr(args, 'async_checkpoint_mib', 0)
    if staging < 0 or (staging and getattr(args, 'device', None) == 'tpu'):
        parser.error('--async-checkpoint-mib requires a non-negative budget on CPU or CUDA')
    if getattr(args, 'varlen_gdn', None) == 'native' and getattr(args, 'gdn_kernels', None) == 'off':
        parser.error('--varlen-gdn native conflicts with --gdn-kernels off')


def supports_context(args):
    settings = getattr(args, 'architecture_config', None) or {}
    return (getattr(args, 'stage', None) == 'cpt'
            and (getattr(args, 'architecture', None) or 'dense') == 'dense'
            and settings.get('architecture', 'dense') == 'dense'
            and getattr(args, 'packing', None) in (None, 'off')
            and getattr(args, 'compile_mode', 'off') in ('off', 'auto')
            and getattr(args, 'float8', None) in (None, 'off')
            and not settings.get('lastkv_chunk_size')
            and not any(getattr(args, k, None) for k in (
                'mtp', 'ple', 'lastkv_chunk_size', 'token_budget', 'validation_config', 'validation_config_obj')))


def flags(args):
    from . import activations, float8_training
    yield from activations.flags(args)
    yield from float8_training.flags(args)
    if getattr(args, 'ddp_batched_grad_copy', None):
        yield '--ddp-batched-grad-copy'
    if getattr(args, 'fused_ops', None) == 'liger':
        yield from ('--fused-ops', 'liger')
    if getattr(args, 'fsdp_policy', None) not in (None, 'full'):
        yield from ('--fsdp-policy', args.fsdp_policy)
    if getattr(args, 'fsdp_prefetch_depth', None):
        yield from ('--fsdp-prefetch-depth', str(args.fsdp_prefetch_depth))
    if getattr(args, 'compile_mode', None) in ('mlp', 'block'):
        yield '--compile'
        yield args.compile_mode
    for key, default in [('varlen_attention', None), ('varlen_gdn', None), ('profile', 'off'),
                         ('profile_interval', 10), ('prefetch_depth', 0), ('prefetch_mib', 256),
                         ('async_checkpoint_mib', 0)]:
        value = getattr(args, key, default)
        if value != default:
            yield '--' + key.replace('_', '-')
            yield str(value)


def _decision(mode, reports, group, device):
    available = bool(reports) and all(ok for ok, _ in reports)
    if group:
        available = group.all_finite(available, device)
    reason = next((msg for ok, msg in reports if not ok), None)
    if not available and reason is None:
        reason = 'unavailable on another rank' if reports else 'no matching layers'
    if mode == 'native' and not available:
        raise RuntimeError(f'Native packed kernel required but unavailable: {reason}')
    return dict(backend='native' if available else 'segmented',
                reason=reason or 'native probe passed on every participating device')


def configure(model, args, dtype, device, hardware, *, group=None, saved=None, doctor=False):
    result = _packed(model, args, dtype, device, hardware, group, saved, doctor)
    if not doctor:
        from . import activations, float8_training, kernels
        kernels.configure(model, args, device, hardware)
        float8_training.configure(model, args, device, hardware, group=group)
        if getattr(args, 'context_parallel', False):
            from kai_model import context_parallel
            if not group or not supports_context(args):
                raise ValueError('Context parallelism requires distributed dense CPT with fixed batches')
            hardware['context_parallel'] = context_parallel.attach(model)
        if getattr(args, 'ddp_batched_grad_copy', False):
            if not group or getattr(args, 'fsdp2', False):
                raise ValueError('Batched gradient copies require DDP buckets')
            hardware['ddp_batched_grad_copy'] = True
        decoder = getattr(model, 'model', None)
        if hasattr(decoder, 'kai_lastkv_chunk_size'):
            # Right padding may be skipped only for causal kernels without
            # data-dependent FP8 scaling or dropout changing other rows' work.
            decoder._kai_right_padding_causal = (
                device.type in ('cpu', 'cuda')
                and getattr(args, 'float8', None) in (None, 'off')
                and model.config._attn_implementation == 'sdpa'
                and not getattr(model.config, 'attention_dropout', 0))
            # Batched equal-length rows retain a separate recurrent state per
            # document. Keep the original independently aligned chunk schedule
            # for distributed/split/compiled/FP8 or other unverified layouts.
            decoder._kai_equal_lastkv_rows = (
                getattr(args, 'packing', None) == 'bfd' and group is None
                and device.type in ('cpu', 'cuda')
                and not any(getattr(args, k, False) for k in ('fsdp2', 'split_model', 'mp_pipeline', 'context_parallel'))
                and getattr(args, 'compile_mode', 'off') in (None, 'off')
                and getattr(args, 'float8', None) in (None, 'off')
                and getattr(args, 'fused_ops', None) in (None, 'off', 'torch')
                and getattr(model.config, 'model_type', None) == 'qwen3_5_text'
                and model.config._attn_implementation == 'sdpa'
                and not getattr(model.config, 'attention_dropout', 0))
        activations.configure(model, args, hardware)
        if getattr(args, 'fsdp2', False):
            from . import fsdp2
            fsdp2.configure(model, args, hardware, saved)
    mode = getattr(args, 'compile_mode', 'off')
    if not doctor and mode != 'off':
        from . import compilation
        compilation.configure(model, mode, hardware)
        if not group or group.rank == 0:
            print(f'KAI | torch.compile {mode} | dynamic shapes | first update compiles kernels', flush=True)
    return result


def _packed(model, args, dtype, device, hardware, group, saved, doctor):
    from kai_model import varlen, varlen_attention, varlen_gdn

    validation = getattr(getattr(args, 'validation_config_obj', None), 'padding_free', False)
    packed = getattr(args, 'packing', None) == 'bfd'
    if not (packed or validation or doctor):
        if any(getattr(args, 'varlen_' + k, None) == 'native' for k in ('attention', 'gdn')):
            raise ValueError('Native varlen requires --packing bfd or padding-free validation')
        return
    prior = (saved or {}).get('packed_execution', {})
    lastkv = hasattr(getattr(model, 'model', None), 'kai_lastkv_chunk_size')
    layers = [m for m in model.modules() if getattr(m, '_kai_varlen_attached', False)]
    output = {}
    for kind, tag in [('attention', 'attention'), ('gdn', 'linear')]:
        mode = getattr(args, 'varlen_' + kind, None)
        if mode is None and prior:
            mode = ('native' if prior.get('full_attention' if kind == 'attention' else 'gated_delta_net')
                    in ('flash-attention-varlen', 'native-varlen') else 'segmented')
        if lastkv:
            if mode == 'native':
                raise ValueError('LastKV requires segmented packed samples')
            mode = 'segmented'
        if kind == 'gdn' and getattr(args, 'gdn_kernels', None) == 'off':
            if mode == 'native':
                raise ValueError('Saved or required native GDN conflicts with --gdn-kernels off')
            mode = 'segmented'
        if kind == 'attention' and mode in (None, 'auto') and getattr(args, '_explicit_attention', False):
            mode = 'segmented'
        modules = [m for m in layers if varlen._kind(m) == tag]
        reports = []
        error = None
        try:
            if mode == 'segmented':
                reports.append((False, 'independent LastKV history per sample' if lastkv
                                else 'segmented path selected by policy'))
            else:
                for module in modules:
                    param = next(module.parameters(), None)
                    local = (device if doctor or getattr(args, 'fsdp2', False) or param is None
                             or param.device.type == 'meta' else param.device)
                    # Explicit packed probe permits FlashAttention independently of the
                    # ordinary SDPA config. Freeze the outcome for the entire run.
                    if kind == 'attention':
                        module.kai_varlen_attention_backend = 'native'
                        report = varlen_attention.probe(module, local, dtype, training=packed or doctor)
                        if report.native_available:
                            module._kai_attention_probe = report
                        reports.append((report.native_available, report.reason))
                    else:
                        report = varlen_gdn._capability_for(module, local, dtype, packed or doctor)
                        reports.append((report['available'], report['reason']))
                    if not reports[-1][0]:
                        break
        except Exception as exc:
            error = exc
        if group and not group.all_finite(error is None, device) and error is None:
            raise RuntimeError(f'Packed {kind} probe failed on another rank')
        if error is not None:
            raise error
        decision = output[kind] = _decision(mode, reports, group, device)
        native = decision['backend'] == 'native'
        if doctor:
            continue
        if kind == 'attention':
            for module in modules:
                module.kai_varlen_attention_backend = 'native' if native else 'segmented-sdpa'
        elif modules and native:
            varlen_gdn.attach(model, mode='native',
                              device=device if getattr(args, 'fsdp2', False) else None,
                              dtype=dtype, training=packed)
    hardware['varlen'] = output
    model._kai_packed_backends = output
    return output


def doctor_probe(args, device, dtype):
    import torch
    from kai_model import varlen
    from . import qwen

    config = qwen.config_for_model(args.model, args.revision)
    _, cls = qwen.text_classes(config.model_type)
    # Keep only one mixer of each kind. The probes allocate their own tiny tensors.
    config.layer_types = list(dict.fromkeys(config.layer_types))
    config.num_hidden_layers = len(config.layer_types)
    with torch.device('meta'):
        model = cls(config)
    varlen.attach(model)
    return configure(model, args, dtype, device, {}, doctor=True)


def describe(report):
    return ' | '.join(f"{name}={row['backend']} ({row['reason']})" for name, row in report.items())
