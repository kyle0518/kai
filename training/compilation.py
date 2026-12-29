"""Training-only tensor regions. Keep module identities, hooks and cache replay outside Dynamo."""
from functools import partial
from math import ceil
import os
from statistics import median


def _training_forward(module, backend):
    # Compatibility for other architectures. Qwen3.5 dense uses the explicit
    # tensor regions below instead of tracing Python module/LastKV dispatch.
    import torch

    eager = module.forward
    compiled = torch.compile(eager, backend=backend, dynamic=True)

    def forward(*args, **kwargs):
        if module.training and torch.is_grad_enabled():
            return compiled(*args, **kwargs)
        return eager(*args, **kwargs)

    return forward


def _checkpointed_forward(checkpoint, backend):
    import torch

    compiled = {}

    def run(function, *inputs, **options):
        if not isinstance(function, partial):
            raise RuntimeError('Unsupported checkpoint wrapper for --compile block. Try --compile mlp.')
        body = function.func
        if body not in compiled:
            compiled[body] = torch.compile(body, backend=backend, dynamic=True)
        call = partial(compiled[body], *function.args, **function.keywords)
        return checkpoint(call, *inputs, **options)

    return run


def _linear(x, params):
    from torch.nn.functional import linear

    weight, bias, *adapter = params
    output = linear(x, weight, bias)
    if adapter:
        output = output + linear(linear(x, adapter[0]), adapter[1])
    return output


def _swiglu(x, gate, up, down):
    from torch.nn.functional import silu

    return _linear(silu(_linear(x, gate)) * _linear(x, up), down)


def _rms_norm(x, weight, eps):
    # Pinned Qwen3.5 zero-centred RMSNorm, including its cast order.
    import torch

    hidden = x.float()
    output = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + eps)
    return (output * (1.0 + weight.float())).type_as(x)


def _residual(residual, normalized, update, gain, bias, output_dtype):
    import torch

    score = torch.addcmul(bias.float(), normalized.float(), gain.float())
    scale = 2 * score.sigmoid()
    return torch.addcmul(residual.float(), update.float(), scale).to(output_dtype)


def _hooks(modules):
    # Functional tensor regions must not elide a child module's custom hooks.
    from torch.nn.modules import module as hooks

    names = ('_forward_hooks', '_forward_pre_hooks', '_backward_hooks', '_backward_pre_hooks')
    return (any(getattr(hooks, '_global' + name, None) for name in names)
            or any(getattr(module, name, None) for module in modules for name in names))


def _body(module):
    # Selective activation checkpointing already wraps MLP.forward. Compile
    # the original body, not the checkpoint/ContextVar replay machinery.
    attr = '_kai_plain_forward' if hasattr(module, '_kai_plain_forward') else 'forward'
    return attr, getattr(module, attr)


def _stock(method, cls):
    return getattr(method, '__func__', None) is cls.forward


class _Regions:
    def __init__(self, torch, inductor, stats):
        self.torch = torch
        self.inductor = inductor
        self.stats = stats
        self.compiled = {}
        self.next_target = 0

    def install(self, kind, function, target, attr, eager, inputs, *, children=()):
        if kind not in self.compiled:
            info = self.stats['regions'][kind] = dict(targets=0, graphs=0, calls=0, compiled_calls=0,
                                                     eager_calls=0, target_calls={}, shapes=[])

            def backend(graph, examples):
                compiled = self.inductor(graph, examples)
                info['graphs'] += 1
                self.stats['graphs'] += 1

                def run(*args, **kwargs):
                    info['compiled_calls'] += 1
                    return compiled(*args, **kwargs)

                return run

            # The same callable accepts explicit tensor parameters across all
            # physical layers, both Loop visits, chunks and devices. No Python
            # module, ContextVar, cache object or native mixer is in the graph.
            self.compiled[kind] = self.torch.compile(function, backend=backend, dynamic=True, fullgraph=True)
        info = self.stats['regions'][kind]
        compiled = self.compiled[kind]
        index = self.next_target
        self.next_target += 1
        info['targets'] += 1

        def forward(*args, **kwargs):
            if not target.training or not self.torch.is_grad_enabled():
                return eager(*args, **kwargs)
            info['calls'] += 1
            targets = info['target_calls']
            targets[index] = targets.get(index, 0) + 1
            values = inputs(*args, **kwargs)
            if _hooks(children) or values is None:
                info['eager_calls'] += 1
                return eager(*args, **kwargs)
            if self.stats.get('observe_shapes'):
                x = values[0]
                shape = f'{tuple(x.shape)} stride={tuple(x.stride())} {x.dtype} {x.device}'
                if kind == 'decoder-swiglu' and any(len(p) > 2 for p in values[1:]):
                    shape += ' Loop second'
                if shape not in info['shapes']:
                    if len(info['shapes']) < 16:
                        info['shapes'].append(shape)
                    else:
                        info['shapes_truncated'] = True
            return compiled(*values)

        setattr(target, attr, forward)


def _dense_regions(model, mode, stats, torch, inductor):
    from transformers.activations import ACT2FN
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5MLP, Qwen3_5RMSNorm
    from kai_model.gated_residual import ResidualGate
    from kai_model.loop_lora import LoopProjection, LoopRMSNorm, _active_layer

    book = _Regions(torch, inductor, stats)
    skipped = stats['excluded_targets']

    def mlp(module):
        attr, eager = _body(module)
        if (type(module) is not Qwen3_5MLP or not _stock(eager, Qwen3_5MLP)
                or module.config.hidden_act != 'silu' or not isinstance(module.act_fn, torch.nn.Module)
                or type(module.act_fn) is not type(ACT2FN['silu'])
                or 'forward' in vars(module.act_fn)):
            return False
        projections = tuple(getattr(module, name) for name in ('gate_proj', 'up_proj', 'down_proj'))
        if not all(type(p) in (torch.nn.Linear, LoopProjection) and 'forward' not in vars(p)
                   for p in projections):
            # Liger or FP8/custom projections keep their own native arithmetic.
            return False
        children = (*module.act_fn.modules(), *(m for p in projections for m in p.modules()))

        def inputs(x):
            params = []
            visit = _active_layer.get()
            for p in projections:
                values = (p.weight, p.bias)
                if type(p) is LoopProjection and visit is p.kai_layer_key:
                    a, b = p.kai_lora_a, p.kai_lora_b
                    if (type(a) is not torch.nn.Linear or type(b) is not torch.nn.Linear
                            or a.bias is not None or b.bias is not None
                            or 'forward' in vars(a) or 'forward' in vars(b)):
                        return None
                    values += (a.weight, b.weight)
                params.append(values)
            return x, *params

        book.install('decoder-swiglu', _swiglu, module, attr, eager, inputs, children=children)
        return True

    def norm(module):
        attr, eager = _body(module)
        if type(module) is Qwen3_5RMSNorm and _stock(eager, Qwen3_5RMSNorm):
            def inputs(x):
                return x, module.weight, module.eps
            children = ()
        elif type(module) is LoopRMSNorm and _stock(eager, LoopRMSNorm):
            second = module.kai_second_norm
            if type(second) is not Qwen3_5RMSNorm or not _stock(second.forward, Qwen3_5RMSNorm):
                return False

            def inputs(x):
                selected = second if _active_layer.get() is module.kai_layer_key else module
                return x, selected.weight, selected.eps

            children = (second,)
        else:
            return False
        book.install('decoder-rmsnorm', _rms_norm, module, attr, eager, inputs, children=children)
        return True

    def gate(module):
        attr, eager = _body(module)
        if type(module) is not ResidualGate or not _stock(eager, ResidualGate):
            return False

        def inputs(residual, normalized, update):
            return residual, normalized, update, module.gain, module.bias, torch.result_type(residual, update)

        book.install('gated-writeback', _residual, module, attr, eager, inputs)
        return True

    for layer in model.model.layers:
        if not mlp(layer.mlp):
            skipped['mlp'] = skipped.get('mlp', 0) + 1
        if mode == 'block':
            for name in ('input_layernorm', 'post_attention_layernorm'):
                if not norm(getattr(layer, name)):
                    skipped['norm'] = skipped.get('norm', 0) + 1
            for name in ('kai_attn_residual', 'kai_mlp_residual'):
                module = getattr(layer, name, None)
                if module is not None and not gate(module):
                    skipped['gate'] = skipped.get('gate', 0) + 1
    if not book.next_target:
        raise ValueError('No supported tensor regions for --compile ' + mode
                         + '; keep custom/Liger/FP8 kernels eager or use --compile off')
    stats['modules'] = book.next_target


def configure(model, mode, hardware):
    import torch
    from torch._dynamo.backends.registry import lookup_backend
    from torch._inductor import config
    from .triton_warmup import available_workers

    if os.environ.get('TORCH_COMPILE_DISABLE') == '1' or torch._dynamo.config.disable:
        raise RuntimeError('torch.compile is disabled by the environment')
    if 'TORCHINDUCTOR_COMPILE_THREADS' not in os.environ:
        config.compile_threads = min(config.compile_threads or 32, available_workers())

    layers = list(model.model.layers)
    if mode not in ('block', 'mlp') or not layers:
        raise ValueError('Compilation needs decoder blocks and --compile block or mlp')
    dense = getattr(getattr(model, 'config', None), 'model_type', None) == 'qwen3_5_text'
    if (dense or mode == 'mlp') and not all(hasattr(layer, 'mlp') for layer in layers):
        raise ValueError('This architecture does not expose an MLP on every decoder block')
    stats = dict(mode=mode, dynamic=True, graphs=0, backend='inductor',
                 compile_threads=config.compile_threads, regions={}, excluded_targets={})
    inductor = lookup_backend('inductor')

    if dense:
        stats.update(strategy='tensor-regions', fullgraph=True,
                     eager_boundary=['GDN/attention mixers', 'LastKV/Loop visit scheduling',
                                     'PLE/ESC/Block AttnRes', 'MTP', 'CE/optimizer'])
        _dense_regions(model, mode, stats, torch, inductor)
    else:
        # Preserve support for other decoder architectures, without claiming a
        # fragmented module trace is measured full-region coverage.
        stats.update(strategy='legacy-partial', fullgraph=False)
        targets = list(dict.fromkeys([layer.mlp for layer in layers] if mode == 'mlp' else layers))
        stats['modules'] = len(targets)

        def backend(graph, inputs):
            result = inductor(graph, inputs)
            stats['graphs'] += 1
            return result

        for target in targets:
            if mode == 'block':
                for name in ('linear_attn', 'self_attn'):
                    mixer = getattr(target, name, None)
                    if mixer is not None and getattr(mixer, '_kai_varlen_attached', False):
                        mixer.forward = torch.compiler.disable(mixer.forward)
            if getattr(target, 'gradient_checkpointing', False):
                target._gradient_checkpointing_func = _checkpointed_forward(target._gradient_checkpointing_func, backend)
            else:
                target.forward = _training_forward(target, backend)
    hardware['compile'] = stats


def snapshot(stats):
    """Only used by benchmark workers, after the synchronized update boundary."""
    from copy import deepcopy
    from torch._dynamo import utils

    result = deepcopy(stats)
    result.pop('observe_shapes', None)
    breaks = getattr(utils, 'counters', {}).get('graph_break', {})
    result['graph_breaks'] = sum(breaks.values())
    result['graph_break_reasons'] = [str(reason).splitlines()[0][:160]
                                    for reason, _ in sorted(breaks.items(), key=lambda x: -x[1])[:3]]
    # Guard failures are NOT the number of recompilations: another cached
    # graph may satisfy a different guard. Show both that and backend graphs.
    guards = getattr(utils, 'guard_failures', {})
    result['guard_failures'] = sum(len(reasons) for reasons in guards.values())
    return result


def timing_report(warm, final):
    """Report actual successful forward region invocations, not a FLOP percentage."""
    result = final.copy()
    result['warmup_graphs'] = warm['graphs']
    result['warmup_graph_breaks'] = warm['graph_breaks']
    result['warmup_guard_failures'] = warm['guard_failures']
    result['timed_new_graphs'] = final['graphs'] - warm['graphs']
    result['timed_graph_breaks'] = final['graph_breaks'] - warm['graph_breaks']
    result['timed_guard_failures'] = final['guard_failures'] - warm['guard_failures']
    regions = {}
    for name, info in final['regions'].items():
        before = warm['regions'][name]
        counts = {key: info[key] - before[key] for key in ('calls', 'compiled_calls', 'eager_calls', 'graphs')}
        active = sum(n > before['target_calls'].get(target, 0) for target, n in info['target_calls'].items())
        regions[name] = {k: v for k, v in info.items() if k != 'target_calls'}
        regions[name].update(observed_targets=active, timed=counts)
    result['regions'] = regions
    result['coverage_verified'] = bool(regions) and all(
        info['observed_targets'] == info['targets'] and info['timed']['calls'] > 0
        and info['timed']['calls'] == info['timed']['compiled_calls'] and not info['timed']['eager_calls']
        for info in regions.values())
    result['stable'] = not result['timed_new_graphs'] and not result['timed_graph_breaks']
    return result


def describe(info):
    if not info:
        return 'no compile evidence'
    regions = info.get('regions', {})
    coverage = ', '.join(f"{name}: {r.get('observed_targets', 0)}/{r['targets']} targets, "
                         f"{r.get('timed', {}).get('compiled_calls', 0)}/{r.get('timed', {}).get('calls', 0)} timed calls"
                         for name, r in regions.items()) or 'partial module trace; coverage unmeasured'
    return (f"{info.get('graphs', 0)} graphs ({info.get('warmup_graphs', 0)} warmup, +{info.get('timed_new_graphs', 0)} timed) | "
            f"{info.get('timed_graph_breaks', 0)} timed graph breaks | "
            f"{info.get('timed_guard_failures', 0)} timed guard failures | {coverage}")


def break_even(reference, candidate):
    """Estimate how many timed updates amortize extra first-update time."""
    if reference.get('quick_verify') and candidate.get('quick_verify'):
        from statistics import mean
        n = min(len(reference['step_seconds']), len(candidate['step_seconds']))
        saving = mean(reference['step_seconds'][:n]) - mean(candidate['step_seconds'][:n])
    else:
        saving = median(reference['step_seconds']) - median(candidate['step_seconds'])
    if saving <= 0:
        return None
    extra = candidate['warmup_seconds'] - reference['warmup_seconds']
    return ceil(max(0, extra) / saving)
