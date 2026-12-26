"""Recommend one CUDA layout for a fresh full CPT/SFT run."""
import argparse
from copy import copy
from dataclasses import asdict, dataclass, field
import gc
from itertools import permutations
import json
import math
import os
from pathlib import Path
import shlex
from types import SimpleNamespace

from . import execution, trial_workload, mp_pipeline, plan_choices, plan_eta, plan_search, precision, qwen
from kai_model import ce, loss_config, mtp_config, ple_config
from .arguments import (LAYOUT_PARALLELISMS, PARALLEL_LAYOUTS, add_compile_workers, add_parallelism_option,
                        check_compile_workers, default_model_revision)
from kai_model.architecture_config import public_architecture
from .model_flags import add_loop_option, add_loop_layers_option, check_loop_layers, loop_flags
from .plan_memory import GIB, Shape, estimate, fsdp_state
from .progress_style import CommandProgress
MODES = {
    'single': 'Single GPU',
    'ddp': 'DDP (full replica per GPU)',
    'split': 'Two-GPU layer split',
    'fsdp2': 'FSDP2 (sharded weights, gradients and optimizer)',
}


@dataclass(frozen=True)
class GPU:
    index: int
    name: str
    free: int
    total: int
    bf16: bool
    fp16: bool = True
    tf32: bool | None = None

    def __post_init__(self):
        if self.tf32 is None:
            object.__setattr__(self, 'tf32', self.bf16)

    def capabilities(self):
        return precision.Capabilities(self.bf16, self.fp16, self.tf32)


@dataclass(frozen=True)
class Layout:
    mode: str
    cards: tuple
    peaks: tuple
    mixed_precision: str = 'bf16'
    tf32: bool = False
    mp_pipeline: bool = False
    muon_compute_dtype: str | None = None
    linear_ce: dict | None = field(default=None, hash=False)

    @property
    def replicas(self):
        return len(self.cards) if self.mode in ('ddp', 'fsdp2') else 1

    @property
    def spare(self):
        return min(g.free - m.required for g, m in zip(self.cards, self.peaks, strict=True))


def reclaim_unused_memory(torch, cuda_available):
    """Release only memory this process no longer uses, before taking the snapshot."""
    gc.collect()
    if cuda_available:
        torch.cuda.empty_cache()


def detect(torch):
    cards, errors = [], []
    cuda_available = torch.cuda.is_available()
    try:
        reclaim_unused_memory(torch, cuda_available)
    except (RuntimeError, OSError) as error:
        errors.append(f'Could not release unused memory in this process: {error}')
    count = torch.cuda.device_count() if cuda_available else 0
    for index in range(count):
        try:
            with torch.cuda.device(index):
                free, total = torch.cuda.mem_get_info()
                caps = precision.capable(torch, index)
                cards.append(GPU(index, torch.cuda.get_device_name(index), free, total,
                                 caps.bf16, caps.fp16, caps.tf32))
        except (RuntimeError, OSError) as error:
            errors.append(f'cuda:{index}: unable to measure memory: {error}')
    nccl = bool(count and torch.distributed.is_available() and torch.distributed.is_nccl_available())
    return cards, count, nccl, errors


def pinned_text_config():
    return qwen.pinned_text_config()


def model_revision(model, requested):
    """Resolve the Hub default head for an unpinned model, then keep that SHA."""
    revision = requested or default_model_revision(model)
    if revision or Path(model).is_dir():
        return qwen.training_revision(model, revision)

    from huggingface_hub import HfApi
    from huggingface_hub.errors import HTTPError

    try:
        commit = HfApi().model_info(str(model), timeout=15).sha
    except (HTTPError, OSError) as exc:
        raise ValueError(f'Cannot resolve the latest commit for {model}. Check Hub access, '
                         'pass --revision with a commit SHA, or use a local snapshot.') from exc
    if not qwen.is_revision_commit(commit):
        raise ValueError(f'Cannot pin {model}: Hub did not return a commit SHA')
    return commit.lower()


def model_budget(args, torch):
    from . import full, optimizer_mix
    from kai_model.architecture import compose_model
    from kai_model.architecture_config import architecture_settings

    revision = model_revision(args.model, args.revision)
    linear_ce = loss_config.resolve(args)
    config = qwen.config_for_model(args.model, revision)
    _, causal_lm = qwen.text_classes(config.model_type)
    if args.max_length is not None and args.max_length > config.max_position_embeddings:
        raise ValueError(f'--max-length exceeds the model context ({config.max_position_embeddings:,})')
    settings = architecture_settings(args.architecture, depth=config.num_hidden_layers,
                                     block_attnres=getattr(args, 'block_attnres', False),
                                     s0=getattr(args, 's0', False),
                                     esc=getattr(args, 'esc', False), gated_residual=getattr(args, 'gated_residual', False),
                                     loop_lora=getattr(args, 'loop_lora', False),
                                     loop_lora_rank=getattr(args, 'loop_lora_rank', None),
                                     loop_layers=getattr(args, 'loop_layers', None))
    selected_groups = None
    # Meta tensors provide shapes only. Never read safetensors or allocate model weights.
    with torch.device('meta'):
        model = causal_lm(config)
        model.tie_weights()
        if getattr(args, 'mtp', False):
            from kai_model.mtp import Predictor

            model.mtp = Predictor(model.config)
        ple_index = None
        if getattr(args, 'ple', False):
            width = len(settings['layers']) if settings['architecture'] == 'dualloop' else 8
            default = ple_config.default_for_model(
                config.num_hidden_layers, config.model_type, width,
                settings['layers'] if settings['architecture'] == 'dualloop' else None)
            selected = ple_config.groups(args.ple_groups or default)
            selected_groups = selected
            ple_index = dict(version=ple_config.VERSION, groups=list(selected), excluded=[], bigram=[], trigram=[])
        compose_model(model, settings, ple_index=ple_index)
    if not all(p.is_meta for p in model.parameters()):
        raise RuntimeError('The model did not support allocation-free shape inspection')
    if config.tie_word_embeddings and model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError('Could not verify the input/output weight tie in the memory estimate')
    params = tuple(model.parameters())
    shape = Shape.from_model(model, config)
    shapes = tuple(tuple(p.shape) for p in params)
    choices = getattr(args, 'optimizer_candidates', (args.optimizer,))
    matrices = set()
    if 'muon' in choices:
        from .optimizers import hidden_matrices

        matrices = hidden_matrices(model)
    by_optimizer = {}
    for kind in choices:
        mix_config = getattr(args, 'optimizer_mix', None)
        _, single = full.plan(model, 1, settings, kind, mix_config=mix_config)
        cut, split = (full.plan(model, 2, settings, kind, mix_config=mix_config)
                      if len(model.model.layers) > 1 else (None, ()))
        methods = optimizer_mix.methods_for(model, mix_config) if kind == 'mix' else None
        uses_muon = optimizer_mix.requires_muon(kind, mix_config)
        fp32 = None
        if uses_muon:
            _, fp32_single = full.plan(model, 1, settings, kind, mix_config=mix_config, muon_compute_dtype='fp32')
            fp32_cut, fp32_split = (
                full.plan(model, 2, settings, kind, mix_config=mix_config, muon_compute_dtype='fp32')
                if len(model.model.layers) > 1 else (None, ()))
            fp32 = dict(single=fp32_single[0], split=tuple(fp32_split), cut=fp32_cut)
        muon_masks = tuple(id(p) in matrices for p in params) if kind == 'muon' else None
        by_optimizer[kind] = dict(single=single[0], split=tuple(split), cut=cut,
                                  shapes=shapes, muon_masks=muon_masks, shape=shape,
                                  optimizer_methods=tuple(methods[id(p)] for p in params) if methods else None,
                                  requires_muon=uses_muon, fp32_muon=fp32,
                                  config=config.to_dict(), parameters=sum(p.numel() for p in params),
                                  context_limit=config.max_position_embeddings,
                                  architecture=settings, ple_groups=selected_groups,
                                  linear_ce=linear_ce,
                                  mtp_depth=args.mtp_depth if getattr(args, 'mtp', False) else 0)
    return revision, dict(by_optimizer[choices[0]], by_optimizer=by_optimizer)


def layouts(cards, budget, *, goal, optimizer, batch_size, max_length, nccl,
            stage='cpt', mixed_precision='auto', tf32='auto', pipeline=None, parallelism=None, nproc=None,
            token_batching=False, token_memory_shape=None):
    shape = budget['shape']
    requested = PARALLEL_LAYOUTS.get(parallelism)
    mtp_depth = budget.get('mtp_depth', 0)

    uses_muon = budget.get('requires_muon', optimizer == 'muon')

    def make(mode, cards):
        if (requested is not None and requested[0] != mode) or (pipeline is True and mode != 'split'):
            return
        caps = precision.merge([gpu.capabilities() for gpu in cards])
        try:
            enabled = precision.resolve_tf32(caps, tf32)
        except ValueError:
            return
        muon_compute_dtype = ('bf16' if caps.bf16 else 'fp32') if uses_muon else None
        profile = (budget.get('fp32_muon') or budget) if muon_compute_dtype == 'fp32' else budget
        layout_batch_size, layout_max_length = batch_size, max_length
        if token_memory_shape is not None:
            layout_batch_size, layout_max_length = token_memory_shape(mode, cards)
        if mode == 'fsdp2':
            state = fsdp_state(budget['shapes'], len(cards), optimizer, muon_masks=budget.get('muon_masks'),
                               optimizer_methods=budget.get('optimizer_methods'), muon_compute_dtype=muon_compute_dtype)
            states = (state,) * len(cards)
        elif mode == 'split':
            states = profile['split']
        else:
            states = (profile['single'],) * len(cards)
        for mixed in precision.plan_modes(caps, mixed_precision, stage, sharded=mode == 'fsdp2'):
            if mixed == 'fp16' and (budget.get('linear_ce') or {}).get('backend') == 'fused':
                continue
            split_variants = ((requested[1],) if requested is not None and mode == 'split' else
                              (False, True) if pipeline is None else (pipeline,))
            for pipelined in (split_variants if mode == 'split' else (False,)):
                if pipelined and (token_batching or mtp_depth or shape.ple_layers or shape.esc or shape.block_attnres):
                    continue
                yield Layout(mode, cards, estimate(shape, states, mode=mode, cut=profile['cut'],
                                                   batch_size=layout_batch_size, max_length=layout_max_length,
                                                   mixed_precision=mixed, mp_pipeline=pipelined, mtp_depth=mtp_depth,
                                                   linear_ce=budget.get('linear_ce')),
                             mixed, enabled, pipelined, muon_compute_dtype, budget.get('linear_ce'))

    def usable(card):
        return ((mixed_precision != 'bf16' or card.bf16)
                and (mixed_precision != 'fp16' or card.fp16)
                and (tf32 != 'on' or card.tf32))

    cards = tuple(sorted(filter(usable, cards), key=lambda g: (-g.free, g.index)))
    for gpu in cards:
        yield from make('single', (gpu,))
    # Avoid letting a non-BF16 card pull down a native BF16 group in auto mode.
    # Explicit precision is synchronized across all cards that support it.
    groups = ((tuple(g for g in cards if g.bf16), tuple(g for g in cards if not g.bf16))
              if mixed_precision == 'auto' else (cards,))
    for compatible in groups:
        if nccl and (goal == 'throughput' or parallelism == 'ddp') and len(compatible) >= (nproc or 2):
            replicas = compatible[:nproc] if nproc is not None else compatible
            for template in make('ddp', replicas):
                enough = tuple(g for g in replicas if g.free >= template.peaks[0].required)
                # An explicit world size is fixed even when one replica fails.
                selected = replicas if nproc is not None else (enough if len(enough) >= 2 else replicas[:2])
                units = budget.get('global_units')
                if units and nproc is None:
                    size = next((n for n in range(len(selected), 1, -1) if units % n == 0), None)
                    if size is None:
                        continue
                    selected = selected[:size]
                if selected == replicas:
                    yield template
                else:
                    yield from (layout for layout in make('ddp', selected)
                                if layout.mixed_precision == template.mixed_precision)
        if len(budget['split']) == 2 and all(budget['split']):
            for pair in permutations(compatible, 2):
                yield from make('split', pair)
        if nccl and mixed_precision != 'fp16':
            counts = (nproc,) if nproc is not None else range(2, len(compatible) + 1)
            for count in counts:
                if count > len(compatible):
                    continue
                yield from make('fsdp2', compatible[:count])


def choose(candidates, goal):
    fits = [x for x in candidates if x.spare >= 0]
    if goal == 'throughput':
        ddp = [x for x in fits if x.mode == 'ddp']
        if ddp:
            return min(ddp, key=lambda x: (x.mixed_precision == 'fp16', -len(x.cards), -x.spare))
    order = ('single', 'split', 'fsdp2')
    return min((x for x in fits if x.mode != 'ddp'),
               key=lambda x: (x.mixed_precision == 'fp16', order.index(x.mode), len(x.cards),
                              (not x.mp_pipeline) if goal == 'throughput' and x.mode == 'split' else x.mp_pipeline,
                              -x.spare),
               default=None)


def compare_layouts(args, selected, candidates, budget, count, *, progress=None):
    """Time eligible CE and layout combinations with real optimizer updates."""
    eta = plan_eta.has_training_file(args) if hasattr(args, 'data') else False
    goal = 'throughput' if getattr(args, 'parallelism', None) == 'ddp' else args.goal
    if (getattr(args, 'no_benchmark', False) or selected is None
            or (goal != 'throughput' and selected.mode == 'single' and not eta)):
        return selected, None
    profiles = [layout for layout in plan_search.representatives(candidates, selected, goal)
                if layout.spare >= 0]
    if not profiles or (len(profiles) < 2 and selected.mode != 'ddp' and not eta and
                        (args.goal != 'throughput' or not selected.linear_ce)):
        return selected, None
    order = {'ddp': 0, 'single': 1, 'split': 2, 'fsdp2': 3}
    profiles.sort(key=lambda x: (order[x.mode], x.mp_pipeline))
    from . import plan_benchmark

    if progress is not None:
        action = ('Comparing eligible layouts' if len(profiles) > 1
                  else f'Verifying {option_name(selected.mode, selected.mp_pipeline)}')
        progress.stage(4, 'Layout trials', f'{action} with synthetic training')
    prepared = None
    shape_error = None
    if eta:
        try:
            prepared = batching_lengths(args, getattr(args, '_trial_revision', None))
        except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            shape_error = str(error)
    workloads = {}
    reports = []
    startup_timeout = getattr(args, 'benchmark_startup_timeout', plan_benchmark.STARTUP_TIMEOUT)
    trial_units = plan_search.trial_units(args, profiles, plan_benchmark.MICROBATCHES)
    # A supported kernel is not necessarily faster. Challenge automatic
    # native choices on the same layout, with the same CE and workload.
    overrides = {}
    for position, layout in enumerate(profiles, 1):
        microbatches = (trial_units // layout.replicas if trial_units else
                        getattr(args, 'gradient_accumulation', None) or plan_benchmark.MICROBATCHES)
        default_timeout = plan_benchmark.TIMEOUT * max(1., microbatches / plan_benchmark.MICROBATCHES)
        measurement_timeout = getattr(args, 'benchmark_timeout', None) or default_timeout
        policy = layout.linear_ce or budget.get('linear_ce')
        indices = tuple(g.index for g in layout.cards)
        visible = selected_visibility(indices, count, os.environ.get('CUDA_VISIBLE_DEVICES'))
        name = option_name(layout.mode, layout.mp_pipeline)
        if policy and args.goal == 'throughput':
            name += f' {plan_search.label(policy)}'
        override = overrides.get(id(layout), {})
        if override:
            name += ' segmented ' + '+'.join(k.removeprefix('varlen_') for k in override)
        trial = f'{name} ({position}/{len(profiles)})'

        def show_trial(detail, *, count=None):
            progress.update(f'{trial}: {detail}', count=count)
        payload = dict(stage=args.stage, model=args.model, config=budget['config'], parameters=budget['parameters'],
                       architecture=args.architecture, optimizer=args.optimizer, max_length=args.max_length,
                       batch_size=args.batch_size, mode=layout.mode, mixed_precision=layout.mixed_precision,
                       tf32=layout.tf32, mp_pipeline=layout.mp_pipeline, microbatches=microbatches,
                       startup_timeout=startup_timeout,
                       measurement_timeout=measurement_timeout)
        if budget.get('architecture') is not None:
            payload['architecture_config'] = budget['architecture']
        if getattr(args, 'gdn_compile_workers', None):
            payload['gdn_compile_workers'] = args.gdn_compile_workers
        if policy:
            payload['linear_ce'] = policy
        width = getattr(args, 'loop_layers', None)
        if width is None and (budget.get('architecture') or {}).get('architecture') == 'dualloop':
            width = len(budget['architecture']['layers'])
        if width is not None:
            payload['loop_layers'] = width
        if args.optimizer == 'mix':
            payload['optimizer_mix'] = args.optimizer_mix
        if getattr(args, 'gated_residual', False):
            payload['gated_residual'] = True
        if getattr(args, 'loop_lora', False):
            payload['loop_lora'] = True
            payload['loop_lora_rank'] = getattr(args, 'loop_lora_rank', None)
        if getattr(args, 'esc', False):
            payload['esc'] = True
        if getattr(args, 's0', False):
            payload['s0'] = True
        if getattr(args, 'block_attnres', False):
            payload['block_attnres'] = True
        if getattr(args, 'mtp', False):
            payload.update(mtp_depth=args.mtp_depth, mtp_min_depth=getattr(args, 'mtp_min_depth', args.mtp_depth),
                           mtp_weight=args.mtp_weight, seed=getattr(args, 'seed', plan_eta.TRAIN_SEED))
        if getattr(args, 'ple', False):
            # Use the exact groups used for the meta-model shape estimate.
            architecture = budget.get('architecture') or {}
            config = budget['config']
            default = ple_config.default_for_model(
                config['num_hidden_layers'], config.get('model_type'), width or 8,
                architecture.get('layers') if architecture.get('architecture') == 'dualloop' else None)
            payload['ple_groups'] = budget.get('ple_groups') or ple_config.groups(args.ple_groups or default)
        train_accumulation = plan_search.accumulation(args, layout)
        key = layout.replicas, train_accumulation, microbatches
        if key not in workloads:
            workloads[key] = trial_workload.workload(
                args, world=layout.replicas, accumulation=train_accumulation,
                microbatches=microbatches, prepared=prepared)
        spec = workloads[key]
        payload.update(workload=spec, revision=getattr(args, '_trial_revision', None),
                       varlen_attention=getattr(args, 'varlen_attention', None),
                       varlen_gdn=getattr(args, 'varlen_gdn', None),
                       gdn_kernels=getattr(args, 'gdn_kernels', 'auto'),
                       require_gdn_kernels=getattr(args, 'require_gdn_kernels', False),
                       attention_backend=getattr(args, 'attention_backend', 'auto'))
        payload.update(override)
        if directory := getattr(args, 'benchmark_cache', None):
            payload.update(benchmark_cache=str(directory.expanduser().resolve()),
                           selected_gpus=list(indices), free_bytes=[gpu.free for gpu in layout.cards],
                           estimated_bytes=[p.estimated for p in layout.peaks])
        if progress is None or not progress.enabled:
            timing = plan_benchmark.worker_command(layout, visible, payload=payload)
        else:
            show_trial('Starting synthetic worker')
            timing = plan_benchmark.worker_command(layout, visible, payload=payload, show_progress=show_trial)
            status = timing['status']
            summary = (f'{timing["tokens_per_second"]:,.0f} supervised tokens/s'
                       if status == 'passed' else {
                           'oom': 'CUDA memory exhausted', 'host_oom': 'System RAM exhausted',
                           'timeout': 'Timed out', 'nonfinite': 'Non-finite values',
                           'terminated': 'Worker terminated', 'skipped': 'Worker could not start',
                       }.get(status, 'Trial failed'))
            progress.finish(f'{trial}: {summary}.', status='OK' if status == 'passed' else 'WARN',
                            count=(plan_benchmark.SAMPLES, plan_benchmark.SAMPLES, 'timed updates')
                            if progress.animated and status == 'passed' else None)
        if timing['status'] == 'passed' and timing.get('measured_peak_bytes'):
            peaks = timing['measured_peak_bytes']
            if len(peaks) != len(layout.cards) or any(
                    peak + estimate.margin > gpu.free
                    for peak, estimate, gpu in zip(peaks, layout.peaks, layout.cards)):
                timing.update(status='insufficient_vram', error='Measured peak leaves too little VRAM headroom.')
        if not override and goal == 'throughput' and spec['packing'] == 'bfd':
            native = [key for key in ('varlen_attention', 'varlen_gdn')
                      if payload[key] in (None, 'auto') and (
                          (timing.get('varlen') or {}).get(key[7:], {}).get('backend') == 'native')]
            # Only test alternatives to paths the worker actually selected.
            alternatives = [[key] for key in native]
            if len(native) > 1:
                alternatives.append(native)
            if timing['status'] in ('oom', 'failed') and not native:
                fallback = [k for k in ('varlen_attention', 'varlen_gdn') if payload[k] in (None, 'auto')]
                if fallback:
                    alternatives.append(fallback)
            for keys in alternatives:
                challenger = copy(layout)
                overrides[id(challenger)] = dict.fromkeys(keys, 'segmented')
                profiles.append(challenger)
        reports.append(dict(mode=layout.mode, mixed_precision=layout.mixed_precision, tf32=layout.tf32,
                            gpus=list(indices), mp_pipeline=layout.mp_pipeline, linear_ce=policy,
                            microbatches_per_step=microbatches, measurement_timeout=measurement_timeout,
                            trial_global_batch_size=spec['examples'], workload=spec['kind'],
                            trial_effective_tokens=spec['effective_tokens'],
                            trial_supervised_tokens=spec['supervised_tokens'],
                            gradient_accumulation=train_accumulation,
                            global_batch_size=args.batch_size * train_accumulation * layout.replicas,
                            required_bytes=[p.required for p in layout.peaks], **timing))
    winner, decision = plan_search.select_trial(profiles, reports, choose)
    selected_run = next((r for r in reports if r.get('selected')), None)
    measurement_timeout = max(r['measurement_timeout'] for r in reports)
    comparison = dict(runs=reports, warmup_steps=plan_benchmark.WARMUP, timed_steps=plan_benchmark.SAMPLES,
                      microbatches_per_step=max(r['microbatches_per_step'] for r in reports), startup_timeout=startup_timeout,
                      measurement_timeout=measurement_timeout, per_layout_timeout=startup_timeout + measurement_timeout)
    if selected_run:
        comparison['microbatches_per_step'] = selected_run['microbatches_per_step']
    if shape_error:
        comparison['workload_warning'] = 'Could not read prepared lengths, using fixed synthetic rows: ' + shape_error
    return winner, dict(comparison, decision=decision)


def recommend(cards, budget, *, goal, optimizer, batch_size, max_length, nccl,
              stage='cpt', mixed_precision='auto', tf32='auto', pipeline=None, parallelism=None, nproc=None):
    goal = 'throughput' if parallelism == 'ddp' else goal
    return choose(layouts(cards, budget, goal=goal, optimizer=optimizer, batch_size=batch_size,
                          max_length=max_length, nccl=nccl, stage=stage, mixed_precision=mixed_precision,
                          tf32=tf32, pipeline=pipeline, parallelism=parallelism, nproc=nproc), goal)


def smaller_settings(args, cards, budget, nccl, *, candidates_at=None):
    def fits(length, batch):
        if candidates_at is not None:
            return any(x.layout.spare >= 0 for x in candidates_at(length, batch))
        return recommend(cards, budget, goal=args.goal, optimizer=args.optimizer,
                         max_length=length, batch_size=batch, nccl=nccl,
                         stage=getattr(args, 'stage', 'cpt'), mixed_precision=getattr(args, 'mixed_precision', 'auto'),
                         tf32=getattr(args, 'tf32', 'auto'), pipeline=getattr(args, 'mp_pipeline', None),
                         parallelism=getattr(args, 'parallelism', None), nproc=getattr(args, 'nproc', None)) is not None

    # Preserve sequence length first; a smaller microbatch often needs only
    # one flag change. Try a single-parameter length change before changing both.
    batch = args.batch_size
    while batch > 1:
        batch //= 2
        if fits(args.max_length, batch):
            return dict(max_length=args.max_length, batch_size=batch)

    # Prefer a conventional smaller window rather than the highest number this
    # heuristic barely clears. Never emit training commands for altered settings.
    first = 1 << max(0, (args.max_length - 1).bit_length() - 1)
    for batch in dict.fromkeys((args.batch_size, 1)):
        length = first
        while length >= 64:
            if fits(length, batch):
                return dict(max_length=length, batch_size=batch)
            length //= 2
    return None


def selected_visibility(indices, count, original):
    if original is None and tuple(indices) == tuple(range(count)):
        return None
    mapping = original.split(',') if original is not None else list(map(str, range(count)))
    if len(mapping) < count:
        raise ValueError('Cannot preserve the original CUDA_VISIBLE_DEVICES mapping safely')
    return ','.join(mapping[i].strip() for i in indices)


def next_child(root, prefix='run'):
    """Mirror `kai train`: an existing output directory receives a numbered child."""
    for number in range(1, 1_000_000):
        path = root / f'{prefix}-{number:04d}'
        if path.exists() or path.is_symlink() or (root / f'.{path.name}.pending').exists():
            continue
        return path
    raise ValueError(f'No available {prefix} directory under {root}')


def unused_output(requested, stage):
    if requested is not None:
        path = Path(requested)
        if path.exists() or path.is_symlink():
            # `kai train` never overwrites: it claims a numbered child under this path, so plan
            # the same child instead of refusing to plan the run the user is about to continue.
            if not path.is_dir():
                raise ValueError(f'Output exists but is not a directory: {requested}')
            return str(next_child(path))
        return requested
    base = Path(f'runs/{stage}-01')
    prefix, _, suffix = base.name.rpartition('-')
    numbered = bool(prefix and suffix.isascii() and suffix.isdecimal())
    if numbered:
        start, width = int(suffix), len(suffix)
    for i in range(10000):
        if i == 0:
            path = base
        elif numbered:
            path = base.with_name(f'{prefix}-{start + i:0{width}d}')
        else:
            path = Path(f'{base}-{i}')
        if not path.exists() and not path.is_symlink():
            return str(path)
    raise ValueError(f'No unused training output name near {base}')


def batching_memory_shape(length, budget, *, packing, args=None, revision=None):
    """Return a physical-token envelope for a planned microbatch.

    Packed rows contain at most ``budget`` decoder tokens (or one complete
    over-budget sample). Padded rows can be much wider than their token sum:
    ``[2048, 1]`` under a 2049-token budget occupies 4096 physical tokens.
    Use the prepared lengths when available; otherwise bound every possible
    positive-length bin rather than assuming a fixed padding multiplier.
    """
    if packing:
        return 1, max(length, budget)
    physical = None
    if args is not None and plan_eta.has_training_file(args):
        try:
            lengths, _ = batching_lengths(args, revision, max_length=length)
            decoder = tuple(value - 1 for value in lengths)
            from .variable import pack_indices

            bins = pack_indices(decoder, budget, seed=getattr(args, 'seed', 42), shuffle=False)
            physical = max((len(bin_) * max(decoder[index] for index in bin_) for bin_ in bins),
                           default=0)
        except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            physical = None
    if physical is None:
        # For n rows with maximum decoder length M, the smallest feasible token
        # sum is M + n - 1. Maximizing n * min(length, budget - n + 1) over
        # integer n gives an exact worst-case bound without iterating a huge budget.
        candidates = {1, budget, (budget + 1) // 2, (budget + 2) // 2, budget - length + 1}
        physical = max(n * min(length, budget - n + 1)
                       for n in candidates if 1 <= n <= budget)
    return 1, max(length, physical)


def batching_policy(args, *, world, accumulation):
    """Resolve the effective per-microbatch budget for one planned layout."""
    from .token_batching import policy_from_args

    options = copy(args)
    options.gradient_accumulation = accumulation
    return policy_from_args(options, world)


def batching_lengths(args, revision, *, max_length=None):
    """Return complete example and supervised lengths for the prepared split."""
    length = args.max_length if max_length is None else max_length
    cache = getattr(args, '_kai_batching_lengths_cache', None)
    if cache is None:
        cache = {}
        setattr(args, '_kai_batching_lengths_cache', cache)
    key = (revision, length)
    if key in cache:
        return cache[key]
    if args.stage == 'sft':
        from . import qwen, train

        folder = plan_eta.folder_for(args)
        tokenizer = qwen.load_tokenizer(args.model, revision)
        train.verify_inputs(folder / 'train.jsonl', folder / 'validation.jsonl')
        examples = train.read_split(folder / 'train.jsonl', tokenizer, length)
        if not examples:
            raise ValueError('The training split has no supervised tokens')
        result = tuple(example.length for example in examples), tuple(len(example.target) for example in examples)
    else:
        options = copy(args)
        options.max_length = length
        with plan_eta.prepared_targets(options, revision) as targets:
            supervised = tuple(targets.count_at(index) for index in range(targets.examples))
            result = tuple(value + 1 for value in supervised), supervised
    cache[key] = result
    return result


def batching_update_budget(args, revision, policy, *, world):
    """Count optimizer updates and supervised tokens under the token plan."""
    from .token_batching import build_epoch_plan

    lengths, supervised = batching_lengths(args, revision)
    dataset = SimpleNamespace(example_lengths=lambda: lengths, supervised_lengths=lambda: supervised)
    first = build_epoch_plan(dataset, policy, world=world, epoch=0)
    steps_per_epoch = len(first)
    epochs = getattr(args, 'epochs', 1)
    cap = getattr(args, 'max_steps', None)
    updates = min(epochs * steps_per_epoch, cap) if cap is not None else epochs * steps_per_epoch
    full, partial = divmod(updates, steps_per_epoch)
    tokens = full * sum(supervised)
    if partial:
        plan = build_epoch_plan(dataset, policy, world=world, epoch=full)
        tokens += sum(sum(plan.supervised[index] for index in plan.group_indices(group))
                      for group in range(partial))
    return updates, tokens


def batching_metrics(args, revision, policy, *, world, accumulation):
    """Plan epoch 0 from prepared lengths, without materializing training batches."""
    if policy is None or not plan_eta.has_training_file(args):
        return None
    from .token_batching import build_epoch_plan, epoch_metrics

    try:
        lengths, supervised = batching_lengths(args, revision)
        dataset = SimpleNamespace(example_lengths=lambda: lengths, supervised_lengths=lambda: supervised)
        epoch = build_epoch_plan(dataset, policy, world=world, epoch=0)
        return dict(epoch_metrics(epoch), epoch=0, examples=len(lengths),
                    optimizer_steps=len(epoch), world=world,
                    gradient_accumulation=accumulation)
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        return dict(status='unavailable', reason=str(error))


def command(args, revision, layout, count, original_visibility):
    indices = tuple(g.index for g in layout.cards)
    visible = selected_visibility(indices, count, original_visibility)
    flags = ['./kai', 'train', args.stage, '--device', 'cuda',
             *loop_flags(args.architecture, getattr(args, 'loop_layers', None),
                         loop_lora=getattr(args, 'loop_lora', False),
                         loop_lora_rank=getattr(args, 'loop_lora_rank', None)),
             '--model', args.model, '--optimizer', args.optimizer,
             '--mixed-precision', layout.mixed_precision, '--tf32', 'on' if layout.tf32 else 'off',
             '--max-length', str(args.max_length),
             '--batch-size', str(args.batch_size), '--data', args.data if args.data is not None else f'data/{args.stage}',
             '--output', unused_output(args.output, args.stage)]
    if args.optimizer == 'mix' and getattr(args, 'optimizer_config', None) is not None:
        flags.extend(('--optimizer-config', str(args.optimizer_config)))
    for name, default in (('gdn_compile_workers', None), ('epochs', 1), ('max_steps', None), ('gradient_accumulation', None),
                          ('seed', plan_eta.TRAIN_SEED)):
        value = getattr(args, name, default)
        if value != default:
            flags.extend(('--' + name.replace('_', '-'), str(value)))
    if getattr(args, 'validation_config', None) is not None:
        flags.extend(('--validation-config', str(args.validation_config)))
    if getattr(args, 'validation_tokens', None) is not None:
        flags.extend(('--validation-tokens', str(args.validation_tokens)))
    if getattr(args, 'eval_batch_size', None) is not None:
        flags.extend(('--eval-batch-size', str(args.eval_batch_size)))
    flags.extend(execution.flags(args))
    if getattr(args, 'gdn_kernels', 'auto') == 'off':
        flags.extend(('--gdn-kernels', 'off'))
    if getattr(args, 'require_gdn_kernels', False):
        flags.append('--require-gdn-kernels')
    if getattr(args, 'attention_backend', 'auto') != 'auto':
        flags.extend(('--attention-backend', args.attention_backend))
    if getattr(args, 'packing', None) is not None:
        flags.extend(('--packing', args.packing))
    if getattr(args, 'token_budget', None) is not None:
        flags.extend(('--token-budget', str(args.token_budget)))
    if getattr(args, 'token_budget_scope', None) is not None:
        flags.extend(('--token-budget-scope', args.token_budget_scope))
    if getattr(args, 'packing_shuffle', None) is not None:
        flags.append('--packing-shuffle' if args.packing_shuffle else '--no-packing-shuffle')
    if getattr(args, 'wsd', False):
        flags.append('--wsd')
    elif getattr(args, 'warmup', False):
        flags.append('--warmup')
    elif warmup := getattr(args, 'warmup_steps', None):
        flags.extend(('--warmup-steps', str(warmup)))
    if getattr(args, 'gated_residual', False):
        flags.append('--gated-residual')
    if getattr(args, 'esc', False):
        flags.append('--esc')
    if getattr(args, 's0', False):
        flags.append('--s0')
    if getattr(args, 'block_attnres', False):
        flags.append('--block-attnres')
    if getattr(args, 'mtp', False):
        flags.extend(mtp_config.flags(args))
    if layout.linear_ce and getattr(args, 'goal', None) == 'throughput':
        flags.extend(('--loss-backend', layout.linear_ce['backend']))
        if 'chunk_size' in layout.linear_ce:
            flags.extend(('--logit-chunk-size', str(layout.linear_ce['chunk_size'])))
    else:
        flags.extend(loss_config.flags(args))
    if getattr(args, 'ple', False):
        flags.append('--ple')
        if args.ple_groups is not None:
            flags.extend(('--ple-groups', args.ple_groups))
    if revision and (args.revision or revision != default_model_revision(args.model)):
        flags.extend(('--revision', revision))
    mode = LAYOUT_PARALLELISMS.get((layout.mode, layout.mp_pipeline))
    if mode:
        flags.extend(('--parallelism', mode))
    if layout.mode in ('ddp', 'fsdp2'):
        flags.extend(('--nproc', str(len(indices))))
    return ('CUDA_VISIBLE_DEVICES=' + shlex.quote(visible) + ' ' if visible is not None else '') + shlex.join(flags)


def layout_report(layout):
    muon_dtype = getattr(layout, 'muon_compute_dtype', None)
    return dict(mode=layout.mode, parallelism=LAYOUT_PARALLELISMS.get((layout.mode, layout.mp_pipeline)),
                **({'muon_compute_dtype': muon_dtype} if muon_dtype else {}),
                selected_gpus=[g.index for g in layout.cards],
                mixed_precision=layout.mixed_precision, tf32=layout.tf32, mp_pipeline=layout.mp_pipeline,
                floor_bytes=[p.floor for p in layout.peaks], backward_bytes=[p.backward for p in layout.peaks],
                estimated_peak_bytes=[p.estimated for p in layout.peaks], required_bytes=[p.required for p in layout.peaks],
                margin_bytes=[p.margin for p in layout.peaks], spare_bytes=layout.spare)


def layout_options(args, candidates, selected, comparison, *, nccl, cards):
    """Explain unselected paths independently of the display and measured scores."""
    options = []
    tested = plan_search.best_runs((comparison or {}).get('runs', []))
    modes = [('ddp', False), ('split', True), ('split', False), ('fsdp2', False)]
    if any(layout.mode == 'single' for layout in candidates) and args.goal == 'throughput':
        modes.append(('single', False))
    for mode, pipeline in modes:
        key = (mode, pipeline)
        row = dict(mode=mode, mp_pipeline=pipeline)
        if selected is not None and key == (selected.mode, selected.mp_pipeline):
            row.update(status='selected')
        elif key in tested:
            trial = tested[key]
            if trial['status'] != 'passed':
                row.update(status='trial_failed', trial_status=trial['status'], timeout_phase=trial.get('timeout_phase'),
                           reason=trial.get('error', trial['status']))
            else:
                winner = tested.get((selected.mode, selected.mp_pipeline)) if selected else None
                if winner and trial['tokens_per_second'] >= .95 * winner['tokens_per_second']:
                    reason = ('within 5%; preferred DDP' if selected.mode == 'ddp' else
                              'within 5%; preferred the simpler layout')
                    row.update(status='near_tie', reason=reason)
                else:
                    row.update(status='slower', reason='lower measured throughput')
        elif getattr(args, 'parallelism', None) and key != PARALLEL_LAYOUTS[args.parallelism]:
            row.update(status='not_requested', reason='a different --parallelism mode was requested')
        elif args.mp_pipeline is True and mode != 'split':
            row.update(status='not_requested', reason='--mp-pipeline requires layer splitting')
        elif mode == 'ddp' and args.goal != 'throughput' and getattr(args, 'parallelism', None) != 'ddp':
            row.update(status='not_requested', reason='only considered for throughput')
        elif mode in ('ddp', 'fsdp2') and not nccl:
            row.update(status='unavailable', reason='NCCL unavailable')
        elif mode == 'fsdp2' and args.mixed_precision == 'fp16':
            row.update(status='unavailable', reason='FSDP2 does not use FP16')
        elif (mode in ('ddp', 'fsdp2') and getattr(args, '_global_units', None) and len(cards) >= 2
              and not any(args._global_units % n == 0 for n in range(2, len(cards) + 1))):
            row.update(status='incompatible_batch', reason='global batch cannot be divided evenly among replicas')
        elif mode == 'split' and pipeline and (getattr(args, 'gradient_accumulation', None) == 1
                                              or getattr(args, '_global_units', None) == 1):
            row.update(status='not_requested', reason='pipeline needs at least two microbatches')
        elif mode == 'split' and pipeline and getattr(args, 'mtp', False):
            row.update(status='not_requested', reason='MTP uses serial layer splitting')
        elif mode == 'split' and (args.mp_pipeline is not None and args.mp_pipeline != pipeline):
            row.update(status='not_requested', reason='disabled by the pipeline flag')
        else:
            same = [x for x in candidates if (x.mode, x.mp_pipeline) == key]
            best = max(same, key=lambda x: x.spare, default=None)
            if best is None:
                row.update(status='unavailable', reason='needs two compatible GPUs')
            elif best.spare < 0:
                gpu, need = min(zip(best.cards, best.peaks, strict=True), key=lambda pair: pair[0].free - pair[1].required)
                row.update(status='insufficient_vram', reason='not enough VRAM', gpu=gpu.index,
                           free_bytes=gpu.free, required_bytes=need.required)
            elif selected and selected.mode == 'single':
                row.update(status='not_tested', reason='one GPU was enough')
            elif args.no_benchmark:
                row.update(status='not_tested', reason='benchmark disabled')
            elif selected and comparison and not any(
                    x.spare >= 0 and x.mixed_precision == selected.mixed_precision and x.tf32 == selected.tf32
                    for x in same):
                row.update(status='not_tested', reason='does not fit at the trial precision')
            elif selected and args.goal == 'fit' and len(best.cards) > len(selected.cards):
                row.update(status='not_tested', reason='needs more GPUs')
            else:
                row.update(status='not_tested', reason='not preferred under the selected goal')
        options.append(row)
    return options if len(cards) > 1 else []


def report(args, torch, *, progress=None):
    if progress is not None:
        progress.update('Reading available GPU memory')
    cards, count, nccl, errors = detect(torch)
    if progress is not None:
        if cards:
            progress.finish(f'{len(cards)} usable CUDA GPU{"s" if len(cards) != 1 else ""}.')
        else:
            progress.finish('Could not read any CUDA GPU.', status='WARN')
    torch_version = getattr(torch, '__version__', None)
    cuda_build = getattr(getattr(torch, 'version', None), 'cuda', None)
    result = dict(torch_version=str(torch_version) if torch_version else None, cuda_build=cuda_build,
                  stage=args.stage, model=args.model, architecture=public_architecture(args.architecture), optimizer=args.optimizer,
                  requested_optimizer=args.optimizer, requested_max_length=args.max_length,
                  requested_parallelism=args.parallelism, requested_nproc=args.nproc,
                  max_length=args.max_length, batch_size=args.batch_size, goal=args.goal, gpus=[asdict(g) for g in cards],
                  notes=list(errors), recommendation=None)
    if getattr(args, 'compare_fused', False):
        availability = ce.fused_availability()
        result['fused_ce'] = availability
        if not availability['installed']:
            action = 'is unavailable' if args.loss_backend == 'fused' else 'was not benchmarked'
            result['notes'].append(f'Liger fused CE {action}: {availability["reason"]}.')
    if args.output is not None:
        try:
            planned_output = unused_output(args.output, args.stage)
        except ValueError as error:
            result['reason'] = str(error)
            return result
        if str(planned_output) != str(args.output):
            result['notes'].append(f'{args.output} already exists; this run will train into '
                                   f'{planned_output}, the same child kai train would claim.')
    if not cards:
        result['reason'] = ('Could not read free memory on any CUDA GPU. Check that CUDA GPUs are visible, '
                            'then run ./kai doctor to diagnose the environment.')
        if torch_version and cuda_build is None:
            result['notes'].append('This PyTorch build has no CUDA support. Use the README GPU environment setup.')
        return result
    args = copy(args)
    args._global_units = plan_search.global_units(args, cards)
    if args.parallelism is not None:
        required = args.nproc or 2
        if len(cards) < required:
            result['reason'] = f'--parallelism {args.parallelism} needs {required} readable CUDA GPUs; found {len(cards)}.'
            return result
        if args.parallelism in ('ddp', 'fsdp2') and not nccl:
            result['reason'] = f'--parallelism {args.parallelism} requires NCCL for CUDA.'
            return result
        if (args.parallelism in ('ddp', 'fsdp2') and args._global_units
                and not any(args._global_units % n == 0 for n in range(2, len(cards) + 1))):
            result['reason'] = 'No available replica count divides --global-batch-size / --batch-size evenly.'
            return result
        if args.parallelism == 'fsdp2' and args.mixed_precision == 'fp16':
            result['reason'] = precision.FSDP_FP16
            return result
    from .optimizer_mix import requires_muon

    muon_available = hasattr(getattr(torch, 'optim', None), 'Muon')
    needs_muon = requires_muon(args.optimizer, getattr(args, 'optimizer_mix', None))
    if args.optimizer == 'mix':
        result['optimizer_mix'] = args.optimizer_mix
    if needs_muon and not muon_available:
        result['reason'] = 'Muon is unavailable in this PyTorch build; run the documented environment setup.'
        return result
    if args.mixed_precision == 'bf16' and not any(g.bf16 for g in cards):
        result['reason'] = (precision.BF16_WARNING +
                            ' Re-run plan with --mixed-precision auto or off; FP16 may overflow.')
        return result
    if args.mixed_precision == 'fp16' and not any(g.fp16 for g in cards):
        result['reason'] = 'No visible GPU supports FP16. Re-run plan with --mixed-precision off.'
        return result
    if args.tf32 == 'on' or (args.tf32 == 'off' and any(g.tf32 for g in cards)):
        try:
            precision.resolve_tf32(precision.Capabilities(False, False, any(g.tf32 for g in cards)), args.tf32)
        except ValueError as error:
            result['reason'] = str(error)
            return result
    allowed = plan_choices.optimizer_order(args.stage, args.optimizer, muon_available=muon_available,
                                           native_bf16=any(g.bf16 for g in cards))
    model_args = copy(args)
    model_args.optimizer, model_args.optimizer_candidates = allowed[0], allowed
    if progress is not None:
        progress.stage(2, 'Model shape', 'Reading configuration (no model weights)')
    revision, metadata = model_budget(model_args, torch)
    args._trial_revision = revision
    if progress is not None:
        progress.finish('Model dimensions ready.')
        progress.stage(3, 'Memory fit', 'Estimating VRAM for allowed layouts')
    budgets = metadata.get('by_optimizer', {allowed[0]: metadata})

    planning_goal = 'throughput' if args.parallelism == 'ddp' else args.goal
    memory_shapes = {}

    def candidates_at(length, batch=args.batch_size):
        token_batching = args.packing == 'bfd' or args.token_budget is not None

        def token_shape(mode, layout_cards):
            replicas = len(layout_cards) if mode in ('ddp', 'fsdp2') else 1
            accumulation = (max(1, args._global_units // replicas) if args._global_units else
                            args.gradient_accumulation or plan_eta.TRAIN_ACCUMULATION)
            policy = batching_policy(args, world=replicas, accumulation=accumulation)
            key = (length, policy.token_budget, policy.packing)
            if key not in memory_shapes:
                memory_shapes[key] = batching_memory_shape(
                    length, policy.token_budget, packing=policy.packing,
                    args=args, revision=revision)
            return memory_shapes[key]

        # CE policy search is layout-independent. Use the largest local-token
        # envelope (single rank) so global budgets remain conservative there,
        # while each actual layout gets its exact world-resolved shape below.
        policy_batch, policy_length = (token_shape('single', ()) if token_batching else (batch, length))
        for kind in allowed:
            if kind not in budgets:
                continue
            units = args._global_units
            if getattr(args, 'global_batch_size', None):
                if args.global_batch_size % batch:
                    continue
                units = args.global_batch_size // batch
            for policy in plan_search.policies(args, budgets[kind].get('linear_ce'), policy_length, policy_batch):
                profile = dict(budgets[kind], linear_ce=policy, global_units=units)
                for layout in layouts(cards, profile, goal=planning_goal, optimizer=kind, batch_size=batch,
                                      max_length=length, nccl=nccl, stage=args.stage,
                                      mixed_precision=args.mixed_precision, tf32=args.tf32, pipeline=args.mp_pipeline,
                                      parallelism=args.parallelism, nproc=args.nproc,
                                      token_batching=token_batching,
                                      token_memory_shape=token_shape if token_batching else None):
                    if units and units % layout.replicas:
                        continue
                    if layout.mp_pipeline and (units == 1 or getattr(args, 'gradient_accumulation', None) == 1):
                        continue
                    yield plan_choices.Candidate(kind, layout)

    lengths = plan_choices.context_lengths(args.max_length, metadata.get('context_limit', plan_choices.CONTEXT_TARGET))
    decision = plan_choices.select_windows(lengths, candidates_at, goal=planning_goal, preference=allowed,
                                           automatic_precision=args.mixed_precision == 'auto')
    best = decision.choice
    closest = max(decision.candidates, key=lambda x: x.layout.spare, default=None)
    winner_or_closest = best or closest
    requested_optimizer, requested_length = args.optimizer, args.max_length
    args.optimizer = winner_or_closest.optimizer if winner_or_closest is not None else allowed[0]
    args.max_length = decision.max_length
    budget = budgets[args.optimizer]
    if budget.get('linear_ce'):
        result['linear_ce'] = (winner_or_closest.layout.linear_ce if winner_or_closest else None) or budget['linear_ce']
        if budget['linear_ce']['backend'] == 'fused':
            result['notes'].append('Experimental Liger CE uses a conservative full projection allowance.')
    candidates = [item.layout for item in decision.candidates if item.optimizer == args.optimizer]
    layout = best.layout if best else None
    if args.goal == 'throughput' and winner_or_closest:
        result['ce_candidates'] = [
            dict(mode=x.mode, mp_pipeline=x.mp_pipeline, linear_ce=x.linear_ce, gpus=[g.index for g in x.cards],
                 mixed_precision=x.mixed_precision, tf32=x.tf32, required_bytes=[p.required for p in x.peaks],
                 spare_bytes=x.spare, status='eligible' if x.spare >= 0 else 'insufficient_vram')
            for x in plan_search.representatives(candidates, winner_or_closest.layout, args.goal)]
    if getattr(args, 'mtp', False):
        result['mtp'] = mtp_config.from_args(args)
    if getattr(args, 'esc', False):
        result['esc'] = dict(parameters=len(budget['shape'].layer_types))
        result['notes'].append('ESC injects once per physical layer and uses serial MP for split models.')
    if getattr(args, 'block_attnres', False):
        shape = budget['shape']
        boundaries = len(shape.layer_types) // 4 - 1
        result['block_attnres'] = dict(boundaries=boundaries, parameters=boundaries * (shape.hidden + 1))
        result['notes'].append('Block AttnRes reads once per four-layer boundary and uses serial MP for split models.')
    if getattr(args, 's0', False):
        shape = budget['shape']
        count = len(shape.s0_layers)
        result['s0'] = dict(layers=count, parameters=count * shape.delta_heads * shape.delta_key_dim * shape.delta_value_dim)
        result['notes'].append('S0 trains one initial state per physical Gated DeltaNet layer, shared across Loop visits.')
    if getattr(args, 'gated_residual', False):
        shape = budget['shape']
        result['gated_residual'] = dict(modules=2 * len(shape.layer_types),
                                        parameters=4 * shape.hidden * len(shape.layer_types))
    if getattr(args, 'ple', False):
        shape = budget['shape']
        added = 2 * ple_config.ROWS * ple_config.WIDTH + 4 * shape.hidden * ple_config.WIDTH * len(shape.ple_layers)
        result['ple'] = dict(groups=[i // 4 + 1 for i in shape.ple_layers], layers=list(shape.ple_layers),
                             rows_per_order=ple_config.ROWS, width_per_order=ple_config.WIDTH, added_parameters=added)
        result['notes'].append(f'PLE adds {added:,} parameters and uses serial MP, not MP pipeline.')
    display_profile = (budget.get('fp32_muon') or budget) if (
        winner_or_closest and getattr(winner_or_closest.layout, 'muon_compute_dtype', None) == 'fp32') else budget
    result.update(revision=revision, parameters=budget['parameters'], single_floor_bytes=sum(display_profile['single']),
                  optimizer=args.optimizer, max_length=args.max_length)
    if public_architecture(args.architecture) == 'loop':
        counts = getattr(budget.get('shape'), 'checkpoint_groups', ())
        shape = budget['shape']
        visits = [shape.layer_types[i] for group in counts for i in group]
        result['architecture_work'] = dict(physical_layers=len(shape.layer_types), logical_layers=len(visits),
                                           loop_layers=sum(len(core) for core in shape.dual_cores),
                                           cache_slots=len(visits),
                                           delta_visits=visits.count('linear_attention'),
                                           attention_visits=visits.count('full_attention'),
                                           gate_updates=len(shape.dual_cores), cores=list(map(list, shape.dual_cores)))
        if getattr(args, 'loop_lora', False):
            result['loop_lora'] = dict(rank=shape.loop_lora_rank, layers=list(shape.loop_lora_layers),
                                       parameters=shape.loop_lora_parameters)
            result['loop_rmsnorm'] = dict(modules=shape.loop_rmsnorm_parameters // shape.hidden,
                                           parameters=shape.loop_rmsnorm_parameters)
        if display_profile.get('cut') is not None and counts:
            left = sum(g[0] < display_profile['cut'] for g in counts)
            result['architecture_work']['split_layer_visits'] = [left, len(counts) - left]
            result['architecture_work']['split_before_layer'] = display_profile['cut']
            result['notes'].append('Loop keeps each core and gate on one device. '
                                   'Use bench-train to compare serial MP vs MP pipeline with the actual accumulation.')
    if best and requested_optimizer == 'auto':
        result['optimizer_reason'] = plan_choices.OPTIMIZER_REASONS[args.optimizer]
    if best and requested_length is None and args.max_length != plan_choices.CONTEXT_TARGET:
        result['automatic_context_target'] = plan_choices.CONTEXT_TARGET
    result['notes'].append('Shape-based VRAM estimate, not a CUDA measurement. Includes full-length training '
                           'backward (including logits/loss), optimizer update and extra safety margin. '
                           'Model/data access and runtime errors unrelated to VRAM are not checked.')
    if args.packing == 'bfd' or args.token_budget is not None:
        result['notes'].append('Token-batching VRAM uses prepared BFD-bin dimensions when available and a worst-case '
                               'physical-token envelope otherwise. Timed updates use the selected token policy.')
    comparison = None
    if layout is not None:
        if progress is not None:
            progress.finish('Found a layout with enough estimated VRAM.')
        layout, comparison = compare_layouts(args, layout, candidates, budget, count, progress=progress)
        if comparison is None and progress is not None:
            why = 'Disabled by --no-benchmark.' if args.no_benchmark else 'No eligible layouts to compare.'
            progress.finish(why, status='SKIP', stage=(4, 'Layout trials'))
        if comparison is not None:
            result['benchmark'] = comparison
            chosen = next((trial for trial in comparison['runs'] if trial.get('selected')), {})
            if chosen.get('varlen'):
                result['varlen'] = chosen['varlen']
                for kind, row in chosen['varlen'].items():
                    setattr(args, 'varlen_' + kind, row['backend'])
            if len({run['trial_global_batch_size'] for run in comparison['runs']}) > 1:
                result['batch_warning'] = ('Fixed per-rank accumulation gives different global batches. '
                                           'Use --global-batch-size for equal work per update.')
            if layout is None:
                result.pop('linear_ce', None)
                result['reason'] = 'None of the tested layouts completed the synthetic training trial.'
    if layout is not None and (args.goal == 'throughput' or args._global_units):
        args.gradient_accumulation = plan_search.accumulation(args, layout)
        result.update(gradient_accumulation=args.gradient_accumulation,
                      global_batch_size=args.batch_size * layout.replicas * args.gradient_accumulation)
        if layout.linear_ce:
            result['linear_ce'] = layout.linear_ce
        if comparison:
            winner = next(r for r in comparison['runs'] if r.get('selected'))
            result['tokens_per_second'] = winner['tokens_per_second']
            result['trial_global_batch_size'] = winner['trial_global_batch_size']
    if layout is not None:
        accumulation = plan_search.accumulation(args, layout)
        policy = batching_policy(args, world=layout.replicas, accumulation=accumulation)
        if policy is not None:
            result['batching'] = policy.record()
            metrics = batching_metrics(args, revision, policy, world=layout.replicas,
                                       accumulation=accumulation)
            if metrics is not None:
                result['batching_metrics'] = metrics
    eta_stage = (5, 'Training time')
    if comparison is not None:
        if progress is not None and progress.stages >= 5:
            progress.stage(*eta_stage, 'Counting the prepared training tokens')
        result['training_time'] = plan_eta.report(args, revision, comparison)
        if (args.packing == 'bfd' or args.token_budget is not None) and result['training_time']['status'] == 'estimated':
            try:
                budgets = {}
                for item in result['training_time']['layouts']:
                    if item['trial_status'] != 'passed':
                        continue
                    workers = len(item['gpus']) if item['mode'] in ('ddp', 'fsdp2') else 1
                    local_accumulation = (args._global_units // workers if args._global_units else accumulation)
                    if workers not in budgets:
                        budgets[workers] = batching_update_budget(
                            args, revision, batching_policy(args, world=workers, accumulation=local_accumulation),
                            world=workers)
                    updates, tokens = budgets[workers]
                    seconds = tokens / item['tokens_per_second']
                    if math.isfinite(seconds) and seconds > 0:
                        item.update(updates=updates, supervised_tokens=tokens,
                                    estimated_training_seconds=seconds)
            except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                result['training_time'].update(status='unavailable', reason=str(error))
                result['training_time'].pop('layouts', None)
        if progress is not None and progress.stages >= 5:
            estimated = result['training_time']['status'] == 'estimated'
            progress.finish('Estimated time from measured throughput.' if estimated else 'No time estimate available.',
                            status='OK' if estimated else 'SKIP')
    elif plan_eta.has_training_file(args):
        result['training_time'] = dict(status='unavailable', reason='No layout was timed.',
                                       data_supplied=args.data is not None)
        if progress is not None and progress.stages >= 5:
            progress.finish('No layout was timed.', status='SKIP', stage=eta_stage)
    result['layout_options'] = layout_options(args, candidates, layout, comparison, nccl=nccl, cards=cards)
    if comparison and layout is None:
        return result
    result['precision_warnings'] = []
    if not any(g.bf16 for g in (layout.cards if layout else cards)):
        result['precision_warnings'].append(precision.BF16_WARNING)
    if layout is None:
        if args.mixed_precision == 'fp16' and nccl and len(cards) > 1:
            result['precision_warnings'].append(precision.FSDP_FP16)
        result['reason'] = (f'No compatible GPU set can run the requested --parallelism {args.parallelism}.'
                            if args.parallelism and not candidates else
                            'No supported CUDA layout has enough free memory for the estimated peak plus safety margin.')
        if candidates:
            result['closest_layout'] = layout_report(max(candidates, key=lambda x: x.spare))
            if progress is not None:
                progress.update('Checking whether a smaller context or batch fits')
            if alternative := smaller_settings(args, cards, budget, nccl, candidates_at=candidates_at):
                result['alternative_settings'] = alternative
                result['notes'].append('A smaller setting cleared the estimate. The requested settings were not changed.')
            else:
                result['notes'].append('Free GPU memory, use a GPU with more VRAM, or choose a smaller model, '
                                       'then rerun ./kai plan.')
        if len({gpu.bf16 for gpu in cards}) > 1:
            result['notes'].append('A multi-GPU layout uses devices with matching native BF16 support.')
        if progress is not None:
            progress.finish('No layout fits the requested settings.', status='WARN')
            progress.finish('No layout cleared the VRAM estimate.', status='SKIP', stage=(4, 'Layout trials'))
        return result

    reasons = {
        'single': 'One GPU clears the estimated peak with safety margin; no multi-GPU communication is needed.',
        'ddp': 'Throughput requested, and every selected GPU clears the estimated peak with safety margin.',
        'split': 'Split one full model across two GPUs; both clear the estimated peak with safety margin.',
        'fsdp2': 'Shard optimizer state, weights and gradients; every rank clears the estimated peak with safety margin.',
    }
    result.update(layout_report(layout), recommendation=layout.mode, reason=reasons[layout.mode],
                  reserve_bytes=max(p.margin for p in layout.peaks), roomy=True,
                  recommended_usage=command(args, revision, layout, count, os.environ.get('CUDA_VISIBLE_DEVICES')))
    if layout.mixed_precision == 'fp16':
        result['precision_warnings'].append(precision.FP16_WARNING)
    elif not all(g.bf16 for g in layout.cards) and all(g.fp16 for g in layout.cards):
        if layout.mode == 'fsdp2':
            result['precision_warnings'].append(precision.FSDP_FP16)
        else:
            result['precision_warnings'].append('FP16 is available as an opt-in. ' + precision.FP16_WARNING)
    if not layout.tf32 and args.tf32 == 'auto':
        reason = ('NVIDIA_TF32_OVERRIDE=0 disables TF32.' if os.environ.get('NVIDIA_TF32_OVERRIDE') == '0'
                  else 'TF32 is not supported by every selected GPU.')
        result['notes'].append(reason)
    if args.data is None:
        result['notes'].append(f'Replace data/{args.stage} with your prepared data directory if it differs.')
    return result


def gib(value):
    return f'{value / GIB:.2f} GiB'


def option_name(mode, pipeline=False):
    return ('MP pipeline' if pipeline else 'MP serial') if mode == 'split' else {
        'ddp': 'DDP', 'fsdp2': 'FSDP2', 'single': 'Single GPU'}[mode]


def print_other_options(result):
    groups = {}
    statuses = {'insufficient_vram': 'VRAM', 'slower': 'slower', 'near_tie': 'within 5%'}
    for option in result.get('layout_options', ()):
        status = option['status']
        if status in ('selected', 'not_requested'):
            continue
        if status == 'trial_failed':
            why = {'oom': 'trial VRAM OOM', 'host_oom': 'trial RAM OOM', 'timeout': 'trial timed out',
                   'nonfinite': 'non-finite trial', 'terminated': 'worker killed',
                   'skipped': 'trial skipped'}.get(option.get('trial_status'), 'trial failed')
            if option.get('trial_status') == 'timeout':
                why = {'startup': 'setup/warm-up timed out', 'measurement': 'measurement timed out'}.get(
                    option.get('timeout_phase'), why)
        else:
            why = statuses.get(status, option['reason'])
        groups.setdefault(why, []).append(option_name(option['mode'], option['mp_pipeline']))
    if groups:
        print('Not chosen: ' + '; '.join(f"{', '.join(names)} ({why})" for why, names in groups.items()) + '.')


def print_details(result, planned, gpus):
    print('\nVRAM details:')
    if 'single_floor_bytes' in result:
        print(f'  Full-replica state and optimizer floor: {gib(result["single_floor_bytes"])}')
    if planned and not result['recommendation']:
        print(f'  Closest layout: {MODES[planned["mode"]]}')
    estimates = {}
    if planned:
        for i, peak, need in zip(planned['selected_gpus'], planned['estimated_peak_bytes'],
                                 planned['required_bytes'], strict=True):
            estimates[i] = (peak, need)
    for i, g in gpus.items():
        line = f'  cuda:{i} ({g["name"]}): {gib(g["free"])} of {gib(g["total"])} free'
        if 'bf16' in g and 'tf32' in g:
            line += f'; native BF16: {"yes" if g["bf16"] else "no"}, TF32: {"yes" if g["tf32"] else "no"}'
        if i in estimates:
            peak, need = estimates[i]
            line += f'; {gib(peak)} estimated peak, {gib(need)} required with margin'
        print(line)
    for note in result['notes']:
        print(f'  - {note}')
    for option in result.get('layout_options', ()):
        if option['status'] == 'insufficient_vram':
            print(f"  {option_name(option['mode'], option['mp_pipeline'])}: cuda:{option['gpu']} "
                  f"has {gib(option['free_bytes'])} free, needs {gib(option['required_bytes'])} with margin.")
    if candidates := result.get('ce_candidates'):
        print('  CE memory estimates with safety margin:')
        for item in candidates:
            name = option_name(item['mode'], item['mp_pipeline'])
            ce = plan_search.label(item['linear_ce'])
            needs = ', '.join(f'cuda:{i} {gib(need)}' for i, need in zip(item['gpus'], item['required_bytes']))
            status = 'fits' if item['status'] == 'eligible' else 'skipped, insufficient VRAM'
            print(f'    {name} {ce} ({precision.LABELS[item["mixed_precision"]]}): {needs} ({status})')
    for trial in result.get('benchmark', {}).get('runs', []):
        policy = plan_search.label(trial.get('linear_ce'))
        label = option_name(trial['mode'], trial.get('mp_pipeline', False))
        if policy:
            label += f' {policy}'
        print(f"  {label}: CUDA devices {trial['gpus']}; "
              f"{precision.LABELS[trial['mixed_precision']]}; TF32 {'on' if trial['tf32'] else 'off'}.")
        if trial['status'] == 'passed':
            print(f"    Synthetic trial: {trial['tokens_per_second']:,.0f} supervised tokens/s.")
        else:
            if error := trial.get('error'):
                print(f'    {error}')
            if detail := trial.get('detail'):
                for line in detail.splitlines():
                    print(f'    {line}')


def print_training_time(report, *, details=False):
    if report['status'] != 'estimated':
        if details or report.get('data_supplied'):
            print(f"Estimated training time: unavailable. {report['reason']}")
        return
    from .progress import duration

    cap = f", cap {report['max_steps']:,} updates" if report['max_steps'] is not None else ''
    print(f"Estimated training time ({report['epochs']} epochs{cap}, training updates only):")
    rows = report['layouts'] if details else plan_search.best_runs(report['layouts']).values()
    for row in rows:
        name = option_name(row['mode'], row['mp_pipeline'])
        if row.get('linear_ce') and details:
            name += ' ' + plan_search.label(row['linear_ce'])
        if 'estimated_training_seconds' not in row:
            print(f"  {name}: unavailable ({row['trial_status']})")
            continue
        seconds = row['estimated_training_seconds']
        time = '<1s' if seconds < 1 else duration(seconds)
        print(f"  {name}: ~{time} ({row['updates']:,} updates, {row['supervised_tokens']:,} supervised tokens "
              f"at {row['tokens_per_second']:,.0f} tok/s)")
    print('  Based on synthetic trials; excludes data preparation, validation, checkpoints and uploads.')
    if report.get('stage') == 'sft':
        print('  SFT timing can differ when real prompts are long or answers are short.')
    if report['trial_microbatches'] != report['gradient_accumulation']:
        print(f"  Trial uses {report['trial_microbatches']} microbatches/update; "
              f"training uses {report['gradient_accumulation']}. "
              'Set --global-batch-size to match trial and training batches.')


def print_report(result, *, details=False, default_data=False):
    mode = result['recommendation']
    gpus = {g['index']: g for g in result['gpus']}
    planned = result if mode else result.get('closest_layout')
    if mode:
        print(f'Recommended usage:\n{result["recommended_usage"]}')
        label = MODES[mode] + (' with pipeline' if result.get('mp_pipeline') else '')
        print(f'\n{label}: {gib(result["spare_bytes"])} spare on the tightest GPU '
              'after the estimated peak and safety margin.')
        if policy := result.get('linear_ce'):
            print(f'Linear CE: {loss_config.describe(policy)}.')
        if batching := result.get('batching'):
            unit = 'tokens/microbatch' if batching['token_budget_scope'] == 'rank' else 'tokens/update'
            print(f"Token batching: {batching['mode']}; requested budget "
                  f"{batching['requested_token_budget']:,} {unit}, "
                  f"effective {batching['token_budget']:,} tokens/microbatch; "
                  f"shuffle {'on' if batching['shuffle'] else 'off'}.")
            if 'packed_batches' in (metrics := result.get('batching_metrics', {})):
                print(f"Token plan (epoch {metrics['epoch']}): {metrics['packed_batches']:,} microbatches, "
                      f"{metrics['valid_tokens']:,} valid tokens, padding {metrics['padding_ratio']:.1%}, "
                      f"packing utilization {metrics['packing_utilization']:.1%}.")
            elif metrics.get('reason'):
                print(f"Token plan unavailable: {metrics['reason']}")
        if 'global_batch_size' in result:
            print(f"Global batch: {result['global_batch_size']} examples/update "
                  f"({result['gradient_accumulation']} microbatches per rank).")
            if 'tokens_per_second' in result:
                print(f"Measured {result['tokens_per_second']:,.0f} supervised tokens/s "
                      f"with {result['trial_global_batch_size']} examples per trial update.")
            elif result['goal'] == 'throughput':
                print('Estimate only. Throughput was not measured.')
        if reason := result.get('optimizer_reason'):
            print(f'Optimizer: {plan_choices.OPTIMIZER_LABELS[result["optimizer"]]} (auto: {reason}).')
        if target := result.get('automatic_context_target'):
            print(f'Context: {result["max_length"]:,} tokens (auto; target {target:,}).')
            if result['stage'] == 'sft' and result['max_length'] < target:
                print('Check that your prepared conversations fit this shorter context.')
        if default_data and not details:
            print(f'Replace data/{result["stage"]} if your prepared data is elsewhere.')
    else:
        print('No recommended training command.')
        if comparison := result.get('benchmark'):
            print(result['reason'])
            statuses = {r['status'] for r in comparison['runs']}
            if 'oom' in statuses:
                print('Try lowering --max-length or --batch-size, then re-run plan.')
            elif 'host_oom' in statuses:
                print('The trial could not allocate system RAM. Free RAM, then re-run plan.')
            elif 'nonfinite' in statuses:
                print('Try --mixed-precision off, then re-run plan.')
            elif not details:
                print('Use --details to see the worker errors.')
        elif planned:
            needs = dict(zip(planned['selected_gpus'], planned['required_bytes'], strict=True))
            i = min(needs, key=lambda index: gpus[index]['free'] - needs[index])
            length, batch = result['max_length'], result['batch_size']
            print(f'At {length:,} tokens and batch size {batch}, the closest layout '
                  f'({MODES[planned["mode"]]}) needs {gib(needs[i])} on cuda:{i} ({gpus[i]["name"]}) '
                  f'with safety margin; only {gib(gpus[i]["free"])} is free.')
            if alt := result.get('alternative_settings'):
                changes = []
                for flag, key in (('--max-length', 'max_length'), ('--batch-size', 'batch_size')):
                    if alt[key] != result[key]:
                        changes.append(flag)
                print(f"Try lowering {' and '.join(changes)}, then re-run plan.")
            else:
                print('No smaller window or batch checked here fits. Free VRAM or try a smaller '
                      'compatible model with --model and omit --loop, then re-run plan.')
        else:
            print(result['reason'])
    if result.get('goal') == 'throughput' and result.get('benchmark'):
        if warning := result.get('batch_warning'):
            print('Warning: ' + warning)
        if warning := result['benchmark'].get('workload_warning'):
            print('Warning: ' + warning)
        kind = result['benchmark']['runs'][0].get('workload', 'fixed-synthetic')
        print(f'Synthetic trials (* recommended) | {kind} | random weights and token IDs')
        print('  Layout         CE             GPUs  Global batch  Tokens/s')
        for trial in result['benchmark']['runs']:
            name = option_name(trial['mode'], trial['mp_pipeline'])
            ce = plan_search.label(trial.get('linear_ce'))
            rate = f"{trial['tokens_per_second']:,.1f}" if trial['status'] == 'passed' else trial['status']
            marker = '*' if trial.get('selected') else ' '
            print(f"{marker} {name:<14} {ce:<14} {len(trial['gpus']):>4}  {trial['trial_global_batch_size']:>12}  {rate:>8}")
            if trial.get('measured_peak_bytes'):
                peaks = ', '.join(gib(value) for value in trial['measured_peak_bytes'])
                print(f"  valid {trial['trial_effective_tokens']:,} | supervised "
                      f"{trial['trial_supervised_tokens']:,} | peak {peaks} | cache {trial.get('cache', 'off')}")
    if result.get('varlen'):
        print('Packed ' + execution.describe(result['varlen']))
    print_other_options(result)
    if estimate := result.get('training_time'):
        print_training_time(estimate, details=details)
    if planned and 'mixed_precision' in planned:
        print(f'{"Precision" if mode else "Closest layout precision"}: '
              f'{precision.LABELS[planned["mixed_precision"]]} | '
              f'TF32: {"on" if planned["tf32"] else "off"}')
    if planned and (muon_dtype := planned.get('muon_compute_dtype')):
        label = ' (automatic fallback)' if muon_dtype == 'fp32' else ''
        print(f'Muon orthogonalization: {muon_dtype.upper()}{label}.')
    for warning in result.get('precision_warnings', ()):
        print('Warning: ' + warning)
    if details:
        print_details(result, planned, gpus)


def main(argv=None):
    from . import wsd
    from .cli import add_token_batching_options, check_token_batching_args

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

    add_residual_options(parser)
    ple_config.add_options(parser)
    parser.add_argument('--nproc', type=int, metavar='N',
                        help='fix the number of GPUs for --parallelism ddp or fsdp2')
    parser.add_argument('--model', default=qwen.MODEL_ID, help='default: pinned Qwen3.5-2B (Instruct)')
    parser.add_argument('--revision', metavar='REF',
                        help='Hub commit, tag or branch; omitted: pinned built-ins, latest for other Hub models, '
                             'no revision for local folders')
    add_loop_option(parser)
    add_loop_layers_option(parser)
    parser.add_argument('--optimizer', choices=plan_choices.OPTIMIZERS, default='auto',
                        help='picks by stage and GPU fit (default: auto); any named optimizer is fixed')
    from . import optimizer_mix

    optimizer_mix.add_option(parser)
    parser.add_argument('--goal', choices=('fit', 'throughput'), default='fit',
                        help='fit favors fewer GPUs (default: fit). Throughput compares standard and chunked CE '
                             'across eligible GPU layouts by aggregate tokens/s')
    parser.add_argument('--compare-fused', action='store_true',
                        help='include Liger fused CE in throughput trials when Doctor-compatible dependencies are installed')
    parser.add_argument('--max-length', type=int, metavar='N',
                        help='fixed context length; omit to try 2048 and shorter windows as needed')
    parser.add_argument('--batch-size', type=int, default=1, metavar='N',
                        help='examples per batch per device (default: 1)')
    add_token_batching_options(parser)
    execution.add_options(parser, runtime=True)
    parser.add_argument('--benchmark-cache', type=Path, metavar='DIR',
                        help='reuse matching timings after a successful live warmup and VRAM check')
    parser.add_argument('--gdn-kernels', choices=('auto', 'off'), default='auto')
    parser.add_argument('--require-gdn-kernels', action='store_true')
    parser.add_argument('--attention-backend', choices=('auto', 'sdpa', 'eager'), default='auto')
    parser.add_argument('--data', metavar='DIR',
                        help='prepared directory for trainee command and time estimate (default: data/<stage>)')
    parser.add_argument('--epochs', type=int, default=1, metavar='N', help='full passes in the estimate (default: 1)')
    parser.add_argument('--max-steps', type=int, metavar='N', help='cap optimizer updates in the estimate and command')
    wsd.add_options(parser)
    batches = parser.add_mutually_exclusive_group()
    batches.add_argument('--gradient-accumulation', type=int, metavar='N',
                         help='fix microbatches per rank for trials and training (global batch can vary by layout)')
    batches.add_argument('--global-batch-size', type=int, metavar='N',
                         help='fix examples per update across layouts for trials and training')
    parser.add_argument('--seed', type=int, default=plan_eta.TRAIN_SEED, metavar='N',
                        help='training shuffle seed (default: 42)')
    from .train import parse_eval_batch_size, parse_positive_int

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
    from .plan_benchmark import STARTUP_TIMEOUT, TIMEOUT
    parser.add_argument('--benchmark-startup-timeout', type=int, default=STARTUP_TIMEOUT, metavar='SECONDS',
                        help=f'per-layout setup and warm-up limit (default: {STARTUP_TIMEOUT}s)')
    parser.add_argument('--benchmark-timeout', type=int, metavar='SECONDS',
                        help=f'per-layout timed updates limit (default: {TIMEOUT}s, scaled for accumulation)')
    display = parser.add_mutually_exclusive_group()
    display.add_argument('--details', action='store_true', help='show per-GPU estimates and notes after the summary')
    display.add_argument('--json', action='store_true', help='print a machine-readable plan')
    args = parser.parse_args(argv)
    if args.validation_tokens is not None and args.validation_config is None:
        parser.error('--validation-tokens requires --validation-config')
    check_token_batching_args(parser, args)
    execution.check(parser, args)
    if args.require_gdn_kernels and args.gdn_kernels == 'off':
        parser.error('--require-gdn-kernels conflicts with --gdn-kernels off')
    if args.packing != 'bfd' and 'native' in (args.varlen_attention, args.varlen_gdn) and not args.validation_config:
        parser.error('native varlen requires --packing bfd or padding-free validation')
    check_loop_layers(parser, args)
    check_compile_workers(parser, args)
    wsd.check_args(parser, args)
    optimizer_mix.check_args(parser, args)
    mtp_config.check_args(parser, args)
    loss_config.check_args(parser, args)
    if args.compare_fused and args.goal != 'throughput':
        parser.error('--compare-fused requires --goal throughput')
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
    if any(x is not None and x < 1 for x in (args.epochs, args.max_steps, args.gradient_accumulation)):
        parser.error('--epochs, --max-steps and --gradient-accumulation must be positive')
    if args.gradient_accumulation == 1 and (args.parallelism == 'mp-pipeline' or args.mp_pipeline is True):
        parser.error('MP pipeline requires at least two microbatches per update')
    if args.mtp and (args.parallelism == 'mp-pipeline' or args.mp_pipeline is True):
        parser.error('MTP can use serial MP, DDP or FSDP2, not --parallelism mp-pipeline')
    if args.parallelism is not None and args.mp_pipeline is not None:
        parser.error('--parallelism cannot be combined with the old --[no-]mp-pipeline flags')
    if args.nproc is not None and (args.parallelism not in ('ddp', 'fsdp2') or args.nproc < 2):
        parser.error('--nproc needs --parallelism ddp or fsdp2 and a value of at least 2')
    if (args.max_length is not None and args.max_length < 2) or args.batch_size < 1:
        parser.error('--max-length must be at least 2 and --batch-size must be positive')
    if args.global_batch_size is not None:
        if args.global_batch_size < 1 or args.global_batch_size % args.batch_size:
            parser.error('--global-batch-size must be a positive multiple of --batch-size')
        units = args.global_batch_size // args.batch_size
        if args.nproc and units % args.nproc:
            parser.error('--global-batch-size must be divisible by --batch-size times --nproc')
        if units == 1 and (args.parallelism in ('ddp', 'fsdp2', 'mp-pipeline') or args.mp_pipeline):
            parser.error('the requested parallelism needs at least two batches per global update')
    stages = 5 if not args.no_benchmark and plan_eta.has_training_file(args) else 4
    with CommandProgress('Plan', stages, enabled=not args.json, transient=True) as progress:
        progress.stage(1, 'Python & CUDA', 'Importing PyTorch')
        try:
            import torch
        except (ImportError, OSError):
            progress.finish('PyTorch import failed.', status='FAIL')
            progress.clear()
            parser.exit(1, 'PyTorch could not be imported. Activate .venv or follow the README environment setup.\n')
        try:
            result = report(args, torch, progress=progress)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            progress.finish('Could not prepare a training plan.', status='FAIL')
            progress.clear()
            parser.exit(1, f'Could not estimate training memory: {error}\n')
        if result.get('recommendation'):
            progress.dismiss()
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print_report(result, details=args.details, default_data=args.data is None)
    return result
