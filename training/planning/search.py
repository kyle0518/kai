"""Expand sequence, batching, optimizer and CE candidates using per-request caches."""
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Callable

from .. import execution, float8_training, kernels, plan_eta, plan_search, qwen
from ..arguments import CONTEXT_MODES
from . import batch_search, choices as plan_choices
from .batching import batching_policy, bucket_row_limit, packed_row_limit


def smaller_settings(args, cards, budget, nccl, *, candidates_at=None, recommend_fn=None):
    if recommend_fn is None:
        from .layouts import recommend as recommend_fn

    def fits(length, batch):
        if candidates_at is not None:
            return any(x.layout.spare >= 0 for x in candidates_at(length, batch))
        return recommend_fn(cards, budget, goal=args.goal, optimizer=args.optimizer,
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
        while length >= 64 and length > (getattr(args, 'lastkv_chunk_size', None) or 0) + 1:
            if fits(length, batch):
                return dict(max_length=length, batch_size=batch)
            length //= 2
    return None


@dataclass
class SearchSpace:
    args: object
    cards: list
    nccl: bool
    revision: str | None
    metadata: dict
    allowed: tuple
    layouts: Callable
    memory_shape: Callable
    batching_policy_fn: Callable | None = None
    bucket_row_limit_fn: Callable | None = None
    memory_shapes: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        self.budgets = self.metadata.get('by_optimizer', {self.allowed[0]: self.metadata})
        self.goal = 'throughput' if self.args.parallelism == 'ddp' else self.args.goal
        # Keep capability decisions local to this model and hardware inventory.
        self.local_flash = lru_cache(maxsize=None)(self._flash)
        self.gdn_packages = None
        self.float8_recipes = ()
        # CPU state offload is a distinct measured placement. Do not change
        # the user's optimizer just to obtain this alternative.
        from .checkpoint_trials import available_host_bytes

        self.cpu_offload = bool(
            'adamw' in self.allowed and
            (getattr(self.args, 'fsdp_cpu_offload', False) or getattr(self.args, '_auto_fsdp_cpu_offload', False))
            and self.args.parallelism in (None, 'fsdp2')
            and getattr(self.args, 'fsdp_policy', None) in (None, 'full')
            and not getattr(self.args, 'fsdp_prefetch_depth', None)
            and self.args.mixed_precision != 'fp16'
            and self.nccl and len(self.cards) > 1 and self.metadata.get('parameters', 0) > 0
            and available_host_bytes() >= self.metadata.get('parameters', 0) * (32 + 4 * (self.args.nproc or len(self.cards)))
        )
        if (getattr(self.args, '_auto_float8', False) and self.args.stage == 'cpt'
                and self.args.mixed_precision in ('auto', 'bf16')
                and any(g.float8 for g in self.cards) and kernels.installed('torchao')):
            recipes = []
            for recipe in float8_training.RECIPES:
                try:
                    float8_training.validate_config(self.metadata.get('config') or {}, recipe)
                except (ValueError, AttributeError):
                    continue
                recipes.append(recipe)
            self.float8_recipes = tuple(recipes)

    def _flash(self, mixed, indices):
        return kernels.for_model(self.metadata.get('config') or {}, mixed, indices)

    def candidates_at(self, length, batch=None):
        args, revision = self.args, self.revision
        choices = batch_search.strategies(args, length, revision) if batch is None else ()
        for batches in choices or (None,):
            options = batches.options(args) if batches else args
            for item in self.for_strategy(options, length, batch or options.batch_size):
                if batches:
                    item = replace(item, layout=replace(item.layout, batches=batches))
                yield item

    def _token_shape(self, args, length, mode, layout_cards):
        memory_shapes, revision = self.memory_shapes, self.revision
        replicas = len(layout_cards) if mode in ('ddp', 'fsdp2') else 1
        accumulation = (max(1, args._global_units // replicas) if args._global_units else
                        args.gradient_accumulation or plan_eta.TRAIN_ACCUMULATION)
        policy_fn = batching_policy if self.batching_policy_fn is None else self.batching_policy_fn
        policy = policy_fn(args, world=replicas, accumulation=accumulation)
        key = (length, policy.token_budget, policy.packing, policy.bucket, getattr(policy, 'padded_bfd', False))
        if (policy.bucket or getattr(policy, 'padded_bfd', False)) and key not in memory_shapes:
            row_limit_fn = bucket_row_limit if self.bucket_row_limit_fn is None else self.bucket_row_limit_fn
            rows = row_limit_fn(args, revision, length, policy.token_budget)
            memory_shapes[key] = (1, max(length, policy.token_budget), rows)
        if key not in memory_shapes:
            envelope = self.memory_shape(length, policy.token_budget, packing=policy.packing,
                                         args=args, revision=revision)
            if policy.packing and len(envelope) == 2:
                envelope = (*envelope, packed_row_limit(args, revision, length, policy.token_budget))
            memory_shapes[key] = envelope
        return memory_shapes[key]

    def for_strategy(self, args, length, batch):
        budgets, allowed = self.budgets, self.allowed
        if args.parallelism in CONTEXT_MODES and not execution.supports_context(args):
            return
        if getattr(args, 'attention_backend', 'auto') in kernels.FLASH and args.packing == 'bfd':
            return
        token_batching = args.packing == 'bfd' or args.token_budget is not None

        def token_shape(mode, layout_cards):
            return self._token_shape(args, length, mode, layout_cards)

        # CE policy search is layout-independent. Use the largest local-token
        # envelope (single rank) so global budgets remain conservative there,
        # while each actual layout gets its exact world-resolved shape below.
        policy_batch, policy_length = (token_shape('single', ())[:2] if token_batching else (batch, length))
        for kind in allowed:
            if kind not in budgets:
                continue
            units = args._global_units
            if getattr(args, 'global_batch_size', None):
                if args.global_batch_size % batch:
                    continue
                units = args.global_batch_size // batch
            def project(policy, *, modes=None, kind=kind, units=units):
                packed = (getattr(args, 'varlen_attention', None) or 'auto') if args.packing == 'bfd' else None
                # An explicit ordinary attention backend preserves segmented
                # auto, but a separately pinned native packed path is allowed.
                if packed == 'auto' and getattr(args, 'attention_backend', 'auto') != 'auto':
                    packed = 'segmented'
                profile = dict(budgets[kind], linear_ce=policy, global_units=units,
                               float8_recipes=self.float8_recipes, packed_attention=packed)
                shape = token_shape if token_batching else None
                if not getattr(args, 'fsdp_cpu_offload', False):
                    yield from self.project(args, profile, modes, kind, batch, length, shape)
                if self.cpu_offload and kind == 'adamw':
                    if modes is None or 'fsdp2' in modes:
                        yield from self.project(args, dict(profile, fsdp_cpu_offload=True),
                                                {'fsdp2'}, kind, batch, length, shape)

            choices = plan_search.policies(args, budgets[kind].get('linear_ce'), policy_length, policy_batch)
            for layout in plan_search.ce_layouts(args, choices, project):
                yield plan_choices.Candidate(kind, layout)

    def project(self, args, profile, modes, kind, batch, length, token_shape):
        units = profile['global_units']
        cards, nccl, planning_goal = self.cards, self.nccl, self.goal
        local_flash = self.local_flash
        for layout in self.layouts(cards, profile, goal=planning_goal, optimizer=kind, batch_size=batch, modes=modes,
                              max_length=length, nccl=nccl, stage=args.stage,
                              mixed_precision=args.mixed_precision, tf32=args.tf32, pipeline=args.mp_pipeline,
                              parallelism=args.parallelism, nproc=args.nproc,
                              token_batching=token_shape is not None, mp_size=args.mp_size,
                              accumulation=units or args.gradient_accumulation or plan_eta.TRAIN_ACCUMULATION,
                              activation_checkpointing=args.activation_checkpointing,
                              auto_activations=args._auto_activations and not args.no_benchmark,
                              auto_offload=getattr(args, '_auto_offload', True) and not args.no_benchmark
                              and getattr(args, 'compile_mode', 'off') in ('auto', 'off'),
                              context=execution.supports_context(args),
                              flash=getattr(args, 'attention_backend', 'auto') in kernels.FLASH,
                              flash_rescue=(local_flash if profile.get('packed_attention') in ('auto', 'native')
                                            or (getattr(args, 'attention_backend', 'auto') == 'auto'
                                                and args.packing != 'bfd' and profile.get('linear_ce')) else None),
                              fsdp_prefetch_depth=getattr(args, 'fsdp_prefetch_depth', None),
                              measure=not args.no_benchmark, fsdp_policy=args.fsdp_policy,
                              activation_offload_mib=args.activation_offload_mib,
                              token_memory_shape=token_shape):
            if units and units % layout.replicas:
                continue
            if getattr(args, 'attention_backend', 'auto') in kernels.FLASH:
                if args.attention_backend not in local_flash(
                        layout.mixed_precision, tuple(card.index for card in layout.cards)):
                    continue
            if layout.mp_pipeline and (units == 1 or getattr(args, 'gradient_accumulation', None) == 1):
                continue
            yield layout
            if self.goal == 'throughput' and not args.no_benchmark:
                yield from self.memory_probes(args, layout, profile)

    def memory_probes(self, args, layout, profile):
        """An empirical near-fit screen for kernels without a proven VRAM formula.

        The reference estimate is not rewritten. A real full backward/update
        with measured per-device headroom must succeed before selection.
        The persistent training state and its safety margin must fit; the
        temporary memory forecast is deliberately not a hard exclusion.
        The existing trial deadline bounds experiments that still OOM.
        """
        from .timing import probe_margin
        if layout.spare >= 0 or not all(
                p.floor + probe_margin(layout, p.floor, p.floor) <= g.free
                for p, g in zip(layout.peaks, layout.cards, strict=True)):
            return
        from ..activations import offload_enabled
        from .checkpoint_trials import available_host_bytes

        offload = offload_enabled(layout.activation_checkpointing)
        if offload and layout.mode == 'split' and not layout.mp_pipeline:
            # Serial MP has a process-wide pinned activation cap; do not
            # multiply it by devices or assign fictional per-stage savings.
            cap = getattr(args, 'activation_offload_mib', 0) << 20
            shortfall = sum(max(0, p.required - g.free) for p, g in zip(layout.peaks, layout.cards, strict=True))
            if (cap > 0 and shortfall <= cap and available_host_bytes() >= 2 * cap
                    and getattr(args, 'compile_mode', 'off') in ('off', 'auto')
                    and getattr(args, 'float8', 'off') in (None, 'off')
                    and getattr(args, 'activation_offload', None) != 'off'):
                yield replace(layout, memory_probe=(('activation_offload', 'on'),),
                              probe_only=True, activation_options=())
            # This probe must exercise the exact offload recipe; do not turn
            # it into an unbounded sweep of incompatible compile/FP8 modes.
            return
        config = profile.get('config') or {}
        if not config:
            return
        variants = []
        if (getattr(args, 'gdn_kernels', 'auto') != 'off'
                and 'linear_attention' in config.get('layer_types', ())):
            if self.gdn_packages is None:
                self.gdn_packages = set(qwen.gdn_kernel_versions())
            if ({'flash-linear-attention','fla-core'} & self.gdn_packages
                    and 'causal-conv1d' in self.gdn_packages):
                settings = dict(gdn_kernels='auto', require_gdn_kernels=True)
                if (args.packing == 'bfd' and getattr(args, 'varlen_gdn', None) != 'segmented'
                        and not getattr(args, 'lastkv_chunk_size', None)):
                    settings['varlen_gdn'] = 'native'
                variants.append(settings)
        if (getattr(args, 'fused_ops', None) in ('auto','liger')
                and config.get('model_type') == 'qwen3_5_text'
                and kernels.installed('liger-kernel') and kernels.installed('triton')):
            variants.append(dict(fused_ops='liger'))
        # Dense FP8 does not reduce FP32 masters or optimizer state. The real
        # kernel may still change transient GEMM/saved-activation memory.
        fp8 = layout.float8_recipes
        pinned = getattr(args, 'float8', 'off')
        if pinned not in (None,'off'):
            fp8 = (pinned,)
        compiled = getattr(args, 'compile_mode', 'off')
        compile_modes = (('mlp','block') if compiled == 'auto' else
                         (compiled,) if compiled in ('mlp','block') else ())
        if layout.mode in CONTEXT_MODES or not kernels.installed('triton') or offload:
            compile_modes = ()
        if offload:
            fp8 = ()
        common = {}
        for settings in variants:
            common.update(settings)
        probes = list(variants)
        if len(variants) > 1:
            probes.append(common)
        probes.extend(dict(float8=recipe) for recipe in fp8)
        if common:
            probes.extend(dict(common,float8=recipe) for recipe in fp8)
        probes.extend(dict(compile_mode=mode) for mode in compile_modes)
        if common:
            probes.extend(dict(common,compile_mode=mode) for mode in compile_modes)
        if layout.required_attention or layout.required_varlen_attention == 'native':
            # These backend estimates also remain conservative, so let a
            # near-fit explicit native candidate prove actual allocation.
            probes.append(dict(attention_backend=layout.required_attention or getattr(args, 'attention_backend', 'auto')))
        for settings in dict.fromkeys(tuple(sorted(p.items())) for p in probes if p):
            yield replace(layout, memory_probe=settings, probe_only=True, activation_options=())

    def select(self):
        args, metadata = self.args, self.metadata
        lengths = plan_choices.context_lengths(args.max_length, metadata.get('context_limit', plan_choices.CONTEXT_TARGET))
        if size := getattr(args, 'lastkv_chunk_size', None):
            lengths = tuple(length for length in lengths if length > size + 1)
            if not lengths:
                raise ValueError('LastKV needs a longer context. Set --max-length above --lastkv-chunk-size + 1')
        return plan_choices.select_windows(lengths, self.candidates_at, goal=self.goal, preference=self.allowed,
                                               automatic_precision=args.mixed_precision == 'auto')
