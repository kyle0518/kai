"""Expand sequence, batching, optimizer and CE candidates using per-request caches."""
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Callable

from .. import execution, kernels, plan_eta, plan_search
from ..arguments import CONTEXT_MODES
from . import batch_search, choices as plan_choices
from .batching import batching_policy, bucket_row_limit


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
    memory_shapes: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        self.budgets = self.metadata.get('by_optimizer', {self.allowed[0]: self.metadata})
        self.goal = 'throughput' if self.args.parallelism == 'ddp' else self.args.goal
        # Keep capability decisions local to this model and hardware inventory.
        self.local_flash = lru_cache(maxsize=None)(self._flash)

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
        policy = batching_policy(args, world=replicas, accumulation=accumulation)
        key = (length, policy.token_budget, policy.packing, policy.bucket)
        if policy.bucket and key not in memory_shapes:
            rows = bucket_row_limit(args, revision, length, policy.token_budget)
            memory_shapes[key] = (1, max(length, policy.token_budget), rows)
        if key not in memory_shapes:
            memory_shapes[key] = self.memory_shape(
                length, policy.token_budget, packing=policy.packing,
                args=args, revision=revision)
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
                profile = dict(budgets[kind], linear_ce=policy, global_units=units)
                return self.project(args, profile, modes, kind, batch, length, token_shape if token_batching else None)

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
                              accumulation=units or args.gradient_accumulation,
                              activation_checkpointing=args.activation_checkpointing,
                              auto_activations=args._auto_activations and not args.no_benchmark,
                              context=execution.supports_context(args),
                              flash=getattr(args, 'attention_backend', 'auto') in kernels.FLASH,
                              flash_rescue=(local_flash if getattr(args, 'attention_backend', 'auto') == 'auto'
                                            and args.packing != 'bfd' and profile.get('linear_ce') else None),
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

    def select(self):
        args, metadata = self.args, self.metadata
        lengths = plan_choices.context_lengths(args.max_length, metadata.get('context_limit', plan_choices.CONTEXT_TARGET))
        if size := getattr(args, 'lastkv_chunk_size', None):
            lengths = tuple(length for length in lengths if length > size + 1)
            if not lengths:
                raise ValueError('LastKV needs a longer context. Set --max-length above --lastkv-chunk-size + 1')
        return plan_choices.select_windows(lengths, self.candidates_at, goal=self.goal, preference=self.allowed,
                                               automatic_precision=args.mixed_precision == 'auto')
