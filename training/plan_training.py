"""Recommend one CUDA layout for a fresh full CPT/SFT run."""
from copy import copy
import gc
import json
import os

from kai_model import ce, loss_config, mtp_config, ple_config
from kai_model.architecture_config import public_architecture
from . import execution, float8_training, kernels, mp_layout, mp_pipeline, plan_eta, plan_search, precision, qwen
from .arguments import CONTEXT_MODES
from .plan_memory import GIB, Shape, estimate, fsdp_state, stage_estimator
from .progress_style import CommandProgress
from .planning import batch_search, choices as plan_choices
from .planning.batching import (
    batching_lengths, batching_metrics, batching_memory_shape as compute_batching_memory_shape,
    batching_policy, batching_update_budget, bucket_row_limit,
)
from .planning.candidates import layouts as enumerate_layouts, mp_groups
from .planning.commands import command, next_child, unused_output
from .planning.display import gib, print_details, print_other_options, print_report, print_training_time
from .planning.hardware import (
    GPU, detect, model_budget, model_revision, pinned_text_config, reclaim_unused_memory, selected_visibility,
)
from .planning.layouts import (
    MODES, Layout, choose, layout_options, layout_report, option_name, recommend as choose_recommendation,
)
from .planning.options import parse as parse_options
from .planning.preflight import compatible_model, eligible_optimizers, inventory
from .planning.report import default_hooks, report as build_report
from .planning.search import SearchSpace, smaller_settings as find_smaller_settings
from .planning.trials import compare_layouts


# Keep the historical facade names available for callers that patch planner primitives.
def layouts(cards, budget, *, goal, optimizer, batch_size, max_length, nccl,
            stage='cpt', mixed_precision='auto', tf32='auto', pipeline=None, parallelism=None, nproc=None,
            token_batching=False, token_memory_shape=None, mp_size=None, accumulation=None,
            activation_checkpointing='full', activation_offload_mib=0, auto_activations=False, auto_offload=None, measure=True,
            fsdp_policy=None, modes=None, context=False, flash=False, fsdp_prefetch_depth=None, flash_rescue=None):
    """Compatibility generator; resolve patchable planner primitives on iteration."""
    yield from enumerate_layouts(
        cards, budget, goal=goal, optimizer=optimizer, batch_size=batch_size, max_length=max_length, nccl=nccl,
        stage=stage, mixed_precision=mixed_precision, tf32=tf32, pipeline=pipeline, parallelism=parallelism,
        nproc=nproc, token_batching=token_batching, token_memory_shape=token_memory_shape, mp_size=mp_size,
        accumulation=accumulation, activation_checkpointing=activation_checkpointing,
        activation_offload_mib=activation_offload_mib, auto_activations=auto_activations, auto_offload=auto_offload, measure=measure,
        fsdp_policy=fsdp_policy, modes=modes, context=context, flash=flash,
        fsdp_prefetch_depth=fsdp_prefetch_depth, flash_rescue=flash_rescue,
        forecast_memory=lambda *a, **kw: estimate(*a, **kw),
        fsdp_state_fn=lambda *a, **kw: fsdp_state(*a, **kw),
        stage_estimator_fn=lambda *a, **kw: stage_estimator(*a, **kw),
        mp_groups_fn=lambda *a, **kw: mp_groups(*a, **kw))


def recommend(cards, budget, *, goal, optimizer, batch_size, max_length, nccl,
              stage='cpt', mixed_precision='auto', tf32='auto', pipeline=None, parallelism=None, nproc=None):
    return choose_recommendation(cards, budget, goal=goal, optimizer=optimizer, batch_size=batch_size,
                                 max_length=max_length, nccl=nccl, stage=stage, mixed_precision=mixed_precision,
                                 tf32=tf32, pipeline=pipeline, parallelism=parallelism, nproc=nproc,
                                 layout_factory=layouts, choose_fn=choose)


def smaller_settings(args, cards, budget, nccl, *, candidates_at=None):
    return find_smaller_settings(args, cards, budget, nccl, candidates_at=candidates_at,
                                 recommend_fn=recommend)


def batching_memory_shape(length, budget, *, packing, args=None, revision=None):
    """Compatibility wrapper for the physical-token memory envelope."""
    return compute_batching_memory_shape(length, budget, packing=packing, args=args, revision=revision,
                                         lengths_reader=batching_lengths)


def report(args, torch, *, progress=None):
    """Wire the public facade's patchable dependencies into Plan orchestration."""
    hooks = default_hooks()
    hooks.copy_fn = copy
    hooks.detect = detect
    hooks.inventory = inventory
    hooks.eligible_optimizers = eligible_optimizers
    hooks.model_budget = model_budget
    hooks.compatible_model = compatible_model
    hooks.search_space = SearchSpace
    hooks.layouts = layouts
    hooks.batching_memory_shape = batching_memory_shape
    hooks.batching_policy = batching_policy
    hooks.batching_metrics = batching_metrics
    hooks.bucket_row_limit = bucket_row_limit
    hooks.compare_layouts = compare_layouts
    hooks.smaller_settings = smaller_settings
    hooks.command = command
    hooks.unused_output = unused_output
    hooks.layout_options = layout_options
    hooks.layout_report = layout_report
    hooks.public_architecture = public_architecture
    return build_report(args, torch, progress=progress, hooks=hooks)


def main(argv=None):
    parser, args = parse_options(argv)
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
