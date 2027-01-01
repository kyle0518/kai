"""Translate one immutable ablation setting into a benchmark worker request."""
from dataclasses import dataclass
import os
import math
from types import SimpleNamespace

from ..planning.hardware import selected_visibility
from .recipe import fixed_layout
from .workload import batch_shapes, padded_positions, spec_for


@dataclass(frozen=True, kw_only=True)
class Arm:
    """Retain the exact parameters for a cold retry or a reverse-order recheck."""
    policy: dict
    world: int = 1
    grouped: bool = False
    packed: bool = False
    bucket: bool = False
    attention: str = 'segmented'
    gdn: str = 'segmented'
    reference_gdn: bool = False
    compile_mode: str = 'off'
    pipeline: bool = False
    checkpointing: str = 'full'
    h2d: str = 'off'
    fsdp_policy: str = 'full'
    dense_attention: str = 'auto'
    fused_ops: str = 'torch'
    context: bool = False
    batched_copy: bool = False
    fsdp_depth: int = 0
    fp8: str = 'off'

    def workload(self, experiment):
        return spec_for(experiment.rows, 1 if self.context else self.world, self.packed,
                        experiment.token_budget, bool(experiment.args.data), grouped=self.grouped,
                        bucket=self.bucket, batch_size=experiment.batch_size)

    def placement(self, experiment):
        if self.context:
            mode = experiment.focus
        elif experiment.layout in ('fsdp2', 'cp-fsdp2'):
            mode = 'fsdp2'
        elif experiment.layout == 'mp':
            mode = 'split'
        else:
            mode = 'single' if self.world == 1 else 'ddp'
        devices = experiment.indices if mode == 'split' else experiment.indices[:self.world]
        return SimpleNamespace(mode=mode, cards=devices)


def payload_for(experiment, arm, name, spec, *, deadline, gdn_mode, snapshot, reuse_snapshot):
    """No probing, timing or device allocation while building a request."""
    args, focus, layout_kind = experiment.args, experiment.focus, experiment.layout
    if arm.reference_gdn:
        gdn_mode = 'off'
    mode = arm.placement(experiment).mode
    payload = dict(stage=args.stage, model=args.model, revision=experiment.revision, config=experiment.config,
                   architecture='dense', optimizer=args.optimizer, mode=mode, device=args.device,
                   mixed_precision=experiment.precision, tf32=False, batch_size=experiment.batch_size,
                   max_length=args.max_length, linear_ce=arm.policy, microbatches=max(map(len, spec['ranks'])),
                   samples=args.repeats, warmup_steps=getattr(args, 'warmup_updates', 1), varlen_attention=arm.attention, varlen_gdn=arm.gdn, workload=spec,
                   verify=True, attention_backend=arm.dense_attention, fused_ops=arm.fused_ops,
                   end_by=None if math.isinf(deadline) else deadline, progress_timeout=True,
                   gdn_kernels=gdn_mode, compile_mode=arm.compile_mode,
                   gdn_compile_workers=getattr(args, 'gdn_compile_workers', None),
                   cpu_compile_lanes=getattr(args, '_cpu_compile_lanes', 1),
                   cpu_compile_lane_index=getattr(args, '_cpu_compile_lane_index', 0),
                   probe_seconds=experiment.probe_seconds if not experiment.cpu and gdn_mode == 'auto' else None)
    payload.update(experiment.model_options)
    if getattr(args, 'quick_verify', False):
        payload['quick_verify'] = True
    if layout_kind in ('fsdp2', 'cp-fsdp2'):
        payload.update(fsdp_policy=arm.fsdp_policy, fsdp_prefetch_depth=arm.fsdp_depth)
    elif mode == 'ddp' and (layout_kind == 'ddp' or arm.batched_copy):
        payload['ddp_batched_grad_copy'] = arm.batched_copy
    elif layout_kind == 'mp':
        payload.update(mp_size=args.mp_size, mp_cuts=args.mp_cuts, mp_pipeline=arm.pipeline)
    if focus == 'float8' or arm.fp8 != 'off':
        payload['float8'] = arm.fp8
    if fixed_layout(args):
        payload['verify_combo'] = True
    if focus == 'execution' or fixed_layout(args):
        payload.update(activation_checkpointing=arm.checkpointing, h2d_prefetch=arm.h2d,
                       activation_offload_mib=args.activation_offload_mib)
    if focus == 'lastkv':
        payload['eval_cache_tokens'] = args.max_length // args.lastkv_chunk_size * args.lastkv_chunk_size
        if name != 'lastkv':
            base = dict(experiment.model_options['architecture_config'])
            base.pop('lastkv_chunk_size', None)
            payload['architecture_config'] = base
    if getattr(args, 'lastkv_chunk_size', None) and (focus != 'lastkv' or name == 'lastkv'):
        payload['lastkv_chunk_size'] = args.lastkv_chunk_size
        payload['verify_lastkv_gates'] = focus == 'lastkv'
        if experiment.fixed and mode in ('single', 'split') and args.max_length - 1 > args.lastkv_chunk_size:
            payload['verify_lastkv_blend'] = True
    if focus == 'packed-gdn':
        payload.update(require_gdn_kernels=True, trace_packed_gdn=arm.gdn == 'auto')
    if snapshot:
        payload.update(snapshot_path=snapshot, reuse_snapshot=reuse_snapshot)
    if arm.attention == 'auto' or arm.gdn == 'auto':
        payload['probe_kind'] = 'attention' if arm.attention == 'auto' else 'gdn'
    return payload


def launch(worker, clock, experiment, arm, spec, payload, *, name, control, remaining):
    """The only boundary to the external process for training comparisons."""
    args, rows, focus = experiment.args, experiment.rows, experiment.focus
    layout = arm.placement(experiment)
    visible = '' if experiment.cpu else selected_visibility(
        tuple(layout.cards), experiment.count, os.environ.get('CUDA_VISIBLE_DEVICES'))
    end_by = experiment.deadline
    deadline = math.inf if payload['end_by'] is None else payload['end_by']
    reserved = f' | {end_by-deadline:.0f}s reserved for recheck' if deadline < end_by else ''
    label = f'{name:<20}' if focus == 'combo' else f'{name:<20} vs {control or "base":<16}'
    available = 'no total time limit' if math.isinf(remaining) else f'{remaining:.0f}s available'
    lane = getattr(args, '_verify_lane', '')
    tag = f'[{lane}] ' if lane else ''
    print(f'{tag}{label} | {available}{reserved} | {args.timeout}s without progress', flush=True)
    batches = sum(map(len, spec['ranks']))
    physical = spec['effective_tokens'] if arm.packed else padded_positions(spec)
    padding = 1 - spec['effective_tokens'] / physical
    if focus in ('batching', 'packing', 'packed-gdn') or arm.grouped or arm.bucket or arm.packed:
        largest = max(b * n for rank in batch_shapes(spec) for b, n in rank)
        print(f'  {spec["grouping"]} | {batches} microbatches | {len(rows)/batches:.2f} sequences/microbatch '
              f'| {physical} positions | padding {padding:.1%} | max {largest} positions/microbatch '
              f'| budget {spec["token_budget"]}', flush=True)
    started = clock()

    events = []

    def progress(message, *, count=None):
        if payload.get('trace_packed_gdn') and message.startswith('GDN +'):
            events.append(message)
        if count:
            done, total, unit = count
            message += f' | {done}/{total} {unit}'
        left = '' if math.isinf(deadline) else f' | {max(0, deadline - clock()):.0f}s left'
        print(f'  {tag}{message}{left}', flush=True)
    row = worker(layout, visible, payload=payload, timeout=args.timeout, startup_timeout=args.timeout,
                 show_progress=progress)
    if 'warmup_limit' in payload:
        row['warmup_limit'] = payload['warmup_limit']
    if 'activation_checkpointing' in payload:
        from ..activations import split_policy
        checkpoint, enabled = split_policy(arm.checkpointing)
        row['activation_checkpointing'] = checkpoint
        row['activation_offload_enabled'] = enabled
    if experiment.layout == 'fsdp2':
        row['fsdp_policy'] = arm.fsdp_policy
    if events:
        row['packed_events'] = events
    row.update(name=name, control=control, policy=arm.policy, world=arm.world, token_budget=spec['token_budget'],
               microbatches=batches, sequences_per_batch=len(rows)/batches, padding_ratio=padding,
               physical_positions=physical, grouping=spec['grouping'], microbatch_shapes=batch_shapes(spec),
               cuda_indices=[] if experiment.cpu else layout.cards,
               elapsed_seconds=clock() - started)
    if deadline < end_by and row['status'] == 'timeout':
        row['error'] = row['error'].replace('Total time budget exhausted.',
                                            'Trial budget exhausted. Time reserved for recheck.')
    return row
