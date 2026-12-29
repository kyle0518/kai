"""Resolve the working set once, before an ablation launches any training workers."""
from argparse import Namespace
from copy import copy
from dataclasses import dataclass

from .. import qwen
from ..arguments import CONTEXT_MODES
from ..planning import hardware
from . import recipe
from .budget import end_time, setup_budget
from .devices import cuda_setup, default_precision
from .recipe import GROUP_FOCUS, SINGLE_SEQUENCE
from .workload import shapes


@dataclass(frozen=True)
class Experiment:
    args: Namespace
    focus: str
    layout: str
    precision: str
    revision: str | None
    config: dict
    model_options: dict
    count: int
    indices: list[int]
    rows: list
    token_budget: int
    fixed: bool
    deadline: float
    probe_seconds: float | None

    @property
    def cpu(self):
        return self.args.device == 'cpu'

    @property
    def batch_size(self):
        if recipe.fixed_layout(self.args):
            return self.args.batch_size
        return 1 if self.focus in (*SINGLE_SEQUENCE, 'cp-fsdp2') else 2

    @property
    def baseline(self):
        if self.focus in ('packing', 'batching') or getattr(self.args, 'sweep', False):
            return 'chunked'
        return {'compile': 'eager', 'kernels': 'sdpa'}.get(self.focus, 'standard')


def prepare(args, torch, *, clock):
    """Preserve the caller's requested limits while sizing a private working copy."""
    args = copy(args)
    focus = getattr(args, 'focus', 'all')
    combo = recipe.fixed_layout(args)
    layout_kind = recipe.layout(args)
    long_ce = focus in SINGLE_SEQUENCE
    cpu = args.device == 'cpu'
    count = ((args.nproc or 2) if layout_kind in GROUP_FOCUS else 1) if cpu else torch.cuda.device_count()
    if not count:
        raise ValueError('No CUDA GPUs visible. Run kai doctor on the GPU host.')
    if args.parallelism == 'ddp' and count < 2:
        raise ValueError('DDP verification needs at least two visible GPUs')
    if args.nproc is not None and (args.nproc > count or args.nproc < 2 or args.parallelism == 'single'):
        raise ValueError('--nproc must select 2 or more visible GPUs for distributed verification')
    end_by = end_time(args)
    with setup_budget(end_by, clock=clock):
        if cpu:
            revision = hardware.model_revision(args.model, args.revision)
            config = qwen.config_for_model(args.model, revision).to_dict()
            indices, inventory, minimum = list(range(count)), [], 0
        else:
            revision, config, indices, inventory, minimum = cuda_setup(args, torch, count)
            layout_kind = recipe.layout(args)
        if args.max_length > config['max_position_embeddings']:
            raise ValueError('Requested length exceeds the model context')
        if layout_kind in GROUP_FOCUS and len(indices) < 2:
            raise ValueError('Distributed verification requires at least two participating ranks')
        if focus in CONTEXT_MODES:
            from kai_model.context_parallel import validate_config
            validate_config(config, len(indices))
        sweep = getattr(args, 'sweep', False)
        selected = getattr(args, 'checks', None) or recipe.DEFAULT_CHECKS
        varied = sweep and ('packing' in selected or getattr(args, 'synthetic_shapes', None) == 'mixed')
        if combo and args.examples is None:
            ranks = len(indices) if layout_kind in ('ddp', 'fsdp2') else 1
            if sweep:
                # A second microbatch lets H2D overlap compute and tests delayed
                # reductions. Keep the default short on single/serial layouts.
                pair = 'transfer' in selected or 'parallel' in selected or layout_kind in ('ddp', 'fsdp2')
                args.examples = (4 if varied or args.data else 2 if pair else 1) * ranks
                if (getattr(args, 'quick_verify', False) and varied and not args.data
                        and getattr(args, 'synthetic_shapes', None) != 'fixed' and args.batch_size == 1):
                    # Keep distinct Bucket, physical-padded BFD, matched
                    # padding-free and true BFD groups at the original context.
                    args._quick_shape_ranks = ranks
            elif args.kai and args._combo_auto and not args.data and args.packing != 'bfd':
                args.examples = args.batch_size * ranks * (2 if args.h2d_prefetch == 'on' else 1)
            else:
                args.examples = max(4, 2 * args.batch_size * ranks)
        if focus in ('fsdp2', 'ddp') and args.examples is None:
            args.examples = 4 * len(indices)
        if focus == 'mp' and args.examples is None:
            args.examples = 2 * len(indices)
        rows = ([[i, args.max_length, args.max_length - 1] for i in indices] if focus == 'cp-fsdp2'
                else shapes(args, revision))
        if focus in ('fsdp2', 'ddp') and len(rows) < 4 * len(indices):
            raise ValueError('Supply at least four examples per GPU for two full microbatches per rank.')
        if focus in ('mp', 'execution') and len(rows) < 3:
            raise ValueError('This comparison requires at least two microbatches (3 or more examples)')
        requested_shapes = getattr(args, 'synthetic_shapes', None)
        fixed = (requested_shapes == 'fixed' or requested_shapes is None and combo and not varied
                 and not args.data and args.packing != 'bfd')
        if fixed:
            rows = [[i, args.max_length, rows[0][2]] for i in range(args.examples)]
        if long_ce:
            rows = rows[:1]  # First synthetic example uses the full context.
        model_options = recipe.model_options(args, config)
    precision = args.mixed_precision
    if precision == 'auto':
        precision = 'off' if cpu else default_precision(torch, indices)
    if cpu and precision != 'off':
        raise ValueError('CPU verification requires FP32')
    budget = args.token_budget or args.max_length * 5 // 4
    if not rows or len(rows) < 2 and not (long_ce or combo):
        raise ValueError('At least two training rows are required')
    if budget < max(n - 1 for _, n, _ in rows):
        raise ValueError('Increase --token-budget to cover the longest decoder input')
    probe_seconds = getattr(args, 'gdn_probe_seconds', None)
    experiment = Experiment(args, focus, layout_kind, precision, revision, config, model_options, count,
                            indices, rows, budget, fixed, end_by, probe_seconds)
    return experiment, _metadata(experiment, torch, inventory, minimum)


def _metadata(experiment, torch, inventory, minimum):
    args, focus, indices = experiment.args, experiment.focus, experiment.indices
    cpu, fixed = experiment.cpu, experiment.fixed
    long_ce = focus in SINGLE_SEQUENCE
    model_options = experiment.model_options
    report = dict(model=args.model, revision=experiment.revision, stage=args.stage, precision=experiment.precision,
                  torch=str(torch.__version__), cuda=torch.version.cuda,
                  devices=['cpu'] * len(indices) if cpu else [torch.cuda.get_device_name(i) for i in indices],
                  cuda_indices=[] if cpu else indices, gpu_memory=inventory, minimum_replica_bytes=minimum,
                  focus=focus, shapes=('one full sequence per FSDP2 rank' if focus == 'cp-fsdp2' else
                                       'fixed full-length sequences' if fixed else
                                       'single full-length sequence' if long_ce else
                                       'sampled prepared lengths' if args.data else 'synthetic mixed lengths'), seed=319,
                  samples=args.repeats, warmup=getattr(args, 'warmup_updates', 1),
                  quick_verify=getattr(args, 'quick_verify', False), runs=[])
    if getattr(args, '_quick_shape_ranks', None):
        report['quick_shape_ratios'] = ['1', '3/8', '1/3', '1/8']
    if args.optimizer == 'mix':
        report['optimizer_mix'] = args.optimizer_mix
    if fit := getattr(args, '_memory_fit', None):
        report['memory_fit'] = fit
    if model_options:
        settings = model_options['architecture_config']
        report.update(architecture=settings, ple_groups=model_options.get('ple_groups'))
        if getattr(args, 'mtp', False):
            from kai_model import mtp_config
            report['mtp'] = mtp_config.from_args(args)
    if experiment.layout == 'mp':
        report.update(mp_size=args.mp_size, mp_cuts=list(args.mp_cuts))
    rows = experiment.rows
    report.update(budget_seconds=args.budget_seconds, idle_timeout_seconds=args.timeout, examples=len(rows),
                  token_budget=experiment.token_budget,
                  max_length=args.max_length, chunk_size=args.chunk_size, optimizer=args.optimizer)
    if size := getattr(args, 'lastkv_chunk_size', None):
        report['lastkv_chunk_size'] = size
        chunks = max((n - 2) // size + 1 for _, n, _ in rows)
        report['max_sample_chunks'] = chunks
    return report
