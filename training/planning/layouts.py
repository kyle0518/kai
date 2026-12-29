"""Layout representation, feasibility preferences and explanations."""
from dataclasses import dataclass, field, replace

from .. import plan_search
from .batch_search import Batches
from ..arguments import CONTEXT_MODES, PROCESS_MODES, LAYOUT_PARALLELISMS, PARALLEL_LAYOUTS


MODES = {
    'single': 'Single GPU',
    'ddp': 'DDP (full replica per GPU)',
    'cp': 'Context parallel (one sequence split across GPUs)',
    'cp-fsdp2': 'Context parallel with FSDP2 (sharded model state and sequence)',
    'split': 'Layer split',
    'fsdp2': 'FSDP2 (sharded weights, gradients and optimizer)',
}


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
    batches: Batches | None = None
    cuts: tuple = ()
    activation_checkpointing: str = 'full'
    activation_options: tuple = ()
    fsdp_policy: str = 'full'
    fsdp_prefetch_depth: int = 0
    fsdp_prefetch_slot: int = 0
    required_attention: str | None = None
    required_varlen_attention: str | None = None
    float8_recipes: tuple = ()
    float8_workspace: int = 0
    fsdp_cpu_offload: bool = False
    memory_probe: tuple = ()
    probe_only: bool = False
    original_required_bytes: tuple = ()

    def execution(self, activation, fsdp_policy, parameters, prefetch_depth=None, float8=False):
        """Start from a measured base. Include both storage and communication costs."""
        peaks = self.peaks if activation == self.activation_checkpointing else dict(self.activation_options)[activation]
        if fsdp_policy != self.fsdp_policy:
            from ..plan_memory import fsdp_peaks
            if self.mode != 'fsdp2' or self.fsdp_policy != 'full':
                raise ValueError('Cannot override a fixed FSDP2 layout')
            peaks = fsdp_peaks(peaks, fsdp_policy, parameters, self.mixed_precision)
        if prefetch_depth is None:
            prefetch_depth = self.fsdp_prefetch_depth
        if prefetch_depth != self.fsdp_prefetch_depth:
            from ..plan_memory import add_workspace
            if not self.fsdp_prefetch_slot or self.fsdp_prefetch_depth:
                raise ValueError('Cannot override a fixed FSDP2 prefetch depth')
            peaks = add_workspace(peaks, prefetch_depth * self.fsdp_prefetch_slot)
        if float8 and self.float8_workspace:
            from ..plan_memory import add_workspace
            peaks = add_workspace(peaks, self.float8_workspace)
        return replace(self, activation_checkpointing=activation, fsdp_policy=fsdp_policy, peaks=peaks,
                       fsdp_prefetch_depth=prefetch_depth)

    @property
    def memory_kernel(self):
        # A memory saving backend is not interchangeable with its baseline.
        return self.required_attention, self.required_varlen_attention, self.memory_probe

    def confirm_memory_probe(self, timing):
        """Convert a passed isolated worker into a measured-fit layout."""
        if not self.probe_only:
            return self
        from ..plan_memory import Peak
        from .timing import probe_margin
        observed = [max(timing[key][i] for key in ('measured_peak_bytes','startup_peak_bytes') if key in timing)
                    for i in range(len(self.cards))]
        peaks = tuple(Peak(p.floor, max(p.floor, used), probe_margin(self, p.floor, used))
                      for p, used in zip(self.peaks, observed, strict=True))
        result = replace(self, peaks=peaks, probe_only=False, float8_workspace=0,
                         original_required_bytes=tuple(p.required for p in self.peaks))
        if result.spare < 0:
            raise ValueError('Measured memory probe still fails safety margin')
        return result

    @property
    def replicas(self):
        return len(self.cards) if self.mode in ('ddp', 'fsdp2') else 1

    @property
    def spare(self):
        return min(g.free - m.required for g, m in zip(self.cards, self.peaks, strict=True))


def choose(candidates, goal):
    fits = [x for x in candidates if x.spare >= 0]
    if goal == 'throughput':
        ddp = [x for x in fits if x.mode == 'ddp']
        if ddp:
            return min(ddp, key=lambda x: (x.mixed_precision == 'fp16', -len(x.cards), -x.spare))
    order = ('single', 'split', 'fsdp2', *CONTEXT_MODES)
    return min((x for x in fits if x.mode != 'ddp'),
               key=lambda x: (x.mixed_precision == 'fp16', order.index(x.mode), len(x.cards),
                              (not x.mp_pipeline) if goal == 'throughput' and x.mode == 'split' else x.mp_pipeline,
                              -x.spare),
               default=None)


def recommend(cards, budget, *, goal, optimizer, batch_size, max_length, nccl,
              stage='cpt', mixed_precision='auto', tf32='auto', pipeline=None, parallelism=None, nproc=None,
              layout_factory=None, choose_fn=None):
    if layout_factory is None:
        from .candidates import layouts as layout_factory
    if choose_fn is None:
        choose_fn = choose

    goal = 'throughput' if parallelism == 'ddp' else goal
    return choose_fn(layout_factory(cards, budget, goal=goal, optimizer=optimizer, batch_size=batch_size,
                                    max_length=max_length, nccl=nccl, stage=stage, mixed_precision=mixed_precision,
                                    tf32=tf32, pipeline=pipeline, parallelism=parallelism, nproc=nproc), goal)


def layout_report(layout):
    muon_dtype = getattr(layout, 'muon_compute_dtype', None)
    return dict(mode=layout.mode, parallelism=LAYOUT_PARALLELISMS.get((layout.mode, layout.mp_pipeline)),
                **(dict(memory_probe=dict(layout.memory_probe), memory_probe_measured=not layout.probe_only,
                           original_required_bytes=list(layout.original_required_bytes))
                   if layout.memory_probe else {}),
                **(dict(required_attention=layout.required_attention) if layout.required_attention else {}),
                **(dict(required_varlen_attention=layout.required_varlen_attention)
                   if layout.required_varlen_attention else {}),
                **({'muon_compute_dtype': muon_dtype} if muon_dtype else {}),
                **(dict(fsdp_policy=layout.fsdp_policy, fsdp_cpu_offload=layout.fsdp_cpu_offload) if layout.mode == 'fsdp2' else {}),
                selected_gpus=[g.index for g in layout.cards],
                **(dict(mp_size=len(layout.cards), mp_cuts=list(layout.cuts)) if layout.mode == 'split' else {}),
                mixed_precision=layout.mixed_precision, tf32=layout.tf32, mp_pipeline=layout.mp_pipeline,
                floor_bytes=[p.floor for p in layout.peaks], backward_bytes=[p.backward for p in layout.peaks],
                estimated_peak_bytes=[p.estimated for p in layout.peaks], required_bytes=[p.required for p in layout.peaks],
                margin_bytes=[p.margin for p in layout.peaks], spare_bytes=layout.spare)


def layout_options(args, candidates, selected, comparison, *, nccl, cards):
    """Explain unselected paths independently of the display and measured scores."""
    options = []
    tested = plan_search.best_runs((comparison or {}).get('runs', []))
    search = (comparison or {}).get('search', {})
    excluded = {(item['mode'], item['mp_pipeline']): item['reasons']
                for item in search.get('excluded', [])}
    modes = [('ddp', False), ('split', True), ('split', False), ('fsdp2', False)]
    for mode in CONTEXT_MODES:
        if any(layout.mode == mode for layout in candidates) or getattr(args, 'parallelism', None) == mode:
            modes.append((mode, False))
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
            elif trial.get('screening_only'):
                row.update(status='screening_only', reason='short update only')
            else:
                winner = tested.get((selected.mode, selected.mp_pipeline)) if selected else None
                if winner and plan_search.score(trial) >= .95 * plan_search.score(winner):
                    reason = 'similar measured throughput'
                    row.update(status='near_tie', reason=reason)
                else:
                    row.update(status='slower', reason='lower measured throughput')
        elif getattr(args, 'parallelism', None) and key != PARALLEL_LAYOUTS[args.parallelism]:
            row.update(status='not_requested', reason='a different --parallelism mode was requested')
        elif args.mp_pipeline is True and mode != 'split':
            row.update(status='not_requested', reason='--mp-pipeline requires layer splitting')
        elif mode == 'ddp' and args.goal != 'throughput' and getattr(args, 'parallelism', None) != 'ddp':
            row.update(status='not_requested', reason='only considered for throughput')
        elif mode in PROCESS_MODES and not nccl:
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
            elif args.no_benchmark:
                row.update(status='not_tested', reason='benchmark disabled')
            elif selected and comparison and not any(
                    x.spare >= 0 and x.mixed_precision == selected.mixed_precision and x.tf32 == selected.tf32
                    for x in same):
                row.update(status='not_tested', reason='does not fit at the trial precision')
            elif key in excluded and (why := next((reason for reason in excluded[key]
                                                   if not reason.startswith('extra CE')), None)):
                row.update(status='not_tested', reason=why)
            elif comparison and comparison.get('budget_limited'):
                row.update(status='not_tested', reason='trial budget reached')
            elif selected and args.goal == 'fit' and selected.mode == 'single':
                row.update(status='not_tested', reason='one GPU was enough')
            elif selected and args.goal == 'fit' and len(best.cards) > len(selected.cards):
                row.update(status='not_tested', reason='needs more GPUs')
            else:
                row.update(status='not_tested', reason='not preferred under the selected goal')
        options.append(row)
    return options if len(cards) > 1 else []


def option_name(mode, pipeline=False):
    return ('MP pipeline' if pipeline else 'MP serial') if mode == 'split' else {
        'ddp': 'DDP', 'cp': 'CP', 'cp-fsdp2': 'CP + FSDP2', 'fsdp2': 'FSDP2', 'single': 'Single GPU'}[mode]
