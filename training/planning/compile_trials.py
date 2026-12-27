"""Measure execution variants against the same fresh eager control on one finalist."""
from statistics import median
from time import perf_counter

from .. import compilation, fsdp2, kernels, plan_benchmark, plan_eta
from .timing import compare_speed, enough_memory


def _paths(row):
    return (row.get('gdn_dispatch'), {k: v['backend'] for k, v in (row.get('varlen') or {}).items()})


def assess(layout, control, candidate, tokens, *, compiled=True):
    """Check timing stability, matched work, headroom and warmup payback."""
    if candidate['status'] != 'passed':
        return candidate['status']
    graphs = candidate.get('compile', {}).get('graphs', 0)
    if (compiled and not graphs) or _paths(control) != _paths(candidate):
        return 'unmatched backend'
    if not enough_memory(layout, candidate):
        return 'insufficient VRAM headroom'
    if any(candidate[key] != control[key] for key in ('effective_tokens', 'supervised_tokens')):
        return 'workload mismatch'
    check = candidate['comparison'] = compare_speed(control, candidate)
    candidate['break_even_updates'] = compilation.break_even(control, candidate)
    if check['verdict'] != 'FASTER':
        return check['verdict'].lower()
    if tokens is None:
        return 'unknown training duration'
    extra = max(0., candidate['warmup_seconds'] - control['warmup_seconds'])
    benefit = tokens * (1 / control['tokens_per_second'] - 1 / candidate['tokens_per_second'])
    candidate['net_seconds_saved'] = benefit - extra
    return 'eligible' if benefit > extra else 'warmup exceeds savings'


def training_tokens(args, row, payload):
    if plan_eta.has_training_file(args):
        estimate = plan_eta.report(args, payload.get('revision'), dict(
            runs=[row], microbatches_per_step=payload['microbatches']))
        if estimate['status'] == 'estimated':
            return estimate['layouts'][0].get('supervised_tokens')
    elif getattr(args, 'max_steps', None):
        # Only count work actually represented by the synthetic trial.
        return args.max_steps * row['supervised_tokens'] * min(
            1., row['gradient_accumulation'] / row['microbatches_per_step'])


class Finalist:
    """One independent recipe. Cross-layout scheduling lives in tournament.py."""

    def __init__(self, args, index, layout, row, recipe, *, reuse_snapshot):
        self.index, self.layout, self.row = index, layout, row
        self.visible, base = recipe
        self.payload = dict(base, startup_peak=True, samples=3)
        self.payload.pop('benchmark_cache', None)
        self.payload.pop('probe_seconds', None)
        if reuse_snapshot and self.payload.get('snapshot_path'):
            self.payload['reuse_snapshot'] = True
        for kind, info in (row.get('varlen') or {}).items():
            self.payload['varlen_' + kind] = info['backend']
        self.control = self.best = None
        self.full_update = False
        self.tokens = training_tokens(args, row, base)
        self.report = dict(run_index=index, selected='off', estimated_training_tokens=self.tokens,
                           initial_tokens_per_second=row['tokens_per_second'], runs=[])
        self.storage = [name for name, _ in layout.activation_options]
        self.attentions = ()
        if base.get('attention_backend', 'auto') == 'auto' and base.get('stage') in ('cpt', 'sft'):
            self.attentions = kernels.for_model(
                base.get('config') or {}, layout.mixed_precision, [g.index for g in layout.cards],
                packed=(base.get('workload') or {}).get('packing') == 'bfd',
                lastkv=bool(getattr(args, 'lastkv_chunk_size', None)))
        self.liger = (getattr(args, 'fused_ops', None) == 'auto' and base.get('stage') in ('cpt', 'sft')
                      and (base.get('config') or {}).get('model_type') == 'qwen3_5_text'
                      and kernels.installed('liger-kernel'))
        self.lookahead = (layout.fsdp_prefetch_slot > 0 and getattr(args, 'fsdp_prefetch_depth', None) is None
                          and 'fsdp_prefetch_depth' in vars(args))
        self.batched_copy = (layout.mode in ('ddp', 'cp') and getattr(args, 'ddp_batched_grad_copy', None) is None
                             and 'ddp_batched_grad_copy' in vars(args))
        self.accumulation_options(args)
        mode = getattr(args, 'compile_mode', 'off')
        self.scopes = ['mlp', 'block'] if mode == 'auto' else [mode] if mode != 'off' else []
        if layout.mode in ('cp', 'cp-fsdp2'):
            self.scopes = []
        if self.tokens is None:
            # Plain eager variants have no Inductor start-up cost. No
            # automatic compile recommendation without a known duration.
            self.scopes = []
            if mode != 'off':
                self.report['compile_skip'] = 'supply prepared data or --max-steps to estimate compile payback'

    def accumulation_options(self, args):
        """Re-evaluate choices when a one-microbatch screen becomes a full update."""
        accumulates = min(self.payload['microbatches'], self.row['gradient_accumulation']) > 1
        self.prefetch = getattr(args, 'h2d_prefetch', None) == 'auto' and not self.layout.mp_pipeline and accumulates
        self.sharding = []
        if self.layout.mode == 'fsdp2' and not getattr(args, 'fsdp_policy', None):
            self.sharding = [p for p in fsdp2.POLICIES[1:] if accumulates or not fsdp2.delay_sync(p)]

    @property
    def has_variants(self):
        return bool(self.storage or self.sharding or self.prefetch or self.scopes or self.attentions
                    or self.liger or self.batched_copy or self.lookahead)

    def settings(self):
        return dict(activation_checkpointing=self.layout.activation_checkpointing,
                    attention_backend=self.payload.get('attention_backend', 'auto'),
                    fused_ops=self.payload.get('fused_ops', 'torch'),
                    ddp_batched_grad_copy=self.payload.get('ddp_batched_grad_copy', False),
                    h2d_prefetch=self.payload['h2d_prefetch'], compile_mode='off',
                    fsdp_prefetch_depth=self.layout.fsdp_prefetch_depth, fsdp_policy=self.layout.fsdp_policy)

    def measure(self, settings, clock, progress, deadline):
        start = perf_counter()
        estimate = self.control['worker_seconds'] if self.control else clock.typical
        if not clock.can_start(deadline, estimate=estimate):
            clock.skipped += 1
            self.report['reason'] = 'trial budget reached'
            return None
        label = (f"{self.layout.mode} {self.row['batching']} | checkpoint {settings['activation_checkpointing']} "
                 f"| H2D {settings['h2d_prefetch']} | compile {settings['compile_mode']}")
        if self.full_update:
            label += f" | full update {self.payload['workload']['examples']} rows"
        if self.layout.mode == 'fsdp2':
            label += ' | FSDP2 ' + settings['fsdp_policy'] + f" | prefetch {settings['fsdp_prefetch_depth']}"
        if settings['ddp_batched_grad_copy']:
            label += ' | batched gradient copies'
        if settings['attention_backend'] in kernels.FLASH or settings['fused_ops'] == 'liger':
            label += f" | {settings['attention_backend']} | {settings['fused_ops']}"

        def show(message, *, count=None):
            progress.update(f'{label} | {clock.remaining:.0f}s left | {message}', count=count)

        callback = show if progress and progress.enabled else None
        if callback:
            show('Starting matched trial')
        trial = dict(self.payload, **settings, end_by=min(deadline, clock.deadline))
        if self.layout.mode != 'fsdp2':
            trial.pop('fsdp_policy')
        row = plan_benchmark.worker_command(self.layout, self.visible, payload=trial, show_progress=callback)
        row.update(settings)
        if self.full_update:
            row['full_update_examples'] = trial['workload']['examples']
        self.report['runs'].append(row)
        if row.get('snapshot_status') == 'saved':
            self.payload['reuse_snapshot'] = True
        clock.record(start, row)
        return row

    def repeat(self, clock, progress, deadline):
        repeat = self.measure(self.settings(), clock, progress, deadline)
        if repeat is None:
            return
        expected = self.payload['workload'] if self.full_update else self.row
        if repeat['status'] == 'passed':
            if not enough_memory(self.layout, repeat):
                repeat.update(status='insufficient_vram', error='Fresh trial exceeded VRAM headroom')
            elif _paths(self.row) != _paths(repeat) or any(
                    expected[key] != repeat[key] for key in ('supervised_tokens', 'effective_tokens')):
                repeat.update(status='unmatched', error='Fresh control changed backend or workload')
        if repeat['status'] != 'passed':
            self.report['reason'] = 'fresh eager control unavailable'
            # A budget cutoff adds no evidence. A real failure invalidates
            # an earlier pass, including any cached timing.
            if repeat['status'] != 'timeout' or not repeat.get('budget_exhausted', not clock.remaining):
                self.row.update(status=repeat['status'], error=repeat.get('error', repeat['status']))
            return
        self.control = repeat
        self.report['repeat_tokens_per_second'] = repeat['tokens_per_second']

    def variants(self):
        """Change one dimension at a time and retain only measured improvements."""
        initial = self.settings()
        for mode in self.storage:
            if self.best and self.best['activation_checkpointing'] == 'off':
                # A full no-recompute pass fit with headroom and won. The
                # intermediate storage policy would add recomputation.
                break
            yield dict(initial, activation_checkpointing=mode)
        settings = self.best_settings()
        for policy in self.sharding:
            yield dict(settings, fsdp_policy=policy)
        if self.lookahead:
            for depth in (2, 1):
                variant = dict(self.best_settings(), fsdp_prefetch_depth=depth)
                if self.configured(variant).spare >= 0:
                    yield variant
                    break
        if self.batched_copy:
            yield dict(self.best_settings(), ddp_batched_grad_copy=True)
        if self.prefetch:
            yield dict(self.best_settings(), h2d_prefetch='on')
        settings = self.best_settings()
        for attention in self.attentions:
            yield dict(settings, attention_backend=attention)
        if self.liger:
            yield dict(self.best_settings(), fused_ops='liger')
        settings = self.best_settings()
        for scope in self.scopes:
            yield dict(settings, compile_mode=scope)

    def best_settings(self):
        settings = self.settings()
        return {k: self.best[k] for k in settings} if self.best else settings

    def configured(self, settings):
        return self.layout.execution(settings['activation_checkpointing'], settings['fsdp_policy'],
                                     self.payload['parameters'], settings['fsdp_prefetch_depth'])

    def attempt(self, settings, clock, progress, deadline):
        candidate = self.configured(settings)
        if candidate.spare < 0:
            self.report.setdefault('skipped', []).append(dict(settings, reason='insufficient estimated VRAM'))
            return
        row = self.measure(settings, clock, progress, deadline)
        if row is None:
            return
        # For eager changes without a duration, score the measured steady
        # state. Compilation requires a real amortization horizon.
        tokens = self.tokens or self.control['supervised_tokens']
        row['decision'] = assess(candidate, self.control, row, tokens, compiled=settings['compile_mode'] != 'off')
        if row['decision'] != 'eligible':
            return
        if self.best:
            # Avoid attributing a previous gain to an additional mechanism.
            if compare_speed(self.best, row)['verdict'] != 'FASTER':
                row['decision'] = 'no stable gain over current best'
                return
            if self.best['net_seconds_saved'] >= row['net_seconds_saved']:
                row['decision'] = 'smaller gain after warm-up'
                return
        self.best = row

    def commit(self):
        """Preserve shape metadata while publishing only the chosen measurement."""
        measured = self.best or self.control
        if not measured:
            return self.layout
        original = self.row
        if not self.full_update and not self.best and original.get('cache') != 'hit':
            # A median over both orders removes one-off spikes from screening.
            times = original['step_seconds'] + measured['step_seconds']
            self.report['pooled_steps'] = [len(original['step_seconds']), len(measured['step_seconds'])]
            measured = dict(measured, step_seconds=times,
                            tokens_per_second=measured['supervised_tokens'] / median(times),
                            effective_tokens_per_second=measured['effective_tokens'] / median(times))
            for key in ('measured_peak_bytes', 'startup_peak_bytes', 'reserved_peak_bytes',
                        'startup_reserved_peak_bytes', 'available_bytes', 'startup_available_bytes'):
                if key in measured and key in original:
                    reduce = min if 'available' in key else max
                    measured[key] = [reduce(a, b) for a, b in zip(original[key], measured[key], strict=True)]
        else:
            self.report.pop('pooled_steps', None)
        original.update(measured, timed_steps=len(measured['step_seconds']))
        if self.layout.mode != 'fsdp2':
            original.pop('fsdp_policy', None)
        self.report['selected'] = original['compile_mode']
        layout = self.configured(self.best_settings())
        original['required_bytes'] = [p.required for p in layout.peaks]
        if self.best and self.tokens:
            extra = max(0., self.best['warmup_seconds'] - self.control['warmup_seconds'])
            original['amortized_tokens_per_second'] = self.tokens / (self.tokens / original['tokens_per_second'] + extra)
        return layout
