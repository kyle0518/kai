"""Measure execution variants against the same fresh eager control on one finalist."""
from dataclasses import replace
from statistics import median
import os
from time import perf_counter

from .. import compilation, fsdp2, kernels, plan_benchmark, plan_eta
from .timing import compare_speed, enough_memory
from .trial_progress import worker_view


def _paths(row):
    return (row.get('gdn_dispatch'), {k: v['backend'] for k, v in (row.get('varlen') or {}).items()})


def assess(layout, control, candidate, tokens, *, compiled=True, gdn_changed=False):
    """Check timing stability, matched work, headroom and warmup payback."""
    if candidate['status'] != 'passed':
        return candidate['status']
    info = candidate.get('compile', {})
    graphs = info.get('graphs', 0)
    if compiled and (info.get('stable') is False or info.get('coverage_verified') is False):
        return 'unverified compile coverage'
    before, after = _paths(control), _paths(candidate)
    if gdn_changed:
        # Switching to the reference GDN is intentional, but changing the
        # packed attention path or silently retaining the native GDN is not.
        matches = (bool(after[0]) and all(x == 'torch' for x in after[0])
                   and after[1].get('gdn', 'segmented') == 'segmented'
                   and before[1].get('attention') == after[1].get('attention'))
    else:
        matches = before == after
    if (compiled and not graphs) or not matches:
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
        if reuse_snapshot and self.payload.get('snapshot_path'):
            self.payload['reuse_snapshot'] = True
        for kind, info in (row.get('varlen') or {}).items():
            self.payload['varlen_' + kind] = info['backend']
        self.control = self.best = None
        self.variant_keys = set()
        self.full_update = False
        self.tokens = training_tokens(args, row, base)
        self.report = dict(run_index=index, selected='off', estimated_training_tokens=self.tokens,
                           initial_tokens_per_second=row['tokens_per_second'], runs=[])
        self.storage = [name for name, _ in layout.activation_options]
        self.attentions = ()
        if getattr(args, 'attention_backend', 'auto') == 'auto' and base.get('stage') in ('cpt', 'sft'):
            self.attentions = kernels.for_model(
                base.get('config') or {}, layout.mixed_precision, [g.index for g in layout.cards],
                packed=(base.get('workload') or {}).get('packing') == 'bfd',
                lastkv=bool(getattr(args, 'lastkv_chunk_size', None)))
            self.attentions = tuple(a for a in self.attentions if a != base.get('attention_backend'))
        self.float8 = getattr(layout, 'float8_recipes', ())
        self.tf32_compare = (getattr(args, 'tf32', None) == 'auto' and getattr(layout, 'tf32', False)
                             and os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE') != '1')
        self.async_checkpoint = (getattr(args, '_auto_async_checkpoint', False)
                                 and ((getattr(args, 'max_steps', None) or 0) > getattr(args, 'save_every', 50)
                                      or (self.tokens is not None and self.tokens >
                                          row.get('supervised_tokens', 1) * getattr(args, 'save_every', 50))))
        self.cpu_prefetch = (getattr(args, '_auto_cpu_prefetch', False)
                             and (base.get('workload') or {}).get('kind') == 'prepared-lengths')
        self.gdn_reference = (base.get('gdn_kernels') == 'auto'
                              and not base.get('require_gdn_kernels')
                              and getattr(args, 'varlen_gdn', None) != 'native'
                              and (any(x != 'torch' for x in (row.get('gdn_dispatch') or ()))
                                   or (row.get('varlen') or {}).get('gdn', {}).get('backend') == 'native'))
        self.liger = (getattr(args, 'fused_ops', None) == 'auto' and base.get('stage') in ('cpt', 'sft')
                      and (base.get('config') or {}).get('model_type') == 'qwen3_5_text'
                      and kernels.installed('liger-kernel'))
        self.lookahead = (layout.fsdp_prefetch_slot > 0 and getattr(args, 'fsdp_prefetch_depth', None) is None
                          and 'fsdp_prefetch_depth' in vars(args))
        self.batched_copy = (layout.mode in ('ddp', 'cp') and getattr(args, 'ddp_batched_grad_copy', None) is None
                             and 'ddp_batched_grad_copy' in vars(args))
        self.accumulation_options(args)
        mode = getattr(args, 'compile_mode', 'off')
        self.scopes = ['mlp', 'block'] if mode == 'auto' else []
        self.explicit_compile_auto = mode == 'auto' and getattr(args, '_compile_explicit', False)
        if layout.mode in ('cp', 'cp-fsdp2'):
            self.scopes = []
        if self.tokens is None and mode == 'auto':
            self.report['compile_skip'] = 'training duration unknown; measure speed and break-even, but do not auto-select compiled execution'

    def accumulation_options(self, args):
        """Re-evaluate choices when a one-microbatch screen becomes a full update."""
        accumulates = min(self.payload['microbatches'], self.row['gradient_accumulation']) > 1
        self.prefetch = getattr(args, 'h2d_prefetch', None) == 'auto' and not self.layout.mp_pipeline and accumulates
        self.sharding = []
        if (self.layout.mode == 'fsdp2' and not getattr(self.layout, 'fsdp_cpu_offload', False)
                and not getattr(args, 'fsdp_policy', None)):
            self.sharding = [p for p in fsdp2.POLICIES[1:] if accumulates or not fsdp2.delay_sync(p)]

    @property
    def has_variants(self):
        return bool(self.storage or self.sharding or self.prefetch or self.scopes or self.attentions
                    or self.liger or self.batched_copy or self.lookahead or self.float8 or self.gdn_reference or self.cpu_prefetch or self.async_checkpoint or self.tf32_compare)

    def settings(self):
        return dict(activation_checkpointing=self.layout.activation_checkpointing,
                    attention_backend=self.payload.get('attention_backend', 'auto'),
                    fused_ops=self.payload.get('fused_ops', 'torch'),
                    ddp_batched_grad_copy=self.payload.get('ddp_batched_grad_copy', False),
                    h2d_prefetch=self.payload['h2d_prefetch'], compile_mode=self.payload.get('compile_mode', 'off'),
                    float8_recipe=self.payload.get('float8', 'off'),
                    gdn_kernels=self.payload.get('gdn_kernels', 'auto'),
                    varlen_gdn=self.payload.get('varlen_gdn'), tf32=getattr(self.layout, 'tf32', False),
                    prefetch_depth=self.payload.get('prefetch_depth', 0),
                    fsdp_prefetch_depth=self.layout.fsdp_prefetch_depth, fsdp_policy=self.layout.fsdp_policy)

    def measure(self, settings, clock, progress, deadline, *, phase='runtime tuning'):
        start = perf_counter()
        estimate = self.control['worker_seconds'] if self.control else clock.typical
        if not clock.can_start(deadline, estimate=estimate):
            clock.skipped += 1
            self.report['reason'] = 'trial budget reached'
            self.report.setdefault('unmeasured', []).append(dict(settings, reason='trial budget reached'))
            return None
        label = (f"{self.layout.mode} {self.row['batching']} | checkpoint {settings['activation_checkpointing']} "
                 f"| H2D {settings['h2d_prefetch']} | compile {settings['compile_mode']}")
        if self.full_update:
            label += f" | full update {self.payload['workload']['examples']} rows"
        if self.layout.mode == 'fsdp2':
            label += ' | FSDP2 ' + settings['fsdp_policy'] + f" | prefetch {settings['fsdp_prefetch_depth']}"
        if settings['ddp_batched_grad_copy']:
            label += ' | batched gradient copies'
        if settings['float8_recipe'] != 'off':
            label += ' | FP8 ' + settings['float8_recipe']
        if settings['gdn_kernels'] == 'off':
            label += ' | GDN torch'
        if settings['attention_backend'] in kernels.FLASH or settings['fused_ops'] == 'liger':
            label += f" | {settings['attention_backend']} | {settings['fused_ops']}"

        trial = dict(self.payload, **settings, end_by=clock.worker_deadline(deadline))
        if 'prefetch_depth' not in self.payload:
            trial.pop('prefetch_depth', None)
        recipe = trial.pop('float8_recipe')
        if recipe != 'off':
            trial['float8'] = recipe
        else:
            trial.pop('float8', None)
        if self.layout.mode != 'fsdp2':
            trial.pop('fsdp_policy')
        from ..activations import offload_enabled
        # Compile and FP8 are separate unsupported combinations; never present
        # a candidate with offload pending as a successful measured winner.
        if offload_enabled(settings['activation_checkpointing']) and (
                settings['compile_mode'] != 'off' or settings['float8_recipe'] != 'off'):
            self.report.setdefault('skipped', []).append(dict(settings, reason='activation offload requires eager non-FP8'))
            return None
        view = worker_view(clock, progress, label, phase, started=start, payload=trial)
        if view:
            view.show('Starting matched trial')
        row = plan_benchmark.worker_command(self.layout, self.visible, payload=trial,
                                            show_progress=view.show if view else None)
        row.update(settings)
        if (row['status'] == 'passed' and offload_enabled(settings['activation_checkpointing'])
                and not row.get('offloaded_bytes')):
            row.update(status='failed', error='Worker did not exercise activation offload')
        if (row['status'] == 'passed' and settings['prefetch_depth']
                and not (row.get('cpu_prefetch') or {}).get('background_fetches')):
            row.update(status='failed', error='Worker did not exercise CPU prefetch')
        if self.full_update:
            row['full_update_examples'] = trial['workload']['examples']
        self.report['runs'].append(row)
        if row.get('snapshot_status') == 'saved':
            self.payload['reuse_snapshot'] = True
        clock.record(start, row, phase=phase)
        if view:
            view.finish('Worker returned: ' + row['status'], status='OK' if row['status'] == 'passed' else 'WARN')
        return row

    def repeat(self, clock, progress, deadline):
        repeat = self.measure(self.settings(), clock, progress, deadline, phase='matched rechecks')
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
            exhausted = clock.limited and repeat.get('budget_exhausted', not clock.remaining)
            if repeat['status'] != 'timeout' or not exhausted:
                self.row.update(status=repeat['status'], error=repeat.get('error', repeat['status']))
            return
        self.control = repeat
        self.report['repeat_tokens_per_second'] = repeat['tokens_per_second']

    def variants(self):
        """One challenger per execution family before finer refinements.

        A small budget should not be consumed by several recomputation modes
        before GDN, FP8, prefetch or independent decoder kernels get a turn.
        Every trial starts from the latest measured best settings.
        """
        from itertools import zip_longest

        families = [
            [dict(activation_checkpointing=mode) for mode in self.storage],
            [dict(fsdp_policy=policy) for policy in self.sharding],
            [dict(fsdp_prefetch_depth=depth) for depth in (1, 2)] if self.lookahead else [],
            [dict(ddp_batched_grad_copy=True)] if self.batched_copy else [],
            [dict(h2d_prefetch='on')] if self.prefetch else [],
            [dict(prefetch_depth=depth) for depth in (1, 2)] if self.cpu_prefetch else [],
            [dict(tf32=False)] if self.tf32_compare else [],
            [dict(gdn_kernels='off', varlen_gdn='segmented'
                  if self.payload.get('varlen_gdn') == 'native' else self.payload.get('varlen_gdn'))]
                if self.gdn_reference else [],
            [dict(float8_recipe=recipe) for recipe in self.float8],
            [dict(attention_backend=backend) for backend in self.attentions],
            [dict(fused_ops='liger')] if self.liger else [],
        ]
        for wave in zip_longest(*families):
            for change in wave:
                if change is not None:
                    settings = self.best_settings()
                    reason = self.redundant_refinement(settings, change)
                    if reason:
                        self.report.setdefault('skipped', []).append(dict(dict(settings, **change), reason=reason))
                        continue
                    yield dict(settings, **change)
        settings = self.best_settings()
        for scope in self.scopes:
            yield dict(settings, compile_mode=scope)

    def redundant_refinement(self, settings, change):
        """Defer repeated refinements only with relevant measured evidence."""
        from .dominance import measured_clear

        if change.get('activation_checkpointing') not in (None, 'off'):
            # Even if no-recompute tied the base and was not selected, its
            # successful robust-memory measurement is evidence that adding
            # extra recompute or transfers is unnecessary for capacity.
            candidates = [r for r in self.report['runs'] if r.get('activation_checkpointing') == 'off'
                          and r['status'] == 'passed' and all(r.get(k) == v for k,v in settings.items()
                          if k != 'activation_checkpointing')]
            if settings['activation_checkpointing'] == 'off' and (self.best or self.control):
                candidates.append(self.best or self.control)
            if any(measured_clear(self.configured(dict(settings,activation_checkpointing='off')), r)
                   for r in candidates):
                return 'measured no-recompute recipe has extra headroom; storage policy held for memory rescue'
        if change.get('prefetch_depth') == 2:
            failed = [r for r in self.report['runs'] if r.get('prefetch_depth') == 1
                      and all(r.get(k) == v for k,v in settings.items() if k != 'prefetch_depth')
                      and (r['status'] in ('host_oom','oom') or
                           r.get('error') == 'Worker did not exercise CPU prefetch')]
            if failed:
                return 'depth-one CPU prefetch could not exercise its path or fit memory; deeper queue deferred'
        if change.get('fsdp_policy') == 'keep-accumulate':
            # Keep and accumulate affect different communication phases.
            # Try their combination if either has a gain or uncertain result;
            # otherwise defer one extra full startup for the jointly costly arm.
            controls = [r for r in self.report['runs'] if r.get('fsdp_policy') in ('keep','accumulate')
                        and r['status'] == 'passed' and all(r.get(k) == v for k,v in settings.items()
                        if k != 'fsdp_policy')]
            if {r['fsdp_policy'] for r in controls} == {'keep','accumulate'} and all(
                    r.get('comparison',{}).get('verdict') in ('SIMILAR','SLOWER') for r in controls):
                return 'both communication changes measured no stable gain; combined policy deferred'
        return None

    def quick_changes(self):
        """One high-information proposal per mechanism, not depth sweeps.

        These are optional experiments after a safe measured eager control.
        The caller may defer a proposal; that is not a performance claim.
        """
        from ..activations import offload_enabled, split_policy
        order = ('off','mixer','alternate','mlp','full')
        changes = []
        if self.float8:
            # Native FP8 can materially change matrix throughput. One
            # compatible recipe is a useful first comparison.
            changes.append(('FP8',dict(float8_recipe=self.float8[0])))
        if self.storage:
            base = self.settings()['activation_checkpointing']
            alternatives = [mode for mode in self.storage if
                            (offload_enabled(mode),order.index(split_policy(mode)[0]))
                            < (offload_enabled(base),order.index(split_policy(base)[0]))]
            if alternatives:
                mode = min(alternatives,key=lambda m:(offload_enabled(m),order.index(split_policy(m)[0])))
                changes.append(('saved activations',dict(activation_checkpointing=mode)))
        if self.sharding:
            # Prefer delaying repeated gradient sync when an update
            # accumulates. If it cannot fit, keep-reshard is independent.
            alternatives = [m for m in ('accumulate','keep','keep-accumulate') if m in self.sharding]
            settings = self.best_settings()
            fit = [m for m in alternatives if self.configured(dict(settings,fsdp_policy=m)).spare >= 0]
            changes.append(('FSDP communication',dict(fsdp_policy=(fit or alternatives)[0])))
        if self.attentions:
            changes.append(('attention kernel',dict(attention_backend=self.attentions[0])))
        if self.liger:
            changes.append(('decoder kernels',dict(fused_ops='liger')))
        if self.batched_copy:
            changes.append(('gradient copies',dict(ddp_batched_grad_copy=True)))
        if self.gdn_reference:
            changes.append(('reference GDN',dict(gdn_kernels='off',varlen_gdn='segmented'
                           if self.payload.get('varlen_gdn')=='native' else self.payload.get('varlen_gdn'))))
        if self.lookahead:
            changes.append(('FSDP lookahead',dict(fsdp_prefetch_depth=1)))
        if self.prefetch:
            changes.append(('H2D overlap',dict(h2d_prefetch='on')))
        if self.cpu_prefetch:
            changes.append(('CPU prefetch',dict(prefetch_depth=1)))
        if self.tf32_compare:
            changes.append(('TF32 off',dict(tf32=False)))
        return changes

    def best_settings(self):
        settings = self.settings()
        return {k: self.best[k] for k in settings} if self.best else settings

    def configured(self, settings):
        configured = self.layout.execution(settings['activation_checkpointing'], settings['fsdp_policy'],
                                           self.payload['parameters'], settings['fsdp_prefetch_depth'],
                                           float8=settings['float8_recipe'] != 'off')
        return replace(configured, tf32=settings['tf32'])

    def attempt(self, settings, clock, progress, deadline, *, allow_rescue=True):
        # A near-fit probe only certifies its exact measured recipe. Runtime
        # tuning uses the shorter throughput specimen, not the capacity witness.
        if self.layout.original_required_bytes:
            self.report.setdefault('skipped', []).append(dict(settings, reason='requires a new full capacity witness'))
            return
        candidate = self.configured(settings)
        if candidate.spare < 0:
            # A communication/FP8/etc. optimization may need a previously
            # slower memory-saving activation policy. Recompute the joint
            # configuration before excluding it. Explicit activation pins
            # have no alternatives and are never relaxed.
            base = self.layout.activation_checkpointing
            alternatives = [base, *(name for name, _ in self.layout.activation_options)]
            from ..activations import offload_enabled
            for mode in ('full', 'offload', *(m for m in alternatives if offload_enabled(m) and m != 'offload')):
                if (mode in alternatives and mode != settings['activation_checkpointing']
                        and not (offload_enabled(mode) and
                                 (settings['compile_mode'] != 'off' or settings['float8_recipe'] != 'off'))):
                    rescue = dict(settings, activation_checkpointing=mode)
                    if (fit := self.configured(rescue)).spare >= 0:
                        settings, candidate = rescue, fit
                        break
            else:
                self.report.setdefault('skipped', []).append(dict(settings, reason='insufficient estimated VRAM'))
                return
        key = tuple(sorted(settings.items()))
        if key in self.variant_keys or settings == self.settings():
            self.report.setdefault('skipped', []).append(dict(settings, reason='identical recipe already exercised'))
            return
        row = self.measure(settings, clock, progress, deadline)
        if row is None:
            return
        self.variant_keys.add(key)
        # For eager changes without a duration, score the measured steady
        # state. Compilation requires a real amortization horizon.
        tokens = (self.tokens if settings['compile_mode'] != 'off' and self.settings()['compile_mode'] == 'off'
                  else self.tokens or self.control['supervised_tokens'])
        # Unknown duration still permits measured eager speed rankings;
        # Inductor must demonstrate payback unless explicitly pinned.
        row['decision'] = assess(candidate, self.control, row, tokens,
                                 compiled=settings['compile_mode'] != 'off',
                                 gdn_changed=settings['gdn_kernels'] != self.settings()['gdn_kernels'])
        if row['decision'] != 'eligible':
            if allow_rescue and row['decision'] in ('oom', 'insufficient_vram', 'insufficient VRAM headroom'):
                from ..activations import offload_enabled
                alternatives = []
                for mode in (self.layout.activation_checkpointing, *self.storage):
                    if mode == settings['activation_checkpointing']:
                        continue
                    if offload_enabled(mode) and (settings['compile_mode'] != 'off' or settings['float8_recipe'] != 'off'):
                        continue
                    changed = dict(settings, activation_checkpointing=mode)
                    if tuple(sorted(changed.items())) in self.variant_keys or changed == self.settings():
                        continue
                    fit = self.configured(changed)
                    if fit.spare >= 0 and fit.spare > candidate.spare:
                        alternatives.append((fit.spare, changed))
                if alternatives:
                    _, saved = max(alternatives, key=lambda item: item[0])
                    self.report.setdefault('storage_rescues', []).append(dict(
                        original=settings, retry=saved, reason=row['decision']))
                    self.attempt(saved, clock, progress, deadline, allow_rescue=False)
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
        if original.get('capacity_witness'):
            from .capacity import merge_memory
            measured = dict(measured)
            merge_memory(measured, original)
        original.update(measured, timed_steps=len(measured['step_seconds']))
        original['_capacity_payload'] = self.payload
        if self.layout.mode != 'fsdp2':
            original.pop('fsdp_policy', None)
        self.report['selected'] = original['compile_mode']
        layout = self.configured(self.best_settings())
        original['required_bytes'] = [p.required for p in layout.peaks]
        if self.best and self.tokens:
            extra = max(0., self.best['warmup_seconds'] - self.control['warmup_seconds'])
            original['amortized_tokens_per_second'] = self.tokens / (self.tokens / original['tokens_per_second'] + extra)
        return layout
