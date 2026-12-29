"""Measured-first throughput search for everyday Plan.

Every returned recipe is still run in an isolated real optimizer-update
worker. Estimates set the order and the information value of experiments,
not the measured ranking or a claim of an exhaustive optimum.
"""
from collections import Counter
from math import log2

from ..activations import offload_enabled, split_policy
from . import batch_search as batches
from .dominance import clear


def enabled(args):
    return getattr(args, 'search', 'thorough') == 'quick'


def _backend(p):
    return (p.linear_ce or {}).get('backend', 'standard')


def _active_storage(p):
    return ('off', 'mixer', 'alternate', 'mlp', 'full').index(split_policy(p.activation_checkpointing)[0])


def _static_path(p):
    return (p.required_attention, p.required_varlen_attention, p.memory_probe)


def _rescue_arm(p):
    # A genuinely different storage/CE/kernel or packing path may fit where
    # an isolated worker OOMed. Do not enumerate every tile/cut permutation.
    grouping = p.batches.packing if p.batches and p.batches.budget else 'fixed'
    # Unused optional activation menus do not change the current worker's
    # memory path. Keep actual repartitioning / sharding choices distinct.
    return (batches.strategy(p), batches._ce_arm(p.linear_ce), p.activation_checkpointing,
            p.cuts, p.fsdp_policy, p.fsdp_prefetch_depth, _static_path(p), grouping)


class QuickSearch:
    """Progressively admit only useful representatives.

    Before any pass there is no global worker-count cap: other hardware
    families and distinct memory rescues remain available until exhausted.
    After a pass, compare one credible rival (a second rescue turn if that
    rival fails), up to one higher capacity per successful strategy, then
    one independent recipe refinement. Explicit
    CE comparison flags can admit additional measured arms.
    """
    def __init__(self, shortlist, sample, args):
        self.shortlist, self.sample, self.args = shortlist, sample, args
        self.pool = {id(p): p for p in shortlist.shortlisted
                     if batches.sample_fits(p, sample)}
        self.offered = {}
        self.planned = {}
        self.rivals = 0
        self.refinements = 0
        self.capacity_checked = set()
        self.refined_axes = set()
        self.rescue_arms = set()
        self.safe_rescue_families = set()
        self.kernel_challenges = set()
        self.had_pass = False

    def offer(self, candidates):
        for p in candidates:
            if batches.sample_fits(p, self.sample):
                self.offered[id(p)] = p

    def effort(self, p):
        """Dimensionless optimistic work heuristic, never estimated tok/s."""
        estimate = self.shortlist.estimates.get(id(p))
        work = estimate.work if estimate else 1 / (max(1, min(g.sms for g in p.cards)) * p.replicas)
        launches = estimate.launches if estimate else 1
        # Extra collectives, saved-activation copies, recomputation and
        # very small tiles are known work, but their actual costs vary.
        communication = {'single': 1., 'ddp': 1., 'fsdp2': 1.10,
                         'cp': 1.15, 'cp-fsdp2': 1.25, 'split': 1.04}[p.mode]
        storage = 1 + .075 * _active_storage(p) + (.28 if offload_enabled(p.activation_checkpointing) else 0.)
        tile = (p.linear_ce or {}).get('chunk_size', 512)
        ce = 1 + .025 * max(0., log2(512 / max(1, tile)))
        return work * communication * storage * ce * (1 + .035 * log2(max(1, launches)))

    def order(self, p):
        return (p.probe_only, self.effort(p) * (1.08 if not clear(p,p.peaks) else 1.),
                batches._rank(p), -p.spare)

    def candidates(self):
        all_candidates = {**self.pool, **self.offered}
        return [p for key,p in all_candidates.items()
                if key not in self.shortlist.attempted and key not in self.planned
                and not self.shortlist.retry_redundant(p)]

    def representative(self, group):
        fixed = [p for p in group if batches._fixed(p) and not p.probe_only]
        normal = [p for p in fixed if not p.required_attention
                  and p.required_varlen_attention != 'native' and not p.memory_probe]
        conventional = [p for p in normal if _backend(p) in ('standard','chunked')]
        # Prefer a real conventional control when possible, but a required
        # special kernel or a smaller storage path still gets a rescue turn.
        options = conventional or normal or fixed or group
        base = min(options,key=self.order)
        # A conventional full projection that fits and does not require
        # additional active recompute/offload is a useful control. Chunking
        # is a memory mechanism, not an assumed faster CE implementation.
        standard = [p for p in conventional if _backend(p)=='standard'
                    and _active_storage(p)<=_active_storage(base)
                    and offload_enabled(p.activation_checkpointing)==offload_enabled(base.activation_checkpointing)
                    and self.effort(p)<=1.15*self.effort(base)]
        if standard:
            base=min(standard,key=self.order)
        # Among similarly plausible, safely fitting representatives, avoid
        # choosing batch one merely for zero padding. A filled larger
        # microbatch exercises real capacity/launch efficiency immediately.
        larger = [p for p in options if batches._fixed(p) and clear(p,p.peaks)
                  and not p.probe_only and batches._size(p)>batches._size(base)
                  and offload_enabled(p.activation_checkpointing)==offload_enabled(base.activation_checkpointing)
                  and _active_storage(p)<=_active_storage(base)
                  and self.effort(p)<=1.15*self.effort(base)]
        return min(larger,key=lambda p:(-batches._size(p),self.order(p))) if larger else base

    def admit(self, p, phase, reason):
        self.planned[id(p)] = phase
        self.shortlist.round(phase, [p])
        self.shortlist.hierarchy_pending.discard(id(p))
        self.shortlist.deferred.pop(id(p), None)
        if phase == 'rescue':
            self.rescue_arms.add(_rescue_arm(p))
        return p, phase, reason

    def _rivals(self, candidates, tried, lead, profiles, reports):
        groups = batches._families(p for p in candidates if batches.strategy(p) not in tried)
        # If the optimistic relative compute differs greatly, defer without
        # claiming dominance. Distinct memory/FP8 capability or a larger
        # viable batch can still justify a challenger.
        choices = [self.representative(group) for group in groups.values()]
        # Replication is a real independent communication strategy. In
        # particular, a newly fitting narrow CE tile must get a turn rather
        # than be lost behind two memory-sharded representatives.
        replicas = [p for p in choices if p.mode=='ddp' and not p.probe_only
                    and len(p.cards)>=len(lead.cards) and lead.mode!='ddp']
        if replicas:
            return replicas
        tokens = (sum(self.sample[0]) if self.sample else
                  (getattr(self.args,'max_length',None) or 2048) *
                  (getattr(self.args,'gradient_accumulation',None) or 2*lead.replicas))
        small = (getattr(self.args,'global_batch_size',None) or 100) <= 2*len(lead.cards)
        if lead.mode!='single' and (tokens<=4096 or small):
            # Small updates can spend more time on collectives than useful
            # compute; a working single-device control is informative.
            singles=[p for p in choices if p.mode=='single' and not p.probe_only]
            if singles:
                return singles
        collective_failed = any(p.mode in ('ddp','cp','cp-fsdp2','fsdp2') and r['status']!='passed'
                                for p,r in zip(profiles,reports,strict=True))
        if collective_failed:
            serial = [p for p in choices if p.mode=='split' and not p.mp_pipeline]
            if serial:
                return serial
        return [p for p in choices if self.effort(p) <= 1.60*self.effort(lead)
                or batches._size(p) > batches._size(lead)
                or (p.float8_recipes and not lead.float8_recipes)]

    def _capacity(self,candidates,passing):
        if len(self.capacity_checked)>=2:
            return None
        frontiers = []
        # One actual larger-batch witness on each of the two measured
        # strategies. Do not infer that the short race decided capacity.
        for key,group in batches._families(candidates).items():
            if key in self.capacity_checked:
                continue
            family_pass = [p for p,_ in passing if batches.strategy(p)==key and batches._fixed(p)]
            if not family_pass:
                continue
            best_size = max(map(batches._size,family_pass))
            larger = [p for p in group if batches._fixed(p) and batches._size(p)>best_size]
            if not larger:
                continue
            maximum = max(map(batches._size,larger))
            boundary = [p for p in larger if batches._size(p)==maximum]
            frontiers.append((self.representative(boundary),maximum/best_size))
        if frontiers:
            p,_ = min(frontiers,key=lambda item:(item[0].probe_only,-item[1],self.order(item[0])))
            self.capacity_checked.add(batches.strategy(p))
            return p
        return None

    def _refinement(self, candidates, passing, reports, profiles):
        # The highest measured throughput, not the estimate, owns the next
        # adjustment. Try one informative axis, then reconsider.
        control = max(passing, key=lambda item:item[1]['tokens_per_second'])[0]
        family = batches.strategy(control)
        options = [p for p in candidates if batches.strategy(p) == family
                   and batches._grouping_useful(p, self.sample, True)]
        seen = [(p,r) for p,r in zip(profiles,reports,strict=True) if batches.strategy(p)==family]
        seen_backends = {_backend(p) for p,_ in seen}
        seen_group = {p.batches.packing for p,_ in seen if p.batches and p.batches.budget}
        axes = []
        fixed = [(p,r) for p,r in seen if batches._fixed(p) and r['status']=='passed']
        if len({batches._size(p) for p,_ in fixed})>1 and 'intermediate' not in self.refined_axes:
            smallest,largest = min(fixed,key=lambda x:batches._size(x[0])),max(fixed,key=lambda x:batches._size(x[0]))
            low,high = batches._size(smallest[0]),batches._size(largest[0])
            middle = [p for p in options if batches._fixed(p) and low<batches._size(p)<high
                      and batches._size(p) not in {batches._size(q) for q,_ in fixed}]
            if middle and largest[1]['tokens_per_second'] <= smallest[1]['tokens_per_second']*1.05:
                # Flat/slower boundary measurements make a midpoint much
                # more informative than more tiny variations around either.
                p=min(middle,key=lambda p:(abs(batches._size(p)**2-low*high),self.order(p)))
                self.refined_axes.add('intermediate')
                return p,'measured capacity boundary gave no gain; intermediate batch'
        # Allow one measured allocation failure of an optional capacity
        # challenger to reopen its safer CE/storage counterpart.
        if 'capacity rescue' not in self.refined_axes:
            failed = [p for p,r in zip(profiles,reports,strict=True)
                      if self.planned.get(id(p)) in ('capacity','refinement') and r['status'] in ('oom','insufficient_vram')]
            rescue = [p for p in candidates if id(p) in self.offered and any(
                batches.strategy(p)==batches.strategy(q) and p.batches==q.batches and
                _rescue_arm(p)!=_rescue_arm(q) for q in failed)]
            if rescue:
                self.refined_axes.add('capacity rescue')
                return batches.safe_candidate(rescue),'measured optional allocation failure; safer recipe'
        if 'ce' not in self.refined_axes and _backend(control)!='standard' and 'standard' not in seen_backends:
            standard = [p for p in options if _backend(p)=='standard'
                        and p.batches==control.batches and not p.probe_only]
            if standard:
                # A full-projection control can beat memory-saving chunked
                # CE even if it needs more recomputation. Do not replace that
                # genuine tradeoff by another similarly tiled kernel.
                self.refined_axes.add('ce')
                return min(standard,key=self.order),'standard CE versus measured memory-saving loss'
        if 'storage' not in self.refined_axes:
            cheaper = [p for p in options if p.batches==control.batches
                       and _active_storage(p)<_active_storage(control)]
            if cheaper:
                axes.append(('storage',min(cheaper,key=self.order)))
        if 'ce' not in self.refined_axes:
            alternate = [p for p in options if _backend(p) not in seen_backends]
            if alternate:
                axes.append(('ce',min(alternate,key=lambda p:(p.batches!=control.batches,self.order(p)))))
        if 'packing' not in self.refined_axes:
            packed = [p for p in options if not batches._fixed(p) and p.batches.packing not in seen_group]
            if packed:
                # Prefer packing only if the metadata suggests materially
                # fewer padded positions/launches, or its native path is new.
                packed = [p for p in packed if self.effort(p) < 1.05*self.effort(control)
                          or batches._special_path(p)]
                if packed:
                    axes.append(('packing',min(packed,key=self.order)))
        if 'kernel' not in self.refined_axes:
            special = [p for p in options if _static_path(p)!=_static_path(control)
                       and batches._special_path(p)]
            if special:
                axes.append(('kernel',min(special,key=self.order)))
        if not axes:
            return None
        # Rank distinct axes by capacity/work opportunity; do not enumerate
        # CE tile choices or a Cartesian product after one successful recipe.
        axis,p = min(axes,key=lambda item: (self.effort(item[1]),self.order(item[1])))
        self.refined_axes.add(axis)
        return p, f'measured leader: {axis} challenger'

    @staticmethod
    def _rescue_axes(p):
        grouping = p.batches.packing if p.batches and p.batches.budget else 'fixed'
        # These mechanisms can change whether the real worker fits or runs.
        # Optional menu permutations/tile widths are not separate axes.
        kernel = (p.required_attention, p.required_varlen_attention=='native', p.memory_probe)
        return {('ce',batches._ce_arm(p.linear_ce)),('storage',p.activation_checkpointing),
                ('packing',grouping),('kernel',kernel),('sharding',p.fsdp_policy,p.fsdp_prefetch_depth)}

    def kernel_challenger(self,layout,keys):
        key = (batches.strategy(layout),tuple(keys),layout.required_varlen_attention,layout.probe_only)
        if key in self.kernel_challenges:
            return False
        self.kernel_challenges.add(key)
        return True

    def _rescue(self,candidates,profiles,reports):
        groups = batches._families(candidates)
        attempted = batches._families(profiles)
        # One strongest safe-memory combination per failing family, not
        # one retry per CE/storage/cut permutation. If still no success,
        # advance only on an actual new execution axis.
        choices = []
        for family,group in groups.items():
            history = attempted.get(family,())
            if family not in self.safe_rescue_families:
                choices.append((batches.safe_candidate(group),True))
                continue
            exercised = set().union(*(self._rescue_axes(p) for p in history))
            different = [p for p in group if _rescue_arm(p) not in self.rescue_arms
                         and self._rescue_axes(p)-exercised]
            if different:
                p=min(different,key=lambda p:(p.probe_only,batches._size(p),-p.spare,
                                              -len(self._rescue_axes(p)-exercised),self.order(p)))
                choices.append((p,False))
        if choices:
            p,safe=min(choices,key=lambda item:(not item[1],self.order(item[0])))
            if safe:
                self.safe_rescue_families.add(batches.strategy(p))
            return p
        return None

    def next(self, profiles, reports):
        candidates = self.candidates()
        passing = [(p,r) for p,r in zip(profiles,reports,strict=True)
                   if r['status']=='passed' and not r.get('screening_only')]
        tried = {batches.strategy(p) for p in profiles}
        if not passing:
            # After a fresh-control failure restart the success search, not
            # a stale fixed attempt count.
            if self.had_pass:
                self.rivals = self.refinements = 0
                self.refined_axes.clear()
                self.capacity_checked.clear()
                self.had_pass = False
            groups = batches._families(p for p in candidates if batches.strategy(p) not in tried)
            if groups:
                representatives = list(map(self.representative,groups.values()))
                if profiles and profiles[-1].mode in ('ddp','cp','cp-fsdp2','fsdp2') and reports[-1]['status']!='passed':
                    # After actual collective failure prioritize an unused
                    # non-collective execution path if one can fit.
                    serial=[p for p in representatives if p.mode=='split' and not p.mp_pipeline]
                    if serial:
                        representatives=serial
                p = min(representatives,key=self.order)
                return self.admit(p,'initial' if not reports else 'rescue','untried hardware strategy')
            if p := self._rescue(candidates,profiles,reports):
                return self.admit(p,'rescue','no recipe has passed; independent memory path')
            restored = self.shortlist.fallback(self.sample)
            if restored is not None:
                return self.admit(restored,'rescue','no recipe has passed; held dominance backup')
            return None

        self.had_pass = True
        lead = max(passing,key=lambda item:item[1]['tokens_per_second'])[0]
        passed_families = {batches.strategy(p) for p,_ in passing}
        if len(passed_families)<2 and self.rivals<2:
            rivals = self._rivals(candidates,tried,lead,profiles,reports)
            if rivals:
                self.rivals += 1
                return self.admit(min(rivals,key=self.order),'initial','credible competing hardware strategy')

        # Weak measured replication scaling is evidence, not merely an
        # estimated preference. Give one genuinely restored layout a turn.
        if self.rivals<2:
            reopened = [p for p in candidates if batches.strategy(p) not in tried
                        and 'replication gain not confirmed' in self.shortlist.restored.get(id(p),'')]
            if reopened:
                self.rivals += 1
                return self.admit(min(reopened,key=self.order),'rescue','measured replica scaling not confirmed')

        # Explicitly requested comparison flags are additional intentional
        # trials, not part of the default quick optional refinement allowance.
        observed = {_backend(p) for p in profiles}
        for backend in self.shortlist.requested_ce:
            if backend not in observed:
                options = [p for p in candidates if _backend(p)==backend]
                if options:
                    p = min(options,key=lambda p:(batches.strategy(p)!=batches.strategy(lead),
                                                  p.batches!=lead.batches,self.order(p)))
                    return self.admit(p,'refinement','explicit CE comparison')
        if getattr(self.args,'token_budget',None) and getattr(self.args,'packing',None) is None:
            grouping = {p.batches.packing for p in profiles if p.batches and p.batches.budget
                        and batches.strategy(p)==batches.strategy(lead)}
            options = [p for p in candidates if p.batches and p.batches.budget
                       and batches.strategy(p)==batches.strategy(lead) and p.batches.packing not in grouping]
            if options:
                return self.admit(min(options,key=self.order),'refinement','explicit token budget: alternate grouping')
        if p := self._capacity(candidates,passing):
            return self.admit(p,'capacity','larger feasible matched capacity on measured strategy')
        if self.refinements<1:
            if option := self._refinement(candidates,passing,reports,profiles):
                p,reason = option
                self.refinements += 1
                return self.admit(p,'refinement',reason)
        return None

    def report(self, completed):
        return dict(policy='quick', exhaustive=False,
                    reason=('safe measured recommendation; further candidate and runtime comparisons deferred'
                            if completed else 'no completed safe measured recommendation'),
                    optional_recipe_refinements=self.refinements, capacity_witnesses=len(self.capacity_checked),
                    rival_trials=self.rivals)
