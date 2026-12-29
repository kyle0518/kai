"""Execute individual arms, keeping per-run state out of the recipe and worker."""
from dataclasses import dataclass, field
from typing import Callable

from . import budget, display, lastkv
from .evidence import compare, validate
from .experiment import Experiment
from .request import Arm, launch, payload_for
from .workload import padded_positions, same_groups


@dataclass
class Runner:
    experiment: Experiment
    report: dict
    worker: Callable
    clock: Callable[[], float]
    snapshot: str | None
    results: dict = field(default_factory=dict, init=False)
    failures: list[str] = field(default_factory=list, init=False)
    workloads: dict = field(default_factory=dict, init=False)
    arms: dict[str, Arm] = field(default_factory=dict, init=False)
    costs: list[float] = field(default_factory=list, init=False)
    full_controls: set[str] = field(default_factory=set, init=False)
    reuse_snapshot: bool = field(default=False, init=False)
    gdn_mode: str = field(init=False)

    def __post_init__(self):
        self.gdn_mode = getattr(self.experiment.args, 'gdn_kernels', 'auto')

    def remaining(self):
        return self.experiment.deadline - self.clock()

    def skip(self, name, reason):
        self.report['runs'].append(dict(name=name, status='skipped', reason=reason))
        print(f'  {name} SKIP | {reason}', flush=True)

    def best_pair(self):
        wins = [r for name, r in self.results.items() if name == r['name']
                and r.get('comparison', {}).get('verdict') == 'FASTER']
        if wins:
            # A large gain against a slow intermediate control can still be slow overall.
            winner = max(wins, key=lambda r: r['tokens_per_second'])
            return winner, self.results[winner['control']]

    def trial(self, name, control, *, optional=False, **options):
        options.setdefault('policy', dict(backend='chunked', chunk_size=self.experiment.args.chunk_size))
        return self.run(name, control, Arm(**options), optional=optional)

    def run(self, name, control, arm, *, repeat=False, optional=False):
        if control and control not in self.results:
            return self.skip(name, 'no completed control')
        exp = self.experiment
        deadline, remaining, reason = budget.launch_window(
            exp, arm, self.costs, self.best_pair(), repeat=repeat, now=self.clock(), optional=optional)
        if reason:
            return self.skip(name, reason)
        spec = arm.workload(exp)
        if not all(spec['ranks']):
            return self.skip(name, 'too few groups to supply all ranks')
        if arm.packed and arm.grouped and padded_positions(spec) == spec['effective_tokens']:
            return self.skip(name, 'no padding in the physical-budget groups')
        if exp.focus != 'combo' and (arm.grouped or arm.bucket) and not arm.packed and not repeat:
            prior = self.workloads[control]
            if same_groups(spec, prior):
                self.results[name] = self.results[control]
                self.workloads[name] = spec
                return self.skip(name, 'identical groups, reusing the control')
            estimate = budget.padded_estimate(self.results[control], prior, spec)
            if remaining < estimate:
                return self.skip(name, f'padded run estimate {estimate:.1f}s exceeds {remaining:.1f}s available')
        if not repeat:
            self.arms[name] = arm
        payload = payload_for(exp, arm, name, spec, deadline=deadline, gdn_mode=self.gdn_mode,
                              snapshot=self.snapshot, reuse_snapshot=self.reuse_snapshot)
        if (payload.get('quick_verify') and control and not repeat and name not in self.full_controls
                and arm.fp8 == 'off'):
            ref = self.results[control]
            if len(ref['step_seconds']) == exp.args.repeats and ref.get('quick_verify'):
                payload['screen_reference'] = ref['step_seconds']
        row = launch(self.worker, self.clock, exp, arm, spec, payload, name=name, control=control, remaining=remaining)
        packed_gdn = exp.focus == 'packed-gdn'
        if (row.get('timeout_phase') == 'gdn_probe' and self.gdn_mode == 'auto'
                and not packed_gdn and not self.results and not repeat and self.remaining() > 1):
            # Retry before the first completed measurement only, then pin the fallback.
            self.report['runs'].append(dict(row, name=name + '-gdn-probe'))
            self.gdn_mode = 'off'
            self.report['gdn_fallback'] = row['error']
            print('  TIMEOUT | ' + row['error'], flush=True)
            print('  Retrying with PyTorch GDN for all trials. Native GDN will be skipped.', flush=True)
            print('  To repeat this backend without probing, use --gdn-kernels off.', flush=True)
            return self.run(name, control, arm, optional=optional)
        if packed_gdn and row['status'] == 'passed':
            expected = 'native' if arm.gdn == 'auto' else 'segmented'
            actual = (row.get('varlen') or {}).get('gdn', {}).get('backend')
            if actual != expected or set(row.get('gdn_dispatch', ())) != {'fla+causal-conv1d'}:
                row.update(status='failed', error=f'Expected FLA with {expected} packed GDN, got {actual}')
        self.report['runs'].append(row)
        if row['status'] != 'passed':
            reason = row.get('error') if row['status'] == 'timeout' else row.get('detail') or row.get('error')
            print(f"  {row['status'].upper()} | {reason}", flush=True)
            if row.get('compile'):
                from ..compilation import describe
                print('  ' + describe(row['compile']), flush=True)
            if name == 'gdn' and row['status'] == 'timeout' and not packed_gdn:
                print('  To isolate native packed GDN, use kai verify --focus packed-gdn.', flush=True)
            if row['status'] not in ('oom', 'timeout', 'fallback'):
                self.failures.append(name)
            return
        display.worker_result(row, payload)
        if row.get('snapshot_status') == 'saved':
            self.reuse_snapshot = True
        self.costs.append(budget.cost(row))
        return self.record(row, spec, arm, repeat)

    def record(self, row, spec, arm, repeat):
        """Only numerically matched rows can serve as controls in same-model trials."""
        exp = self.experiment
        name, control = row['name'], row['control']
        if exp.focus in ('combo', 'float8', 'lastkv'):
            # These comparisons have separate criteria for drift or changed architectures.
            if exp.focus == 'lastkv' and (error := lastkv.record(row)):
                row.update(status='failed', error=error)
                self.failures.append(name)
                print('  FAILED | ' + error, flush=True)
                return
            self.results[name] = row
            return row
        ref = self.results[control] if control else row
        display.resources(row, ref, 'compile' if arm.compile_mode != 'off' else exp.focus, arm.compile_mode)
        native_control = set(ref.get('gdn_dispatch', ())) == {'fla+causal-conv1d'}
        if arm.reference_gdn and set(row.get('gdn_dispatch', ())) != {'torch'}:
            row.update(status='failed', error='PyTorch GDN control did not run the requested reference kernels')
            self.failures.append(name)
            print('  FAILED | ' + row['error'], flush=True)
            return
        if (not (native_control and arm.reference_gdn)
                and set(ref.get('gdn_dispatch', ())) != set(row.get('gdn_dispatch', ()))):
            row.update(status='skipped', reason='GDN backend differs from control')
            print('  SKIP | ' + row['reason'], flush=True)
            return
        try:
            info = row.get('compile') or {}
            if arm.compile_mode != 'off' and info.get('strategy') == 'tensor-regions' and (
                    not info.get('stable') or not info.get('coverage_verified')):
                raise ValueError('unverified timed compile coverage')
            if getattr(exp.args, 'sweep', False):
                validate(row, self.report)
                if row['cuda_indices'] != ref['cuda_indices']:
                    raise ValueError('unmatched device placement')
                info = row.get('compile') or {}
                if arm.compile_mode != 'off' and (info.get('mode') != arm.compile_mode or not info.get('graphs')):
                    raise ValueError('missing compiled graphs')
                from ..activations import offload_enabled
                if offload_enabled(arm.checkpointing) and not row.get('offloaded_bytes'):
                    raise ValueError('no saved activations were offloaded')
                if ref.get('stage_ends') != row.get('stage_ends'):
                    raise ValueError('unmatched MP cuts')
                if arm.packed:
                    for kind in ('attention', 'gdn'):
                        requested = 'native' if getattr(arm, kind) in ('auto', 'native') else 'segmented'
                        if (row.get('varlen') or {}).get(kind, {}).get('backend') != requested:
                            raise ValueError(f'missing {requested} packed {kind} evidence')
                if arm.fp8 != 'off':
                    # FP8 changes numeric precision. Measure speed and drift
                    # against the fixed BF16 control, not same-precision parity.
                    from .float8 import compare_cost
                    stats = compare_cost(dict(self.report, float8=arm.fp8), ref, row)
                    row['cost_comparison'] = stats
                    print(f"  FP8 drift (not parity) | speed {stats['speed_delta']:+.1%} | "
                          f"loss Δ {stats['loss_abs']:.3g} | gradient rel-L2 {stats['gradient_rel_l2']:.3g}",
                          flush=True)
                    return row
            check = row['comparison'] = compare(ref, row, exp.precision)
        except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
            self.failures.append(name)
            row.update(status='mismatch', error=str(exc))
            print(f'  MISMATCH | {exc}', flush=True)
            return
        if arm.compile_mode != 'off' and control and not repeat and check['parity']:
            from .evidence import compile_payback
            steps = row['break_even_updates'] = compile_payback(ref, row, check)
            print('  Estimated break-even | ' + ('not established by a material speed gain' if steps is None
                                                  else f'{steps} timed updates (provisional)'), flush=True)
        if not control and check['parity']:
            check['verdict'] = 'REFERENCE'
        if not check['parity']:
            self.failures.append(name)
            row['status'] = 'mismatch'
        elif not repeat:
            self.results[name] = row
            self.workloads[name] = spec
        if exp.focus != 'packed-gdn' and control and check['parity'] and exp.baseline in self.results:
            baseline = compare(self.results[exp.baseline], row, exp.precision)
            if baseline['parity']:
                row['vs_' + exp.baseline] = baseline['speed_delta']
        display.comparison(row, arm.packed)
        return row

    def recheck(self):
        """Repeat the fastest winning pair in reverse order, without reusing groups."""
        pair = self.best_pair()
        if not pair:
            return
        winner, base = pair
        if self.remaining() < sum(map(budget.cost, pair)):
            return self.skip('recheck', 'insufficient time for a second pair')
        again = self.run('repeat-candidate', winner['name'], self.arms[winner['name']], repeat=True)
        if not again or not again['comparison']['parity']:
            return
        control = self.run('repeat-control', base['name'], self.arms[base['name']], repeat=True)
        if not control or not control['comparison']['parity']:
            return
        second = compare(control, again, self.experiment.precision)
        winner['recheck'] = second
        print(f"Reverse pair | {winner['name']} vs {base['name']} | "
              f"{second['speed_delta']:+.1%} | {second['verdict']}", flush=True)
        if not second['parity']:
            self.failures.append(winner['name'])
            winner['comparison']['verdict'] = 'MISMATCH'
        else:
            winner['comparison']['verdict'] = 'CONFIRMED' if second['verdict'] == 'FASTER' else 'INCONCLUSIVE'
        if 'break_even_updates' in winner and winner['comparison']['verdict'] != 'CONFIRMED':
            winner['break_even_updates'] = None
            print('  Compile break-even not established after the reverse pair.', flush=True)
