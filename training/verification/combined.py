"""One removal at a time on a fixed model, workload and placement."""
from .evidence import pair, validate


def _print_summary(report):
    print('\nCombined ablation | positive = faster or less VRAM with the feature enabled')
    print('Feature             On tok/s   Off tok/s      Speed   Peak saved    Result')
    for item in report['effects']:
        label = item['feature']
        if not item.get('parity'):
            print(f"{label:<18} {'-':>9} {'-':>11} {'-':>10} {'-':>12}    {item['verdict']}")
            continue
        saved = '-' if item['peak_saving'] is None else f"{item['peak_saving']:+.1%}"
        print(f"{label:<18} {item['on_tokens_per_second']:>9.1f} {item['off_tokens_per_second']:>11.1f} "
              f"{item['speed_delta']:>+10.1%} {saved:>12}    {item['verdict']}")
    print(f"Coverage | {report['matched']}/{len(report['effects'])} matched | "
          "overall compares the whole recipe against defaults | individual effects do not add up")
    print('CONFIRMED and HARMFUL require the same result in reverse order. Other speed calls are provisional.')


def measure(report, recipe, controls, trial, skip, failures, cost, remaining):
    """Run the combined configuration once, then change only the named feature."""
    from .evidence import compile_payback
    from ..plan_search import label

    report.update(recipe=recipe, controls=controls, effects=[])
    print(f"Combined | CE {label(recipe['policy'])} | checkpoint {recipe['checkpointing']} | "
          f"compile {recipe['compile_mode']} | H2D {recipe['h2d']} | attention {recipe['dense_attention']} | "
          f"ops {recipe['fused_ops']} | tests {', '.join(controls)}", flush=True)
    precision = report['precision']

    def mismatch(name, reason):
        if name not in failures:
            failures.append(name)
        print(f'  MISMATCH | {name} | {reason}', flush=True)

    def run(name, options):
        row = trial(name, None, **options)
        if not row:
            return
        try:
            validate(row, report)
            info = row.get('compile') or {}
            if options['compile_mode'] != 'off' and (info.get('mode') != options['compile_mode']
                                                     or not info.get('graphs')):
                raise ValueError('missing compiled graphs')
            if options['compile_mode'] != 'off' and info.get('strategy') == 'tensor-regions' and (
                    not info.get('stable') or not info.get('coverage_verified')):
                raise ValueError('unverified timed compile coverage')
        except (KeyError, ValueError, TypeError) as error:
            row.update(status='mismatch', error=str(error))
            mismatch(name, error)
            return
        peak = ', '.join(f'{v / 2**30:.2f}' for v in row['measured_peak_bytes']) or 'n/a'
        from ..compilation import describe
        extra = ' | ' + describe(info) if info else ''
        if allocated := row.get('post_warmup_allocated_bytes'):
            extra += ' | after warmup incl. grads GiB [' + ', '.join(f'{n / 2**30:.2f}' for n in allocated) + ']'
        print(f"  {row['tokens_per_second']:.1f} supervised tok/s | peak GiB [{peak}] "
              f"| warmup {row['warmup_seconds']:.2f}s{extra}", flush=True)
        return row

    full = run('combined', recipe)
    if not full and report['runs'][-1].get('status') == 'oom':
        print('  Combined run needs more VRAM. For fixed synthetic tests, omit --parallelism and '
              '--max-length to size the entire comparison, or use shorter inputs.', flush=True)
    repeatable = []
    for feature, options in controls.items():
        name = 'all-off' if feature == 'overall' else 'without-' + feature
        effect = dict(feature=feature, enabled='combined', control=name)
        report['effects'].append(effect)
        if not full:
            skip(name, 'no completed combined run')
            effect.update(verdict='UNMEASURED')
            continue
        control = run(name, options)
        if not control:
            last = report['runs'][-1]
            effect.update(verdict=last['status'].upper(), reason=last.get('reason') or last.get('error'))
            continue
        regrouped = options['packed'] != recipe['packed']
        if regrouped:
            effect['comparison_scope'] = 'same examples and physical budget; grouping may differ'
        try:
            change = pair(control, full, precision, regrouped=regrouped)
        except ValueError as error:
            effect.update(verdict='MISMATCH', reason=str(error))
            mismatch(name, error)
            continue
        effect.update(change, on_tokens_per_second=full['tokens_per_second'],
                      off_tokens_per_second=control['tokens_per_second'])
        print(f"  With {feature} | {change['verdict']} {change['speed_delta']:+.1%} | "
              f"loss Δ {change['loss_abs']:.3g} | gradient sample rel-L2 {change['gradient_rel_l2']:.3g}", flush=True)
        if feature == 'compile':
            steps = effect['break_even_updates'] = compile_payback(control, full, change)
            print('  Compile break-even | ' + ('not established by a material speed gain' if steps is None
                                                else f'{steps} updates (provisional)'), flush=True)
        if change['verdict'] in ('FASTER', 'SLOWER'):
            repeatable.append((effect, control))

    # Recheck one strong marginal effect, including a potential regression.
    # Both new arms must also agree numerically with their original measurements.
    if repeatable and not failures:
        ranked = sorted(repeatable, key=lambda pair: (pair[0]['feature'] == 'overall', -abs(pair[0]['speed_delta'])))
        for effect, control in ranked:
            if remaining() < 1.05 * (cost(full) + cost(control)):
                continue
            feature = effect['feature']
            print(f'Reverse pair | {feature} off then on', flush=True)
            off = run('repeat-' + effect['control'], controls[feature])
            on = run('repeat-combined', recipe) if off else None
            if on:
                try:
                    pair(control, off, precision)
                    pair(full, on, precision)
                    second = pair(off, on, precision, regrouped=controls[feature]['packed'] != recipe['packed'])
                    effect['recheck'] = second
                    if second['verdict'] == effect['verdict']:
                        effect['verdict'] = 'CONFIRMED' if second['verdict'] == 'FASTER' else 'HARMFUL'
                    else:
                        effect['verdict'] = 'INCONCLUSIVE'
                    print(f"  Reverse | {second['speed_delta']:+.1%} | {second['verdict']}", flush=True)
                except ValueError as error:
                    effect.update(verdict='MISMATCH', parity=False, reason=str(error))
                    mismatch('repeat-' + feature, error)
                if 'break_even_updates' in effect and effect['verdict'] != 'CONFIRMED':
                    effect['break_even_updates'] = None
                    print('  Compile break-even not established after the reverse pair.', flush=True)
            break
        else:
            skip('recheck', 'insufficient time for two more runs')

    for row in report['runs']:
        from .evidence import strip_samples
        strip_samples(row)
    matched = sum(bool(e.get('parity')) for e in report['effects'])
    report.update(matched=matched, failed=failures, ok=not failures and matched > 0)
    from .benefits import print_summary
    print_summary(report)
    _print_summary(report)
    if failures:
        print('Verification failed | ' + ', '.join(failures))
    elif not matched:
        print('Insufficient evidence | no complete matched pair')
