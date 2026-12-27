"""Interpret LastKV evidence without requiring parity across different architectures."""
import math
from time import perf_counter


def record(row):
    gradients = row.pop('gradients', [])
    if (not gradients or not all(map(math.isfinite, gradients))
            or not math.isfinite(row['first_loss']) or not math.isfinite(row['first_grad_norm'])
            or row['first_grad_norm'] <= 0):
        return 'Missing, zero or non-finite warmup gradients or non-finite loss'
    gate = ''
    if row['name'] == 'lastkv':
        norm = row.get('gate_grad_norm', 0)
        if not row.get('gated_layers') or not math.isfinite(norm) or norm <= 0:
            return 'No measured LastKV blending gradient'
        gate = f" | gate grad norm {norm:.3g} ({row['gated_layers']} layers)"
        norms = row.get('history_grad_norms', {})
        if not {'key', 'value'} <= norms.keys() or not all(math.isfinite(v) and v > 0 for v in norms.values()):
            return 'Missing or non-finite cross-chunk gradients'
        print('  First boundary gradients | ' + ' | '.join(f'{k} {v:.3g}' for k, v in sorted(norms.items())))

    def gib(field):
        peak = max(row.get(field, ()), default=0)
        return f'{peak / 2**30:.2f} GiB' if peak else 'n/a'

    print(f"  {row['name']} | {row['tokens_per_second']:.1f} supervised tok/s | "
          f"training peak {gib('measured_peak_bytes')} | startup peak {gib('startup_peak_bytes')} | "
          f"first loss {row['first_loss']:.5f} | grad norm {row['first_grad_norm']:.3g}{gate}", flush=True)
    if cache := row.get('eval_cache'):
        print(f"  Eval Full Attention KV | {cache['tokens']:,} tokens | {cache['kv_bytes']:,} bytes")
    elif error := row.get('eval_cache_error'):
        print('  Eval cache unavailable | ' + error)


def finish(report, results, failures, started, gdn_mode):
    from ..planning.timing import compare_speed

    control_name = report.get('lastkv_control', 'dense')
    control, candidate = results.get(control_name), results.get('lastkv')
    reason = None
    if not control or not candidate:
        reason = 'incomplete pair'
    elif set(control.get('gdn_dispatch', ())) != set(candidate.get('gdn_dispatch', ())):
        reason = 'different GDN backends'
    elif any(control[k] != candidate[k] for k in ('effective_tokens', 'supervised_tokens', 'policy', 'cuda_indices')):
        reason = 'different workload or CE'
    elif report['cuda_indices'] and not all(r['measured_peak_bytes'] for r in (control, candidate)):
        reason = 'missing training peak'
    if reason:
        print(f'No LastKV cost comparison | {reason}')
        report['inconclusive'] = reason
    else:
        timing = report['cost_comparison'] = compare_speed(control, candidate)
        saving = timing['peak_saving']
        memory = f'{saving:+.1%}' if saving is not None else 'n/a'
        print(f"LastKV vs {control_name} | speed {timing['speed_delta']:+.1%} ({timing['verdict']}) | "
              f"training peak saved {memory} | {candidate['supervised_tokens']:,} supervised tokens/update")
        base_kv, new_kv = control.get('eval_cache'), candidate.get('eval_cache')
        if base_kv and new_kv and base_kv['tokens'] == new_kv['tokens']:
            saving = report['eval_kv_saving'] = 1 - new_kv['kv_bytes'] / base_kv['kv_bytes']
            print(f"Eval Full Attention KV saved {saving:+.1%} at {base_kv['tokens']:,} tokens "
                  "(chunk boundary, excludes GDN, model weights and training activations)")
    report.update(ok=not failures and not reason, failed=failures, gdn_kernels=gdn_mode,
                  elapsed_seconds=perf_counter() - started)
    print(f"Elapsed {report['elapsed_seconds']:.1f}s | cost only. Compare trained checkpoints on held-out long text "
          "to assess quality.")
    return report
