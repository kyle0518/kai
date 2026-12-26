"""Run isolated, matched training updates on the target machine. No model weights required."""
import argparse
import json
import math
import os
from pathlib import Path
import random
from statistics import median
from time import perf_counter
from types import SimpleNamespace


def sample_gradients(model):
    """Sample post-clipping gradients on warmup only. Report full pre-clip norm separately."""
    import torch

    pieces = []
    for param in model.parameters():
        if param.grad is None or not param.numel():
            continue
        flat = param.grad.detach().flatten()
        pieces.append(flat[::max(1, flat.numel() // 16)][:16].float())
    if not pieces:
        raise RuntimeError('Missing gradients after the verification update')
    return torch.cat(pieces).cpu().tolist()


def compare(reference, candidate, precision):
    a, b = reference['gradients'], candidate['gradients']
    if len(a) != len(b) or not a:
        raise ValueError('Gradient samples have different shapes or are empty')
    denominator = math.sqrt(sum(x*x for x in a))
    if not denominator or not reference['first_grad_norm']:
        raise ValueError('Reference gradients are empty or zero')
    grad_error = math.sqrt(sum((x-y)**2 for x, y in zip(a, b))) / denominator
    norm_error = abs(candidate['first_grad_norm'] / reference['first_grad_norm'] - 1)
    loss_error = abs(candidate['first_loss'] - reference['first_loss'])
    loss_tol, grad_tol = ((1e-4, 1e-3) if precision == 'off' else (0.03, 0.08))
    speed = candidate['tokens_per_second'] / reference['tokens_per_second'] - 1
    peaks = candidate['measured_peak_bytes']
    base = reference['measured_peak_bytes']
    saving = 1 - max(peaks) / max(base) if base and peaks else None
    same = all(candidate[k] == reference[k] for k in ('effective_tokens', 'supervised_tokens'))
    ok = same and loss_error <= loss_tol and max(grad_error, norm_error) <= grad_tol
    times = candidate['step_seconds']
    jitter = median(abs(x - median(times)) for x in times) / median(times)
    ref_times = reference['step_seconds']
    noise = max(jitter, median(abs(x - median(ref_times)) for x in ref_times) / median(ref_times))
    threshold = max(.05, 2 * noise)
    # Require a consistent direction in at least four of five matched steps.
    ratios = [a / b - 1 for a, b in zip(ref_times, times, strict=True)]
    votes = math.ceil(.8 * len(ratios))
    faster = speed > threshold and sum(r > .02 for r in ratios) >= votes
    slower = speed < -threshold and sum(r < -.02 for r in ratios) >= votes
    verdict = ('MISMATCH' if not ok else 'NOISY' if noise > .1 else
               'FASTER' if faster else 'SLOWER' if slower else
               'INCONCLUSIVE' if abs(speed) > .05 else 'SIMILAR')
    return dict(verdict=verdict, parity=ok, loss_abs=loss_error, gradient_rel_l2=grad_error,
                norm_relative_error=norm_error, loss_limit=loss_tol, gradient_limit=grad_tol,
                speed_delta=speed, peak_saving=saving, relative_mad=noise)


def shapes(args, revision):
    from .plan_training import batching_lengths

    if args.data:
        lengths, supervised = batching_lengths(args, revision)
        indices = random.Random(42).sample(range(len(lengths)), min(len(lengths), args.examples))
        return [[i, lengths[j], supervised[j]] for i, j in enumerate(indices)]
    result = []
    for i in range(args.examples):
        length = max(4, args.max_length * (4, 3, 1, 2)[i % 4] // 4)
        result.append([i, length, length - 1 if args.stage == 'cpt' else length // 2])
    return result


def spec_for(rows, world, packed, budget, prepared, *, grouped=False):
    from .variable import pack_indices

    groups = (pack_indices([n - 1 for _, n, _ in rows], budget) if packed or grouped else
              [list(range(i, min(i+2, len(rows)))) for i in range(0, len(rows), 2)])
    batches = [[rows[i] for i in batch] for batch in groups]
    return dict(kind='prepared-lengths' if prepared else 'ragged-synthetic',
                packing='bfd' if packed else 'off', token_budget=budget if packed or grouped else None,
                ranks=[batches[i::world] for i in range(world)], examples=len(rows),
                effective_tokens=sum(n - 1 for _, n, _ in rows), supervised_tokens=sum(t for _, _, t in rows))


def run(args, torch):
    from . import execution, plan_benchmark, plan_training, qwen
    from kai_model import ce

    cpu = args.device == 'cpu'
    count = 1 if cpu else torch.cuda.device_count()
    if not count:
        raise ValueError('No CUDA GPUs visible. Run kai doctor on the GPU host.')
    if args.parallelism == 'ddp' and count < 2:
        raise ValueError('DDP verification needs at least two visible GPUs')
    worlds = [1]
    if args.parallelism != 'single' and count > 1:
        worlds.append(min(args.nproc or 2, count))
    if args.nproc and (args.nproc > count or args.nproc < 2 or len(worlds) == 1):
        raise ValueError('--nproc must select 2 or more visible GPUs for DDP')
    precision = args.mixed_precision
    if precision == 'auto':
        precision = ('bf16' if not cpu and all(torch.cuda.get_device_capability(i)[0] >= 8
                                                for i in range(max(worlds))) else 'off')
    if cpu and precision != 'off':
        raise ValueError('CPU verification requires FP32')
    revision = plan_training.model_revision(args.model, args.revision)
    config = qwen.config_for_model(args.model, revision)
    if args.max_length > config.max_position_embeddings:
        raise ValueError('Requested length exceeds the model context')
    rows = shapes(args, revision)
    budget = args.token_budget or args.max_length * 5 // 4
    if not rows:
        raise ValueError('No training rows available')
    report = dict(model=args.model, revision=revision, stage=args.stage, precision=precision,
                  torch=str(torch.__version__), cuda=torch.version.cuda,
                  devices=['cpu'] if cpu else [torch.cuda.get_device_name(i) for i in range(max(worlds))],
                  shapes='prepared lengths' if args.data else 'synthetic mixed lengths', seed=319,
                  samples=args.repeats, warmup=1, runs=[])
    print(f"KAI verify | {args.model} | {args.stage} | {precision} | {report['devices']}")
    print(f"{report['shapes']} | random weights & token IDs | {len(rows)} examples/update | "
          f"1 warmup + {args.repeats} timed updates | no timing cache", flush=True)
    report.update(budget_seconds=args.budget_seconds, examples=len(rows),
                  max_length=args.max_length, chunk_size=args.chunk_size, optimizer=args.optimizer)
    print(f"Budget {args.budget_seconds}s including setup | only matched, correct updates are compared",
          flush=True)
    end_by = args.started + args.budget_seconds
    chunk = dict(backend='chunked', chunk_size=args.chunk_size)
    standard = dict(backend='standard')
    results = {}
    costs = []
    failures = []
    controls = {}

    def skip(name, reason):
        report['runs'].append(dict(name=name, status='skipped', reason=reason))
        print(f'  {name} SKIP | {reason}', flush=True)

    def trial(name, control, *, policy=chunk, world=1, grouped=False, packed=False,
              attention='segmented', gdn='segmented', repeat=False):
        remaining = end_by - perf_counter()
        minimum = min(costs) * .85 if costs else 0
        if remaining < max(1, minimum):
            return skip(name, 'insufficient remaining budget')
        if control and control not in results:
            return skip(name, 'no completed control')
        mode = 'single' if world == 1 else 'ddp'
        layout = SimpleNamespace(mode=mode, cards=list(range(world)))
        visible = '' if cpu else plan_training.selected_visibility(
            tuple(range(world)), count, os.environ.get('CUDA_VISIBLE_DEVICES'))
        spec = spec_for(rows, world, packed, budget, bool(args.data), grouped=grouped)
        if grouped and not packed and spec['ranks'] == controls.get(control, {}).get('ranks'):
            results[name] = results[control]
            controls[name] = spec
            return skip(name, 'identical groups, reusing the control')
        payload = dict(stage=args.stage, model=args.model, config=config.to_dict(), architecture='dense',
                       optimizer=args.optimizer, mode=mode, device=args.device, mixed_precision=precision,
                       tf32=False, batch_size=2, max_length=args.max_length, linear_ce=policy,
                       microbatches=max(map(len, spec['ranks'])), samples=args.repeats,
                       varlen_attention=attention, varlen_gdn=gdn, workload=spec, verify=True,
                       end_by=end_by)
        print(f'{name:<20} vs {control or "base":<16} | {remaining:.0f}s left', flush=True)
        started = perf_counter()
        row = plan_benchmark.worker_command(layout, visible, payload=payload, timeout=args.timeout,
                                             startup_timeout=args.timeout)
        row.update(name=name, control=control, policy=policy, world=world, token_budget=spec['token_budget'],
                   elapsed_seconds=perf_counter()-started)
        report['runs'].append(row)
        if row['status'] != 'passed':
            print(f"  {row['status'].upper()} | {row.get('detail') or row.get('error')}", flush=True)
            if row['status'] not in ('oom', 'timeout'):
                failures.append(name)
            return
        costs.append(row['elapsed_seconds'])
        if not repeat:
            results[name] = row
            controls[name] = spec
        ref = results[control] if control else row
        check = row['comparison'] = compare(ref, row, precision)
        if not control:
            check['verdict'] = 'REFERENCE'
        if not check['parity']:
            failures.append(name)
            if not repeat:
                results.pop(name, None)
        if packed:
            print('  ' + execution.describe(row['varlen']), flush=True)
            if name in ('attention', 'gdn') and row['varlen'][name]['backend'] != 'native' and check['parity']:
                check['verdict'] = 'FALLBACK'
        peaks = ', '.join(f'{b / 2**30:.2f}' for b in row['measured_peak_bytes']) or 'n/a'
        memory = '' if check['peak_saving'] is None else f" saved {check['peak_saving']:+.1%}"
        print(f"  {check['verdict']} | {row['tokens_per_second']:,.1f} supervised tok/s "
              f"({check['speed_delta']:+.1%}) | {row['effective_tokens_per_second']:,.1f} valid tok/s "
              f"| peak GiB [{peaks}]{memory} | loss Δ {check['loss_abs']:.3g} "
              f"| gradient sample rel-L2 {check['gradient_rel_l2']:.3g}", flush=True)
        return row

    trial('standard', None, policy=standard)
    trial('chunked', 'standard' if 'standard' in results else None)
    trial('bfd-padded', 'chunked', grouped=True)
    trial('padding-free', 'bfd-padded', packed=True)
    if len(worlds) > 1:
        trial('ddp', 'chunked', world=max(worlds))
    if args.fused:
        avail = ce.fused_availability()
        if not avail['installed'] or cpu or precision == 'fp16':
            skip('fused', 'Liger requires CUDA and BF16 or FP32')
        else:
            trial('fused', 'standard' if 'standard' in results else 'chunked',
                  policy=dict(backend='fused', liger_version=avail['version']))
    # The native probes run before each worker loads timed updates. A
    # capability miss is never evidence for a kernel speedup.
    if cpu or precision == 'off':
        skip('attention', 'FlashAttention requires CUDA FP16/BF16')
    else:
        trial('attention', 'padding-free', packed=True, attention='auto')
    if cpu:
        skip('gdn', 'native packed GDN requires CUDA')
    else:
        trial('gdn', 'padding-free', packed=True, gdn='auto')
    if all(key in results and results[key]['varlen'][key]['backend'] == 'native'
           for key in ('attention', 'gdn')):
        trial('both', 'attention', packed=True, attention='native', gdn='native')

    # Re-measure the control after the largest apparent win. This catches
    # thermal drift and warm-cache effects while bounding the extra GPU cost.
    wins = [r for name, r in results.items() if name == r['name']
            and r['comparison']['verdict'] == 'FASTER']
    if wins:
        winner = max(wins, key=lambda r: r['comparison']['speed_delta'])
        base = results[winner['control']]
        spec = controls[winner['control']]
        repeat = trial('recheck', base['name'], policy=base['policy'], world=base['world'],
                       grouped=spec['token_budget'] is not None, packed=spec['packing'] == 'bfd',
                       attention='native' if base['name'] == 'attention' else 'segmented', repeat=True)
        if repeat and repeat['comparison']['parity']:
            second = compare(repeat, winner, precision)
            winner['recheck'] = second
            winner['comparison']['verdict'] = ('CONFIRMED' if second['verdict'] == 'FASTER'
                                               else 'INCONCLUSIVE')
    print('\nAblation             Control           Speed     Peak saved    Result')
    for row in report['runs']:
        row.pop('gradients', None)
        check = row.get('comparison')
        if not check or not row.get('control') or row['name'] == 'recheck':
            continue
        memory = '-' if check['peak_saving'] is None else f"{check['peak_saving']:+.1%}"
        delta = '-' if check['verdict'] == 'FALLBACK' else f"{check['speed_delta']:+.1%}"
        print(f"{row['name']:<20} {row['control']:<17} {delta:>7} {memory:>14}    {check['verdict']}")
    report['elapsed_seconds'] = perf_counter() - args.started
    report['failed'] = failures
    report['ok'] = not failures and any(
        row.get('control') and row.get('comparison', {}).get('parity') for row in report['runs'])
    print(f"Elapsed {report['elapsed_seconds']:.1f}s | first-update loss, full gradient norm and sampled gradients")
    print('FASTER is provisional. CONFIRMED also beat a fresh control. FALLBACK did not test a native kernel.')
    return report


def main(argv=None):
    started = perf_counter()
    p = argparse.ArgumentParser(prog='kai verify', description=__doc__)
    p.add_argument('stage', choices=['cpt', 'sft'], nargs='?', default='cpt')
    p.add_argument('--model', default='Qwen/Qwen3.5-0.8B')
    p.add_argument('--revision')
    p.add_argument('--data', help='prepared KAI data directory for real length and supervision shapes')
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--parallelism', choices=['auto', 'single', 'ddp'], default='auto',
                   help='auto compares single and two-rank DDP when available')
    p.add_argument('--nproc', type=int)
    p.add_argument('--mixed-precision', choices=['auto', 'off', 'bf16', 'fp16'], default='auto')
    p.add_argument('--optimizer', choices=['adafactor', 'adamw', 'lion'], default='adafactor')
    p.add_argument('--max-length', type=int, default=512)
    p.add_argument('--examples', type=int, default=4)
    p.add_argument('--token-budget', type=int)
    p.add_argument('--chunk-size', type=int, default=256)
    p.add_argument('--fused', action='store_true')
    p.add_argument('--budget-seconds', type=int, default=300, help='total verification budget (default 300)')
    p.add_argument('--timeout', type=int, default=120, help='per-worker startup or measurement limit')
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--json', type=Path, metavar='FILE', help='also save measurements to a new JSON file')
    args = p.parse_args(argv)
    args.started = started
    if (args.budget_seconds < 1 or args.max_length < 4 or args.examples < 2 or args.repeats < 3 or args.timeout < 1
            or args.chunk_size < 1 or args.token_budget is not None and args.token_budget < 1):
        p.error('Use length >= 4, examples >= 2, repeats >= 3 and positive budgets, chunk size and timeout')
    if args.json and args.json.exists():
        p.error('Choose a new JSON filename')
    import torch
    try:
        result = run(args, torch)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            with args.json.open('x', encoding='utf-8') as file:
                json.dump(result, file, indent=2, allow_nan=False)
    except (RuntimeError, ValueError, OSError) as error:
        p.error(str(error))
    if not result['ok']:
        raise SystemExit(1)
    return result
