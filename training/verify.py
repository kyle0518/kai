"""Run isolated, matched training updates on the target machine. No model weights required."""
import argparse
from contextlib import contextmanager
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import signal
from time import perf_counter
from types import SimpleNamespace

from . import verify_combo, verify_warmup
from .arguments import CONTEXT_MODES


SINGLE_SEQUENCE = ('long-ce', 'lastkv', 'kernels', 'float8', 'cp')
GROUP_FOCUS = ('fsdp2', 'ddp', *CONTEXT_MODES)


def default_precision(torch, indices):
    """Match Plan's native BF16 check on every participating GPU."""
    from .precision import capable

    return 'bf16' if all(capable(torch, index).bf16 for index in indices) else 'off'


def sample_gradients(model, *, allow_empty=False):
    """Sample post-clipping gradients on warmup only. Report full pre-clip norm separately."""
    import torch

    pieces = {}
    for param in model.parameters():
        if param.grad is None or not param.numel():
            continue
        grad = param.grad.detach()
        if hasattr(grad, 'to_local'):
            grad = grad.to_local()
        flat = grad.flatten()
        if flat.numel():
            sample = flat[::max(1, flat.numel() // 16)][:16].float()
            pieces.setdefault(sample.device, []).append(sample)
    if not pieces and allow_empty:
        return []
    if not pieces:
        raise RuntimeError('Missing gradients after the verification update')
    # Layer-split trials span devices. Copy once per device, outside timing.
    return torch.cat([torch.cat(parts).cpu() for parts in pieces.values()]).tolist()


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
    from .planning.timing import compare_speed
    timing = compare_speed(reference, candidate)
    same = all(candidate[k] == reference[k] for k in ('effective_tokens', 'supervised_tokens'))
    ok = same and loss_error <= loss_tol and max(grad_error, norm_error) <= grad_tol
    if not ok:
        timing['verdict'] = 'MISMATCH'
    return dict(**timing, parity=ok, loss_abs=loss_error, gradient_rel_l2=grad_error,
                norm_relative_error=norm_error, loss_limit=loss_tol, gradient_limit=grad_tol)


@contextmanager
def setup_budget(deadline):
    """Limit configuration and tokenizer work on the Linux CLI before any GPU worker starts."""
    def expired(*_):
        raise TimeoutError('Verification time budget exhausted during setup')
    remaining = deadline - perf_counter()
    if remaining <= 0:
        expired()
    if not hasattr(signal, 'setitimer') or signal.getitimer(signal.ITIMER_REAL)[0]:
        yield
        return
    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def prepared_shapes(args, revision):
    """Sample a bounded prefix for timing. No full-corpus scan, cache build or data audit."""
    from . import cpt, cpt_tokens, prepare_sft, qwen, train

    tokenizer = qwen.load_tokenizer(args.model, revision)
    limit = args.max_length
    with (Path(args.data) / 'train.jsonl').open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            if args.stage == 'sft':
                example = train.encode(tokenizer, prepare_sft.messages(row))
                if example.length > limit:
                    raise ValueError('Sampled SFT row exceeds --max-length. Increase the limit.')
                yield example.length, len(example.target)
            else:
                eod = cpt_tokens._eod(tokenizer)
                tokens = tokenizer.encode(row['text'], add_special_tokens=False, truncation=False, verbose=False)
                if not tokens or eod in tokens:
                    raise ValueError('Empty document or unexpected document separator')
                for block in cpt.windows([eod, *tokens, eod], limit):
                    yield len(block), len(block) - 1


def shapes(args, revision):
    if args.data:
        pool = list(islice(prepared_shapes(args, revision), max(64, args.examples)))
        picked = random.Random(42).sample(pool, min(len(pool), args.examples))
        return [[i, n, t] for i, (n, t) in enumerate(picked)]
    result = []
    for i in range(args.examples):
        length = max(4, args.max_length * (4, 3, 1, 2)[i % 4] // 4)
        result.append([i, length, length - 1 if args.stage == 'cpt' else length // 2])
    return result


def spec_for(rows, world, packed, budget, prepared, *, grouped=False, bucket=False, batch_size=2):
    from .token_batching import length_buckets
    from .variable import pack_indices

    if packed or grouped or bucket:
        group = length_buckets if bucket else pack_indices
        groups = group([n - 1 for _, n, _ in rows], budget)
    else:
        groups = [list(range(i, min(i+batch_size, len(rows)))) for i in range(0, len(rows), batch_size)]
    batches = [[rows[i] for i in batch] for batch in groups]
    return dict(kind='prepared-lengths' if prepared else 'ragged-synthetic',
                packing='bfd' if packed else 'off', token_budget=budget if packed or grouped or bucket else None,
                ranks=[batches[i::world] for i in range(world)], examples=len(rows),
                effective_tokens=sum(n - 1 for _, n, _ in rows), supervised_tokens=sum(t for _, _, t in rows))


def padded_positions(spec):
    return sum(len(batch) * max(n - 1 for _, n, _ in batch)
               for rank in spec['ranks'] for batch in rank)


def mp_setup(args, torch, count, revision, model):
    from . import precision

    width = args.mp_size or min(count, len(model['mp_costs'].boundaries) - 1)
    if not 2 <= width <= count:
        raise ValueError('MP verification needs the requested number of visible CUDA GPUs (at least two)')
    indices = list(getattr(args, '_combo_indices', range(width)))
    profile = model
    if model.get('fp32_muon') and not all(precision.capable(torch, i).bf16 for i in indices):
        profile = model['fp32_muon']
    costs = profile['mp_costs']
    cuts = args.mp_cuts or costs.partition(width)
    states = costs.layout(cuts)
    inventory = []
    for i, state in zip(indices, states, strict=True):
        free, total = torch.cuda.mem_get_info(i)
        required = sum(state)
        print(f'  cuda:{i} {free / 2**30:.2f}/{total / 2**30:.2f} GiB free | '
              f'stage needs > {required / 2**30:.2f} GiB before activations', flush=True)
        if free <= required:
            raise ValueError(f'Insufficient free memory on MP stage {i}')
        inventory.append(dict(index=i, free_bytes=free, total_bytes=total, eligible=True, required_bytes=required))
    args.mp_size, args.mp_cuts = width, cuts
    return revision, model['config'], indices, inventory, None


def cuda_setup(args, torch, count):
    """Reuse Plan's allocation-free model inspection and the trainer's hard VRAM floor."""
    from . import plan_training, precision

    print('Checking per-GPU memory before allocating synthetic weights', flush=True)
    options = SimpleNamespace(**{'architecture': 'dense', **vars(args)})
    revision, model = plan_training.model_budget(options, torch)
    if getattr(args, 'focus', None) == 'combo':
        from . import verify_fit
        if fit := verify_fit.choose(args, torch, count, model):
            verify_fit.apply(args, fit)
    if verify_combo.layout(args) in ('fsdp2', 'cp-fsdp2'):
        from .verify_fsdp import setup
        return setup(args, torch, count, revision, model)
    if verify_combo.layout(args) == 'mp':
        return mp_setup(args, torch, count, revision, model)
    minimum = sum(model['single'])
    fp32 = sum(model['fp32_muon']['single']) if model.get('fp32_muon') else minimum
    inventory = []
    print(f'Per replica > {minimum / 2**30:.2f} GiB before activations '
          f'(FP32 training state and largest {args.optimizer} update)', flush=True)
    for index in range(count):
        try:
            free, total = torch.cuda.mem_get_info(index)
        except RuntimeError as error:
            print(f'  cuda:{index} unavailable | {error}', flush=True)
            continue
        required = fp32 if fp32 != minimum and not precision.capable(torch, index).bf16 else minimum
        fits = free > required
        inventory.append(dict(index=index, free_bytes=free, total_bytes=total, eligible=fits, required_bytes=required))
        reason = '' if fits else ' | insufficient free memory for one replica'
        if required != minimum:
            reason += f' | FP32 Muon needs > {required / 2**30:.2f} GiB'
        print(f'  cuda:{index} {free / 2**30:.2f}/{total / 2**30:.2f} GiB free{reason}', flush=True)
    eligible = sorted((r for r in inventory if r['eligible']), key=lambda r: -r['free_bytes'])
    if requested_devices := getattr(args, '_combo_indices', None):
        by_index = {r['index']: r for r in eligible}
        eligible = [by_index[i] for i in requested_devices if i in by_index]
    if getattr(args, 'focus', None) == 'float8':
        from . import float8_training
        eligible = [r for r in eligible if float8_training.supported(torch, r['index'])]
        if not eligible:
            raise ValueError('Float8 requires free memory on a compatible NVIDIA SM90+ GPU')
    requested = 1 if args.parallelism == 'single' else min(args.nproc or 2, count)
    explicit = args.parallelism == 'ddp' or args.nproc is not None
    # Every rank in a heterogeneous group uses the same Muon precision.
    if any(r['required_bytes'] == fp32 for r in eligible[:requested]) and fp32 > minimum:
        joint = [r for r in eligible if r['free_bytes'] > fp32]
        native = [r for r in eligible if r['required_bytes'] == minimum]
        if len(joint) >= requested or len(native) <= len(joint):
            minimum, eligible = fp32, joint
        else:
            eligible = native
    if not eligible or (explicit and len(eligible) < requested):
        raise ValueError(f'{len(eligible)} of {count} GPUs have enough free memory. '
                         'Check nvidia-smi for other GPU processes. Each DDP rank needs a full replica. '
                         'Reducing the CE chunk size cannot shrink the training state.')
    indices = [r['index'] for r in eligible[:requested]]
    return revision, model['config'], indices, inventory, minimum


def run(args, torch):
    if getattr(args, 'focus', None) == 'gdn':
        from . import verify_gdn
        return verify_gdn.run(args, torch)

    from .verify_weights import snapshot

    with snapshot() as path:
        return _run(args, torch, path)


def _run(args, torch, snapshot_path):
    from . import execution, plan_benchmark, plan_training, qwen
    from kai_model import ce

    focus = getattr(args, 'focus', 'all')
    combo = focus == 'combo'
    layout_kind = verify_combo.layout(args)
    lastkv = focus == 'lastkv'
    long_ce = focus in SINGLE_SEQUENCE
    single_row = long_ce or focus == 'cp-fsdp2'
    packed_gdn = focus == 'packed-gdn'
    cpu = args.device == 'cpu'
    count = ((args.nproc or 2) if layout_kind in GROUP_FOCUS else 1) if cpu else torch.cuda.device_count()
    if not count:
        raise ValueError('No CUDA GPUs visible. Run kai doctor on the GPU host.')
    if args.parallelism == 'ddp' and count < 2:
        raise ValueError('DDP verification needs at least two visible GPUs')
    if args.nproc is not None and (args.nproc > count or args.nproc < 2 or args.parallelism == 'single'):
        raise ValueError('--nproc must select 2 or more visible GPUs for distributed verification')
    end_by = args.started + args.budget_seconds
    with setup_budget(end_by):
        if cpu:
            revision = plan_training.model_revision(args.model, args.revision)
            config = qwen.config_for_model(args.model, revision).to_dict()
            indices, inventory, minimum = list(range(count)), [], 0
        else:
            revision, config, indices, inventory, minimum = cuda_setup(args, torch, count)
            layout_kind = verify_combo.layout(args)
        if args.max_length > config['max_position_embeddings']:
            raise ValueError('Requested length exceeds the model context')
        if layout_kind in GROUP_FOCUS and len(indices) < 2:
            raise ValueError('Distributed verification requires at least two participating ranks')
        if focus in CONTEXT_MODES:
            from kai_model.context_parallel import validate_config
            validate_config(config, len(indices))
        if combo and args.examples is None:
            ranks = len(indices) if layout_kind in ('ddp', 'fsdp2') else 1
            if args.kai and args._combo_auto and not args.data and args.packing != 'bfd':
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
        fixed = combo and not args.data and args.packing != 'bfd'
        if fixed:
            rows = [[i, args.max_length, rows[0][2]] for i in range(args.examples)]
        if long_ce:
            rows = rows[:1]  # First synthetic example uses the full context.
        model_options = verify_combo.model_options(args, config)
    worlds = [1, len(indices)] if len(indices) > 1 and focus in ('all', 'ce') else [1]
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
    report = dict(model=args.model, revision=revision, stage=args.stage, precision=precision,
                  torch=str(torch.__version__), cuda=torch.version.cuda,
                  devices=['cpu'] * len(indices) if cpu else [torch.cuda.get_device_name(i) for i in indices],
                  cuda_indices=[] if cpu else indices, gpu_memory=inventory, minimum_replica_bytes=minimum,
                  focus=focus, shapes=('one full sequence per FSDP2 rank' if focus == 'cp-fsdp2' else
                                       'fixed full-length sequences' if fixed else
                                       'single full-length sequence' if long_ce else
                                       'sampled prepared lengths' if args.data else 'synthetic mixed lengths'), seed=319,
                  samples=args.repeats, warmup=1, runs=[])
    if args.optimizer == 'mix':
        report['optimizer_mix'] = args.optimizer_mix
    if fit := getattr(args, '_memory_fit', None):
        report['memory_fit'] = fit
    print(f"KAI verify | {args.model} | {args.stage} | {precision} | {args.optimizer} | {report['devices']}")
    if model_options:
        from .planning.display import architecture_label
        settings = model_options['architecture_config']
        report.update(architecture=settings, ple_groups=model_options.get('ple_groups'))
        if getattr(args, 'mtp', False):
            from kai_model import mtp_config
            report['mtp'] = mtp_config.from_args(args)
        print('Architecture | ' + architecture_label(dict(settings, ple=report['ple_groups'],
                                                          mtp=report.get('mtp'), lastkv=settings.get('lastkv_chunk_size'))))
    if layout_kind == 'mp':
        report.update(mp_size=args.mp_size, mp_cuts=list(args.mp_cuts))
        label = args.parallelism if combo else 'MP serial vs pipeline'
        print(f'{label} | {args.mp_size} GPUs | cuts {args.mp_cuts}', flush=True)
    elif combo:
        print(f'Fixed layout | {args.parallelism} | {len(indices)} device(s) | '
              + ('same BFD groups' if args.packing == 'bfd' else f'batch {args.batch_size} per rank'))
    elif focus == 'fsdp2':
        print(f'FSDP2 | GPUs {indices} | fixed shards, full sharding vs communication policies')
    elif focus in CONTEXT_MODES:
        print(f"Context parallel | {len(indices)} ranks | input split once | "
              + ('sharded model state' if focus == 'cp-fsdp2' else 'replicated model state'))
    elif focus == 'ddp':
        print(f'DDP | {len(indices)} ranks | ordinary vs batched gradient copies')
    elif not cpu:
        print('Selected ' + ', '.join(f'cuda:{i}' for i in indices) + f' | single-GPU control on cuda:{indices[0]}')
    print(f"{report['shapes']} | max length {args.max_length} | random weights & token IDs | "
          f"{len(rows)} example{'s' if len(rows) != 1 else ''}/update | "
          f"1 warmup + {args.repeats} timed updates | no timing cache", flush=True)
    report.update(budget_seconds=args.budget_seconds, examples=len(rows),
                  max_length=args.max_length, chunk_size=args.chunk_size, optimizer=args.optimizer)
    if size := getattr(args, 'lastkv_chunk_size', None):
        report['lastkv_chunk_size'] = size
        chunks = max((n - 2) // size + 1 for _, n, _ in rows)
        report['max_sample_chunks'] = chunks
        print(f"LastKV | {size} tokens/chunk | up to {chunks} chunks per sample"
              + (f" | CE chunk {args.chunk_size} | full activation checkpointing" if lastkv else ''))
        if chunks < 3:
            print('Short sample | older shared KV requires at least three chunks. '
                  'Increase --max-length or use longer examples.')
    purpose = ('different architectures, compare training costs only' if lastkv
               else 'compare BF16 and FP8 cost and numerical drift, no equivalence claim' if focus == 'float8'
               else 'only matched, correct updates are compared')
    print(f"Budget {args.budget_seconds}s including setup | {purpose}", flush=True)
    gdn_mode = getattr(args, 'gdn_kernels', 'auto')
    probe_seconds = getattr(args, 'gdn_probe_seconds', None)
    if packed_gdn:
        print('Packed GDN | segmented vs native | fixed segmented attention | no PyTorch fallback', flush=True)
    elif not cpu and gdn_mode == 'auto':
        probe_seconds = probe_seconds or min(45, args.budget_seconds * .15)
        print(f'GDN probe budget {probe_seconds:g}s | fallback before the first measurement only', flush=True)
    chunk = dict(backend='chunked', chunk_size=args.chunk_size)
    standard = dict(backend='standard')
    baseline_name = 'chunked' if focus in ('packing', 'batching') else 'standard'
    if focus == 'compile':
        baseline_name = 'eager'
    if focus == 'kernels':
        baseline_name = 'sdpa'
    baseline_key = 'vs_' + baseline_name
    results = {}
    costs = []
    reuse_snapshot = False
    failures = []
    controls = {}
    recipes = {}

    def skip(name, reason):
        report['runs'].append(dict(name=name, status='skipped', reason=reason))
        print(f'  {name} SKIP | {reason}', flush=True)

    def best_pair():
        wins = [r for name, r in results.items() if name == r['name']
                and r['comparison']['verdict'] == 'FASTER']
        if not wins:
            return None
        # A large gain over a slow intermediate control can still be slow overall.
        winner = max(wins, key=lambda r: r['tokens_per_second'])
        return winner, results[winner['control']]

    def cost(row):
        # Only the first successful publisher pays for random initialization and saving.
        saved = row.get('initialization_seconds', 0) if row.get('snapshot_status') == 'saved' else 0
        # Only remove observed autotuning misses. Keep per-layer checks in the estimate.
        return max(0, row['elapsed_seconds'] - saved - row.get('packed_tuning_seconds', 0))

    def optional_deadline():
        pair = best_pair()
        if not pair or focus == 'packing':
            return end_by
        return end_by - 1.05 * sum(map(cost, pair))

    def trial(name, control, *, policy=chunk, world=1, grouped=False, packed=False, bucket=False,
              attention='segmented', gdn='segmented', compile_mode='off', repeat=False,
              pipeline=False, checkpointing='full', h2d='off', fsdp_policy='full',
              dense_attention='auto', fused_ops='torch', context=False, batched_copy=False, fsdp_depth=0, fp8='off'):
        nonlocal gdn_mode, reuse_snapshot
        if control and control not in results:
            return skip(name, 'no completed control')
        deadline = optional_deadline() if not combo and (packed or grouped) and not repeat else end_by
        remaining = deadline - perf_counter()
        minimum = min(costs) * .85 if costs else 0
        if gdn == 'auto' and focus == 'all':
            minimum += probe_seconds
        if remaining < max(1, minimum):
            reason = 'insufficient budget after reserving recheck' if deadline < end_by else 'insufficient remaining budget'
            if gdn == 'auto' and focus == 'all':
                reason += ' | try --focus packed-gdn'
            return skip(name, reason)
        mode = 'split' if layout_kind == 'mp' else 'single' if world == 1 else 'ddp'
        if context:
            mode = focus
        elif layout_kind in ('fsdp2', 'cp-fsdp2'):
            mode = 'fsdp2'
        devices = indices if layout_kind == 'mp' else indices[:world]
        layout = SimpleNamespace(mode=mode, cards=devices)
        visible = '' if cpu else plan_training.selected_visibility(
            tuple(devices), count, os.environ.get('CUDA_VISIBLE_DEVICES'))
        size = args.batch_size if combo else 1 if single_row else 2
        spec = spec_for(rows, 1 if context else world, packed, budget, bool(args.data),
                        grouped=grouped, bucket=bucket, batch_size=size)
        # A reverse trial intentionally has the same groups as its first run.
        # Reuse identical groups only across distinct first-pass policies.
        if not combo and (grouped or bucket) and not packed and not repeat:
            prior = controls[control]
            if spec['ranks'] == prior['ranks']:
                results[name] = results[control]
                controls[name] = spec
                return skip(name, 'identical groups, reusing the control')
            # BFD can increase padding. Scale update time only, keeping setup fixed.
            ref = results[control]
            work = sum(ref['step_seconds']) + ref.get('warmup_seconds', 0)
            ratio = padded_positions(spec) / padded_positions(prior)
            estimate = (cost(ref) + work * max(0, ratio - 1)) * 1.05
            if remaining < estimate:
                return skip(name, f'padded run estimate {estimate:.1f}s exceeds {remaining:.1f}s available')
        if not repeat:
            recipes[name] = dict(policy=policy, world=world, grouped=grouped, packed=packed, bucket=bucket,
                                 attention=attention, gdn=gdn, compile_mode=compile_mode, pipeline=pipeline,
                                 checkpointing=checkpointing, h2d=h2d, fsdp_policy=fsdp_policy,
                                 dense_attention=dense_attention, fused_ops=fused_ops, context=context,
                                 batched_copy=batched_copy, fsdp_depth=fsdp_depth, fp8=fp8)
        payload = dict(stage=args.stage, model=args.model, revision=revision, config=config, architecture='dense',
                       optimizer=args.optimizer, mode=mode, device=args.device, mixed_precision=precision,
                       tf32=False, batch_size=size, max_length=args.max_length, linear_ce=policy,
                       microbatches=max(map(len, spec['ranks'])), samples=args.repeats,
                       varlen_attention=attention, varlen_gdn=gdn, workload=spec, verify=True,
                       attention_backend=dense_attention, fused_ops=fused_ops,
                       end_by=deadline, gdn_kernels=gdn_mode, compile_mode=compile_mode,
                       gdn_compile_workers=getattr(args, 'gdn_compile_workers', None),
                       probe_seconds=probe_seconds if not cpu and gdn_mode == 'auto' else None)
        payload.update(model_options)
        if layout_kind in ('fsdp2', 'cp-fsdp2'):
            payload.update(fsdp_policy=fsdp_policy, fsdp_prefetch_depth=fsdp_depth)
        elif focus == 'float8':
            payload['float8'] = fp8
        elif layout_kind == 'ddp':
            payload['ddp_batched_grad_copy'] = batched_copy
        elif layout_kind == 'mp':
            payload.update(mp_size=args.mp_size, mp_cuts=args.mp_cuts, mp_pipeline=pipeline)
        if combo:
            payload['verify_combo'] = True
        if focus == 'execution' or combo:
            payload.update(activation_checkpointing=checkpointing, h2d_prefetch=h2d,
                           activation_offload_mib=args.activation_offload_mib)
        if lastkv and name != 'lastkv':
            base = dict(model_options['architecture_config'])
            base.pop('lastkv_chunk_size', None)
            payload['architecture_config'] = base
        if getattr(args, 'lastkv_chunk_size', None) and (not lastkv or name == 'lastkv'):
            payload['lastkv_chunk_size'] = args.lastkv_chunk_size
            payload['verify_lastkv_gates'] = lastkv
            if combo and mode in ('single', 'split') and fixed and report['max_sample_chunks'] >= 2:
                # The full synthetic sequence crosses a boundary in every arm.
                # Check the gradients without adding hooks to compiled graphs.
                payload['verify_lastkv_blend'] = True
        if lastkv:
            payload['eval_cache_tokens'] = args.max_length // args.lastkv_chunk_size * args.lastkv_chunk_size
        if packed_gdn:
            payload.update(require_gdn_kernels=True, trace_packed_gdn=gdn == 'auto')
        if snapshot_path:
            payload.update(snapshot_path=snapshot_path, reuse_snapshot=reuse_snapshot)
        if attention == 'auto' or gdn == 'auto':
            payload['probe_kind'] = 'attention' if attention == 'auto' else 'gdn'
        reserved = f' | {end_by-deadline:.0f}s reserved for recheck' if deadline < end_by else ''
        label = f'{name:<20}' if combo else f'{name:<20} vs {control or "base":<16}'
        if limit := verify_warmup.limit(args, remaining):
            payload['warmup_limit'] = limit
            reserved += f' | startup {args.timeout}s, up to {limit}s including warmup'
        print(f'{label} | {remaining:.0f}s available{reserved}', flush=True)
        batches = sum(map(len, spec['ranks']))
        physical = spec['effective_tokens'] if packed else padded_positions(spec)
        padding = 1 - spec['effective_tokens'] / physical
        if focus in ('batching', 'packing', 'packed-gdn'):
            print(f'  {batches} microbatches | {len(rows)/batches:.2f} sequences/microbatch '
                  f'| {physical} positions | padding {padding:.1%}', flush=True)
        started = perf_counter()

        events = []

        def progress(message, *, count=None):
            if payload.get('trace_packed_gdn') and message.startswith('GDN +'):
                events.append(message)
            if count:
                done, total, unit = count
                message += f' | {done}/{total} {unit}'
            print(f'  {message} | {max(0, deadline - perf_counter()):.0f}s left', flush=True)

        row = plan_benchmark.worker_command(layout, visible, payload=payload, timeout=args.timeout,
                                            startup_timeout=args.timeout, show_progress=progress)
        if 'warmup_limit' in payload:
            row['warmup_limit'] = payload['warmup_limit']
        if layout_kind == 'fsdp2':
            row['fsdp_policy'] = fsdp_policy
        if events:
            row['packed_events'] = events
        row.update(name=name, control=control, policy=policy, world=world, token_budget=spec['token_budget'],
                   microbatches=batches, sequences_per_batch=len(rows)/batches, padding_ratio=padding,
                   physical_positions=physical,
                   cuda_indices=[] if cpu else devices,
                   elapsed_seconds=perf_counter()-started)
        if deadline < end_by and row['status'] == 'timeout':
            row['error'] = row['error'].replace('Total time budget exhausted.',
                                                'Trial budget exhausted. Time reserved for recheck.')
        if (row.get('timeout_phase') == 'gdn_probe' and gdn_mode == 'auto'
                and not packed_gdn and not results and not repeat and end_by - perf_counter() > 1):
            # No measurements exist yet. Restart the same control and keep
            # one backend for every comparison, including reverse pairs.
            report['runs'].append(dict(row, name=name + '-gdn-probe'))
            gdn_mode = 'off'
            report['gdn_fallback'] = row['error']
            print('  TIMEOUT | ' + row['error'], flush=True)
            print('  Retrying with PyTorch GDN for all trials. Native GDN will be skipped.', flush=True)
            print('  To repeat this backend without probing, use --gdn-kernels off.', flush=True)
            return trial(name, control, **recipes[name])
        if packed_gdn and row['status'] == 'passed':
            expected = 'native' if gdn == 'auto' else 'segmented'
            actual = (row.get('varlen') or {}).get('gdn', {}).get('backend')
            if actual != expected or set(row.get('gdn_dispatch', ())) != {'fla+causal-conv1d'}:
                row.update(status='failed', error=f'Expected FLA with {expected} packed GDN, got {actual}')
        report['runs'].append(row)
        if row['status'] != 'passed':
            reason = row.get('error') if row['status'] == 'timeout' else row.get('detail') or row.get('error')
            print(f"  {row['status'].upper()} | {reason}", flush=True)
            if name == 'gdn' and row['status'] == 'timeout' and not packed_gdn:
                print('  To isolate native packed GDN, use kai verify --focus packed-gdn.', flush=True)
            if row['status'] not in ('oom', 'timeout', 'fallback'):
                failures.append(name)
            return
        if row.get('gdn_dispatch'):
            print('  GDN | ' + ', '.join(row['gdn_dispatch']), flush=True)
        if payload.get('verify_lastkv_blend') and row.get('gated_layers'):
            print(f"  LastKV | {row['gated_layers']} blend layers | warmup gate grad norm "
                  f"{row['gate_grad_norm']:.3g}", flush=True)
        if status := row.get('snapshot_status'):
            print(f"  Initial weights | {status} in {row['initialization_seconds']:.2f}s", flush=True)
            if status == 'saved':
                reuse_snapshot = True
        costs.append(cost(row))
        if combo or focus == 'float8':
            results[name] = row
            return row
        if lastkv:
            from .verify_lastkv import record

            if error := record(row):
                row.update(status='failed', error=error)
                failures.append(name)
                print('  FAILED | ' + error, flush=True)
                return
            results[name] = row
            return row
        if not repeat:
            results[name] = row
            controls[name] = spec
        ref = results[control] if control else row
        if row.get('offloaded_bytes'):
            print(f"  Pinned activation payload peak {row['offloaded_bytes'] / 2**20:.1f} MiB", flush=True)
        if focus in ('compile', 'execution') and (rss := row.get('worker_peak_rss_bytes')):
            base_rss = ref.get('worker_peak_rss_bytes')
            delta = f' ({rss / base_rss - 1:+.1%})' if control and base_rss else ''
            print(f'  Host RAM | worker peak RSS {rss / 2**30:.2f} GiB{delta} | excludes child processes', flush=True)
        if focus == 'compile':
            from .compilation import break_even
            info = row.get('compile', {})
            print(f"  torch.compile {compile_mode} | {info.get('graphs', 0)} graphs | "
                  f"warmup {row['warmup_seconds']:.2f}s", flush=True)
            if startup := row.get('startup_peak_bytes'):
                print(f'  Startup peak allocated VRAM | {max(startup) / 2**30:.2f} GiB', flush=True)
        if set(ref.get('gdn_dispatch', ())) != set(row.get('gdn_dispatch', ())):
            row.update(status='skipped', reason='GDN backend differs from control')
            if not repeat:
                results.pop(name, None)
            print('  SKIP | ' + row['reason'], flush=True)
            return
        try:
            check = row['comparison'] = compare(ref, row, precision)
        except ValueError as exc:
            failures.append(name)
            if not repeat:
                results.pop(name, None)
            row.update(status='mismatch', error=str(exc))
            print(f'  MISMATCH | {exc}', flush=True)
            return
        if focus == 'compile' and control and not repeat and check['parity']:
            steps = row['break_even_updates'] = break_even(ref, row)
            print('  Estimated break-even | ' + ('no saving' if steps is None else f'{steps} timed updates'),
                  flush=True)
        if not control and check['parity']:
            check['verdict'] = 'REFERENCE'
        if not check['parity']:
            failures.append(name)
            if not repeat:
                results.pop(name, None)
        if not packed_gdn and control and check['parity'] and baseline_name in results:
            baseline = compare(results[baseline_name], row, precision)
            if baseline['parity']:
                row[baseline_key] = baseline['speed_delta']
        if packed:
            print('  ' + execution.describe(row['varlen']), flush=True)
        if row.get('decoder_kernels'):
            print('  Decoder | ' + str(row['decoder_kernels']), flush=True)
        peaks = ', '.join(f'{b / 2**30:.2f}' for b in row['measured_peak_bytes']) or 'n/a'
        memory = '' if check['peak_saving'] is None else f" saved {check['peak_saving']:+.1%}"
        print(f"  {check['verdict']} | {row['tokens_per_second']:,.1f} supervised tok/s "
              f"({check['speed_delta']:+.1%}) | {row['effective_tokens_per_second']:,.1f} valid tok/s "
              f"| peak GiB [{peaks}]{memory} | loss Δ {check['loss_abs']:.3g} "
              f"| gradient sample rel-L2 {check['gradient_rel_l2']:.3g}", flush=True)
        return row

    if combo:
        recipe, controls_combo = verify_combo.recipes(args, indices, config, precision)
        spec = spec_for(rows, recipe['world'], recipe['packed'], budget, bool(args.data), batch_size=args.batch_size)
        verify_combo.validate_batches(recipe, spec)
        report.update(parallelism=args.parallelism, batch_size=args.batch_size, workload=spec)
        if model_options.get('mtp_depth'):
            high = model_options['mtp_depth']
            depths = [mtp_config.depth_at(model_options['seed'], step, model_options['mtp_min_depth'], high)
                      for step in range(1 + args.repeats)]
            report['mtp_depths'] = depths
            print(f'MTP | warmup depth {depths[0]} | timed depths {depths[1:]}', flush=True)
        verify_combo.measure(report, recipe, controls_combo, trial, skip, compare, failures,
                             cost, lambda: end_by - perf_counter())
        report.update(elapsed_seconds=perf_counter() - args.started, gdn_kernels=gdn_mode)
        print(f"Elapsed {report['elapsed_seconds']:.1f}s | GDN kernels {gdn_mode}", flush=True)
        return report
    if lastkv:
        from .verify_lastkv import finish

        # Each arm must be runnable independently, including after a dense OOM.
        report['lastkv_control'] = 'without-lastkv' if verify_combo.modified_backbone(args) else 'dense'
        trial(report['lastkv_control'], None)
        trial('lastkv', None)
        return finish(report, results, failures, args.started, gdn_mode)
    if focus == 'float8':
        from .verify_float8 import finish
        trial('bf16', None)
        trial('float8', 'bf16', fp8=args.float8)
        return finish(dict(report, failed=failures, elapsed_seconds=perf_counter() - args.started,
                           gdn_kernels=gdn_mode, float8=args.float8), results.get('bf16'), results.get('float8'))
    if focus in CONTEXT_MODES:
        base = 'fsdp2' if focus == 'cp-fsdp2' else 'single'
        trial(base, None, world=len(indices) if base == 'fsdp2' else 1)
        trial(focus, base if base in results else None, context=True, world=len(indices))
    elif focus == 'ddp':
        trial('ddp', None, world=len(indices))
        trial('batched-copy', 'ddp', world=len(indices), batched_copy=True)
    elif focus == 'fsdp2':
        from .fsdp2 import POLICIES
        for policy in POLICIES:
            trial(policy, None if policy == 'full' else 'full', world=len(indices), fsdp_policy=policy)
        if not getattr(args, 'lastkv_chunk_size', None):
            trial('prefetch-2', 'full', world=len(indices), fsdp_depth=2)
    elif focus == 'mp':
        trial('mp', None)
        trial('mp-pipeline', 'mp', pipeline=True)
    elif focus == 'execution':
        trial('full', None)
        trial('alternate', 'full', checkpointing='alternate')
        trial('mixer', 'full', checkpointing='mixer')
        trial('mlp', 'full', checkpointing='mlp')
        trial('no-recompute', 'full', checkpointing='off')
        if not cpu:
            trial('h2d-prefetch', 'full', h2d='on')
            trial('offload', 'full', checkpointing='offload')
    elif focus == 'kernels':
        from . import kernels
        available = kernels.for_model(config, precision, indices[:1], lastkv=bool(getattr(args, 'lastkv_chunk_size', None)))
        liger = kernels.installed('liger-kernel')
        if available or liger:
            trial('sdpa', None, dense_attention='sdpa')
        for attention in kernels.FLASH:
            if attention in available:
                trial(attention, 'sdpa', dense_attention=attention)
            else:
                skip(attention, 'requires local compatible FlashAttention and BF16/FP16')
        if liger:
            trial('liger-ops', 'sdpa', dense_attention='sdpa', fused_ops='liger')
        else:
            skip('liger-ops', 'liger-kernel is not installed')
    elif focus == 'compile':
        trial('eager', None)
        trial(args.compile_mode, 'eager', compile_mode=args.compile_mode)
    elif packed_gdn:
        trial('padding-free', None, packed=True)
        trial('gdn', 'padding-free', packed=True, gdn='auto')
    else:
        if focus not in ('packing', 'batching'):
            trial('standard', None, policy=standard)
        trial('chunked', 'standard' if 'standard' in results else None)
        if getattr(args, 'streamed', False):
            if precision == 'fp16':
                skip('streamed', 'Streamed CE requires FP32 or BF16')
            else:
                trial('streamed', 'standard' if 'standard' in results else 'chunked',
                      policy=dict(backend='streamed', chunk_size=args.chunk_size))
        if getattr(args, 'cut', False):
            inventory = ce.cut_availability()
            if not inventory['installed'] or cpu or precision != 'bf16':
                skip('cut', inventory['reason'] or 'Cut CE requires CUDA SM80+ and BF16')
            else:
                trial('cut', 'standard' if 'standard' in results else 'chunked',
                      policy=dict(backend='cut', cce_version=inventory['version']))
    if len(worlds) > 1:
        if len(rows) < 2 * max(worlds):
            for name in ('ddp-standard', 'ddp'):
                skip(name, 'increase --examples to supply at least one full microbatch per rank')
        else:
            trial('ddp-standard', 'standard', policy=standard, world=max(worlds))
            trial('ddp', 'chunked', world=max(worlds))
    elif args.parallelism == 'auto' and count > 1 and focus in ('ce', 'all'):
        for name in ('ddp-standard', 'ddp'):
            skip(name, 'not enough free memory on a second GPU for a full replica')
    if args.fused:
        avail = ce.fused_availability()
        if not avail['installed'] or cpu or precision == 'fp16':
            skip('fused', 'Liger requires CUDA and BF16 or FP32')
        else:
            trial('fused', 'standard' if 'standard' in results else 'chunked',
                  policy=dict(backend='fused', liger_version=avail['version']))
    if focus == 'batching':
        trial('bucket', 'chunked', bucket=True)
        trial('padding-free', 'chunked', packed=True)
        trial('bfd-padded', 'chunked', grouped=True)
    if focus in ('all', 'packing'):
        trial('bfd-padded', 'chunked', grouped=True)
        trial('padding-free', 'bfd-padded', packed=True)
        # The native probes run before each worker loads timed updates. A
        # capability miss is never evidence for a kernel speedup.
        if getattr(args, 'lastkv_chunk_size', None):
            skip('attention', 'LastKV uses segmented packed attention')
        elif cpu or precision == 'off':
            skip('attention', 'FlashAttention requires CUDA FP16/BF16')
        else:
            trial('attention', 'padding-free', packed=True, attention='auto')
        if getattr(args, 'lastkv_chunk_size', None):
            skip('gdn', 'LastKV uses segmented packed GDN')
        elif cpu:
            skip('gdn', 'native packed GDN requires CUDA')
        elif gdn_mode == 'off':
            skip('gdn', 'using PyTorch GDN for this comparison')
        elif 'torch' in results.get('padding-free', {}).get('gdn_dispatch', ()):
            skip('gdn', 'local GDN operators unavailable in the packed control')
        else:
            trial('gdn', 'padding-free', packed=True, gdn='auto')
        if all(key in results and results[key]['varlen'][key]['backend'] == 'native'
               for key in ('attention', 'gdn')):
            trial('both', 'attention', packed=True, attention='native', gdn='native')

    # Repeat the fastest winning pair in reverse order, with the full remaining budget.
    pair = best_pair()
    if pair:
        winner, base = pair
        needed = sum(map(cost, pair))
        if end_by - perf_counter() < needed:
            skip('recheck', 'insufficient time for a second pair')
        else:
            again = trial('repeat-candidate', winner['name'], **recipes[winner['name']], repeat=True)
            if again and again['comparison']['parity']:
                control = trial('repeat-control', base['name'], **recipes[base['name']], repeat=True)
                if control and control['comparison']['parity']:
                    second = compare(control, again, precision)
                    winner['recheck'] = second
                    print(f"Reverse pair | {winner['name']} vs {base['name']} | "
                          f"{second['speed_delta']:+.1%} | {second['verdict']}", flush=True)
                    if not second['parity']:
                        failures.append(winner['name'])
                        winner['comparison']['verdict'] = 'MISMATCH'
                    else:
                        winner['comparison']['verdict'] = ('CONFIRMED' if second['verdict'] == 'FASTER'
                                                           else 'INCONCLUSIVE')
    hide_baseline = packed_gdn or focus in ('compile', 'kernels', *GROUP_FOCUS)
    baseline_header = '' if hide_baseline else f'vs {baseline_name:<8}   '
    print(f'\nAblation             CE         Control             tok/s   vs ctrl   {baseline_header}Peak saved    Result')
    for row in report['runs']:
        row.pop('gradients', None)
        check = row.get('comparison')
        if not check or row['name'].startswith('repeat-'):
            continue
        memory = '-' if not row['control'] or check['peak_saving'] is None else f"{check['peak_saving']:+.1%}"
        delta = f"{check['speed_delta']:+.1%}" if row['control'] else '-'
        baseline = f"{row[baseline_key]:+.1%}" if baseline_key in row else '-'
        net = '' if hide_baseline else f' {baseline:>13}'
        print(f"{row['name']:<20} {row['policy']['backend']:<10} {row['control'] or '-':<16} "
              f"{row['tokens_per_second']:>8.1f} {delta:>9}{net} {memory:>12}    {check['verdict']}")
    incomplete = [r for r in report['runs'] if r['status'] != 'passed']
    if incomplete:
        print('Unmeasured | ' + ', '.join(f"{r['name']} {r['status']}" for r in incomplete))
    report['elapsed_seconds'] = perf_counter() - args.started
    report['gdn_kernels'] = gdn_mode
    if gdn_mode == 'off' and not cpu:
        print('PyTorch GDN only | these results do not measure the local CUDA GDN kernels.')
    report['failed'] = failures
    report['ok'] = not failures and any(
        row.get('control') and row.get('comparison', {}).get('parity') for row in report['runs'])
    print(f"Elapsed {report['elapsed_seconds']:.1f}s | first-update loss, full gradient norm and sampled gradients")
    if failures:
        print('Verification failed | ' + ', '.join(failures))
    elif not report['ok']:
        print('Insufficient evidence | no complete matched pair')
    print('FASTER is provisional. CONFIRMED won both runs in reverse order. FALLBACK did not test a native kernel.')
    return report


def main(argv=None):
    from .arguments import add_compile_workers, check_compile_workers
    from . import float8_training, optimizer_mix

    started = perf_counter()
    p = argparse.ArgumentParser(prog='kai verify', description=__doc__)
    p.add_argument('stage', choices=['cpt', 'sft'], nargs='?', default='cpt')
    p.add_argument('--model', default='Qwen/Qwen3.5-0.8B')
    p.add_argument('--revision')
    p.add_argument('--data', help='prepared KAI data directory for real length and supervision shapes')
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--parallelism', choices=['auto', 'single', 'ddp', 'fsdp2', *verify_combo.MP], default='auto',
                   help='auto compares single and DDP, or fits one layout across all fixed combo arms')
    from .mp_layout import parse_cuts
    p.add_argument('--nproc', type=int)
    p.add_argument('--mp-size', type=int, help='number of visible stages for --focus mp')
    p.add_argument('--mp-cuts', type=parse_cuts, help='decoder boundaries from Plan for --focus mp')
    p.add_argument('--activation-offload-mib', type=int, default=1024)
    p.add_argument('--mixed-precision', choices=['auto', 'off', 'bf16', 'fp16'], default='auto')
    p.add_argument('--optimizer', choices=['adafactor', 'adamw', 'lion', 'muon', 'mix'], default='adafactor')
    optimizer_mix.add_option(p)
    float8_training.add_options(p)
    p.add_argument('--compile', dest='compile_mode', choices=('off', 'block', 'mlp'), help='scope for compile (block) or combo (off)')
    from .model_flags import add_lastkv_option, check_lastkv
    from . import model_preset
    model_preset.add_option(p)
    add_lastkv_option(p)
    verify_combo.add_options(p)
    verify_combo.add_model_options(p)
    p.add_argument('--focus', choices=('all', 'combo', 'mp', 'fsdp2', 'execution', 'compile', 'ce', 'long-ce', 'lastkv',
                                       'packing', 'batching', 'gdn', 'packed-gdn', 'kernels', 'float8', 'ddp',
                                       *CONTEXT_MODES), default='all',
                   help='combo disables one optimization at a time, mp compares serial and pipelined MP, execution checks recomputation and transfers, '
                        'lastkv compares training cost and checks blending gradients, kernels compares decoder kernels, '
                        'cp and cp-fsdp2 split full sequences, ddp compares gradient copies, '
                        'float8 measures speed and drift against BF16, long-ce uses one full sequence, '
                        'fsdp2 compares communication policies, batching compares grouping policies, gdn diagnoses startup, packed-gdn compares GDN training')
    p.add_argument('--max-length', type=int, help='default 512, 1024 with --kai, 2048 for long-ce, lastkv or cp-fsdp2')
    p.add_argument('--examples', type=int, help='default 4, fixed at 1 for --focus long-ce or lastkv')
    p.add_argument('--token-budget', type=int)
    p.add_argument('--chunk-size', type=int, help='logit rows per CE chunk (default 256)')
    p.add_argument('--fused', action='store_true')
    p.add_argument('--streamed', action='store_true', help='compare PyTorch CE with gradients computed per tile')
    p.add_argument('--cut', action='store_true', help='compare unfiltered Cut CE on CUDA BF16')
    p.add_argument('--budget-seconds', type=int, default=300, help='total verification budget (default 300)')
    p.add_argument('--timeout', type=int,
                   help='explicit seconds per startup including warmup and per measurement. '
                        'Default 120, adaptive CUDA warmup up to 240, GDN and compile 240')
    add_compile_workers(p)
    p.add_argument('--gdn-kernels', choices=('auto', 'off'), default='auto',
                   help='use off to compare with PyTorch GDN without the local CUDA probe')
    p.add_argument('--gdn-probe-seconds', type=int,
                   help='CUDA GDN probe limit (15%% of budget up to 45s, no extra cap for GDN modes)')
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--json', type=Path, metavar='FILE', help='also save measurements to a new JSON file')
    args = p.parse_args(argv)
    args.started = started
    check_compile_workers(p, args)
    optimizer_mix.check_args(p, args)
    verify_combo.check(p, args)
    if args.focus != 'combo':
        if args.compile_mode and (args.focus != 'compile' or args.compile_mode == 'off'):
            p.error('--compile block or mlp requires --focus compile or combo')
        args.compile_mode = args.compile_mode or 'block'
        if args.chunk_size is None:
            args.chunk_size = 256
    gdn_focus = args.focus in ('gdn', 'packed-gdn')
    args._auto_timeout = args.timeout is None
    if args._auto_timeout:
        compiling = args.focus == 'compile' or args.focus == 'combo' and args.compile_mode != 'off'
        args.timeout = 240 if gdn_focus or compiling else 120
    if gdn_focus and (args.device != 'cuda' or args.gdn_kernels == 'off'):
        p.error(f'--focus {args.focus} needs CUDA and enabled GDN kernels')
    if args.focus == 'gdn' and (args.data or args.token_budget is not None):
        p.error('--focus gdn only probes kernels and does not run training updates')
    long_ce = args.focus in SINGLE_SEQUENCE
    if args.focus == 'float8':
        if args.float8 == 'off':
            p.error('Select a float8 recipe to compare with BF16')
        args.float8 = args.float8 or 'tensorwise'
        float8_training.check(p, args)
        args.mixed_precision = 'bf16'
    elif args.float8 is not None:
        p.error('--float8 requires --focus float8')
    if args.focus == 'kernels' and args.device != 'cuda':
        p.error('--focus kernels requires CUDA')
    if verify_combo.layout(args) == 'mp':
        if args.focus == 'mp' and (args.device != 'cuda' or args.parallelism != 'auto' or args.token_budget is not None):
            p.error('--focus mp requires CUDA with no --parallelism or token budget')
        if args.mp_cuts:
            if args.mp_size not in (None, len(args.mp_cuts) + 1):
                p.error('--mp-size and --mp-cuts disagree')
            args.mp_size = len(args.mp_cuts) + 1
    elif args.mp_size is not None or args.mp_cuts:
        p.error('MP options require --focus mp or a combo MP layout')
    if args.focus in GROUP_FOCUS:
        if args.parallelism != 'auto' or args.token_budget is not None:
            p.error(f'--focus {args.focus} sets the parallel mode and requires a fixed batch')
        if args.focus in ('fsdp2', 'cp-fsdp2') and args.mixed_precision == 'fp16':
            p.error('FSDP2 supports BF16 or FP32')
        if args.focus in CONTEXT_MODES and (args.stage != 'cpt' or args.data or args.examples is not None):
            p.error(f'--focus {args.focus} uses synthetic fixed-length CPT only')
    if args.activation_offload_mib < 1:
        p.error('--activation-offload-mib must be positive')
    if args.focus in ('mp', 'execution', 'compile', 'long-ce', 'lastkv', 'packing', 'batching', 'gdn', 'packed-gdn', 'kernels', 'float8'):
        if args.parallelism == 'ddp' or args.nproc is not None:
            p.error('DDP requires --focus all or --focus ce')
        args.parallelism = 'single'
    if long_ce and (args.data or args.examples not in (None, 1) or args.token_budget is not None):
        p.error(f'--focus {args.focus} uses one synthetic sequence with --max-length')
    if args.fused and args.focus not in ('ce', 'long-ce', 'all', 'combo'):
        p.error('--fused requires a CE comparison')
    if (args.streamed or args.cut) and args.focus not in ('ce', 'long-ce', 'all', 'combo'):
        p.error('--streamed and --cut require --focus ce, long-ce or all')
    args._auto_length = args.max_length is None
    if args.max_length is None:
        args.max_length = 2048 if long_ce or args.focus == 'cp-fsdp2' else 1024 if args.kai else 512
    if args.focus == 'lastkv' and args.lastkv_chunk_size is None:
        args.lastkv_chunk_size = model_preset.LASTKV_CHUNK_SIZE
    if args.lastkv_chunk_size is not None and args.focus not in (
            'lastkv', 'mp', 'fsdp2', 'execution', 'ce', 'long-ce', 'compile', 'combo', 'ddp',
            'all', 'packing', 'batching', 'kernels'):
        p.error('Use --focus lastkv to measure LastKV training cost')
    check_lastkv(p, args)
    verify_combo.check_model(p, args)
    if args.focus == 'lastkv' and args.max_length - 1 <= 2 * args.lastkv_chunk_size:
        p.error('LastKV comparison needs at least three chunks to exercise shared history. '
                'Increase --max-length or decrease --lastkv-chunk-size')
    if args.examples is None and args.focus not in ('combo', 'mp', *GROUP_FOCUS):
        args.examples = 1 if long_ce else 4
    if args.focus == 'cp':
        args.examples = 1
    min_examples = 1 if long_ce or args.focus == 'combo' else 2
    if (args.budget_seconds < 1 or args.max_length < 4 or (args.examples is not None and args.examples < min_examples)
            or args.repeats < 3 or args.timeout < 1
            or args.gdn_probe_seconds is not None and args.gdn_probe_seconds < 1
            or args.chunk_size < 1 or args.token_budget is not None and args.token_budget < 1):
        p.error(f'Use length >= 4, examples >= {min_examples}, repeats >= 3 and positive budgets, chunk size and timeout')
    if args.json and args.json.exists():
        p.error('Choose a new JSON filename')
    try:
        with setup_budget(started + args.budget_seconds):
            import torch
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
