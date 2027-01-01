"""On-policy RLOO with exact or structured JSON rewards and optional sampling probes."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
from time import perf_counter

from . import data_cache, full, lineage, mp_layout, prepare_sft, prepare_stage, qwen, rl_rewards, wandb_monitor, wsd
from . import train as sft
from .engine.signature import engine_sources


def advantages(rewards):
    """Return reward minus the leave-one-out baseline; no group std or length scaling."""
    if len(rewards) < 2:
        raise ValueError('Need two or more independent samples')
    total = sum(rewards)
    return [r - (total - r) / (len(rewards) - 1) for r in rewards]


def tasks(path, tokenizer, limit, budget):
    with path.open(encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            text = qwen.render_prompt(tokenizer, [{'role': 'user', 'content': row['prompt']}])
            prompt = tokenizer.encode(text, add_special_tokens=False)
            answer = tokenizer.encode(row['answer'], add_special_tokens=False)
            if len(prompt) + budget > limit or len(answer) + 1 > budget:
                raise ValueError(f'{path.name}:{line_no}: prompt + budget or answer + EOS exceeds limits')
            yield prompt, row['answer']


def score(tokenizer, tokens, expected, verifier='exact'):
    """No prefix/substring credit, no special-token hiding, no credit for truncated answers."""
    verdict = rl_rewards.grade(tokenizer, tokens, expected, verifier)
    return verdict.reward, verdict.ended


def rollout(model, tokenizer, prompt, device, budget, *, sample):
    if hasattr(model, '_kai_host_weights'):
        return bucketed_rollout(model, tokenizer, prompt, device, budget, sample=sample)
    return _generate(model, tokenizer, prompt, device, budget, sample=sample, count=1)[0]


def _generate(model, tokenizer, prompt, device, budget, *, sample, count):
    import torch
    from transformers import GenerationConfig

    # A fresh config avoids inherited top_k, top_p, repetition penalties or forced-EOS
    # processors: the training log probability must match the sampling policy.
    config = GenerationConfig(
        max_new_tokens=budget, do_sample=sample, temperature=1., top_k=0 if sample else 50,
        top_p=1., use_cache=not getattr(model, '_kai_no_cache', False), num_beams=1,
        eos_token_id=[tokenizer.eos_token_id, tokenizer.pad_token_id],
        pad_token_id=tokenizer.pad_token_id, num_return_sequences=count)
    x = torch.tensor([prompt], dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad(), full.precision(model):
        output = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                generation_config=config)
    # Finished rows are padded while their peers decode. Score and backprop
    # through the first stop token only, never through synthetic padding.
    stops = (tokenizer.eos_token_id, tokenizer.pad_token_id)
    answers = []
    for tokens in output[:, len(prompt):].tolist():
        end = next((i + 1 for i, t in enumerate(tokens) if t in stops), len(tokens))
        answers.append(tokens[:end])
    return answers


def sample_group(model, tok, prompt, expected, device, args, attempt, *, pause=None):
    """Draw a whole group under one policy. A partial group has no side effects on the cursor."""
    import torch

    torch.manual_seed((args.seed + attempt) % (2**63))
    samples = []
    for offset in range(0, args.group_size, args.rollout_batch_size):
        if pause and pause():
            return None
        count = min(args.rollout_batch_size, args.group_size - offset)
        if count == 1:
            samples.append(rollout(model, tok, prompt, device, args.max_new_tokens, sample=True))
        else:
            samples.extend(_generate(model, tok, prompt, device, args.max_new_tokens, sample=True, count=count))
    results = [rl_rewards.grade(tok, tokens, expected, args.verifier) for tokens in samples]
    return samples, [v.reward for v in results], rl_rewards.group_metrics(samples, results)


def bucketed_rollout(model, tokenizer, prompt, device, budget, *, sample):
    """Uncached right-padded TPU decode; sample the true softmax on the host."""
    import torch

    model.eval()
    tokens = list(prompt)
    stops = {tokenizer.eos_token_id, tokenizer.pad_token_id}
    with torch.no_grad(), full.precision(model):
        for _ in range(budget):
            pad = (-len(tokens)) % 64
            ids = torch.tensor([tokens + [tokenizer.pad_token_id] * pad], dtype=torch.long, device=device)
            mask = torch.tensor([[1] * len(tokens) + [0] * pad], dtype=torch.long, device=device)
            last = torch.tensor([len(tokens) - 1], dtype=torch.long, device=device)
            scores = model(input_ids=ids, attention_mask=mask, logits_to_keep=last,
                           use_cache=False).logits.reshape(-1).float().cpu()
            token = int(torch.multinomial(scores.softmax(-1), 1).item() if sample else scores.argmax().item())
            tokens.append(token)
            if token in stops:
                break
    return tokens[len(prompt):]


def evaluate(model, tok, data, device, budget, clock=None, *, verifier='exact'):
    from collections import Counter

    outcomes = Counter()
    for prompt, expected in data:
        if clock and clock.due():
            return None
        answer = rollout(model, tok, prompt, device, budget, sample=False)
        outcomes[rl_rewards.grade(tok, answer, expected, verifier).reason] += 1
    return dict(n=len(data), exact=outcomes['correct'] / len(data),
                ended=(len(data) - outcomes['truncated']) / len(data), outcomes=dict(outcomes))


def policy_step(model, optimizer, scaler, prompt, samples, rewards, pad, device):
    import torch

    weights = advantages(rewards)
    if not any(weights):
        raise ValueError('A zero-advantage group is not an optimizer step')
    model.train()  # Qwen attention dropout is zero.
    for _ in range(12):
        full.zero_grad(model, optimizer)
        objective = 0.
        for tokens, weight in zip(samples, weights, strict=True):
            # CE is -sum(log p); positive advantage increases log probability.
            # Backpropagate each sample separately to bound the logits' peak memory.
            ce = sft.loss_sum(model, [sft.Example(prompt, tokens)], pad, device)
            loss = ce * (weight / len(samples))
            objective += loss.detach()
            scaler.scale(loss).backward()
        if not torch.isfinite(objective).item():
            raise FloatingPointError('Non-finite policy objective')
        if getattr(model, '_kai_full', False):
            full.check_gradients(model)
        scaler.unscale_(optimizer)
        parameters = full.gradient_parameters(model)
        norm = torch.nn.utils.get_total_norm([p.grad for p in parameters if p.grad is not None],
                                             foreach=False)
        value = norm.item()
        if value == 0:
            raise FloatingPointError('Zero policy gradient; refusing a fake update')
        if not math.isfinite(value):
            # Finite elements can still overflow their aggregate norm. Do not
            # let clipping zero them out and advance the optimizer or momentum.
            if not scaler.is_enabled():
                raise FloatingPointError('Non-finite policy gradient norm')
            next_scale = scaler.get_scale() * scaler.get_backoff_factor()
            if next_scale <= 0:
                raise FloatingPointError('FP16 gradient scale exhausted')
            scaler.update(new_scale=next_scale)
            scale_state = scaler.state_dict()
            scale_state['_growth_tracker'] = 0
            scaler.load_state_dict(scale_state)
            continue
        torch.nn.utils.clip_grads_with_norm_(parameters, 1., norm, foreach=False)
        old = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old:
            full.refreshed(model)
            return objective.item(), value
    raise FloatingPointError('Persistent FP16 overflow')


def run(args):
    with ExitStack() as stack:
        return train(args, stack)


def probe(model, tok, train, device, args, signature):
    """Measure frozen-policy signal on distinct training prompts, without any updates."""
    order = list(range(len(train)))
    random.Random(args.seed).shuffle(order)
    stats = rl_rewards.RolloutStats()
    started = perf_counter()
    with ExitStack() as stack:
        log = None
        if args.output:
            args.output.mkdir(parents=True)
            log = stack.enter_context((args.output / 'metrics.jsonl').open('x', encoding='utf-8'))
        for attempt, index in enumerate(order[:args.probe_groups]):
            prompt, expected = train[index]
            _, _, metrics = sample_group(model, tok, prompt, expected, device, args, attempt)
            stats.add(metrics)
            row = dict(probe_group=attempt + 1, train_row=index + 1, **metrics)
            line = json.dumps(row, allow_nan=False)
            if log:
                print(line, file=log, flush=True)
            print(line, flush=True)
    result = dict(status='probe', training_complete=False, verifier=args.verifier,
                  seed=args.seed, group_size=args.group_size, rollout_batch_size=args.rollout_batch_size,
                  max_new_tokens=args.max_new_tokens, train_sha256=signature['data']['train']['sha256'],
                  parent_sha256=signature['parent']['checkpoint_sha256'],
                  source_sha256=signature['source_sha256'], seconds=perf_counter() - started,
                  rollouts=stats.report())
    if args.output:
        sft.write_json(args.output / 'summary.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'source_sha256'}), flush=True)
    return result


def _resolve_policy(args, saved):
    """Local and Hub resumes must reproduce the same group order, sampling and reward."""
    for name, default in (('verifier', 'exact'), ('rollout_batch_size', 1), ('seed', 42),
                          ('max_length', 512), ('max_new_tokens', 32), ('group_size', 4),
                          ('validation_prompts', 32)):
        previous = (saved or {}).get(name, default)
        requested = getattr(args, name, None)
        if saved is not None and requested is not None and requested != previous:
            raise ValueError(f"Resume mismatch: cannot change --{name.replace('_', '-')}")
        value = previous if requested is None else requested
        if type(value) is not type(default):
            raise ValueError(f'Invalid RL setting: {name}')
        setattr(args, name, value)
    if args.verifier not in ('exact', 'json'):
        raise ValueError('Invalid RL verifier')
    if args.group_size < 2 or not 2 <= args.max_new_tokens < args.max_length or args.validation_prompts < 1:
        raise ValueError('Require group size >= 2, 2 <= max-new-tokens < max-length and positive validation-prompts')
    if not 1 <= args.rollout_batch_size <= args.group_size:
        raise ValueError('--rollout-batch-size must be between 1 and --group-size')
    if args.device == 'tpu' and args.rollout_batch_size != 1:
        raise ValueError('TPU decoding requires --rollout-batch-size 1')
    if saved is not None:
        full.restore_lion(args, saved)
        mp_layout.restore(args, saved)
        if not args._lr_explicit:
            args.learning_rate = saved.get('lr')
        if (saved.get('objective') != f'rloo-{args.verifier}-v1'
                or saved.get('optimizer') != full.OPTIMIZER_IDS[args.optimizer]
                or type(args.learning_rate) not in (int, float) or not math.isfinite(args.learning_rate)
                or args.learning_rate <= 0 or args.learning_rate != saved.get('lr')):
            raise ValueError('Resume mismatch: invalid or changed RL objective, optimizer or learning rate')


def _attempt_offset(step, cursor, limit):
    if type(step) is not int or step < 0 or not isinstance(cursor, dict):
        raise ValueError('Invalid checkpoint progress cursor')
    if step > 0 and 'attempts' not in cursor:
        raise ValueError('RL checkpoint has no attempts cursor; refusing to infer it from optimizer step. '
                         'Restore the original checkpoint/receipt; --finalize-only cannot guess it')
    offset = cursor.get('attempts', 0)
    if type(offset) is not int or not step <= offset <= limit:
        raise ValueError('Invalid checkpoint progress cursor')
    return offset


def _check_references(data):
    # Include the entire validation split, even when the run uses a small cap.
    for name in ('train', 'validation'):
        path = data / f'{name}.jsonl'
        with path.open(encoding='utf-8') as stream:
            for n, raw in enumerate(stream, 1):
                try:
                    rl_rewards.check_reference(json.loads(raw)['answer'], 'json')
                except ValueError:
                    raise ValueError(f'{path.name}:{n}: --verifier json requires one strict JSON '
                                     'object with unique keys in answer') from None


def train(args, stack):
    budget = getattr(args, 'budget', None)
    checkpoint_timer = getattr(args, 'checkpoint_timer', None)
    backup_repo = getattr(args, 'backup_repo', None)
    if backup_repo:
        from .timebox import private_api
        private_api(backup_repo)
    data, out = args.data, args.output
    saved, previous_cursor = None, {}
    if args.resume:
        import torch

        args.resume = sft.resolve_checkpoint(args.resume)
        state = torch.load(args.resume, map_location='cpu', weights_only=True, mmap=True)
        if not isinstance(state, dict) or not isinstance(state.get('signature'), dict) \
                or state['signature'].get('stage') != 'rl':
            raise ValueError('--resume requires a KAI checkpoint from the same training stage')
        saved = dict(state['signature'], step=state.get('step'))
        previous_cursor = state.get('extra', {})
        del state
        _resolve_policy(args, saved)
    args.model, args.revision = lineage.training_model(args, 'rl')
    tok = qwen.load_tokenizer(args.model, args.revision)
    snaps = lineage.snapshot(args.model)
    parent = (saved.get('parent') if saved is not None and not args.init_full else
              full.inspect(args.init_full, 'rl', args.model, args.revision, tok, snaps))
    if not isinstance(parent, dict) or parent.get('stage') != 'sft':
        raise ValueError('RL requires a completed SFT parent in its training lineage')
    args.architecture_config = parent['architecture']
    def verify_data():
        return prepare_stage.verify(data, 'rl')

    cached = data_cache.load(args, stack, data, 'rl', tok, verify_data, budget=args.max_new_tokens)
    if cached is not None:
        manifest, train, valid = cached
    else:
        manifest = verify_data()
        train, valid = [list(tasks(data / f'{split}.jsonl', tok, args.max_length, args.max_new_tokens))
                        for split in ('train', 'validation')]
    if args.verifier == 'json':
        _check_references(data)
    if saved and (saved.get('data') != manifest['files'] or not isinstance(saved.get('parent'), dict)
                  or saved['parent'].get('checkpoint_sha256') != parent['checkpoint_sha256']):
        raise ValueError('Resume mismatch: RL data or SFT checkpoint changed')
    valid = valid[:args.validation_prompts]
    # Mixed-reward groups are unknowable before rollout. This is the upper
    # bound on updates; skipped groups do not consume any warmup steps.
    attempt_limit = args.epochs * len(train)
    start_step = (saved or {}).get('step', 0)
    start_attempt = _attempt_offset(start_step, previous_cursor, attempt_limit)
    planned = min(args.max_steps, attempt_limit)
    schedule = wsd.select(args, planned, saved)
    groups = attempt_limit - start_attempt if start_step < args.max_steps else 0
    if args.probe_groups:
        groups = min(len(train), args.probe_groups)
    counts = dict(train_prompts=len(train), validation_prompts=len(valid), verifier=args.verifier,
                  group_size=args.group_size, rollout_batch_size=args.rollout_batch_size,
                  start_attempt=start_attempt, start_step=start_step, max_new_tokens=args.max_new_tokens,
                  max_groups=groups, max_sampled_tokens=groups * args.group_size * args.max_new_tokens,
                  max_optimizer_steps=0 if args.probe_groups else min(groups, max(0, args.max_steps - start_step)))
    if args.dry_run:
        counts.update(wsd.preview(schedule))
    print(json.dumps(counts), flush=True)
    if args.dry_run:
        return counts
    if out is not None and (out.exists() or out.is_symlink()):
        raise FileExistsError('Choose a new run directory')
    import torch

    from . import precision

    device, _, hardware = sft.configure_device(args.device)
    dtype = precision.runtime(torch, args, device, hardware)
    torch.manual_seed(args.seed)
    from transformers import GenerationConfig
    model = sft.create_model(args, dtype, device, hardware)
    model.generation_config = GenerationConfig()  # no inherited sampling processors
    if getattr(model.config, 'attention_dropout', 0):
        raise ValueError('On-policy re-scoring requires disabled dropout')
    if not args.resume:
        full.initialize(model, args.init_full, parent)
    signature = dict(stage='rl', objective=f'rloo-{args.verifier}-v1', parent=parent, model=args.model,
                     revision=args.revision, dtype=str(dtype), snapshots=snaps,
                     template_sha256=lineage.template_hash(tok), data=manifest['files'],
                     seed=args.seed, method='full', lr=args.learning_rate, group_size=args.group_size,
                     attention_backend=hardware['attention_backend'],
                     gdn_kernel_packages=hardware.get('gdn_kernel_packages', {}),
                     max_length=args.max_length, max_new_tokens=args.max_new_tokens,
                     validation_prompts=args.validation_prompts,
                     source_sha256={Path(f).name: prepare_sft.file_hash(Path(f))
                                    for f in (__file__, qwen.__file__, sft.__file__, lineage.__file__,
                                              data_cache.__file__, rl_rewards.__file__)})
    if args.verifier != 'exact':
        signature['verifier'] = args.verifier
    if args.rollout_batch_size != 1:
        signature['rollout_batch_size'] = args.rollout_batch_size
    from . import runtime_identity
    runtime_identity.bind(signature)
    signature['source_sha256'].update(engine_sources())
    if device.type == 'cuda':
        from . import acceleration
        signature.update(acceleration.gdn_signature(hardware))
        signature['source_sha256']['acceleration.py'] = prepare_sft.file_hash(Path(acceleration.__file__))
        if args.mixed_precision is not None or args.tf32 is not None:
            signature['tf32'] = hardware['tf32']
            signature['source_sha256']['precision.py'] = prepare_sft.file_hash(Path(precision.__file__))
    from kai_model import architecture, architecture_config, forward
    signature.update(full.signature(args))
    wsd.record(signature, schedule)
    if getattr(args, 'optimizer', None) == 'lion':
        from . import lion
        signature['source_sha256']['lion.py'] = prepare_sft.file_hash(Path(lion.__file__))
    signature['source_sha256'].update({Path(f).name: prepare_sft.file_hash(Path(f))
                                        for f in (full.__file__, architecture.__file__, architecture_config.__file__, forward.__file__)})
    if args.device == 'tpu':
        from . import tpu_full
        signature['source_sha256']['tpu_full.py'] = prepare_sft.file_hash(Path(tpu_full.__file__))
    if args.probe_groups:
        return probe(model, tok, train, device, args, signature)
    optimizer = full.optimizer(model, args.learning_rate, getattr(args, 'optimizer', 'adafactor'))
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    cursor, tracking = {}, {}
    step = start = sft.resume(args.resume, signature, model, optimizer, scaler,
                              extra=cursor, tracking=tracking) if args.resume else 0
    offset = _attempt_offset(start, cursor, attempt_limit)
    if (start, offset) != (start_step, start_attempt):
        raise ValueError('RL checkpoint progress changed during preflight')
    at_stop = offset >= attempt_limit or start >= args.max_steps
    from .timebox import PeriodicBackup, finalization_mode
    finalize_only = finalization_mode(args, cursor, at_stop)
    periodic_backup = PeriodicBackup.configured(args, backup_repo)
    out.mkdir(parents=True)
    monitor = wandb_monitor.start(args, out, 'rl', tracking.get('wandb'), stack)
    sft.write_json(out / 'run.json', dict(
        signature=signature, hardware=hardware, start_step=start, epochs=args.epochs,
        max_steps=args.max_steps, start_attempt=offset, attempt_limit=attempt_limit,
        eval_every=args.eval_every,
        finalize_only=finalize_only, manifest=manifest, **({'budget': budget.info()} if budget else {}),
        **({'checkpoint_timer': checkpoint_timer.info()} if checkpoint_timer else {}),
        **({'hf_backup_repo': backup_repo,
            'hf_upload_every': periodic_backup.every if periodic_backup else 0}
           if backup_repo else {}),
        **({'wandb': monitor.identity} if monitor.identity is not None else {}), versions={
            name: version(name) for name in ('torch', 'transformers', 'accelerate')}))
    attempts, skipped, tokens, longest_attempt = offset, 0, 0, 0.
    periodic_validations = 0
    stats = rl_rewards.RolloutStats()
    saved = None

    def done():
        return attempts >= attempt_limit or step >= args.max_steps

    def save_checkpoint(path, *, published=False):
        nonlocal saved
        source_phase = cursor.get('phase')
        eligible = step > start or (finalize_only and step > 0
                                    and source_phase in (None, 'finalize', 'publish'))
        if published and not eligible:
            raise RuntimeError('Refusing to publish a checkpoint without a successful optimizer update')
        phase = ('publish' if published else
                 'finalize' if done() and eligible else
                 'no_updates' if done() else 'train')
        extra = dict(cursor, attempts=attempts, phase=phase)
        sft.checkpoint(path, signature, step, model, optimizer, scaler,
                       extra=extra, wandb=monitor.identity)
        saved = (step, attempts, phase)

    def insurance_checkpoint(prior_upload=None):
        if checkpoint_timer is None or not checkpoint_timer.requested():
            return None
        phase = 'finalize' if done() else 'train'
        same_snapshot = saved == (step, attempts, phase)
        if not same_snapshot:
            save_checkpoint(out / 'checkpoint.pt')
        return checkpoint_timer.publish(out, backup_repo, step, attempts, phase,
                                        prior_upload=prior_upload if same_snapshot else None)

    def pause_if_due(estimate=0.):
        if done():
            return False  # Terminal no-signal handling must run; never upload it as paused work.
        if budget and budget.due(estimate):
            budget.pause(out, start, step, save_checkpoint,
                         already_saved=saved == (step, attempts, 'train'))
            return True
        return False

    before = None
    if not finalize_only:
        if pause_if_due():
            return
        before = evaluate(model, tok, valid, device, args.max_new_tokens, clock=budget, verifier=args.verifier)
        if pause_if_due():
            return
        print(json.dumps(dict(step=start, validation=before)), flush=True)
        monitor.mark(validation_before=before)
    with (out / 'metrics.jsonl').open('x', encoding='utf-8') as log:
        if finalize_only:
            row = dict(finalize_only=True, step=step, attempts=attempts)
            print(json.dumps(row), file=log, flush=True)
            print(json.dumps(row), flush=True)
        for epoch in range(offset // len(train), args.epochs):
            order = list(range(len(train)))
            random.Random(args.seed + epoch).shuffle(order)
            for position, index in enumerate(order):
                if done():
                    break
                if epoch * len(train) + position < offset:
                    continue
                if pause_if_due(longest_attempt):
                    return
                began = perf_counter()
                prompt, expected = train[index]
                group = sample_group(model, tok, prompt, expected, device, args, attempts, pause=pause_if_due)
                if group is None:
                    return
                samples, rewards, metrics = group
                stats.add(metrics)
                attempts += 1
                current = dict(attempts=attempts, epoch=epoch + 1, train_row=index + 1,
                               sampled_at_step=step, rollout_seconds=perf_counter() - began, **metrics)
                if metrics['outcome'] != 'mixed':
                    skipped += 1
                    current.update(skipped='equal_rewards')
                else:
                    lr_metrics = wsd.apply(optimizer, args.learning_rate, schedule, step)
                    lr_metrics.setdefault('learning_rate', args.learning_rate)
                    loss, norm = policy_step(model, optimizer, scaler, prompt, samples, rewards,
                                             tok.pad_token_id, device)
                    step += 1
                    tokens += current['sampled_tokens']
                    current.update(policy_loss=loss, grad_norm=norm)
                    current.update(lr_metrics)
                    full.zero_grad(model, optimizer)
                current.update(step=step, seconds=perf_counter() - began)
                scheduled = (('policy_loss' in current and step % args.save_every == 0)
                             or (done() and step > start))
                if scheduled:
                    save_checkpoint(out / 'checkpoint.pt')
                timer_event = insurance_checkpoint() if 'policy_loss' in current else None
                if scheduled and timer_event is None and periodic_backup and not done() and periodic_backup.due(
                        step, args.save_every, budget=budget):
                    current['hub_backup'] = periodic_backup.publish(out, step)
                if ('policy_loss' in current and args.eval_every and step % args.eval_every == 0
                        and not done()):
                    validation_start = perf_counter()
                    validation = evaluate(model, tok, valid, device, args.max_new_tokens,
                                          clock=budget, verifier=args.verifier)
                    current['validation_seconds'] = perf_counter() - validation_start
                    if validation is None:
                        current['validation_kind'] = 'periodic_incomplete'
                    else:
                        periodic_validations += 1
                        current.update(validation_kind='periodic', validation_exact=validation['exact'],
                                       validation_ended=validation['ended'], validation=validation)
                if 'policy_loss' in current and timer_event is None:
                    timer_event = insurance_checkpoint(current.get('hub_backup'))
                if timer_event is not None:
                    current['checkpoint_timer'] = timer_event
                longest_attempt = max(longest_attempt, current['seconds'])
                if device.type == 'tpu':
                    current['peak_allocated_tpu_bytes'] = torch.accelerator.max_memory_allocated()
                if device.type == 'cuda':
                    current['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
                    current['peak_allocated_per_gpu'] = full.peaks(hardware)
                line = json.dumps(current, allow_nan=False)
                print(line, file=log, flush=True)
                print(line, flush=True)
                if 'policy_loss' in current:
                    monitor.log(current)
                if done():
                    break
                if pause_if_due():
                    return
            if done():
                break
    if (step == start and not finalize_only) or (finalize_only and step == 0):
        result = dict(start_step=start, step=step, attempts=attempts, skipped_this_run=skipped,
                      validation_before=before, status='no_signal', training_complete=False,
                      verifier=args.verifier, rollouts=stats.report(), policy_tokens_this_run=0,
                      **({'finalize_only': True} if finalize_only else {}))
        sft.write_json(out / 'summary.json', result)
        print(json.dumps(result), flush=True)
        raise RuntimeError('No mixed-reward groups; check task difficulty, format or length. No RL weights written.')
    # As in full training, terminal evaluation belongs to publication and cannot be
    # interrupted by the training budget. Each phase is checkpointed before proceeding.
    if saved != (step, attempts, 'finalize'):
        save_checkpoint(out / 'checkpoint.pt')
    after = evaluate(model, tok, valid, device, args.max_new_tokens, verifier=args.verifier)
    if saved != (step, attempts, 'publish'):
        save_checkpoint(out / 'checkpoint.pt', published=True)
    state = torch.load(out / 'checkpoint.pt', map_location='cpu', weights_only=True, mmap=True)
    checkpoint_step = state.get('step')
    extra = state.get('extra') or {}
    checkpoint_attempts = extra.get('attempts')
    published = extra.get('phase') == 'publish'
    del state
    if checkpoint_step != step or checkpoint_attempts != attempts or not published:
        raise RuntimeError(
            f'Refusing to publish summary: checkpoint progress mismatch '
            f'(checkpoint step/attempts {checkpoint_step}/{checkpoint_attempts}, '
            f'summary step/attempts {step}/{attempts})')
    artifact = full.result(out)
    result = dict(start_step=start, step=step, attempts=attempts, skipped_this_run=skipped,
                  policy_tokens_this_run=tokens, training_complete=True,
                  verifier=args.verifier, rollouts=stats.report(),
                  periodic_validations=periodic_validations,
                  **({'finalize_only': True} if finalize_only else {}),
                  validation_before=before, validation_after=after, **artifact)
    if periodic_backup:
        result['periodic_hub_backup'] = periodic_backup.report()
    if checkpoint_timer:
        result['checkpoint_timer'] = checkpoint_timer.report()
    sft.write_json(out / 'summary.json', result)
    monitor.mark(validation_after=after)
    if backup_repo:
        from .timebox import complete
        complete(out, backup_repo, step)
    print(json.dumps(result), flush=True)
    return result


def main(argv=None, *, prog=None):
    from .arguments import (add_runtime, apply_training_parallelism, check_attention_options,
                            check_model_split, require_model_source)
    from .timebox import configure, origin
    started = origin(perf_counter())

    p = argparse.ArgumentParser(prog=prog, description=__doc__, allow_abbrev=False)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--init-full', type=Path,
                   help='completed full Dense SFT run directory (required for fresh RL)')
    add_runtime(p)
    data_cache.add_options(p)
    p.add_argument('--optimizer', choices=('adafactor', 'lion'))
    p.add_argument('--learning-rate', type=float)
    p.add_argument('--verifier', choices=('exact', 'json'),
                   help='exact trimmed text (default) or a strict, type-checked JSON object')
    p.add_argument('--probe-groups', type=int, metavar='N',
                   help='sample up to N training prompts from frozen SFT weights, no updates or uploads')
    p.add_argument('--rollout-batch-size', type=int, metavar='N',
                   help='sample N answers concurrently within one group (CPU/CUDA, default 1)')
    wsd.add_options(p)
    p.set_defaults(seed=None)
    for name, default in [('max-steps', 100), ('epochs', 1), ('save-every', 10)]:
        p.add_argument('--' + name, type=int, default=default)
    p.add_argument('--max-length', type=int, help='prompt plus completion budget (default 512)')
    p.add_argument('--max-new-tokens', type=int, help='per-answer budget including stop (default 32)')
    p.add_argument('--group-size', type=int, help='independent samples per training prompt (default 4)')
    p.add_argument('--validation-prompts', type=int, help='maximum greedy validation prompts (default 32)')
    p.add_argument('--eval-every', type=int, default=0, metavar='N',
                   help='greedy validation every N successful updates (default 0, only before and after)')
    args = p.parse_args(argv)
    if not (args.init_full or args.resume):
        p.error('Fresh RL requires --init-full with a completed SFT run')
    if args.eval_every < 0:
        p.error('--eval-every must be non-negative')
    if args.probe_groups is not None:
        if args.probe_groups < 1 or args.dry_run or args.resume or args.finalize_only:
            p.error('--probe-groups requires N >= 1 and a fresh run without --dry-run or --resume')
        if args.eval_every:
            p.error('--probe-groups samples training prompts only and cannot run --eval-every')
        if any((args.hf_repo, args.time_limit, args.stop_after, args.upload_buffer, args.wandb_project, args.wandb_entity)):
            p.error('--probe-groups is local only and does not support uploads, time limits or W&B')
        args.no_hf_upload = args.no_wandb = True
    if not args.resume:
        try:
            _resolve_policy(args, None)
        except ValueError as error:
            p.error(str(error))
    wsd.check_args(p, args)
    args._optimizer_explicit = args.optimizer is not None
    args._lr_explicit = args.learning_rate is not None
    args.optimizer = args.optimizer or 'adafactor'
    if args.device == 'tpu' and args.optimizer != 'adafactor':
        p.error('Full TPU training requires --optimizer adafactor')
    apply_training_parallelism(p, args, stage='rl')
    check_model_split(p, args, full=True)
    check_attention_options(p, args)
    from .precision import check_args as check_precision_args

    check_precision_args(p, args)
    args.backup_repo, args.budget = configure(p, args, started)
    require_model_source(p, args)
    if args.learning_rate is None:
        args.learning_rate = full.default_lr('rl', args.optimizer)
    if not args.output and not (args.dry_run or args.probe_groups):
        p.error('--output is required unless --dry-run or --probe-groups')
    if any(value <= 0 or not math.isfinite(value) for key, value in vars(args).items()
           if type(value) in (int, float) and key not in ('seed', 'warmup_steps', 'eval_every', 'hf_upload_every')):
        p.error('Training sizes and learning rate must be positive and finite')
    return run(args)


if __name__ == '__main__':
    main()
