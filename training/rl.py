"""Single-device on-policy RLOO with exact verifiers. Optimizes only sampled answer tokens."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
from time import perf_counter

from . import data_cache, full, lineage, prepare_sft, prepare_stage, qwen, wandb_monitor, wsd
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


def score(tokenizer, tokens, expected):
    """No prefix/substring credit, no special-token hiding, no credit for truncated answers."""
    end = {tokenizer.eos_token_id, tokenizer.pad_token_id}
    terminal = bool(tokens) and tokens[-1] in end
    if not terminal:
        return 0, False
    forbidden = set(tokenizer.all_special_ids)
    if any(t in forbidden or t >= len(tokenizer) for t in tokens[:-1]):
        return 0, True
    decoded = tokenizer.decode(tokens[:-1], skip_special_tokens=False,
                               clean_up_tokenization_spaces=False)
    return int(decoded.strip() == expected), True


def rollout(model, tokenizer, prompt, device, budget, *, sample):
    import torch
    from transformers import GenerationConfig

    if hasattr(model, '_kai_host_weights'):
        return bucketed_rollout(model, tokenizer, prompt, device, budget, sample=sample)
    # A fresh config avoids inherited top_k, top_p, repetition penalties or forced-EOS
    # processors: the training log probability must match the sampling policy.
    config = GenerationConfig(
        max_new_tokens=budget, do_sample=sample, temperature=1., top_k=0 if sample else 50,
        top_p=1., use_cache=not getattr(model, '_kai_no_cache', False), num_beams=1,
        eos_token_id=[tokenizer.eos_token_id, tokenizer.pad_token_id],
        pad_token_id=tokenizer.pad_token_id)
    x = torch.tensor([prompt], dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad(), full.precision(model):
        output = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                generation_config=config)
    return output[0, len(prompt):].tolist()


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


def evaluate(model, tok, data, device, budget, clock=None):
    good = ended = 0
    for prompt, expected in data:
        if clock and clock.due():
            return None
        answer = rollout(model, tok, prompt, device, budget, sample=False)
        reward, terminal = score(tok, answer, expected)
        good += reward
        ended += terminal
    return dict(n=len(data), exact=good / len(data), ended=ended / len(data))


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
        norm = torch.nn.utils.clip_grad_norm_(
            full.gradient_parameters(model), 1.,
            foreach=False, error_if_nonfinite=not scaler.is_enabled())
        old = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old:
            if norm.item() == 0:
                raise FloatingPointError('Zero policy gradient; refusing a fake update')
            full.refreshed(model)
            return objective.item(), norm.item()
    raise FloatingPointError('Persistent FP16 overflow')


def run(args):
    with ExitStack() as stack:
        return train(args, stack)


def train(args, stack):
    budget = getattr(args, 'budget', None)
    backup_repo = getattr(args, 'backup_repo', None)
    if backup_repo:
        from .timebox import private_api
        private_api(backup_repo)
    data, out = args.data, args.output
    args.model, args.revision = lineage.training_model(args, 'rl')
    tok = qwen.load_tokenizer(args.model, args.revision)
    snaps = lineage.snapshot(args.model)
    parent = full.inspect(args.init_full, 'rl', args.model, args.revision, tok, snaps)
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
    valid = valid[:args.validation_prompts]
    saved = None
    if args.resume:
        import torch

        state = torch.load(args.resume, map_location='cpu', weights_only=True, mmap=True)
        saved = state['signature']
        del state
        full.restore_lion(args, saved)
    # Mixed-reward groups are unknowable before rollout. This is the upper
    # bound on updates; skipped groups do not consume any warmup steps.
    planned = min(args.max_steps, args.epochs * len(train))
    schedule = wsd.select(args, planned, saved)
    counts = dict(train_prompts=len(train), validation_prompts=len(valid))
    if args.dry_run:
        counts.update(wsd.preview(schedule))
    print(json.dumps(counts), flush=True)
    if args.dry_run:
        return
    if out.exists() or out.is_symlink():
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
    full.initialize(model, args.init_full, parent)
    optimizer = full.optimizer(model, args.learning_rate, getattr(args, 'optimizer', 'adafactor'))
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    signature = dict(stage='rl', objective='rloo-exact-v1', parent=parent, model=args.model,
                     revision=args.revision, dtype=str(dtype), snapshots=snaps,
                     template_sha256=lineage.template_hash(tok), data=manifest['files'],
                     seed=args.seed, method='full', lr=args.learning_rate, group_size=args.group_size,
                     attention_backend=hardware['attention_backend'],
                     gdn_kernel_packages=hardware.get('gdn_kernel_packages', {}),
                     max_length=args.max_length, max_new_tokens=args.max_new_tokens,
                     validation_prompts=args.validation_prompts,
                     source_sha256={Path(f).name: prepare_sft.file_hash(Path(f))
                                    for f in (__file__, qwen.__file__, sft.__file__, lineage.__file__, data_cache.__file__)})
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
    cursor, tracking = {}, {}
    step = start = sft.resume(args.resume, signature, model, optimizer, scaler,
                              extra=cursor, tracking=tracking) if args.resume else 0
    attempt_limit = args.epochs * len(train)
    if type(start) is not int or start < 0:
        raise ValueError('Invalid checkpoint progress cursor')
    if args.resume and start > 0 and 'attempts' not in cursor:
        raise ValueError('RL checkpoint has no attempts cursor; refusing to infer it from optimizer step. '
                         'Restore the original checkpoint/receipt; --finalize-only cannot guess it')
    # RL already had skipped groups, so only a zero-step legacy cursor may default to zero.
    offset = cursor.get('attempts', 0)
    if type(offset) is not int or not start <= offset <= attempt_limit:
        raise ValueError('Invalid checkpoint progress cursor')
    at_stop = offset >= attempt_limit or start >= args.max_steps
    from .timebox import finalization_mode
    finalize_only = finalization_mode(args, cursor, at_stop)
    out.mkdir(parents=True)
    monitor = wandb_monitor.start(args, out, 'rl', tracking.get('wandb'), stack)
    sft.write_json(out / 'run.json', dict(
        signature=signature, hardware=hardware, start_step=start, epochs=args.epochs,
        max_steps=args.max_steps, start_attempt=offset, attempt_limit=attempt_limit,
        finalize_only=finalize_only, manifest=manifest, **({'budget': budget.info()} if budget else {}),
        **({'hf_backup_repo': backup_repo} if backup_repo else {}),
        **({'wandb': monitor.identity} if monitor.identity is not None else {}), versions={
            name: version(name) for name in ('torch', 'transformers', 'accelerate')}))
    attempts, skipped, tokens, longest_attempt = offset, 0, 0, 0.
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
        before = evaluate(model, tok, valid, device, args.max_new_tokens, clock=budget)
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
                # Seed by attempt (not update) so skipped groups also replay identically.
                torch.manual_seed((args.seed + attempts) % (2**63))
                samples = []
                for _ in range(args.group_size):
                    if pause_if_due():
                        return  # Partial sampling group did not change weights or the resume cursor.
                    samples.append(rollout(model, tok, prompt, device, args.max_new_tokens, sample=True))
                results = [score(tok, answer, expected) for answer in samples]
                rewards, ended = zip(*results)
                attempts += 1
                current = dict(attempts=attempts, epoch=epoch + 1,
                               exact=sum(rewards) / len(rewards), ended=sum(ended) / len(ended),
                               sampled_tokens=sum(map(len, samples)))
                if len(set(rewards)) == 1:
                    skipped += 1
                    current.update(skipped='equal_rewards')
                else:
                    lr_metrics = wsd.apply(optimizer, args.learning_rate, schedule, step)
                    loss, norm = policy_step(model, optimizer, scaler, prompt, samples, rewards,
                                             tok.pad_token_id, device)
                    step += 1
                    tokens += current['sampled_tokens']
                    current.update(policy_loss=loss, grad_norm=norm)
                    current.update(lr_metrics)
                    full.zero_grad(model, optimizer)
                current.update(step=step, seconds=perf_counter() - began)
                if (('policy_loss' in current and step % args.save_every == 0)
                        or (done() and step > start)):
                    save_checkpoint(out / 'checkpoint.pt')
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
        sft.write_json(out / 'summary.json', dict(
            start_step=start, step=step, attempts=attempts, skipped_this_run=skipped,
            validation_before=before, status='no_signal',
            **({'finalize_only': True} if finalize_only else {})))
        raise RuntimeError('No mixed-reward groups; check task difficulty, format or length. No RL weights written.')
    # As in full training, terminal evaluation belongs to publication and cannot be
    # interrupted by the training budget. Each phase is checkpointed before proceeding.
    if saved != (step, attempts, 'finalize'):
        save_checkpoint(out / 'checkpoint.pt')
    after = evaluate(model, tok, valid, device, args.max_new_tokens)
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
                  **({'finalize_only': True} if finalize_only else {}),
                  validation_before=before, validation_after=after, **artifact)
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
    p.add_argument('--init-full', type=Path, required=True, help='completed full Dense SFT run directory')
    add_runtime(p)
    data_cache.add_options(p)
    p.add_argument('--optimizer', choices=('adafactor', 'lion'))
    p.add_argument('--learning-rate', type=float)
    wsd.add_options(p)
    for name, default in [('max-steps', 100), ('epochs', 1), ('max-length', 512),
                          ('max-new-tokens', 32), ('group-size', 4), ('save-every', 10),
                          ('validation-prompts', 32)]:
        p.add_argument('--' + name, type=int, default=default)
    args = p.parse_args(argv)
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
    if not args.output and not args.dry_run:
        p.error('--output is required unless --dry-run')
    if args.group_size < 2 or args.max_new_tokens < 2 or args.max_new_tokens >= args.max_length:
        p.error('Require group size >= 2 and 2 <= max-new-tokens < max-length')
    if any(value <= 0 or not math.isfinite(value) for key, value in vars(args).items()
           if type(value) in (int, float) and key not in ('seed', 'warmup_steps')):
        p.error('Training sizes and learning rate must be positive and finite')
    return run(args)


if __name__ == '__main__':
    main()
