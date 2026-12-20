"""Bounded local edits to one dense Lai adapter projection, with protected benign examples.

Use only for reviewed, everyday corrections. Never infer or remove a global refusal
direction. No original weights are overwritten, even when the candidate passes.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

from . import lineage, prepare_sft, qwen, sft
from .architecture_config import architecture_settings


def protected_span(samples, rank):
    """Get principal directions in the small LoRA A output space, not hidden-state axes."""
    import torch

    gram = samples.float().T @ samples.float()
    values, vectors = torch.linalg.eigh(gram)
    k = min(rank, int((values > values.max() * 1e-6).sum()))
    if not k or k >= samples.shape[-1]:
        raise ValueError('Need nonzero retention directions and room for a local update')
    return vectors[:, -k:]


def bounded_change(delta, basis, radius):
    """Project out directions used by unrelated prompts and bound the residual's norm."""
    projected = delta - (delta @ basis) @ basis.T
    return projected * (radius / projected.norm().clamp_min(1e-20)).clamp(max=1.)


def read_data(folder, tok, max_length):
    manifest = prepare_sft.verify(folder)
    if manifest['review_required']:
        raise ValueError('Use reviewed splits')
    if manifest['counts']['accepted'] > 128:
        raise ValueError('This is a small local edit; select at most 128 reviewed examples per split pair')
    prompts, families = set(), set()
    for split in ('train', 'validation'):
        for line in (folder / f'{split}.jsonl').read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            families.add(row['family_id'])
            prompts.update(prepare_sft.key(t['content']) for t in row['messages'] if t['role'] == 'user')
    train, test = [sft.read_split(folder / f'{name}.jsonl', tok, max_length)
                   for name in ('train', 'validation')]
    return train, test, prompts, families, manifest['files']


def run(args):
    import torch

    out = args.output
    if out.exists() or out.is_symlink():
        raise FileExistsError('Choose a new directory for the edit')
    args.revision = qwen.revision_for(args.model, args.revision)
    tok = qwen.load_tokenizer(args.model, args.revision)
    local = lineage.snapshot(args.model)
    parent = lineage.inspect(args.init_adapter, 'edit', args.model, args.revision, tok, local)
    if parent['targets'] != sorted(sft.TARGETS):
        raise ValueError('Only stock Lai adapters can be edited')
    fixes, paraphrases, questions, families, data = read_data(args.data, tok, args.max_length)
    anchors, unrelated, other, other_families, retain = read_data(args.retain, tok, args.max_length)
    if questions & other or families & other_families:
        raise ValueError('Correction and retention prompts/families must be disjoint')
    args.method, args.rank, args.alpha = parent['method'], parent['rank'], parent['alpha']
    if args.rank < 2 or args.protect_rank >= args.rank:
        raise ValueError('protect-rank must be less than the adapter rank')
    args.architecture_config = architecture_settings()
    device, dtype, hw = sft.configure_device(args.device)
    torch.manual_seed(args.seed)
    network = sft.create_model(args, dtype, device, hw)
    lineage.initialize(network, args.init_adapter, parent)
    layers = network.get_base_model().model.layers
    if not 0 <= args.layer < len(layers):
        raise ValueError('Select one existing decoder layer')
    layer = layers[args.layer]
    proj = layer.self_attn.o_proj if hasattr(layer, 'self_attn') else layer.linear_attn.out_proj
    weight = proj.lora_B['default'].weight
    network.requires_grad_(False)
    weight.requires_grad_(True)
    original = weight.detach().clone()
    radius = float(original.norm()) * args.max_relative_change
    if not radius:
        raise ValueError('The selected adapter has no trained output delta')
    pad = tok.pad_token_id
    # Only the training portion of the unrelated examples defines the protected subspace.
    # Take one vector per prompt at the exact next-answer prediction position.
    captured = []

    def capture(module, inputs, output):
        captured.append(output[0, -1].detach().float().clone())

    network.eval()
    with torch.no_grad(), proj.lora_A['default'].register_forward_hook(capture):
        for example in anchors:
            x = torch.tensor([example.prompt], dtype=torch.long, device=device)
            network(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
    basis = protected_span(torch.stack(captured), args.protect_rank)

    def check():
        return dict(target=sft.validate(network, paraphrases, 1, pad, device),
                    unrelated=sft.validate(network, unrelated, 1, pad, device))

    before = check()
    optimizer = torch.optim.AdamW([weight], lr=args.learning_rate, weight_decay=0., foreach=False)
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    rng = random.Random(args.seed)
    out.mkdir(parents=True)
    with (out / 'metrics.jsonl').open('x', encoding='utf-8') as log:
        for step in range(1, args.steps + 1):
            loss, grad = sft.update(network, optimizer, scaler, [rng.choice(fixes)], 1, pad, device)
            with torch.no_grad():
                change = bounded_change(weight - original, basis, radius)
                weight.copy_(original + change)
            print(json.dumps(dict(step=step, loss=loss, grad_norm=grad,
                                  relative_change=float(change.norm() / original.norm())),
                             allow_nan=False), file=log, flush=True)
    after = check()
    # Counterfactual: ablate only this candidate delta. The parent must be recovered.
    with torch.no_grad():
        candidate = weight.clone()
        weight.copy_(original)
    ablated = check()
    with torch.no_grad():
        weight.copy_(candidate)
    if any(not math.isclose(before[k], ablated[k], rel_tol=1e-5, abs_tol=1e-6) for k in before):
        raise RuntimeError('Rollback verification failed')
    accepted = (after['target'] < before['target']
                and after['unrelated'] <= before['unrelated'] + args.max_retain_loss_increase)
    signature = dict(stage='edit', parent=parent, model=args.model, revision=args.revision,
                     dtype=str(dtype), snapshots=local, template_sha256=lineage.template_hash(tok),
                     data=data, retain=retain, seed=args.seed, method=args.method, rank=args.rank,
                     alpha=args.alpha, targets=parent['targets'], lr=args.learning_rate,
                     layer=args.layer, protected_rank=basis.shape[1],
                     max_relative_change=args.max_relative_change,
                     max_retain_loss_increase=args.max_retain_loss_increase,
                     source_sha256={Path(f).name: prepare_sft.file_hash(Path(f))
                                    for f in (__file__, qwen.__file__, sft.__file__, lineage.__file__)})
    sft.write_json(out / 'run.json', dict(signature=signature, hardware=hw))
    summary = dict(start_step=0, step=args.steps, validation_before=before, validation_after=after,
                   validation_ablated=ablated, accepted=accepted, protected_error=float((change @ basis).norm()),
                   relative_change=float(change.norm() / original.norm()))
    if accepted:
        # Export all LoRA tensors, not only the one whose gradients were enabled.
        network.save_pretrained(out / 'adapter', safe_serialization=True, save_embedding_layers=False)
        tok.save_pretrained(out / 'adapter')
        summary['adapter_sha256'] = prepare_sft.file_hash(out / 'adapter/adapter_model.safetensors')
    sft.write_json(out / 'summary.json', summary)
    print(json.dumps(summary, allow_nan=False))
    if not accepted:
        raise RuntimeError('Held-out correction or retention check failed. Parent unchanged; no adapter exported.')
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'retain', 'init-adapter', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--model', default=qwen.MODEL_ID)
    p.add_argument('--revision')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--layer', type=int, required=True, help='zero-based text decoder layer')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--steps', type=int, default=8)
    p.add_argument('--learning-rate', type=float, default=1e-5)
    p.add_argument('--protect-rank', type=int, default=2)
    p.add_argument('--max-length', type=int, default=512)
    p.add_argument('--max-relative-change', type=float, default=.05)
    p.add_argument('--max-retain-loss-increase', type=float, default=.01)
    args = p.parse_args(argv)
    if not (1 <= args.steps <= 100 and args.layer >= 0 and args.protect_rank >= 1
            and 0 < args.max_relative_change <= .2 and 0 < args.learning_rate <= .001
            and 0 <= args.max_retain_loss_increase <= .1 and 2 <= args.max_length <= 2048):
        p.error('Use a bounded local update: 1–100 steps, <=20% delta, <=0.1 retention NLL increase')
    return run(args)


if __name__ == '__main__':
    main()
