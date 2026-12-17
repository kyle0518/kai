"""Export verified full weights or a dense adapter, then exercise GGUF on CPU."""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import full, lineage, prepare_sft, qwen, sft

LLAMA_REVISION = 'e2dd959dea2a65f86019e6e99ad0c593d58eded1'
PROBE = '請用繁體中文打招呼。'


def merge(adapter, model, revision, folder, precision):
    import torch
    from peft import get_peft_model, LoraConfig, TaskType

    revision = qwen.revision_for(model, revision)
    tokenizer = qwen.load_tokenizer(model, revision)
    parent = lineage.inspect(adapter, 'export', model, revision, tokenizer, lineage.snapshot(model))
    if parent['targets'] != sorted(sft.TARGETS):
        raise ValueError('Only the standard dense projection set is supported')
    config = LoraConfig(task_type=TaskType.CAUSAL_LM, target_modules=parent['targets'],
                        r=parent['rank'], lora_alpha=parent['alpha'],
                        use_rslora=parent['method'] == 'rslora', lora_dropout=0., bias='none')
    base = qwen.load_model(model, revision, dtype=getattr(torch, precision))
    candidate = get_peft_model(base, config)
    lineage.initialize(candidate, adapter, parent)
    prompt = qwen.render_prompt(tokenizer, [dict(role='user', content=PROBE)])
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors='pt')

    @torch.no_grad()
    def logits(net):
        return net.eval()(**inputs, use_cache=False, logits_to_keep=1).logits.float()

    reference = logits(candidate)
    merged = candidate.merge_and_unload(safe_merge=True)
    result = logits(merged)
    delta = (result - reference).square().mean().sqrt().item()
    scale = max(1., reference.square().mean().sqrt().item())
    if not math.isfinite(delta) or delta / scale > (.02 if precision == 'float16' else .002):
        raise ValueError(f'Unexpected merged-logit drift: {delta / scale}')
    if any('lora_' in name for name, _ in merged.named_parameters()):
        raise ValueError('Unmerged LoRA tensors remain')
    merged.config.use_cache = True
    merged.generation_config.eos_token_id = [tokenizer.eos_token_id, tokenizer.pad_token_id]
    merged.generation_config.pad_token_id = tokenizer.pad_token_id
    merged.generation_config.use_cache = True
    merged.save_pretrained(folder, safe_serialization=True)
    tokenizer.save_pretrained(folder)
    return prompt, dict(parent=parent, model=model, revision=revision, merge_dtype=precision,
                        relative_rms_logit_error=delta / scale,
                        template_sha256=lineage.template_hash(tokenizer))


def materialize(model, schedule):
    """Give each logical visit its own physical weights and KV/DeltaNet cache index.

    Reuse the first copy of each layer to keep the CPU peak below two full models.
    Do NOT use this for training: it deliberately unties the repeated block.
    """
    from copy import deepcopy
    import torch

    decoder = model.model
    original, types = decoder.layers, list(model.config.layer_types)
    if set(schedule) != set(range(len(original))):
        raise ValueError('Unroll schedule must cover every physical layer')
    seen = set()
    layers = torch.nn.ModuleList()
    for index, slot in enumerate(schedule):
        layer = deepcopy(original[slot]) if slot in seen else original[slot]
        seen.add(slot)
        attention = layer.linear_attn if types[slot] == 'linear_attention' else layer.self_attn
        attention.layer_idx = index
        if hasattr(attention, 'config'):
            attention.config = model.config
        layers.append(layer)
    decoder.layers = layers
    model.config.num_hidden_layers = len(layers)
    model.config.layer_types = [types[slot] for slot in schedule]
    decoder.config = model.config


def export_full(run, model, revision, folder, precision):
    """Convert a shared, trained checkpoint to an ordinary cache-compatible HF model."""
    import torch
    from .architecture import LoopBackbone, loop_schedule

    revision = qwen.revision_for(model, revision)
    tok = qwen.load_tokenizer(model, revision)
    parent = full.inspect(run, 'export', model, revision, tok, lineage.snapshot(model))
    candidate = qwen.load_model(model, revision, dtype=getattr(torch, precision))
    full.initialize(candidate, run, parent)
    prompt = qwen.render_prompt(tok, [dict(role='user', content=PROBE)])
    inputs = tok(prompt, add_special_tokens=False, return_tensors='pt')
    arch = parent['architecture']
    decoder = candidate.model
    physical = len(decoder.layers)
    schedule = tuple(range(physical))

    @torch.no_grad()
    def logits():
        return candidate.eval()(**inputs, use_cache=False, logits_to_keep=1).logits.float()

    if arch['architecture'] == 'loop':
        schedule = loop_schedule(physical, arch['layers'], arch['repeats'])
        candidate.model = LoopBackbone(decoder, schedule)
    reference = logits()
    if len(schedule) != physical:
        candidate.model = decoder
        materialize(candidate, schedule)
    else:
        candidate.model = decoder
    actual = logits()
    relative = ((actual - reference).square().mean().sqrt().item()
                / max(1., reference.square().mean().sqrt().item()))
    if not math.isfinite(relative) or relative > 1e-5:
        raise ValueError(f'Unrolled model and shared loop disagree before quantization: {relative}')
    candidate.config.use_cache = candidate.generation_config.use_cache = True
    candidate.generation_config.eos_token_id = [tok.eos_token_id, tok.pad_token_id]
    candidate.generation_config.pad_token_id = tok.pad_token_id
    candidate.save_pretrained(folder, safe_serialization=True)
    tok.save_pretrained(folder)
    return prompt, dict(parent=parent, model=model, revision=revision, export_dtype=precision,
                        physical_layers=physical, exported_layers=len(schedule), schedule=schedule,
                        relative_rms_logit_error=relative, template_sha256=lineage.template_hash(tok))


def invoke(command, *, capture=False):
    run = subprocess.run(list(map(str, command)), check=True,
                         stdout=subprocess.PIPE if capture else None)
    return run.stdout.decode('utf-8', errors='replace') if capture else None


def convert(hf, out, llama, threads, prompt, *, bench=False, compare_q8=False, keep_f16=False):
    bins = llama / 'build/bin'
    fp = (out if keep_f16 else out.parent) / 'kai-f16.gguf'
    invoke([sys.executable, llama / 'convert_hf_to_gguf.py', hf,
            '--no-mtp', '--outtype', 'f16', '--outfile', fp])
    formats = [('q4_0', ['--pure', '--token-embedding-type', 'Q8_0', '--output-tensor-type', 'Q8_0'])]
    if compare_q8:
        formats.append(('q8_0', []))
    results = {}
    for name, options in formats:
        gguf = out / f'kai-{name}.gguf'
        invoke([bins / 'llama-quantize', *options, fp, gguf, name.upper(), threads])
        with gguf.open('rb') as f:
            if f.read(4) != b'GGUF' or gguf.stat().st_size < 1024:
                raise ValueError(f'Missing or malformed GGUF: {gguf}')
        # Exercise the serialized file with the exact training prompt, not the HF model.
        # A successful load and decode is a compatibility check, NOT a quality metric.
        output = invoke([bins / 'llama-completion', '-m', gguf, '-ngl', 0, '-t', threads,
                         '-c', 512, '-n', 16, '--temp', 0, '--seed', 42, '--no-warmup',
                         '--no-conversation', '--no-display-prompt', '-p', prompt], capture=True)
        response = output.strip()
        if not response:
            raise ValueError(f'CPU decode produced no visible text: {gguf.name}')
        results[name] = dict(file=gguf.name, sha256=prepare_sft.file_hash(gguf),
                             bytes=gguf.stat().st_size, probe=PROBE, response=response,
                             visible_response=True)
        if bench:
            raw = invoke([bins / 'llama-bench', '-m', gguf, '-ngl', 0, '-t', threads,
                          '-p', 128, '-n', 32, '-r', 3, '-o', 'json'], capture=True)
            measurements = json.loads(raw)
            if not measurements or any(not math.isfinite(r['avg_ts']) or r['avg_ts'] <= 0
                                       for r in measurements):
                raise RuntimeError('Missing or invalid CPU benchmark result')
            sft.write_json(out / f'bench-{name}.json', measurements)
    return results


def run(args):
    out = args.output
    if out.exists() or out.is_symlink():
        raise FileExistsError('Choose a new export directory')
    llama = args.llama_dir.resolve()
    required = ['convert_hf_to_gguf.py', 'build/bin/llama-quantize', 'build/bin/llama-completion']
    if args.bench:
        required.append('build/bin/llama-bench')
    if any(not (llama / name).is_file() for name in required):
        raise ValueError(f'Build llama.cpp {LLAMA_REVISION} first: expected {required}')
    revision = None
    if (llama / '.git').exists():
        revision = invoke(['git', '-C', llama, 'rev-parse', 'HEAD'], capture=True).strip()
        if revision != LLAMA_REVISION:
            raise ValueError(f'Use the tested llama.cpp revision {LLAMA_REVISION} in a separate checkout')
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / 'export'
        folder.mkdir()
        hf = (folder if args.keep_hf else Path(tmp)) / 'hf'
        if args.full_run:
            prompt, info = export_full(args.full_run, args.model, args.revision, hf, args.merge_dtype)
        else:
            prompt, info = merge(args.adapter, args.model, args.revision, hf, args.merge_dtype)
        gc.collect()  # Release the CPU backbone before spawning the converter.
        files = convert(hf, folder, llama, args.threads, prompt, bench=args.bench,
                        compare_q8=args.compare_q8, keep_f16=args.keep_f16)
        info.update(files=files, threads=args.threads, llama_revision=revision,
                    tool_sha256={name: prepare_sft.file_hash(llama / name) for name in required},
                    recipe='Q4_0 --pure + Q8_0 embedding/output; optional Q8_0 control')
        sft.write_json(folder / 'export.json', info)
        folder.rename(out)
    print(json.dumps(files, ensure_ascii=False))
    return info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--full-run', type=Path, help='verified full SFT, RL or QAT run directory')
    source.add_argument('--adapter', type=Path, help='legacy dense Kai adapter')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--llama-dir', type=Path, required=True)
    p.add_argument('--model', default=qwen.MODEL_ID)
    p.add_argument('--revision')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--merge-dtype', choices=('float16', 'float32'), default='float16')
    p.add_argument('--keep-hf', action='store_true')
    p.add_argument('--keep-f16', action='store_true')
    p.add_argument('--compare-q8', action='store_true')
    p.add_argument('--bench', action='store_true')
    args = p.parse_args(argv)
    if args.threads < 1:
        p.error('Use a positive CPU thread count')
    import torch
    torch.set_num_threads(args.threads)
    return run(args)


if __name__ == '__main__':
    main()
