"""Publish one verified Lai training run to a private Hugging Face repo as a versioned commit."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .architecture_config import ARCHITECTURE_FILE
from .prepare_sft import file_hash

ADAPTER_FILES = ('adapter_config.json', 'adapter_model.safetensors', 'tokenizer.json',
                 'tokenizer_config.json', 'chat_template.jinja')
EXTRA_FILES = ('run.json', 'summary.json', 'metrics.jsonl')
REPO = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}')
TOKEN_VARS = ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def validate(run_folder, *, allow_experimental=False):
    """Check the run is complete and the adapter on disk is the one it recorded."""
    run_folder = Path(run_folder)
    adapter = run_folder / 'adapter'
    if not adapter.is_dir():
        raise ValueError(f'Expected an adapter directory: {adapter}')
    missing = [name for name in ADAPTER_FILES if not (adapter / name).is_file()]
    if missing:
        raise ValueError(f'Adapter is missing {missing}; download the whole train directory')
    run, summary = read_json(run_folder / 'run.json'), read_json(run_folder / 'summary.json')
    signature = run.get('signature') or {}
    if not signature.get('model') or not signature.get('stage'):
        raise ValueError('run.json has no stage or base model')
    written = adapter / ARCHITECTURE_FILE
    if written.is_file() and not allow_experimental:
        raise ValueError('Experimental Loop/MoE adapter; pass --allow-experimental to publish it as research')
    # The adapter file is authoritative: run.json may predate the marker being recorded.
    settings = read_json(written) if written.is_file() else (signature.get('architecture') or {})
    cfg = read_json(adapter / 'adapter_config.json')
    if cfg.get('peft_type') != 'LORA' or cfg.get('bias') != 'none' or cfg.get('modules_to_save'):
        raise ValueError('Expected a plain Lai LoRA/rsLoRA adapter')
    digest = file_hash(adapter / 'adapter_model.safetensors')
    if summary.get('adapter_sha256') != digest:
        raise ValueError('adapter_model.safetensors changed after training; summary.json disagrees')
    if summary.get('step', 0) <= summary.get('start_step', 0):
        raise ValueError('Run recorded no training steps')
    before, after = summary.get('validation_loss_before'), summary.get('validation_loss_after')
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (before, after)):
        raise ValueError('Run has a non-finite validation loss')
    for key in ('r', 'lora_alpha', 'target_modules'):
        if key not in cfg:
            raise ValueError(f'adapter_config.json is missing {key}')
    if cfg['r'] != signature.get('rank') or cfg['lora_alpha'] != signature.get('alpha'):
        raise ValueError('Adapter configuration does not match its run signature')
    return dict(
        folder=run_folder, adapter=adapter, run=run, summary=summary, signature=signature, config=cfg,
        base_model=signature['model'], revision=signature.get('revision'),
        stage=signature['stage'], step=summary['step'], tokens=summary.get('supervised_tokens_this_run'),
        before=before, after=after, sha256=digest,
        architecture=settings.get('architecture', 'dense'), settings=settings)


def card(facts):
    """Write an honest adapter card: what it is, what it was trained on, and what it cannot do."""
    signature, manifest = facts['signature'], (facts['run'].get('manifest') or {})
    files = manifest.get('files') or {}
    method = 'rsLoRA' if signature.get('method') == 'rslora' else 'LoRA'
    lines = [
        '---',
        'library_name: peft',
        f"base_model: {facts['base_model']}",
        'tags:',
        '- lai',
        '- peft',
        '- traditional-chinese',
        '---',
        '',
        f"# Lai {facts['stage']} adapter: {facts['base_model']}",
        '',
        f"A {method} adapter trained with Lai on Traditional Chinese text. **This is an adapter, not a"
        f" full model.** Load `{facts['base_model']}`"
        + (f" at revision `{facts['revision']}`" if facts['revision'] else '')
        + ' first, then attach this adapter.',
        '',
        '## Training',
        '',
        '| Item | Value |',
        '| --- | --- |',
        f"| Stage | `{facts['stage']}` |",
        f"| Steps | {facts['summary']['start_step']} → {facts['step']} |",
        f"| Supervised tokens (this run) | {facts['tokens']} |",
        f"| Adapter | {method}, rank {signature.get('rank')}, alpha {signature.get('alpha')} |",
        f"| Target modules | {', '.join(signature.get('targets') or [])} |",
        f"| Learning rate | {signature.get('lr')} |",
        f"| Batch / accumulation | {signature.get('batch_size')} / {signature.get('gradient_accumulation')} |",
        f"| Max length | {facts['run'].get('max_length')} |",
        f"| Seed | {signature.get('seed')} |",
        f"| Dtype | `{signature.get('dtype')}` |",
    ]
    if facts['architecture'] != 'dense':
        lines.append(f"| Architecture | **experimental** `{facts['architecture']}` "
                     f"{json.dumps(facts['settings'], ensure_ascii=False)} |")
    versions = facts['run'].get('versions') or {}
    if versions:
        lines.append(f"| Libraries | {', '.join(f'{k} {v}' for k, v in sorted(versions.items()))} |")
    lines += ['', '## Validation', '',
              f"Next-token loss on the held-out split: **{facts['before']:.4f} → {facts['after']:.4f}**.",
              '', 'This is one number on one held-out split of the same corpus. It does not measure chat'
              ' quality, instruction following or safety, and it is not comparable across tokenizers.',
              '']
    if files:
        lines += ['## Data', '']
        if manifest.get('license'):
            lines.append(f"License recorded by the data pipeline: `{manifest['license']}`.")
        for split in ('train', 'validation'):
            if split in files:
                lines.append(f"- `{split}`: {files[split].get('rows')} rows, "
                             f"sha256 `{str(files[split].get('sha256'))[:16]}…`")
        lines += ['', 'The corpus itself is **not** redistributed here; only the adapter weights are.', '']
    lines += ['## Files', '',
              '- `adapter_config.json`, `adapter_model.safetensors`: the adapter',
              '- `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`: matching tokenizer',
              '- `lai/run.json`, `lai/summary.json`, `lai/metrics.jsonl`: full training record',
              '', '## Limitations', '',
              '- Trained with a next-token objective on prose. It does not add safety tuning or RLHF.',
              '- Adapter weights inherit the license and terms of the base model.',
              '']
    return '\n'.join(lines)


def plan(facts, *, gguf=None):
    """Map local files to repository paths, in upload order."""
    pairs = [(facts['adapter'] / name, name) for name in ADAPTER_FILES]
    pairs += [(facts['folder'] / name, f'lai/{name}') for name in EXTRA_FILES
              if (facts['folder'] / name).is_file()]
    if gguf:
        gguf = Path(gguf)
        if not gguf.is_file():
            raise FileNotFoundError(f'GGUF not found: {gguf}')
        pairs.append((gguf, f'gguf/{gguf.name}'))
    return pairs


def token_from_env():
    for name in TOKEN_VARS:
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()
    return None


def commit_message(facts):
    return (f"lai {facts['stage']} step {facts['step']} "
            f"(loss {facts['before']:.4f} -> {facts['after']:.4f})")


def publish(run_folder, repo, *, gguf=None, tag=None, dry_run=False, allow_experimental=False, api=None):
    if not REPO.fullmatch(repo or ''):
        raise ValueError(f'Expected a Hugging Face repo id such as owner/name: {repo!r}')
    facts = validate(run_folder, allow_experimental=allow_experimental)
    text = card(facts)
    pairs = plan(facts, gguf=gguf)
    message = commit_message(facts)
    if dry_run:
        return dict(repo=repo, private=True, message=message, tag=tag, card=text,
                    uploads=[(str(src), dest) for src, dest in pairs])
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi(token=token_from_env())
    api.create_repo(repo_id=repo, repo_type='model', private=True, exist_ok=True)
    info = api.repo_info(repo_id=repo, repo_type='model')
    if not getattr(info, 'private', False):
        raise ValueError(f'{repo} is public; Lai publishes adapters to private repos only')
    with TemporaryDirectory() as td:
        card_path = Path(td) / 'README.md'
        card_path.write_text(text, encoding='utf-8')
        for src, dest in [*pairs, (card_path, 'README.md')]:
            api.upload_file(path_or_fileobj=str(src), path_in_repo=dest, repo_id=repo,
                            repo_type='model', commit_message=message)
    if tag:
        api.create_tag(repo_id=repo, tag=tag, repo_type='model')
    return dict(repo=repo, private=True, message=message, tag=tag, uploaded=len(pairs) + 1, card=text)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True,
                   help='downloaded train directory containing adapter/, run.json and summary.json')
    p.add_argument('--repo', required=True, help='target Hugging Face repo, always private')
    p.add_argument('--gguf', type=Path, help='optional GGUF to publish under gguf/')
    p.add_argument('--tag', help='tag the commit so this run stays addressable, e.g. sft-v3')
    p.add_argument('--allow-experimental', action='store_true',
                   help='publish a Loop/MoE research adapter, labelled as experimental')
    p.add_argument('--dry-run', action='store_true',
                   help='print the card and file plan without contacting Hugging Face')
    args = p.parse_args(argv)
    try:
        result = publish(args.run, args.repo, gguf=args.gguf, tag=args.tag, dry_run=args.dry_run,
                         allow_experimental=args.allow_experimental)
    except (ValueError, FileNotFoundError) as exc:
        p.error(str(exc))
    if args.dry_run:
        print(result['card'])
        print(f'Would publish to PRIVATE {result["repo"]} as: {result["message"]}')
        for src, dest in result['uploads']:
            print(f'  {src} -> {dest}')
        print('No token needed and nothing was uploaded.')
    else:
        print(f"Published {result['uploaded']} files to private {result['repo']}: {result['message']}")
        if result['tag']:
            print(f'Tagged {result["tag"]}')
    return result


if __name__ == '__main__':
    main()
