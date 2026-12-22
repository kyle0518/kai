"""Track the pinned base model and full-training stage lineage."""
import hashlib
import json
from pathlib import Path

from . import qwen
from .prepare_sft import file_hash

PREVIOUS = {'sft': ('cpt',), 'rl': ('sft',),
            'qat': ('sft', 'rl'), 'export': ('sft', 'rl', 'qat')}


def snapshot(model):
    folder = Path(model)
    if not folder.is_dir():
        return {}
    return {p.name: file_hash(p) for p in sorted(folder.iterdir())
            if p.suffix in {'.json', '.safetensors', '.jinja'}}


def _model_record(signature):
    try:
        model, revision = signature['model'], signature['revision']
    except (KeyError, TypeError) as error:
        raise ValueError('Missing model identity or revision in training record') from error
    if not isinstance(model, str) or not model.strip():
        raise ValueError('Invalid model identity in training record')
    if revision is None:
        if not Path(model).is_dir():
            raise ValueError(f'Recorded local model snapshot is not available: {model}')
    elif not qwen.is_revision_commit(revision):
        raise ValueError('Training record does not pin an immutable model revision; use the original pinned run')
    return model, revision


def training_model(args, stage):
    """Read and reconcile model records without loading tokenizers or model weights."""
    recorded = []
    if args.resume is not None:
        import torch

        # Only access the signature; parameter tensors stay mapped, not copied into RAM.
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True, mmap=True)
        signature = checkpoint.get('signature') if isinstance(checkpoint, dict) else None
        if not isinstance(signature, dict) or signature.get('stage') != stage:
            raise ValueError('--resume requires a KAI checkpoint from the same training stage')
        recorded.append(_model_record(signature))
        del checkpoint
    parent = args.init_full
    if parent is not None:
        metadata = json.loads((parent / 'run.json').read_text(encoding='utf-8'))
        recorded.append(_model_record(metadata.get('signature') if isinstance(metadata, dict) else None))
    if not recorded:
        if not args.model:
            raise ValueError('A fresh training run requires --model HUB_ID_OR_LOCAL_SNAPSHOT')
        revision = qwen.training_revision(args.model, args.revision)
        model = str(Path(args.model).resolve()) if revision is None else args.model
        return model, revision

    model, revision = recorded[0]
    if any(pair != (model, revision) for pair in recorded[1:]):
        raise ValueError('Resume checkpoint and parent disagree about the recorded model or revision')
    if args.model is not None and args.model != model:
        same_local = (revision is None and Path(args.model).is_dir()
                      and Path(args.model).resolve() == Path(model).resolve())
        if not same_local:
            raise ValueError(f'--model does not match the recorded training model: {model}')
    if args.revision is not None and args.revision != revision:
        raise ValueError(f'--revision does not match the recorded model revision: {revision}')
    return model, revision


def template_hash(tokenizer):
    return hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
