"""Track the pinned base model and full-training stage lineage."""
import hashlib
import json
import re
from pathlib import Path

from . import qwen
from .prepare_sft import file_hash

PREVIOUS = {'cpt': ('cpt',), 'sft': ('cpt',), 'rl': ('sft',),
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
        from . import runtime_identity
        runtime_identity.require_resume_profile(signature,runtime_identity.record(),
                                                runtime_identity.run_versions(args.resume,signature))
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


def inherit_cpt_parent(args, argv):
    """A new CPT dataset keeps all learned model parts, but not training state."""
    if args.stage != 'cpt' or args.init_full is None:
        return
    if args.resume:
        raise ValueError('Use --resume alone for the same dataset, or --init-full for a fresh CPT dataset')
    from kai_model import mtp_config, ple_config
    from kai_model.architecture_config import public_architecture

    run = json.loads((args.init_full / 'run.json').read_text(encoding='utf-8'))
    sig = run.get('signature') or {}
    arch = sig.get('architecture') or {}
    if sig.get('stage') != 'cpt' or sig.get('method') != 'full':
        raise ValueError('A new CPT dataset requires a completed full CPT parent')
    expected = public_architecture(arch.get('architecture'))
    if expected not in ('dense', 'loop') or (args.architecture != 'dense' and args.architecture != expected):
        raise ValueError('CPT continuation cannot change the parent architecture')
    args.architecture = expected
    for name in ('loop_lora', 'gated_residual', 'esc', 's0', 'block_attnres'):
        before = bool(arch.get(name))
        if getattr(args, name, False) and not before:
            raise ValueError('CPT continuation cannot add --' + name.replace('_', '-') + ' to the parent')
        setattr(args, name, before)
    for name, value in (('loop_layers', len(arch['layers']) if expected == 'loop' else None),
                        ('loop_lora_rank', arch.get('loop_lora_rank')),
                        ('lastkv_chunk_size', arch.get('lastkv_chunk_size'))):
        supplied = getattr(args, name, None)
        if supplied is not None and supplied != value:
            raise ValueError('CPT continuation cannot change --' + name.replace('_', '-'))
        setattr(args, name, value)
    ple = sig.get('ple')
    if args.ple and not ple or args.ple_groups is not None and not ple:
        raise ValueError('CPT continuation cannot add PLE to the parent')
    if ple:
        if args.ple_groups is not None and ple_config.groups(args.ple_groups) != tuple(ple['groups']):
            raise ValueError('CPT continuation cannot change trained PLE groups or index')
        args.ple, args.ple_groups = True, ','.join(map(str, ple['groups']))
    mtp = sig.get('mtp')
    if not mtp:
        if args.mtp:
            raise ValueError('CPT continuation cannot add MTP to the parent')
        return
    if mtp.get('scheme') != mtp_config.SCHEME:
        raise ValueError('Unsupported MTP continuation scheme in the parent')
    high = mtp['depth']
    low = mtp.get('min_depth', high)
    if any(v is not None for v in (args.mtp_depth, args.mtp_min_depth, args.mtp_max_depth)):
        want = mtp_config.bounds(args.mtp_depth, args.mtp_min_depth, args.mtp_max_depth)
        if want != (low, high):
            raise ValueError('CPT continuation cannot change the parent MTP depth policy')
    if any(a.split('=', 1)[0] == '--mtp-weight' for a in argv) and args.mtp_weight != mtp['weight']:
        raise ValueError('CPT continuation cannot change the parent MTP loss weight')
    args.mtp, args.mtp_depth, args.mtp_weight = True, None, mtp['weight']
    args.mtp_min_depth, args.mtp_max_depth = low, high


def cpt_parent_record(folder, state, summary):
    """Compact, checkpoint-bound lineage for repeated CPT datasets and backups."""
    from . import timebox
    sig = state['signature']
    digest = summary['checkpoint_sha256']
    record = dict(checkpoint_sha256=digest, step=state['step'],
                  train_sha256=sig['data']['train']['sha256'],
                  validation_sha256=sig['data']['validation']['sha256'],
                  data_manifest_sha256=(sig.get('data_lineage') or {}).get('prepared_manifest_sha256'))
    wandb = state.get('wandb')
    if isinstance(wandb, dict) and all(isinstance(wandb.get(k), str) and wandb[k] for k in ('project', 'entity', 'id')):
        record['wandb'] = {k: wandb[k] for k in ('project', 'entity', 'id')}
    for name in ('restore-origin.json', 'backup.json', 'checkpoint-upload.json'):
        try:
            receipt = json.loads((folder / name).read_text(encoding='utf-8'))
            remote = receipt.get('remote', receipt)
            file = remote['files']['checkpoint.pt']
            if (file['sha256'] == digest and timebox.REPO.fullmatch(remote['repo'])
                    and qwen.is_revision_commit(remote['revision'])
                    and remote['path'] == timebox.remote_path('cpt')):
                record['hub'] = {k: remote[k] for k in ('repo', 'revision', 'path')}
                break
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue  # A failed/old receipt is not evidence of a parent upload.
    history = (sig.get('parent') or {}).get('cpt_history', [])
    if not isinstance(history, list) or any(not isinstance(item, dict)
            or not isinstance(item.get('checkpoint_sha256'), str)
            or re.fullmatch('[0-9a-f]{64}', item['checkpoint_sha256']) is None for item in history):
        raise ValueError('Invalid CPT parent history')
    if digest in {item['checkpoint_sha256'] for item in history}:
        raise ValueError('Cyclic CPT continuation lineage')
    return [*history, record]
