"""Validate and transfer one cumulative dense (rs)LoRA adapter between stages."""
import hashlib
import json
from pathlib import Path

from .architecture_config import ARCHITECTURE_FILE
from .prepare_sft import file_hash

PREVIOUS = {'sft': ('cpt',), 'rl': ('sft',), 'edit': ('sft', 'rl'),
            'qat': ('sft', 'rl', 'edit'), 'export': ('sft', 'rl', 'edit', 'qat')}


def snapshot(model):
    folder = Path(model)
    if not folder.is_dir():
        return {}
    return {p.name: file_hash(p) for p in sorted(folder.iterdir())
            if p.suffix in {'.json', '.safetensors', '.jinja'}}


def template_hash(tokenizer):
    return hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()


def inspect(adapter, stage, model, revision, tokenizer, snapshots):
    if (adapter / ARCHITECTURE_FILE).exists():
        raise ValueError('Only dense Kai adapters are supported for stage transfer')
    run = json.loads((adapter.parent / 'run.json').read_text(encoding='utf-8'))
    signature = run['signature']
    origin = signature.get('stage', 'sft')
    if origin not in PREVIOUS[stage]:
        raise ValueError(f'Cannot initialize {stage} from {origin}')
    if signature.get('architecture', {}).get('architecture', 'dense') != 'dense':
        raise ValueError('Refusing a non-dense adapter')
    if (signature['template_sha256'] != template_hash(tokenizer)
            or signature.get('snapshots', {}) != snapshots
            or (not snapshots and (signature['model'], signature['revision']) != (model, revision))):
        raise ValueError('Previous stage used a different model, revision or chat template')
    cfg = json.loads((adapter / 'adapter_config.json').read_text(encoding='utf-8'))
    if (cfg.get('peft_type') != 'LORA' or cfg.get('bias') != 'none' or cfg.get('modules_to_save')
            or cfg.get('use_dora') or cfg.get('rank_pattern') or cfg.get('alpha_pattern')
            or (not snapshots and (cfg.get('base_model_name_or_path') != model
                                   or cfg.get('revision') not in (None, revision)))):
        raise ValueError('Expected a plain Kai LoRA/rsLoRA adapter on the selected model')
    if (cfg['r'] != signature['rank'] or cfg['lora_alpha'] != signature['alpha']
            or bool(cfg.get('use_rslora')) != (signature['method'] == 'rslora')
            or sorted(cfg['target_modules']) != signature['targets']):
        raise ValueError('Adapter configuration does not match its run')
    digest = file_hash(adapter / 'adapter_model.safetensors')
    summary = json.loads((adapter.parent / 'summary.json').read_text(encoding='utf-8'))
    if origin == 'edit' and summary.get('accepted') is not True:
        raise ValueError('Previous edit did not pass its retention controls')
    if summary.get('adapter_sha256', digest) != digest or summary['step'] <= summary['start_step']:
        raise ValueError('Previous stage is incomplete or its adapter changed')
    return dict(stage=origin, adapter_sha256=digest, config_sha256=file_hash(adapter / 'adapter_config.json'),
                rank=signature['rank'], alpha=signature['alpha'], method=signature['method'],
                targets=signature['targets'])


def initialize(model, adapter, parent):
    """Copy the prior weights, not its optimizer. Reject missing and unexpected tensors."""
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    if file_hash(adapter / 'adapter_model.safetensors') != parent['adapter_sha256']:
        raise ValueError('Adapter changed during initialization')
    values = load_file(adapter / 'adapter_model.safetensors', device='cpu')
    expected = get_peft_model_state_dict(model, save_embedding_layers=False)
    if (values.keys() != expected.keys()
            or any(v.shape != expected[k].shape or not torch.isfinite(v).all() for k, v in values.items())):
        raise ValueError('Adapter weights do not match the target projection set or are non-finite')
    set_peft_model_state_dict(model, values)
