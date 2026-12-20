"""Optional Qwen3.5 one-layer MTP auxiliary objective with official checkpoint tensors."""
from copy import deepcopy
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

PREFIX = 'mtp.'
SCHEME = 'qwen35-next-two-v1'
DEFAULT_WEIGHT = 0.3


class Predictor(nn.Module):
    """Use the checkpoint's one full-attention decoder layer and shared text embeddings/head.

    Layout follows Qwen3.5's published tensor names and vLLM's Qwen3_5MultiTokenPredictor.
    """
    def __init__(self, config):
        super().__init__()
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm

        if (getattr(config, 'mtp_num_hidden_layers', None) != 1
                or getattr(config, 'mtp_use_dedicated_embeddings', False)):
            raise ValueError('MTP requires a Qwen3.5 snapshot with one MTP layer and shared embeddings')
        self.config = deepcopy(config)
        self.config.num_hidden_layers = 1
        self.config.layer_types = ['full_attention']
        hidden = config.hidden_size
        self.fc = nn.Linear(2 * hidden, hidden, bias=False)
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(self.config, 0)])
        self.norm = Qwen3_5RMSNorm(hidden, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(hidden, eps=config.rms_norm_eps)
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(hidden, eps=config.rms_norm_eps)

    def forward(self, hidden, embedding, attention_mask, rotary):
        from transformers.masking_utils import create_causal_mask

        # h_t plus the teacher-forced embedding e_{t+1} predicts x_{t+2}.
        x = self.fc(torch.cat([self.pre_fc_norm_embedding(embedding),
                              self.pre_fc_norm_hidden(hidden)], dim=-1))
        seq = x.size(1)
        pos = torch.arange(1, seq + 1, device=x.device).view(1, 1, -1).expand(4, x.size(0), -1)
        text_pos, rope_pos = pos[0], pos[1:]
        mask = create_causal_mask(config=self.config, inputs_embeds=x,
                                  attention_mask=attention_mask, cache=None, position_ids=text_pos)
        x = self.layers[0](x, position_embeddings=rotary(x, rope_pos),
                           attention_mask=mask, position_ids=text_pos, cache=None, use_cache=False)
        return self.norm(x)


def load_weights(module, model, revision, dtype):
    """Read only official MTP tensors from the same pretrained snapshot as the text trunk."""
    import json
    from safetensors import safe_open

    folder = Path(model)
    if not folder.is_dir():
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(str(model), revision=revision,
                                       allow_patterns=['*.safetensors', '*.safetensors.index.json']))
    index = folder / 'model.safetensors.index.json'
    if index.is_file():
        mapping = json.loads(index.read_text(encoding='utf-8'))['weight_map']
        names = {shard for key, shard in mapping.items() if key.startswith(PREFIX)}
        if any(Path(name).name != name or not name.endswith('.safetensors') for name in names):
            raise ValueError('Invalid MTP checkpoint shard path')
        shards = {folder / name for name in names}
    else:
        shards = set(folder.glob('*.safetensors'))
    tensors = {}
    for shard in sorted(shards):
        with safe_open(str(shard), framework='pt', device='cpu') as f:
            for key in f.keys():
                if not key.startswith(PREFIX):
                    continue
                name = key.removeprefix(PREFIX)
                if name in tensors:
                    raise ValueError(f'Duplicate official MTP tensor: {key}')
                tensors[name] = f.get_tensor(key).to(dtype)
    if not tensors:
        raise ValueError('No official mtp.* weights found; MTP is not randomly initialized')
    module.load_state_dict(tensors, strict=True)


def enable(base, model, revision, weight):
    base.mtp = Predictor(base.config)
    load_weights(base.mtp, model, revision, next(base.parameters()).dtype)
    base._lai_mtp_weight = weight
    # The switch is confined to training's explicit objective. Normal generate/evaluate
    # calls still use the stock CausalLM forward and never allocate MTP logits.
    base._lai_stock_forward = base.forward
    base.forward = MethodType(training_forward, base)
    return base


def training_forward(base, *args, mtp_positions=None, **kwargs):
    if mtp_positions is None:
        return base._lai_stock_forward(*args, **kwargs)
    if args or kwargs.get('use_cache') is not False:
        raise ValueError('MTP training requires an explicit cache-free batch')
    ids = kwargs['input_ids']
    mask = kwargs['attention_mask']
    positions = kwargs['logits_to_keep']
    hidden = base.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    batch = torch.arange(ids.size(0), device=ids.device)[:, None]
    logits = base.lm_head(hidden[batch, positions])
    # For singleton examples append a dummy column so every DDP rank follows an
    # identical graph, even when the auxiliary labels are all ignored.
    if ids.size(1) < 2:
        ids = F.pad(ids, (0, 1))
        mask = F.pad(mask, (0, 1))
        hidden = F.pad(hidden, (0, 0, 0, 1))
    auxiliary = base.mtp(hidden[:, :-1], base.model.embed_tokens(ids[:, 1:]),
                         mask[:, 1:], base.model.rotary_emb)
    return logits, base.lm_head(auxiliary[batch, mtp_positions])


def positions_and_labels(inputs, labels):
    """For an answer label at t+2, use the preceding target's NTP position t.

    The first answer token has no auxiliary loss; EOS does, unless it is the
    only supervised token. No prompt/history/padding token is ever a target.
    """
    positions = inputs['logits_to_keep'][:, :-1].clamp_max(max(0, inputs['input_ids'].size(1) - 2))
    target = labels[:, 1:]
    if target.size(1) == 0:
        positions = inputs['logits_to_keep'][:, :1].clone().zero_()
        target = labels[:, :1].clone().fill_(-100)
    # A padded final example can have an otherwise legal position for an ignored
    # label. Projection at that point is harmless since CE uses ignore_index.
    return positions, target
