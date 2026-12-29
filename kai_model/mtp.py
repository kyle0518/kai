"""Qwen-native recurrent MTP with one shared pretrained decoder block."""
from copy import deepcopy
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .mtp_config import DEFAULT_DEPTH, LOGIT_CHUNK
from .loss_config import grouped_mtp

PREFIX = 'mtp.'


class Predictor(nn.Module):
    """Use the checkpoint's one full-attention decoder layer and shared text embeddings/head.

    Layout follows Qwen3.5's published tensor names and vLLM's Qwen3_5MultiTokenPredictor.
    """
    def __init__(self, config):
        super().__init__()
        if config.model_type == 'qwen3_5_moe_text':
            from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
                Qwen3_5MoeDecoderLayer as Decoder, Qwen3_5MoeRMSNorm as Norm)
        else:
            from transformers.models.qwen3_5.modeling_qwen3_5 import (
                Qwen3_5DecoderLayer as Decoder, Qwen3_5RMSNorm as Norm)

        if (getattr(config, 'mtp_num_hidden_layers', None) != 1
                or getattr(config, 'mtp_use_dedicated_embeddings', False)):
            raise ValueError('MTP requires a Qwen3.5 snapshot with one MTP layer and shared embeddings')
        self.config = deepcopy(config)
        self.config.num_hidden_layers = 1
        self.config.layer_types = ['full_attention']
        hidden = config.hidden_size
        self.fc = nn.Linear(2 * hidden, hidden, bias=False)
        self.layers = nn.ModuleList([Decoder(self.config, 0)])
        self.norm = Norm(hidden, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Norm(hidden, eps=config.rms_norm_eps)
        self.pre_fc_norm_embedding = Norm(hidden, eps=config.rms_norm_eps)

    def forward(self, hidden, embedding, attention_mask, rotary, hop, cu_seqlens=None, seq_ranges=None):
        # State after hop-1 and e_{t+hop} predict x_{t+hop+1}.
        return self._predict(hidden, embedding, attention_mask, rotary, start=hop,
                             cu_seqlens=cu_seqlens, seq_ranges=seq_ranges)

    def draft(self, hidden, embedding, rotary, cache):
        """Use the first pretrained MTP horizon with a request-local KV cache."""
        return self._predict(hidden, embedding, None, rotary, start=cache.get_seq_length() + 1, cache=cache)

    def _predict(self, hidden, embedding, attention_mask, rotary, *, start, cache=None,
                 cu_seqlens=None, seq_ranges=None):
        if cu_seqlens is not None or seq_ranges is not None:
            if attention_mask is not None or cache is not None:
                raise ValueError('Packed MTP requires cache-free, mask-free sample execution')
            if hidden.shape != embedding.shape:
                raise ValueError('Packed MTP hidden and embedding anchors must align')
            if seq_ranges is None:
                boundaries = cu_seqlens.tolist()
                seq_ranges = tuple(zip(boundaries[:-1], boundaries[1:]))
            else:
                seq_ranges = tuple(tuple(item) for item in seq_ranges)
                valid = bool(seq_ranges) and seq_ranges[0][0] == 0 and seq_ranges[-1][1] - start == hidden.size(1)
                previous = 0
                for left, end in seq_ranges:
                    valid = valid and left == previous and end > left
                    previous = end
                if not valid:
                    raise ValueError('Packed MTP sample ranges must cover the physical row exactly once')
            # ``hidden`` and ``embedding`` have already been shifted by ``hop``
            # in training_forward.  Execute each sample independently and keep
            # zero tails so the next horizon retains physical packed offsets.
            pieces = []
            connected = False
            for left, right in seq_ranges:
                if left >= hidden.size(1):
                    break
                stop = max(left, right - start)
                if stop > left:
                    pieces.append(self._predict(hidden[:, left:stop], embedding[:, left:stop],
                                                None, rotary, start=start))
                    connected = True
                # Each invalid horizon tail keeps its original flat offset,
                # including short and final samples. Unlike chained slice
                # assignments, cat has one assembly backward for the whole row.
                tail = min(right, hidden.size(1))
                if stop < tail:
                    pieces.append(hidden[:, stop:tail] * 0)
            if not connected:
                # DDP/FSDP still require every MTP parameter to participate when
                # all samples are shorter than this horizon. The dummy target is
                # ignored, and multiplication by zero keeps its gradient zero.
                dummy = self._predict(hidden[:, :1], embedding[:, :1], None, rotary, start=start)
                return hidden * 0 + dummy * 0
            return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)

        from transformers.masking_utils import create_causal_mask

        x = self.fc(torch.cat([self.pre_fc_norm_embedding(embedding),
                              self.pre_fc_norm_hidden(hidden)], dim=-1))
        pos = torch.arange(start, start + x.size(1), device=x.device).view(1, 1, -1).expand(4, x.size(0), -1)
        text_pos, rope_pos = pos[0], pos[1:]
        mask = create_causal_mask(config=self.config, inputs_embeds=x,
                                  attention_mask=attention_mask, cache=cache, position_ids=text_pos)
        x = self.layers[0](x, position_embeddings=rotary(x, rope_pos),
                           attention_mask=mask, position_ids=text_pos, cache=cache, use_cache=cache is not None)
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
    # Qwen distributes each expert separately. Transformers uses two packed parameters.
    prefix = 'layers.0.mlp.experts.'
    if any(name.startswith(prefix + '0.') for name in tensors):
        try:
            for dest, parts in [('gate_up_proj', ('gate_proj', 'up_proj')), ('down_proj', ('down_proj',))]:
                packed = torch.empty_like(module.state_dict()[prefix + dest], device='cpu', dtype=dtype)
                for i, expert in enumerate(packed):
                    for row, part in zip(expert.chunk(len(parts)), parts, strict=True):
                        value = tensors.pop(f'{prefix}{i}.{part}.weight')
                        if value.shape != row.shape:
                            raise ValueError(f'Invalid MTP expert shape at {i}.{part}')
                        row.copy_(value)
                if prefix + dest in tensors:
                    raise ValueError('Mixed packed and unpacked MTP experts')
                tensors[prefix + dest] = packed
        except KeyError as exc:
            raise ValueError(f'Missing MTP expert tensor {exc}') from exc
    module.load_state_dict(tensors, strict=True)


def attach(base, predictor, weight, depth):
    base.mtp = predictor
    base._kai_mtp_weight = weight
    base._kai_mtp_depth = depth
    # Keep ordinary next-token forward unchanged. Training invokes the extra
    # loss explicitly; the optional speculative decoder uses Predictor.draft.
    base._kai_stock_forward = base.forward
    base.forward = MethodType(training_forward, base)
    return base


def enable(base, model, revision, weight, depth=DEFAULT_DEPTH, *, load=load_weights):
    predictor = Predictor(base.config)
    load(predictor, model, revision, next(base.parameters()).dtype)
    return attach(base, predictor, weight, depth)


def projected_cross_entropy(head, hidden, labels, policy=None, lengths=None):
    from .projection import linear_ce

    if policy is None:
        # Pre-policy checkpoints projected the entire padded rectangle.
        policy = dict(backend='chunked', chunk_size=LOGIT_CHUNK)
        lengths = None if labels.ndim == 1 else (labels.shape[1],) * labels.shape[0]
    return linear_ce(head, hidden, labels, policy, lengths, multiple_heads=True)


def _all_valid_lastkv_rows(base, ids, mask, labels, lengths):
    """The trainer's host target counts can prove an entire decoder row valid.

    Restrict the fast path to the normal supervised loss, 2D rectangular
    inputs, and rows whose target count equals their physical decoder width.
    This is the all-valid CPT case; do not scan CUDA masks, or infer absence
    of padding from tensor shapes alone. Real padded/SFT rows and external
    logit callers retain their original masks.
    """
    return (hasattr(base.model, 'kai_lastkv_chunk_size') and labels is not None
            and torch.is_tensor(mask) and mask.ndim == 2
            and mask.shape == labels.shape == ids.shape
            and lengths is not None and len(lengths) == ids.size(0)
            and all(n == ids.size(1) for n in lengths))


def training_forward(base, *args, mtp_positions=None, mtp_targets=None, mtp_main_labels=None,
                     mtp_loss_components=False, mtp_lengths=None, **kwargs):
    if mtp_positions is None:
        return base._kai_stock_forward(*args, **kwargs)
    if args or kwargs.get('use_cache') is not False:
        raise ValueError('MTP training requires an explicit cache-free batch')
    depth = len(mtp_positions)
    if not 1 <= depth <= base._kai_mtp_depth or (mtp_main_labels is not None and
                                                (mtp_targets is None or len(mtp_targets) != depth)):
        raise ValueError('MTP inputs must cover the sampled auxiliary horizons within the trained range')
    ids, mask = kwargs['input_ids'], kwargs['attention_mask']
    all_valid = _all_valid_lastkv_rows(base, ids, mask, mtp_main_labels, mtp_lengths)
    model_kwargs = {key: value for key, value in kwargs.items()
                    if key not in ('input_ids', 'attention_mask', 'use_cache', 'logits_to_keep',
                                   'loss_mask', 'sample_ids', 'document_ids')}
    hidden = base.model(input_ids=ids, attention_mask=None if all_valid else mask,
                        use_cache=False, **model_kwargs).last_hidden_state
    batch = torch.arange(ids.size(0), device=hidden.device)[:, None]
    main = hidden[batch, kwargs['logits_to_keep']]
    head = base.lm_head
    training_loss = mtp_main_labels is not None
    policy = getattr(base, '_kai_linear_ce', None)
    group_objectives = training_loss and grouped_mtp(policy)
    objectives = [(main, mtp_main_labels, mtp_lengths)] if group_objectives else None
    if not group_objectives:
        primary = projected_cross_entropy(head, main, mtp_main_labels, policy, mtp_lengths) if training_loss else head(main)
    auxiliary, logits = 0., []
    cu_seqlens = kwargs.get('cu_seqlens', kwargs.get('kai_cu_seqlens'))
    packed = cu_seqlens is not None
    packed_ranges = kwargs.get('kai_seq_ranges') if packed else None

    # Every rank executes every hop even if its examples have no valid targets
    # there. One valid dummy key avoids an all-masked attention row for short
    # sequences; its target is still ignored and its gradient remains zero.
    pad = max(0, depth + 1 - ids.size(1))
    if pad and not packed:
        ids, mask = F.pad(ids, (0, pad)), F.pad(mask, (0, pad))
        hidden = F.pad(hidden, (0, 0, 0, pad))
    embedding = base.model.embed_tokens(ids)
    rotary = base.model.rotary_emb
    physical_length = hidden.size(1)
    for hop, positions in enumerate(mtp_positions, 1):
        step_mask = None if packed or (all_valid and not pad) else mask[:, hop:].clone()
        if step_mask is not None:
            step_mask[:, 0] = 1
        if packed and physical_length <= hop:
            # A one-token packed sample has no anchor at a deeper horizon.  Run
            # one isolated dummy prediction so every MTP parameter remains in
            # the graph; its target is IGNORE_INDEX and contributes zero.
            dummy = hidden[:, :1] * 0
            hidden = base.mtp(dummy, dummy, None, rotary, hop)
        else:
            step_args = (hidden[:, :-hop], embedding[:, hop:], step_mask, rotary, hop)
            if packed:
                step_args = (*step_args, cu_seqlens, packed_ranges)
            hidden = checkpoint(base.mtp, *step_args, use_reentrant=False) if training_loss else base.mtp(*step_args)
            if hidden.size(1) < physical_length:
                hidden = F.pad(hidden, (0, 0, 0, physical_length - hidden.size(1)))
        selected = hidden[batch, positions]
        if training_loss:
            lengths = tuple(max(0, n - hop) for n in mtp_lengths) if mtp_lengths is not None else None
            if group_objectives:
                objectives.append((selected, mtp_targets[hop - 1], lengths))
            else:
                auxiliary = auxiliary + projected_cross_entropy(head, selected, mtp_targets[hop - 1], policy, lengths)
        else:
            logits.append(head(selected))
    if training_loss:
        if group_objectives:
            from .projection import grouped_cross_entropy
            total, components = grouped_cross_entropy(head, objectives, policy, base._kai_mtp_weight / depth)
            return (total, components) if mtp_loss_components else total
        total = primary + (base._kai_mtp_weight / depth) * auxiliary
        if mtp_loss_components:
            # Reuse this forward: detached raw loss sums are only for reporting.
            return total, torch.stack((primary.detach(), auxiliary.detach()))
        return total
    return primary, tuple(logits)


def positions_and_labels(inputs, labels, depth):
    """Build aligned targets for each hop inside the supervised contiguous span."""
    ntp = inputs['logits_to_keep']
    positions, targets = [], []
    for hop in range(1, depth + 1):
        if labels.size(1) <= hop:
            positions.append(torch.zeros_like(ntp[:, :1]))
            targets.append(torch.full_like(labels[:, :1], -100))
            continue
        anchor = ntp[:, :-hop]
        target = labels[:, hop:]
        valid = ((labels[:, :-hop] != -100) & (target != -100) &
                 (ntp[:, hop:] - anchor == hop))
        positions.append(anchor.masked_fill(~valid, 0).clamp_max(max(0, inputs['input_ids'].size(1) - hop - 1)))
        targets.append(target.masked_fill(~valid, -100))
    return tuple(positions), tuple(targets)


def packed_positions_and_labels(inputs, labels, depth):
    """Build MTP targets without allowing a hop to cross a packed sample boundary."""
    if labels.ndim != 1:
        raise ValueError('Packed MTP labels must be flat')
    cu = inputs.get('cu_seqlens', inputs.get('kai_cu_seqlens'))
    if cu is None:
        raise ValueError('Packed MTP requires cu_seqlens')
    ranges = inputs.get('kai_seq_ranges')
    total = ranges[-1][1] if ranges is not None else int(cu[-1])
    # Auxiliary horizons are built over every physical decoder position, even
    # when the primary NTP head compacts away ignored prompt logits.
    ntp = torch.arange(total, device=labels.device)
    if ranges is None:
        boundaries = cu.tolist()
        lengths = [right - left for left, right in zip(boundaries[:-1], boundaries[1:])]
    else:
        lengths = [end - start for start, end in ranges]
    sample_index = torch.repeat_interleave(
        torch.arange(len(lengths), device=labels.device),
        torch.as_tensor(lengths, device=labels.device))
    positions, targets = [], []
    for hop in range(1, depth + 1):
        if labels.numel() <= hop:
            positions.append(torch.zeros_like(ntp[:1]))
            targets.append(torch.full_like(labels[:1], -100))
            continue
        anchor = ntp[:-hop]
        target = labels[hop:]
        valid = ((labels[:-hop] != -100) & (target != -100) &
                 (ntp[hop:] - anchor == hop) &
                 (sample_index[:-hop] == sample_index[hop:]))
        positions.append(anchor.masked_fill(~valid, 0).clamp_max(max(0, inputs['input_ids'].size(1) - hop - 1)))
        targets.append(target.masked_fill(~valid, -100))
    return tuple(positions), tuple(targets)
