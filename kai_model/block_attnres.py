"""KAI boundary-only depth attention, additive to the pretrained residual."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .architecture_config import LOOP_GROUP_SIZE, hybrid_depth


class BlockAttnRes(nn.Module):
    def __init__(self, depth, hidden, eps, device):
        super().__init__()
        boundaries = depth // LOOP_GROUP_SIZE - 1
        self.query = nn.Parameter(torch.zeros(boundaries, hidden, device=device, dtype=torch.float32))
        self.gate = nn.Parameter(torch.zeros(boundaries, device=device, dtype=torch.float32))
        self.eps = eps

    def forward(self, hidden, index, *sources):
        # The softmax axis is depth only. Keep original deltas as values.
        query = self.query[index].to(device=hidden.device, dtype=torch.float32)
        scale = self.gate[index].to(device=hidden.device, dtype=torch.float32).tanh()
        values = torch.stack(sources, dim=-2)
        keys = F.rms_norm(values, (hidden.size(-1),), eps=self.eps)
        scores = (keys * query).sum(-1)
        read = (scores.softmax(-1).unsqueeze(-1) * values).sum(-2)
        return torch.addcmul(hidden.float(), scale, read).to(hidden.dtype)


class BlockHistory:
    """Per forward only. No depth state is carried across tokens or requests."""

    def __init__(self, reader, embedding):
        self.reader = reader
        self.start = embedding.float()
        self.sources = [self.start]

    def boundary(self, hidden, layer):
        # On serial MP each completed source moves over the cut only once.
        if self.start.device != hidden.device:
            self.sources = [source.to(hidden.device) for source in self.sources]
            self.start = self.start.to(hidden.device)
        self.sources.append(hidden.float() - self.start)
        # Begin each physical group after its boundary write, before ESC.
        # Pass immutable inputs to recomputation, never the growing history.
        index = layer // LOOP_GROUP_SIZE - 1
        if self.reader.training and torch.is_grad_enabled():
            out = checkpoint(self.reader, hidden, index, *self.sources,
                             use_reentrant=False, preserve_rng_state=False)
        else:
            out = self.reader(hidden, index, *self.sources)
        self.start = out.float()
        return out


def enable(decoder):
    from .forward import CachelessBackbone

    depth = hybrid_depth(decoder)
    if hasattr(decoder, 'kai_block_attnres'):
        raise ValueError('Block AttnRes has already been attached')
    if not isinstance(decoder, CachelessBackbone):
        decoder = CachelessBackbone(decoder)
    decoder.kai_block_attnres = BlockAttnRes(
        depth, decoder.config.hidden_size, decoder.config.rms_norm_eps,
        decoder.embed_tokens.weight.device).train(decoder.training)
    return decoder
