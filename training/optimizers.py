"""Native PyTorch Muon for hidden matrices, with a joint AdamW state for the rest."""
import torch


def hidden_matrices(model):
    """IDs of trainable internal Linear weights; never embeddings or the output head."""
    return {id(module.weight) for name, module in model.named_modules()
            if name.startswith(('model.layers.', 'mtp.'))
            and isinstance(module, torch.nn.Linear)
            and module.weight.requires_grad and module.weight.ndim == 2}


class MuonAdamW(torch.optim.Optimizer):
    """One optimizer for GradScaler and checkpointing, two native update rules."""

    def __init__(self, matrices, other, *, lr, sharded=False, muon_compute_dtype='bf16'):
        if not matrices or not other:
            raise ValueError('Muon requires both hidden matrices and separate AdamW parameters')
        from .muon_precision import muon_class

        muon = muon_class(sharded=sharded, compute_dtype=muon_compute_dtype)
        self._children = (
            muon(matrices, lr=lr, weight_decay=0., adjust_lr_fn='match_rms_adamw'),
            torch.optim.AdamW(other, lr=lr, weight_decay=0., foreach=False),
        )
        groups = [dict(child.param_groups[0], kai_update=kind)
                  for child, kind in zip(self._children, ('muon', 'adamw'), strict=True)]
        super().__init__(groups, {})
        self._share_state()

    def _share_state(self):
        for child, group in zip(self._children, self.param_groups, strict=True):
            child.param_groups = [group]
            child.state = self.state

    def load_state_dict(self, state_dict):
        if [group.get('kai_update') for group in state_dict['param_groups']] != ['muon', 'adamw']:
            raise ValueError('Expected a Muon/AdamW checkpoint with matching groups')
        super().load_state_dict(state_dict)
        self._share_state()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for child in self._children:
            child.step()
        return loss
