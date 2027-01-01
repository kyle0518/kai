"""One optimizer state and atomic GradScaler step across the mixed update rules."""
import torch

from .lion import Lion
from .optimizer_mix import METHODS, load, parameter_roles, peak_rate, roles_for


class MixedOptimizer(torch.optim.Optimizer):
    """Own all parameters once; children share the parent's groups and state."""

    def __init__(self, model, *, lr, stage, reference_lr, config=None, sharded=False, pretrained_ple=False,
                 muon_compute_dtype='bf16'):
        config = load() if config is None else config
        roles = parameter_roles(model, version=config['version'])
        groups = {role: [] for role in roles_for(config)}
        for param in model.parameters():
            if param.requires_grad:
                groups[roles[id(param)]].append(param)
        by_method = {method: [] for method in METHODS}
        for role, params in groups.items():
            if params:
                rule = config['groups'][role]
                peak = peak_rate(rule, stage, lr, reference_lr,
                                 pretrained_ple=pretrained_ple and role == 'ple_ngrams')
                by_method[rule['optimizer']].append(dict(
                    params=params, lr=peak, kai_peak_lr=peak, weight_decay=rule['weight_decay'], kai_role=role,
                    kai_update=rule['optimizer']))
        classes = {'lion': Lion, 'adamw': torch.optim.AdamW, 'adafactor': torch.optim.Adafactor}
        if by_method['muon']:
            if not hasattr(torch.optim, 'Muon'):
                raise ValueError('Mixed config uses Muon, which requires native torch.optim.Muon')
            from .muon_precision import muon_class

            classes['muon'] = muon_class(sharded=sharded, compute_dtype=muon_compute_dtype)
        if sharded and by_method['adafactor']:
            from .fsdp_optimizers import ShardedAdafactor
            classes['adafactor'] = ShardedAdafactor
        options = {'muon': dict(adjust_lr_fn='match_rms_adamw'),
                   'adamw': dict(foreach=False), 'adafactor': dict(eps=(1e-16, 1e-3), foreach=False)}
        self._children = {kind: classes[kind](items, lr=lr, **options.get(kind, {}))
                          for kind, items in by_method.items() if items}
        super().__init__([group for child in self._children.values() for group in child.param_groups], {})
        self._share_state()

    def _share_state(self):
        for kind, child in self._children.items():
            child.param_groups = [group for group in self.param_groups if group['kai_update'] == kind]
            child.state = self.state

    def load_state_dict(self, state_dict):
        def layout(groups):
            return [(g['kai_role'], g['kai_update'], g['weight_decay'], g['kai_peak_lr'], len(g['params'])) for g in groups]

        if layout(state_dict['param_groups']) != layout(self.param_groups):
            raise ValueError('Mixed optimizer checkpoint has a different parameter-group layout')
        super().load_state_dict(state_dict)
        self._share_state()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for child in self._children.values():
            child.step()
        return loss
