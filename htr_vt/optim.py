"""Optimisation: Sharpness-Aware Minimisation, an EMA of the weights and the warm-up + cosine schedule."""
import math
from copy import deepcopy

import torch


class SAM(torch.optim.Optimizer):
    """SAM (Foret et al., ICLR 2021) around a base optimiser. Per step: loss.backward(); first_step();
    loss_at_perturbed_weights.backward(); second_step()."""

    def __init__(self, params, base_optimizer, rho=0.05, **kwargs):
        super().__init__(params, dict(rho=rho, **kwargs))
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self):
        """Move to the worst-case point w + e(w) within radius rho."""
        grad_norm = torch.norm(torch.stack([p.grad.norm(p=2) for g in self.param_groups
                                            for p in g['params'] if p.grad is not None]), p=2)
        for group in self.param_groups:
            scale = group['rho'] / (grad_norm + 1e-12)
            for p in group['params']:
                if p.grad is not None:
                    self.state[p]['old_p'] = p.data.clone()
                    p.add_(p.grad * scale.to(p))
        self.zero_grad()

    @torch.no_grad()
    def second_step(self):
        """Return to w and update it with the gradient taken at w + e(w)."""
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    p.data = self.state[p]['old_p']
        self.base_optimizer.step()
        self.zero_grad()

    def state_dict(self):
        return self.base_optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self.base_optimizer.load_state_dict(state_dict)
        self.param_groups = self.base_optimizer.param_groups


class ModelEma:
    """Exponential moving average of all model state (weights and BatchNorm statistics)."""

    def __init__(self, model, decay=0.9999):
        self.ema = deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model, num_updates):
        decay = min(self.decay, (1 + num_updates) / (10 + num_updates))
        current = model.state_dict()
        for k, ema_v in self.ema.state_dict().items():
            ema_v.copy_(ema_v * decay + (1. - decay) * current[k].detach())


def cosine_lr(it, warmup_iters, total_iters, max_lr, min_lr=1e-7):
    """Linear warm-up followed by cosine decay."""
    if it < warmup_iters:
        return max_lr * (it + 1) / (warmup_iters + 1)
    return min_lr + (max_lr - min_lr) * 0.5 * (1. + math.cos(math.pi * it / (total_iters - warmup_iters)))
