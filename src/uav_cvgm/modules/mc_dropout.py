"""Monte-Carlo dropout for epistemic-uncertainty regularisation.

Dropout inside C3k2 and C2PSA backbone/neck blocks
(yielding MC-C3k2 / MC-C2PSA) so the network learns morphology-based, rather
than texture/background-based, vehicle representations.

``enable_mc_dropout`` walks an existing model and inserts/activates dropout so
the same checkpoint can be used with and without MC regularisation.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MCDropout2d(nn.Dropout2d):
    """Dropout that stays active at inference when MC sampling is requested."""

    def __init__(self, p: float = 0.1, mc_active: bool = True):
        super().__init__(p=p)
        self.mc_active = mc_active

    def forward(self, x):
        if self.mc_active:
            return nn.functional.dropout2d(x, self.p, training=True)
        return super().forward(x)


def enable_mc_dropout(model: nn.Module, p: float = 0.1, target_types=("C3k2", "C2PSA")) -> int:
    """Append an MC dropout after every block whose class name matches.

    Returns the number of blocks wrapped. Idempotent: re-calling updates ``p``.
    """
    wrapped = 0
    for module in model.modules():
        name = type(module).__name__
        if name in target_types and not getattr(module, "_mc_wrapped", False):
            if hasattr(module, "cv2"):  # ultralytics blocks expose a final conv 'cv2'
                inner = module.cv2
                module.cv2 = nn.Sequential(inner, MCDropout2d(p=p))
                module._mc_wrapped = True
                wrapped += 1
    return wrapped


def set_mc_active(model: nn.Module, active: bool) -> None:
    for m in model.modules():
        if isinstance(m, MCDropout2d):
            m.mc_active = active


@torch.no_grad()
def mc_predict(model, x, n_samples: int = 10):
    """Average ``n_samples`` stochastic forward passes (MC inference)."""
    set_mc_active(model, True)
    outs = [model(x) for _ in range(n_samples)]
    set_mc_active(model, False)
    if isinstance(outs[0], torch.Tensor):
        return torch.stack(outs).mean(0)
    return outs[0]
