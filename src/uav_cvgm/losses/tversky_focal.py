"""Tversky-Focal Loss (TFL).

The Tversky index for class ``c``:

    T_c = sum(P*G) / ( sum(P*G) + alpha*sum(P*(1-G)) + beta*sum((1-P)*G) )

with asymmetric penalties: alpha weights false positives, beta weights false
negatives. Because missed small targets (FNs) dominate the error budget in
aerial imagery we constrain ``beta > alpha``. The focal modifier ``gamma >= 1``
focuses learning on hard (low-overlap) classes:

    L_TFL = sum_c (1 - T_c) ** gamma
"""
from __future__ import annotations

import torch
import torch.nn as nn


def tversky_focal_loss(
    probs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.3,
    beta: float = 0.7,
    gamma: float = 1.5,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Compute TFL.

    Args:
        probs:   predicted foreground probabilities, shape (N, C) or (N,).
        targets: binary ground-truth, same shape as ``probs``.
        alpha:   false-positive weight.
        beta:    false-negative weight (should exceed alpha).
        gamma:   focal exponent (>= 1).
        smooth:  numerical-stability constant.
    """
    if probs.dim() == 1:
        probs = probs.unsqueeze(1)
        targets = targets.unsqueeze(1)
    probs = probs.clamp(0, 1)
    targets = targets.to(probs.dtype)

    dims = 0  # reduce over the sample axis, keep classes
    tp = (probs * targets).sum(dim=dims)
    fp = (probs * (1 - targets)).sum(dim=dims)
    fn = ((1 - probs) * targets).sum(dim=dims)

    tversky = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    loss = torch.pow(1.0 - tversky, gamma)
    return loss.mean()


class TverskyFocalLoss(nn.Module):
    """Module wrapper around :func:`tversky_focal_loss` with a stored weight.

    ``alpha``/``beta``/``gamma`` are CVGM-tunable; they can be overridden per
    forward call (used by the inner loop when the outer loop perturbs Theta).
    """

    def __init__(self, alpha=0.3, beta=0.7, gamma=1.5, weight=0.5, smooth=1.0):
        super().__init__()
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.weight, self.smooth = weight, smooth

    def forward(self, probs, targets, alpha=None, beta=None, gamma=None, weight=None):
        a = self.alpha if alpha is None else alpha
        b = self.beta if beta is None else beta
        g = self.gamma if gamma is None else gamma
        w = self.weight if weight is None else weight
        return w * tversky_focal_loss(probs, targets, a, b, g, self.smooth)
