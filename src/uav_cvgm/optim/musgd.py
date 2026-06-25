"""MuSGD: momentum-unified SGD with Newton-Schulz orthogonalisation.

Follows the Muon / MuSGD family (Liu et al., 2025): the momentum buffer of each
2D weight matrix is orthogonalised with a few Newton-Schulz iterations before
the parameter update, which stabilises convergence on aerial datasets. 1D
parameters (biases, norms) fall back to standard SGD-with-momentum.
"""
from __future__ import annotations

import torch
from torch.optim.optimizer import Optimizer


@torch.no_grad()
def newton_schulz_orthogonalize(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate the orthogonal factor of ``G`` via a quintic Newton-Schulz
    iteration (the coefficients are the standard Muon (3.4445, -4.7750, 2.0315)).

    Operates on the last two dims; transposes so rows <= cols for efficiency.
    """
    assert G.dim() >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


class MuSGD(Optimizer):
    def __init__(self, params, lr=1e-3, momentum=0.95, weight_decay=0.0,
                 ns_steps=5, nesterov=True):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                        ns_steps=ns_steps, nesterov=nesterov)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
            ns_steps, nesterov = group["ns_steps"], group["nesterov"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0:
                    g = g.add(p, alpha=wd)
                state = self.state[p]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = torch.zeros_like(p)
                    state["momentum_buffer"] = buf
                buf.mul_(mom).add_(g)
                update = g.add(buf, alpha=mom) if nesterov else buf

                if p.dim() >= 2:
                    # orthogonalise the (reshaped) matrix update
                    mat = update.reshape(update.size(0), -1)
                    ortho = newton_schulz_orthogonalize(mat, steps=ns_steps)
                    # scale to preserve update magnitude (Muon RMS matching)
                    scale = (mat.size(0) / mat.size(1)) ** 0.5 if mat.size(1) else 1.0
                    update = ortho.reshape_as(update) * scale
                p.add_(update, alpha=-lr)
        return loss
