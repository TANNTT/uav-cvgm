"""MuSGD-aware hypergradient estimators for CVGM (Section III.C).

Naive reverse-mode differentiation through all T inner steps is intractable
(O(T) memory) and numerically unstable through MuSGD's Newton-Schulz recursion.
We provide three estimators of dV_val/d(theta):

1. ``truncated_unroll_hypergrad`` - reverse-mode through only the last K inner
   steps (K << T), the O(K) "truncated unrolling" term of Eq. (7').
2. ``neumann_ift_hypergrad`` - the implicit-function-theorem correction for the
   earlier steps (Lorraine et al., 2020), using a Neumann series for the inverse
   training Hessian via Hessian-vector products. Together (1)+(2) form the
   hybrid estimator of Section III.C.
3. ``finite_difference_hypergrad`` - a black-box, gradient-free fallback used to
   drive CVGM through the (non-differentiable) Ultralytics training pipeline.

Estimators (1)-(2) operate on differentiable closures and are exercised by the
unit tests / surrogate; estimator (3) is what ``cvgm.py`` calls in practice.
"""
from __future__ import annotations

from typing import Callable, List, Sequence

import torch


# ---------------------------------------------------------------------------
# (1) Truncated unrolling
# ---------------------------------------------------------------------------
def truncated_unroll_hypergrad(
    theta: torch.Tensor,
    w_init: Sequence[torch.Tensor],
    inner_step: Callable[[List[torch.Tensor], torch.Tensor], List[torch.Tensor]],
    val_loss_fn: Callable[[List[torch.Tensor], torch.Tensor], torch.Tensor],
    k_steps: int,
) -> torch.Tensor:
    """Reverse-mode hypergradient through the last ``k_steps`` inner updates.

    Args:
        theta:        hyperparameter vector (requires_grad=True).
        w_init:       weights at step T-K (treated as the unroll start, detached).
        inner_step:   differentiable map (W, theta) -> W_next.
        val_loss_fn:  differentiable map (W, theta) -> scalar validation loss.
        k_steps:      number of unrolled steps K.

    Returns:
        d V_val / d theta (same shape as ``theta``).
    """
    w = [p.detach().clone().requires_grad_(True) for p in w_init]
    for _ in range(k_steps):
        w = inner_step(w, theta)
    v = val_loss_fn(w, theta)
    grad = torch.autograd.grad(v, theta, retain_graph=False, allow_unused=True)[0]
    return torch.zeros_like(theta) if grad is None else grad


# ---------------------------------------------------------------------------
# (2) Implicit-function-theorem (Neumann) correction
# ---------------------------------------------------------------------------
def neumann_ift_hypergrad(
    theta: torch.Tensor,
    w_star: Sequence[torch.Tensor],
    train_loss_fn: Callable[[List[torch.Tensor], torch.Tensor], torch.Tensor],
    val_loss_fn: Callable[[List[torch.Tensor], torch.Tensor], torch.Tensor],
    neumann_steps: int = 5,
    alpha: float = 0.1,
) -> torch.Tensor:
    """IFT hypergradient at the (near) fixed point W*(theta).

    Implements (Lorraine et al., 2020):
        dV/dtheta = dV/dtheta - (dV/dW) H^{-1} (d^2 L / dW dtheta)
    with H^{-1} approximated by the Neumann series sum_i (I - alpha H)^i, all
    products evaluated through Hessian-/Jacobian-vector products.
    """
    w = [p.detach().clone().requires_grad_(True) for p in w_star]

    # v1 = dV/dW
    v = val_loss_fn(w, theta)
    v1 = torch.autograd.grad(v, w, retain_graph=True)
    direct = torch.autograd.grad(v, theta, retain_graph=False, allow_unused=True)[0]
    if direct is None:
        direct = torch.zeros_like(theta)

    # train-loss gradient wrt W (kept differentiable for HVP / mixed grads)
    L = train_loss_fn(w, theta)
    g = torch.autograd.grad(L, w, create_graph=True)

    # Neumann approximation of H^{-1} v1
    p = [x.clone() for x in v1]
    acc = [x.clone() for x in v1]
    for _ in range(neumann_steps):
        hv = torch.autograd.grad(g, w, grad_outputs=p, retain_graph=True)
        p = [pi - alpha * hvi for pi, hvi in zip(p, hv)]
        acc = [ai + pi for ai, pi in zip(acc, p)]
    inv_hv = [alpha * x for x in acc]

    # indirect = (d^2 L / dtheta dW) . inv_hv   (mixed partial via vector-Jacobian)
    indirect = torch.autograd.grad(g, theta, grad_outputs=inv_hv,
                                   retain_graph=False, allow_unused=True)[0]
    if indirect is None:
        indirect = torch.zeros_like(theta)
    return direct - indirect


def hybrid_hypergrad(*args, k_steps: int, **kw) -> torch.Tensor:
    """Convenience: truncated-unroll term + IFT correction (Section III.C)."""
    unroll = truncated_unroll_hypergrad(*args[:4], k_steps=k_steps)
    theta, w_init, inner_step, val_loss_fn = args[:4]
    ift = neumann_ift_hypergrad(theta, w_init, kw["train_loss_fn"], val_loss_fn,
                                neumann_steps=kw.get("neumann_steps", 5),
                                alpha=kw.get("alpha", 0.1))
    return unroll + ift


# ---------------------------------------------------------------------------
# (3) Black-box finite-difference fallback (drives the Ultralytics pipeline)
# ---------------------------------------------------------------------------
def finite_difference_hypergrad(
    theta: torch.Tensor,
    evaluate: Callable[[torch.Tensor], float],
    eps: float = 0.05,
    base_value: float | None = None,
) -> torch.Tensor:
    """SPSA-free, coordinate-wise central differences.

    ``evaluate(theta) -> validation loss`` runs a full inner-loop training +
    target-validation evaluation. Cost is 2*dim(theta) evaluations (or dim+1 if
    ``base_value`` is provided and forward differences are acceptable).
    """
    theta = theta.detach()
    grad = torch.zeros_like(theta)
    for i in range(theta.numel()):
        e = torch.zeros_like(theta)
        e.view(-1)[i] = eps
        f_plus = evaluate(theta + e)
        f_minus = evaluate(theta - e)
        grad.view(-1)[i] = (f_plus - f_minus) / (2 * eps)
    return grad
