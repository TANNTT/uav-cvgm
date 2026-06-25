"""Smoke / correctness tests for the differentiable core (no GPU / Ultralytics).

Run:  PYTHONPATH=src python -m pytest tests/ -q
      or simply: PYTHONPATH=src python tests/test_core.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from uav_cvgm.cvgm.hparams import SearchSpace
from uav_cvgm.losses.tversky_focal import tversky_focal_loss
from uav_cvgm.modules.stal import dynamic_threshold, scale_distribution_shift
from uav_cvgm.optim.hypergrad import (neumann_ift_hypergrad,
                                      truncated_unroll_hypergrad)
from uav_cvgm.optim.musgd import MuSGD, newton_schulz_orthogonalize


def test_tversky_focal_basic():
    p = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
    g = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    perfect = tversky_focal_loss(p, g)
    worse = tversky_focal_loss(1 - p, g)
    assert perfect < worse


def test_stal_threshold_monotone():
    th = dynamic_threshold([1e-4, 1e-2, 0.5], tau_min=0.1, tau_base=0.5, k=0.75)
    assert th[0] <= th[1] <= th[2]
    assert np.all(th >= 0.1 - 1e-9)


def test_kl_shift_nonnegative():
    a = np.array([0.7, 0.2, 0.1])
    b = np.array([0.2, 0.3, 0.5])
    assert scale_distribution_shift(a, a) < 1e-6
    assert scale_distribution_shift(a, b) > 0


def test_newton_schulz_orthogonal():
    torch.manual_seed(0)
    g = torch.randn(8, 5)
    q = newton_schulz_orthogonalize(g, steps=10)
    # Newton-Schulz drives the singular values of q towards 1 (semi-orthogonal);
    # check that, not exact orthonormality (the quintic iteration mildly overshoots).
    sv = torch.linalg.svdvals(q)
    assert torch.all((sv > 0.6) & (sv < 1.4)), sv


def test_musgd_decreases_quadratic():
    w = torch.nn.Parameter(torch.randn(6, 6))
    opt = MuSGD([w], lr=0.1)
    f0 = (w ** 2).sum().item()
    for _ in range(50):
        opt.zero_grad()
        loss = (w ** 2).sum()
        loss.backward()
        opt.step()
    assert (w ** 2).sum().item() < f0


def test_truncated_unroll_hypergrad_runs():
    # tiny differentiable surrogate: inner minimises (W - theta)^2
    theta = torch.tensor([1.5], requires_grad=True)

    def inner_step(W, th):
        (w,) = W
        return [w - 0.3 * 2 * (w - th)]

    def val_loss(W, th):
        (w,) = W
        return (w - 2.0) ** 2

    g = truncated_unroll_hypergrad(theta, [torch.zeros(1)], inner_step, val_loss, k_steps=5)
    assert g.shape == theta.shape and torch.isfinite(g).all()


def test_ift_hypergrad_runs():
    theta = torch.tensor([1.0], requires_grad=True)

    def train_loss(W, th):
        (w,) = W
        return (w - th) ** 2

    def val_loss(W, th):
        (w,) = W
        return (w - 2.0) ** 2

    g = neumann_ift_hypergrad(theta, [torch.tensor([1.0])], train_loss, val_loss,
                              neumann_steps=5, alpha=0.3)
    assert torch.isfinite(g).all()


def test_search_space_roundtrip_and_constraint():
    spec = {
        "alpha": {"type": "float", "low": 0.1, "high": 0.5, "init": 0.3},
        "beta": {"type": "float", "low": 0.5, "high": 0.9, "init": 0.7},
        "lr": {"type": "float", "low": 1e-4, "high": 1e-2, "init": 1e-3, "log": True},
    }
    ss = SearchSpace(spec)
    hp = ss.from_normalized(np.array([0.99, 0.01, 0.5]))  # alpha high, beta low -> repair
    assert hp["beta"] > hp["alpha"]
    z = ss.to_normalized({"alpha": 0.3, "beta": 0.7, "lr": 1e-3})
    hp2 = ss.from_normalized(z)
    assert abs(hp2["lr"] - 1e-3) < 1e-4


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} core tests passed.")
