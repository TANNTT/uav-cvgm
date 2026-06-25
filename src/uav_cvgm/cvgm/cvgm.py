"""CVGM-driven hyperparameter optimisation - the bi-level outer loop
(Algorithm 1).

The objective is the target-aware cross-validation risk V_val evaluated on the
small target validation subset D_val_target. Each candidate configuration theta
is scored by training the network on the source domain (Algorithm 2, the inner
loop) and measuring V_val.

Driving signal: with the real (black-box) Ultralytics trainer, exact reverse-
mode differentiation through MuSGD is not available, so the outer loop estimates
the hypergradient with **SPSA** (Simultaneous Perturbation Stochastic
Approximation) by default - two inner-loop runs per meta-epoch irrespective of
dim(theta), which keeps CVGM compute-matched to the HPO baselines. For
differentiable surrogates, ``optim.hypergrad`` provides the exact truncated-
unroll + IFT estimator that this loop can be swapped to use.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List

import numpy as np

from ..utils import get_logger
from .hparams import HParams, SearchSpace

log = get_logger("cvgm")


@dataclass
class CVGMResult:
    theta_opt: HParams
    v_best: float
    history: List[Dict] = field(default_factory=list)
    n_inner_runs: int = 0


class CVGMOptimizer:
    def __init__(
        self,
        search_space: SearchSpace,
        evaluate: Callable[[HParams], float],
        meta_epochs: int = 5,
        alpha_hyper: float = 0.15,
        spsa_c: float = 0.08,
        mode: str = "spsa",
        seed: int = 0,
    ):
        self.ss = search_space
        self.evaluate = evaluate           # HParams -> V_val (lower is better)
        self.meta_epochs = meta_epochs
        self.alpha_hyper = alpha_hyper
        self.spsa_c = spsa_c
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self._runs = 0

    def _eval_z(self, z: np.ndarray) -> float:
        self._runs += 1
        return float(self.evaluate(self.ss.from_normalized(z)))

    def _spsa_grad(self, z: np.ndarray):
        """SPSA estimate of dV/dz at z plus the better of the two probes."""
        delta = self.rng.choice([-1.0, 1.0], size=self.ss.dim)
        c = self.spsa_c
        f_plus = self._eval_z(np.clip(z + c * delta, 0, 1))
        f_minus = self._eval_z(np.clip(z - c * delta, 0, 1))
        ghat = (f_plus - f_minus) / (2.0 * c) * (1.0 / delta)
        probe_v = min(f_plus, f_minus)
        probe_z = (z + c * delta) if f_plus <= f_minus else (z - c * delta)
        return ghat, probe_v, np.clip(probe_z, 0, 1)

    def run(self) -> CVGMResult:
        z = self.ss.init_vector()
        v_best, theta_best = np.inf, self.ss.from_normalized(z)
        history: List[Dict] = []

        for e in range(1, self.meta_epochs + 1):
            ghat, probe_v, probe_z = self._spsa_grad(z)
            z = np.clip(z - self.alpha_hyper * ghat, 0, 1)   # theta update step

            # track best over both the probe points and the updated centre
            for cand_z, cand_v in [(probe_z, probe_v)]:
                if cand_v < v_best:
                    v_best, theta_best = cand_v, self.ss.from_normalized(cand_z)
            history.append({"meta_epoch": e, "probe_v": probe_v, "v_best": v_best,
                            "grad_norm": float(np.linalg.norm(ghat))})
            log.info("[meta %d/%d] probe V_val=%.4f  best=%.4f  |g|=%.3f",
                     e, self.meta_epochs, probe_v, v_best, history[-1]["grad_norm"])

        return CVGMResult(theta_opt=theta_best, v_best=v_best,
                          history=history, n_inner_runs=self._runs)
