"""CVGM-aware detection losses for YOLO26 end-to-end training (Algorithm 2).

Extends Ultralytics' ``v8DetectionLoss`` / ``E2ELoss`` with:
  * shift-adaptive STAL via TaskAlignedAssigner ``beta`` / ``topk`` retuning,
  * Tversky-Focal auxiliary loss (Eqs. 4-5),
  * Progressive loss balancing between cls and reg (Eq. 6).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ..losses.progloss import ProgressiveLossBalancer
from ..losses.tversky_focal import tversky_focal_loss
from ..modules.stal import STALThreshold


def _stal_from_hp(hp: dict) -> STALThreshold:
    return STALThreshold(
        delta_scale=float(hp.get("delta_scale", 0.0)),
        tau_min=float(hp.get("tau_min", 0.10)),
        tau_base=float(hp.get("tau_base", 0.50)),
        k=float(hp.get("k", 0.75)),
        eta=float(hp.get("eta", 0.5)),
    )


def _configure_assigner_stal(assigner, stal: STALThreshold) -> None:
    """Map shift-adaptive STAL thresholds to TAL assigner knobs (proxy)."""
    rel = np.linspace(0.001, 0.08, 12)
    tau = float(np.mean(stal(rel)))
    assigner.beta = float(np.clip(3.0 + 18.0 * tau, 2.0, 14.0))
    assigner.topk = int(np.clip(round(22 - 18.0 * tau), 6, 20))
    assigner.topk2 = max(1, assigner.topk // 2)


def build_cvgm_criterion(model: torch.nn.Module, hp: dict | None = None):
    """Return an E2E or v8 detection criterion wired with CVGM components."""
    from ultralytics.utils.loss import E2ELoss, v8DetectionLoss

    hp = hp or {}
    if getattr(model, "end2end", False):
        return CVGME2ELoss(model, hp=hp)
    return CVGMv8DetectionLoss(model, hp=hp, tal_topk=10)


class CVGMv8DetectionLoss:
    """v8DetectionLoss + STAL assigner tuning + TFL + ProgLoss."""

    def __init__(self, model: torch.nn.Module, hp: dict | None = None,
                 tal_topk: int = 10, tal_topk2: int | None = None):
        from ultralytics.utils.loss import v8DetectionLoss

        hp = hp or {}
        self._core = v8DetectionLoss(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.hyp = self._core.hyp
        self.device = self._core.device

        stal = _stal_from_hp(hp)
        _configure_assigner_stal(self._core.assigner, stal)

        self.tfl_alpha = float(hp.get("alpha", 0.3))
        self.tfl_beta = float(hp.get("beta", 0.7))
        self.tfl_gamma = float(hp.get("gamma", 1.5))
        self.tfl_weight = float(hp.get("lambda_tfl", 0.5))

        epochs = max(1, int(getattr(self.hyp, "epochs", 100)))
        steps = epochs * max(1, int(getattr(self.hyp, "batch", 16)))
        self.progloss = ProgressiveLossBalancer(steps)
        self.global_step = 0

    def parse_output(self, preds):
        return self._core.parse_output(preds)

    def _image_level_tfl(self, preds: dict, batch: dict) -> torch.Tensor:
        scores = preds["scores"].sigmoid()
        probs = scores.amax(dim=1)  # (B, C) max over anchors
        bs, nc = probs.shape
        gt = torch.zeros_like(probs)
        if batch["cls"].numel():
            for i in range(batch["cls"].shape[0]):
                b = int(batch["batch_idx"][i].item())
                c = int(batch["cls"][i].item())
                if 0 <= b < bs and 0 <= c < nc:
                    gt[b, c] = 1.0
        return tversky_focal_loss(
            probs, gt, alpha=self.tfl_alpha, beta=self.tfl_beta, gamma=self.tfl_gamma,
        )

    def loss(self, preds: dict, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        _, loss_vec, loss_detach = self._core.get_assigned_targets_and_loss(preds, batch)
        l_box, l_cls, l_dfl = loss_vec[0], loss_vec[1], loss_vec[2]
        reg = l_box + l_dfl
        l_tfl = self._image_level_tfl(preds, batch)

        lt = self.progloss.lambda_t(self.global_step)
        self.global_step += 1
        combined = lt * l_cls + (1.0 - lt) * reg + self.tfl_weight * l_tfl

        bs = preds["boxes"].shape[0]
        return combined * bs, loss_detach

    def __call__(self, preds: Any, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return self.loss(self.parse_output(preds), batch)


class CVGME2ELoss:
    """E2ELoss with CVGMv8DetectionLoss for both one-to-many and one-to-one heads."""

    def __init__(self, model: torch.nn.Module, hp: dict | None = None):
        hp = hp or {}
        self.one2many = CVGMv8DetectionLoss(model, hp=hp, tal_topk=10)
        self.one2one = CVGMv8DetectionLoss(model, hp=hp, tal_topk=7, tal_topk2=1)
        self.updates = 0
        self.total = 1.0
        self.o2m = 0.8
        self.o2o = self.total - self.o2m
        self.o2m_copy = self.o2m
        self.final_o2m = 0.1
        self.hyp = self.one2one.hyp

    def __call__(self, preds: Any, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        parsed = self.one2many.parse_output(preds)
        one2many, one2one = parsed["one2many"], parsed["one2one"]
        loss_o2m, _ = self.one2many.loss(one2many, batch)
        loss_o2o, detach_o2o = self.one2one.loss(one2one, batch)
        return loss_o2m * self.o2m + loss_o2o * self.o2o, detach_o2o

    def update(self) -> None:
        self.updates += 1
        self.o2m = self.decay(self.updates)
        self.o2o = max(self.total - self.o2m, 0)

    def decay(self, x: int) -> float:
        epochs = max(1, int(getattr(self.hyp, "epochs", 100)))
        return max(1 - x / max(epochs - 1, 1), 0) * (self.o2m_copy - self.final_o2m) + self.final_o2m
