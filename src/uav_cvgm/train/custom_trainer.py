"""Custom Ultralytics DetectionTrainer for Algorithm 2 (CVGM inner loop).

Integrates MC-Dropout, shift-adaptive STAL + TFL + ProgLoss (via
:mod:`detection_loss`), local photometric normalisation, and MuSGD.
"""
from __future__ import annotations

import numpy as np

from ..utils import get_logger
from .cvgm_env import get_cvgm_hparams, mc_dropout_p, use_musgd
from .detection_loss import build_cvgm_criterion

log = get_logger("custom_trainer")


try:
    import torch
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import unwrap_model

    from ..modules.local_norm import LocalPhotometricNorm
    from ..modules.mc_dropout import enable_mc_dropout
    from ..optim.musgd import MuSGD

    class CVGMDetectionTrainer(DetectionTrainer):
        """DetectionTrainer with optional CVGM loss components."""

        def _install_cvgm_criterion(self) -> None:
            """Attach CVGM loss to the live model (never override ``init_criterion``).

            Overriding ``DetectionModel.init_criterion`` with a bound method breaks
            ``torch.save`` / ``torch.load`` of EMA checkpoints because unpickling
            looks up ``_cvgm_init_criterion`` on the class.  We only replace the
            ``criterion`` instance used during training.
            """
            inner = unwrap_model(self.model)
            inner.args = self.args
            inner.criterion = build_cvgm_criterion(inner, get_cvgm_hparams())

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            p = mc_dropout_p()
            if p > 0:
                n = enable_mc_dropout(model, p=p)
                log.info("MC-Dropout enabled on %d blocks (p=%.3f)", n, p)
            return model

        def set_model_attributes(self):
            super().set_model_attributes()
            self._install_cvgm_criterion()

        def resume_training(self, ckpt):
            super().resume_training(ckpt)
            self._install_cvgm_criterion()

        def save_model(self):
            """Strip training-only attrs from EMA so checkpoints reload in ``final_eval``."""
            ema_model = unwrap_model(self.ema.ema)
            saved_crit = getattr(ema_model, "criterion", None)
            ema_model.criterion = None
            # Drop any instance-level ``init_criterion`` override from older runs.
            ema_model.__dict__.pop("init_criterion", None)
            ok = super().save_model()
            ema_model.criterion = saved_crit
            return ok

        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch)
            hp = get_cvgm_hparams()
            clip = float(hp.get("clahe_clip", 0.0) or 0.0)
            if clip <= 0 or "img" not in batch:
                return batch
            # NOTE: preprocess_batch runs on TRAIN batches only; validation and
            # external evaluate_model() do NOT see CLAHE. Applying HSV here also
            # duplicates Ultralytics' hsv_* augmentation. Until a dataset-level
            # transform applies CLAHE consistently, keep clahe_clip=0 in search.
            norm = LocalPhotometricNorm(clahe_clip=clip, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0)
            imgs = batch["img"]
            out = []
            for i in range(imgs.shape[0]):
                im = imgs[i].detach().cpu().permute(1, 2, 0).numpy()
                im = (im * 255.0).clip(0, 255).astype(np.uint8)
                im = norm(im[:, :, ::-1])
                im = torch.from_numpy(im[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0
                out.append(im.to(device=imgs.device, dtype=imgs.dtype))
            batch["img"] = torch.stack(out)
            return batch

        def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9,
                            decay=1e-5, iterations=1e5):
            if use_musgd():
                log.info("Using MuSGD optimizer (lr=%.4g)", lr)
                return MuSGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=decay)
            return super().build_optimizer(model, name, lr, momentum, decay, iterations)

    HAVE_TRAINER = True
except Exception as exc:  # pragma: no cover
    CVGMDetectionTrainer = None
    HAVE_TRAINER = False
    log.warning("Custom trainer unavailable (%s); using stock Ultralytics trainer", exc)


def set_mc_dropout_p(p: float) -> None:
    import os
    os.environ["UAV_MC_DROPOUT_P"] = str(float(p or 0.0))
