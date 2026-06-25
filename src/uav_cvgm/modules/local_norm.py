"""Localised photometric normalisation (theta_photo).

Aerial imagery exhibits strong, spatially varying illumination. Instead of a
single global mean/std normalisation, we apply per-image local contrast
normalisation via CLAHE (Contrast-Limited Adaptive Histogram Equalisation) plus
CVGM-tunable HSV jitter. This disrupts overfitting to source-domain colour/
illumination priors while preserving small-object structure.

Implemented as a callable that operates on HWC uint8 BGR arrays (OpenCV) so it
can be slotted into a dataloader transform.
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


class LocalPhotometricNorm:
    def __init__(self, clahe_clip=2.0, tile_grid=(8, 8), hsv_h=0.015, hsv_s=0.7, hsv_v=0.4):
        self.clahe_clip = clahe_clip
        self.tile_grid = tuple(tile_grid)
        self.hsv_h, self.hsv_s, self.hsv_v = hsv_h, hsv_s, hsv_v

    def _clahe(self, bgr: np.ndarray) -> np.ndarray:
        if cv2 is None or self.clahe_clip <= 0:
            return bgr
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=float(self.clahe_clip), tileGridSize=self.tile_grid)
        l = clahe.apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    def _hsv_jitter(self, bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if cv2 is None:
            return bgr
        gains = 1 + rng.uniform(-1, 1, 3) * np.array([self.hsv_h, self.hsv_s, self.hsv_v])
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] * gains[0]) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * gains[1], 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] * gains[2], 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    def __call__(self, bgr: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        out = self._clahe(bgr)
        out = self._hsv_jitter(out, rng)
        return out
