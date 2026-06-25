"""Small-Target-Aware Label Assignment (STAL), Eqs. (2), (2'), (2'').

Standard label assignment uses a fixed IoU threshold tau=0.5, which is harmful
for tiny aerial targets. STAL replaces it with a scale-dependent threshold:

    tau_dyn = max( tau_min, tau_base * (A_bbox / A_image) ** k )           (2)

To make the threshold explicitly sensitive to the source->target domain gap,
the shift-adaptive variant scales it by the measured scale-distribution shift:

    tau_dyn^shift = tau_dyn * (1 + eta * Delta_scale)                       (2')
    Delta_scale   = KL( p_s(a) || p_t(a) ),  a = A_bbox / A_image          (2'')

where p_s, p_t are normalised histograms of relative box scale over the source
(VisDrone) and the target validation subset, accumulated over fixed bins.
``eta`` is part of the CVGM search space Theta and is jointly optimised.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


# ---------------------------------------------------------------------------
# Scale-distribution shift (Delta_scale)
# ---------------------------------------------------------------------------
def relative_scale_histogram(
    label_files: Iterable[Path],
    n_bins: int = 50,
    eps: float = 1e-8,
) -> np.ndarray:
    """Normalised histogram of relative box area a = w*h (YOLO-normalised).

    YOLO labels already store w, h normalised to [0, 1], so ``a = w * h`` is
    exactly A_bbox / A_image. Bins span [0, 1] on a sqrt scale to resolve the
    dominant small-object regime.
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1) ** 2  # denser bins near 0
    hist = np.zeros(n_bins, dtype=np.float64)
    for lf in label_files:
        lf = Path(lf)
        if not lf.exists():
            continue
        for ln in lf.read_text(encoding="utf-8").splitlines():
            p = ln.split()
            if len(p) < 5:
                continue
            try:
                a = float(p[3]) * float(p[4])
            except ValueError:
                continue
            idx = np.clip(np.searchsorted(edges, a, side="right") - 1, 0, n_bins - 1)
            hist[idx] += 1.0
    hist /= hist.sum() + eps
    return hist


def scale_distribution_shift(p_s: np.ndarray, p_t: np.ndarray, eps: float = 1e-8) -> float:
    """KL( p_s || p_t ) between two normalised scale histograms."""
    p_s = np.asarray(p_s, dtype=np.float64) + eps
    p_t = np.asarray(p_t, dtype=np.float64) + eps
    p_s /= p_s.sum()
    p_t /= p_t.sum()
    return float(np.sum(p_s * np.log(p_s / p_t)))


def labels_dir_files(labels_dir: Path) -> list[Path]:
    return sorted(Path(labels_dir).glob("*.txt"))


# ---------------------------------------------------------------------------
# Dynamic thresholds
# ---------------------------------------------------------------------------
def dynamic_threshold(rel_area, tau_min=0.10, tau_base=0.50, k=0.75):
    """tau_dyn = max(tau_min, tau_base * rel_area ** k)  (Eq. 2)."""
    rel_area = np.asarray(rel_area, dtype=np.float64)
    return np.maximum(tau_min, tau_base * np.power(np.clip(rel_area, 0, 1), k))


def shift_adaptive_threshold(rel_area, delta_scale, eta=0.5, **kw):
    """tau_dyn^shift = tau_dyn * (1 + eta * Delta_scale)  (Eq. 2')."""
    return dynamic_threshold(rel_area, **kw) * (1.0 + eta * float(delta_scale))


class STALThreshold:
    """Stateful shift-adaptive STAL threshold.

    Precompute ``delta_scale`` once from the source and target label histograms,
    then call the instance with a tensor/array of relative box areas to obtain
    per-box assignment thresholds during training.
    """

    def __init__(self, delta_scale=0.0, tau_min=0.10, tau_base=0.50, k=0.75, eta=0.5):
        self.delta_scale = float(delta_scale)
        self.tau_min, self.tau_base, self.k, self.eta = tau_min, tau_base, k, eta

    @classmethod
    def from_label_dirs(cls, source_labels: Path, target_labels: Path, n_bins=50, **kw):
        p_s = relative_scale_histogram(labels_dir_files(source_labels), n_bins)
        p_t = relative_scale_histogram(labels_dir_files(target_labels), n_bins)
        return cls(delta_scale=scale_distribution_shift(p_s, p_t), **kw)

    def __call__(self, rel_area):
        return shift_adaptive_threshold(
            rel_area, self.delta_scale, eta=self.eta,
            tau_min=self.tau_min, tau_base=self.tau_base, k=self.k,
        )

    def as_dict(self):
        return {
            "delta_scale": self.delta_scale,
            "tau_min": self.tau_min,
            "tau_base": self.tau_base,
            "k": self.k,
            "eta": self.eta,
        }
