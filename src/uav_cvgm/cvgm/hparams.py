"""Search space Theta handling shared by CVGM, Random Search and Bayesian Opt.

A :class:`SearchSpace` parses ``configs/search_space.yaml`` and provides:
  * normalised <-> raw vector conversion (optimisation happens in [0, 1]^d),
  * uniform / log-uniform sampling,
  * the beta > alpha constraint repair (Eq. 4 requires FN penalty > FP penalty),
  * conversion of a config to Ultralytics train overrides + module kwargs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


@dataclass
class HParams:
    """A concrete hyperparameter configuration (raw, human-readable values)."""

    values: Dict[str, float] = field(default_factory=dict)

    def __getitem__(self, k):
        return self.values[k]

    def get(self, k, default=None):
        return self.values.get(k, default)

    def as_dict(self):
        return dict(self.values)

    # --- views onto the different consumers -------------------------------
    def ultralytics_overrides(self) -> Dict[str, float]:
        """Map tunable augmentation/lr hyperparameters to Ultralytics args."""
        v = self.values
        out = {}
        for src, dst in [
            ("mosaic", "mosaic"), ("mixup", "mixup"), ("flipud", "flipud"),
            ("fliplr", "fliplr"), ("hsv_h", "hsv_h"), ("hsv_s", "hsv_s"),
            ("hsv_v", "hsv_v"), ("lr", "lr0"),
        ]:
            if src in v:
                out[dst] = float(v[src])
        return out

    def stal_kwargs(self) -> Dict[str, float]:
        v = self.values
        return {kk: float(v[kk]) for kk in ("tau_min", "tau_base", "k", "eta") if kk in v}

    def tfl_kwargs(self) -> Dict[str, float]:
        v = self.values
        return {
            "alpha": float(v.get("alpha", 0.3)),
            "beta": float(v.get("beta", 0.7)),
            "gamma": float(v.get("gamma", 1.5)),
            "weight": float(v.get("lambda_tfl", 0.5)),
        }

    def filter_keys(self, names: List[str]) -> "HParams":
        """Keep only the listed hyperparameters (others dropped)."""
        return HParams({n: self.values[n] for n in names if n in self.values})


# Augmentation + lr subset used for stable black-box meta-search (CVGM v2).
AUG_LR_PARAM_NAMES = [
    "mosaic", "mixup", "flipud", "fliplr", "hsv_h", "hsv_s", "hsv_v", "lr",
]
class SearchSpace:
    def __init__(self, spec: Dict[str, dict]):
        self.names: List[str] = list(spec.keys())
        self.spec = spec

    @property
    def dim(self) -> int:
        return len(self.names)

    # --- bounds helpers ---------------------------------------------------
    def _bounds(self, name):
        s = self.spec[name]
        return float(s["low"]), float(s["high"]), bool(s.get("log", False))

    def init_vector(self) -> np.ndarray:
        """Normalised vector of the configured init values."""
        return self.to_normalized({n: self.spec[n].get("init", self._mid(n)) for n in self.names})

    def _mid(self, name):
        lo, hi, _ = self._bounds(name)
        return 0.5 * (lo + hi)

    # --- conversions ------------------------------------------------------
    def to_normalized(self, raw: Dict[str, float]) -> np.ndarray:
        z = np.zeros(self.dim)
        for i, n in enumerate(self.names):
            lo, hi, log = self._bounds(n)
            x = float(raw[n])
            if log:
                z[i] = (math.log(x) - math.log(lo)) / (math.log(hi) - math.log(lo))
            else:
                z[i] = (x - lo) / (hi - lo)
        return np.clip(z, 0.0, 1.0)

    def from_normalized(self, z: np.ndarray) -> HParams:
        z = np.clip(np.asarray(z, dtype=float), 0.0, 1.0)
        raw = {}
        for i, n in enumerate(self.names):
            lo, hi, log = self._bounds(n)
            if log:
                raw[n] = math.exp(math.log(lo) + z[i] * (math.log(hi) - math.log(lo)))
            else:
                raw[n] = lo + z[i] * (hi - lo)
            if self.spec[n].get("type") == "int":
                raw[n] = int(round(raw[n]))
        return self._repair(HParams(raw))

    def sample(self, rng: np.random.Generator) -> HParams:
        return self.from_normalized(rng.uniform(0, 1, self.dim))

    def _repair(self, hp: HParams) -> HParams:
        """Enforce beta > alpha (Eq. 4 constraint) by swapping if violated."""
        a, b = hp.values.get("alpha"), hp.values.get("beta")
        if a is not None and b is not None and b <= a:
            hp.values["alpha"], hp.values["beta"] = min(a, b), max(a, b) + 1e-3
        return hp

    @classmethod
    def from_config(cls, search_space_cfg: Dict[str, dict]) -> "SearchSpace":
        return cls(search_space_cfg)

    def subspace(self, names: List[str]) -> "SearchSpace":
        """Restrict optimisation to a named subset of Theta."""
        return SearchSpace({n: self.spec[n] for n in names if n in self.spec})

    def merge_defaults(self, hp: HParams) -> HParams:
        """Fill missing keys from ``init`` values in the spec."""
        out = dict(hp.values)
        for n in self.names:
            if n not in out:
                out[n] = self.spec[n].get("init", self._mid(n))
        return self._repair(HParams(out))
