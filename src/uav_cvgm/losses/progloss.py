"""Progressive Loss Balancing (ProgLoss), Eq. (6).

    L_train = lambda_t * L_cls + (1 - lambda_t) * L_reg + lambda_TFL * L_TFL

``lambda_t`` decays over training from emphasising semantic (classification)
learning early to geometric (regression) precision late. We use a cosine
schedule between ``lambda_start`` and ``lambda_end``.
"""
from __future__ import annotations

import math


class ProgressiveLossBalancer:
    def __init__(self, total_steps: int, lambda_start: float = 0.8, lambda_end: float = 0.2):
        self.total_steps = max(1, int(total_steps))
        self.lambda_start = lambda_start
        self.lambda_end = lambda_end

    def lambda_t(self, step: int) -> float:
        """Cosine-decayed classification weight at the given global step."""
        t = min(max(step, 0), self.total_steps) / self.total_steps
        cos = 0.5 * (1 + math.cos(math.pi * t))   # 1 -> 0
        return self.lambda_end + (self.lambda_start - self.lambda_end) * cos

    def combine(self, l_cls, l_reg, l_tfl, step: int, lambda_tfl: float = 0.5):
        lt = self.lambda_t(step)
        return lt * l_cls + (1.0 - lt) * l_reg + lambda_tfl * l_tfl
