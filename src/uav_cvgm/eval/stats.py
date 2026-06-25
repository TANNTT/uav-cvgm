"""Multi-seed aggregation and paired significance testing (protocol Section 5).

We report mean +/- std of mAP@0.5 over seeds and a paired Wilcoxon signed-rank
test between CVGM and each baseline (p < 0.05).
"""
from __future__ import annotations

from typing import Dict, List, Sequence


def aggregate_seeds(values: Sequence[float]) -> Dict[str, float]:
    import numpy as np

    arr = np.asarray(list(values), dtype=float)
    return {
        "mean": float(arr.mean()) if arr.size else float("nan"),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
    }


def wilcoxon_compare(cvgm_scores: Sequence[float], baseline_scores: Sequence[float]) -> Dict:
    """Paired Wilcoxon signed-rank test (CVGM vs one baseline), matched by seed.

    Returns the statistic, p-value and the mean difference. With only 3 seeds the
    test has very low power; the mean difference is reported alongside so small-N
    results remain interpretable with small n (report effect sizes).
    """
    from scipy.stats import wilcoxon

    a = list(cvgm_scores)
    b = list(baseline_scores)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    diff = [x - y for x, y in zip(a, b)]
    out = {"n": n, "mean_diff": sum(diff) / n if n else float("nan"),
           "statistic": float("nan"), "pvalue": float("nan")}
    if n >= 1 and any(d != 0 for d in diff):
        try:
            stat, p = wilcoxon(a, b)
            out["statistic"], out["pvalue"] = float(stat), float(p)
        except ValueError:
            pass
    return out


def build_comparison_table(method_seed_scores: Dict[str, List[float]],
                           reference: str = "CVGM") -> "object":
    """Assemble a mean+/-std table with p-values vs the reference method."""
    import pandas as pd

    rows = []
    ref_scores = method_seed_scores.get(reference, [])
    for method, scores in method_seed_scores.items():
        agg = aggregate_seeds(scores)
        row = {"method": method, "mAP@0.5_mean": agg["mean"], "mAP@0.5_std": agg["std"]}
        if method != reference and ref_scores:
            row["p_vs_" + reference] = wilcoxon_compare(ref_scores, scores)["pvalue"]
        rows.append(row)
    return pd.DataFrame(rows)
