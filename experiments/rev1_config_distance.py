"""Distance of the selected configurations from the SPSA starting point (Discussion D).

Reads only released files: results/rev1/<method>/fold{f}_seed{s}.json for folds 1-3 and TPE fold 0 (results/rev1/tpe5 since rev1.2),
and the fold-0 files of the initial release (results/run_cvgm, results/e5_random_search).
Each selected configuration is mapped to the normalized search space of Table 1
(min-max over the bounds, logarithmic for lr) and its Euclidean distance to the
starting point of CVGM is averaged over the 12 (fold, seed) units.
Reference values: the fixed policy of E4 and uniformly drawn points (100,000 draws, seed 0).

Usage:  python experiments/rev1_config_distance.py
Writes: results/rev1/tables/config_distance.md
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BOUNDS = {  # name: (low, high, log)  -- Table 1
    "mosaic": (0.0, 1.0, False), "mixup": (0.0, 0.3, False), "flipud": (0.0, 0.5, False),
    "fliplr": (0.0, 0.5, False), "hsv_h": (0.0, 0.1, False), "hsv_s": (0.0, 0.9, False),
    "hsv_v": (0.0, 0.9, False), "lr": (1e-4, 1e-2, True),
}
START = {"mosaic": 1.0, "mixup": 0.1, "flipud": 0.2, "fliplr": 0.5,
         "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "lr": 1e-3}
E4 = {"mosaic": 1.0, "mixup": 0.15, "flipud": 0.5, "fliplr": 0.5,
      "hsv_h": 0.05, "hsv_s": 0.9, "hsv_v": 0.6, "lr": 1e-3}
FOLDS, SEEDS = range(4), (0, 42, 2024)
SOURCES = {  # method: (fold-0 folder of the initial release or None, revision folder)
    "CVGM": ("results/run_cvgm", "results/rev1/cvgm"),
    "Random search (E5)": ("results/e5_random_search", "results/rev1/rs"),
    "TPE, 5 start-up trials (E6)": (None, "results/rev1/tpe5"),
    "Optuna random sampling (TPE defaults, reference)": (None, "results/rev1/tpe"),
}


def normalize(cfg: dict) -> np.ndarray:
    z = []
    for name, (lo, hi, log) in BOUNDS.items():
        x = float(cfg[name])
        z.append((math.log(x) - math.log(lo)) / (math.log(hi) - math.log(lo)) if log else (x - lo) / (hi - lo))
    return np.array(z)


def result_file(original: str | None, revision: str, fold: int, seed: int) -> Path:
    if fold == 0 and original is not None:
        return ROOT / original / f"seed_{seed}.json"
    return ROOT / revision / f"fold{fold}_seed{seed}.json"


def main() -> None:
    z_start = normalize(START)
    lines = ["# Distance of selected configurations from the SPSA starting point",
             "",
             "Euclidean distance in the normalized space of Table 1, mean over the 12 (fold, seed) units.",
             "",
             "| Configurations | n | Mean distance to starting point |",
             "|---|---|---|"]
    for method, (original, revision) in SOURCES.items():
        dists = []
        for f in FOLDS:
            for s in SEEDS:
                cfg = json.loads(result_file(original, revision, f, s).read_text(encoding="utf-8"))["best_config"]
                dists.append(float(np.linalg.norm(normalize(cfg) - z_start)))
        lines.append(f"| {method} | {len(dists)} | {np.mean(dists):.2f} (SD {np.std(dists, ddof=1):.2f}) |")
    uniform = np.random.default_rng(0).uniform(size=(100_000, len(BOUNDS)))
    du = np.linalg.norm(uniform - z_start, axis=1)
    lines.append(f"| Uniformly drawn points | 100000 | {du.mean():.2f} (SD {du.std(ddof=1):.2f}) |")
    lines.append(f"| Fixed policy (E4) | 1 | {np.linalg.norm(normalize(E4) - z_start):.2f} |")
    out = ROOT / "results" / "rev1" / "tables" / "config_distance.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWritten: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
