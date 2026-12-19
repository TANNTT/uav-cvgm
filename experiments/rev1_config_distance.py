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
    # rev1.3 (19 Dec 2026): the trainer was called with optimizer=auto, which ignores lr0, so only the seven
    # augmentation parameters take effect. Distances are reported in the 8-dim sampled space (as in rev1.2)
    # and in the 7-dim space of the effective augmentation parameters (lr removed), which the paper uses.
    aug = [k for k, n in enumerate(BOUNDS) if n != "lr"]
    z_start = normalize(START)
    lines = ["# Distance of selected configurations from the SPSA starting point",
             "",
             "Euclidean distance in the normalized space of Table 1, mean over the 12 (fold, seed) units.",
             "8-dim: all sampled parameters (as in tag rev1.2). 7-dim: the seven augmentation parameters only.",
             "The learning rate lr0 was sampled but not used by the trainer (optimizer=auto), see results/rev1/README.md.",
             "",
             "| Configurations | n | Mean distance, 8-dim sampled space | Mean distance, 7-dim augmentation space |",
             "|---|---|---|---|"]
    for method, (original, revision) in SOURCES.items():
        d8, d7 = [], []
        for f in FOLDS:
            for s in SEEDS:
                cfg = json.loads(result_file(original, revision, f, s).read_text(encoding="utf-8"))["best_config"]
                z = normalize(cfg) - z_start
                d8.append(float(np.linalg.norm(z))); d7.append(float(np.linalg.norm(z[aug])))
        lines.append(f"| {method} | {len(d8)} | {np.mean(d8):.2f} (SD {np.std(d8, ddof=1):.2f}) | {np.mean(d7):.2f} (SD {np.std(d7, ddof=1):.2f}) |")
    uniform = np.random.default_rng(0).uniform(size=(100_000, len(BOUNDS)))
    du8 = np.linalg.norm(uniform - z_start, axis=1); du7 = np.linalg.norm((uniform - z_start)[:, aug], axis=1)
    lines.append(f"| Uniformly drawn points | 100000 | {du8.mean():.2f} (SD {du8.std(ddof=1):.2f}) | {du7.mean():.2f} (SD {du7.std(ddof=1):.2f}) |")
    ze = normalize(E4) - z_start
    lines.append(f"| Fixed policy (E4) | 1 | {np.linalg.norm(ze):.2f} | {np.linalg.norm(ze[aug]):.2f} |")
    out = ROOT / "results" / "rev1" / "tables" / "config_distance.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWritten: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
