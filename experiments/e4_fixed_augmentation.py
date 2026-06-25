"""E4 - Fixed (non-CVGM-tuned) augmentation. Serves Claims 1 & 2.

Applies a fixed strong augmentation policy WITHOUT CVGM tuning, then retrains on
VisDrone for the same ``source_epochs`` as CVGM v2 (stock trainer, from base).
Isolates the value of *automatic* hyperparameter search vs. a hand-picked policy.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from _common import (FIXED_AUG_HP, cvgm_protocol, evaluate_on_targets, log,
                     run_final_retrain, save_result, set_seed, source_epochs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_seed(args.seed)

    final_epochs = source_epochs()
    log.info("E4 fixed-augmentation: %d source epochs (CVGM v2 protocol)", final_epochs)

    final = run_final_retrain(
        FIXED_AUG_HP, args.seed,
        project="runs/e4", name=f"fixedaug_seed{args.seed}",
    )
    targets = {}
    w = final.get("weights")
    if w and Path(w).exists():
        targets = evaluate_on_targets(w, args.seed, split="test")

    save_result("e4_fixed_augmentation", args.seed, {
        "method": "fixed_augmentation",
        "protocol": "cvgm_v2",
        "cvgm_config": cvgm_protocol(),
        "config": FIXED_AUG_HP.as_dict(),
        "final_source_epochs": final_epochs,
        "final_source_map50": final.get("map50"),
        "targets": targets,
    })


if __name__ == "__main__":
    main()
