"""E5 - Random Search HPO over Theta (compute-matched). Serves Claim 2.

Samples configurations uniformly from the SAME search space Theta as CVGM,
under an equal inner-loop-epoch budget, and keeps the configuration with the
lowest target-validation loss. The selected config is retrained and evaluated on
the held-out test sets (identical final-eval protocol to CVGM v2).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from _common import (budget, cvgm_protocol, evaluate_on_targets, log, make_inner_evaluator,
                     run_final_retrain, save_result, search_space, set_seed, source_epochs)


def n_trials_for_budget() -> int:
    """Match CVGM's total inner-loop epochs (SPSA = 2 evals/meta-epoch)."""
    b = budget()
    return 2 * int(b["meta_epochs"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_seed(args.seed)

    ss = search_space()
    b = budget()
    evaluate = make_inner_evaluator(args.seed, int(b["inner_epochs"]), tag="rs")
    rng = np.random.default_rng(args.seed)

    n_trials = n_trials_for_budget()
    best_v, best_hp = np.inf, None
    history = []
    for t in range(n_trials):
        hp = ss.sample(rng)
        v = evaluate(hp)
        history.append({"trial": t, "v_val": v, "config": hp.as_dict()})
        if v < best_v:
            best_v, best_hp = v, hp
        log.info("[RS %d/%d] V_val=%.4f best=%.4f", t + 1, n_trials, v, best_v)

    final_epochs = source_epochs()
    final = run_final_retrain(
        best_hp, args.seed,
        project="runs/e5", name=f"rs_final_seed{args.seed}",
    )
    targets = {}
    w = final.get("weights")
    if w and Path(w).exists():
        targets = evaluate_on_targets(w, args.seed, split="test")
    save_result("e5_random_search", args.seed, {
        "method": "random_search",
        "protocol": "cvgm_v2",
        "cvgm_config": cvgm_protocol(),
        "best_v_val": best_v,
        "best_config": best_hp.as_dict() if best_hp else None,
        "inner_epochs_total": evaluate.counter["epochs"],
        "final_source_epochs": final_epochs,
        "final_source_map50": final.get("map50"),
        "history": history,
        "targets": targets,
    })


if __name__ == "__main__":
    main()
