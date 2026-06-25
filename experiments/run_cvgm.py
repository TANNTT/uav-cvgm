"""Run the CVGM bi-level optimisation (Algorithm 1), then retrain the final model
with the optimal hyperparameters and evaluate on the held-out target test sets.

This is the proposed method ("Ours") used across Tables A/B/C.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from _common import (budget, compute_delta_scale, cvgm_protocol, evaluate_on_targets, log,
                     inner_search_space, make_inner_evaluator, run_final_retrain, save_result,
                     search_space, set_seed, source_epochs)
from uav_cvgm.cvgm.cvgm import CVGMOptimizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_seed(args.seed)

    b = budget()
    ss = inner_search_space()
    evaluate = make_inner_evaluator(args.seed, int(b["inner_epochs"]), tag="cvgm")

    try:
        delta = compute_delta_scale()
        log.info("Source->target Delta_scale (KL) = %.4f", delta)
    except Exception as exc:  # pragma: no cover
        delta = float("nan")
        log.warning("Delta_scale unavailable: %s", exc)

    cvgm = CVGMOptimizer(ss, evaluate, meta_epochs=int(b["meta_epochs"]), seed=args.seed)
    result = cvgm.run()
    log.info("CVGM done: best V_val=%.4f over %d inner runs", result.v_best, result.n_inner_runs)

    theta_final = search_space().merge_defaults(result.theta_opt)
    final_epochs = source_epochs()
    final = run_final_retrain(
        result.theta_opt, args.seed,
        project="runs/cvgm", name=f"cvgm_final_seed{args.seed}",
    )
    targets = {}
    w = final.get("weights")
    if w and Path(w).exists():
        targets = evaluate_on_targets(w, args.seed, split="test")
    save_result("run_cvgm", args.seed, {
        "method": "CVGM",
        "protocol": "cvgm_v2",
        "cvgm_config": cvgm_protocol(),
        "best_config": theta_final.as_dict(),
        "best_v_val": result.v_best,
        "delta_scale": delta,
        "n_inner_runs": result.n_inner_runs,
        "inner_epochs_total": evaluate.counter["epochs"],
        "final_source_epochs": final_epochs,
        "final_source_map50": final.get("map50"),
        "history": result.history,
        "trainable_params": "~10 hyperparameters",
        "targets": targets,
    })


if __name__ == "__main__":
    main()
