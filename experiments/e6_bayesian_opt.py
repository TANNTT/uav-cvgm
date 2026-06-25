"""E6 - Bayesian Optimization HPO (TPE via Optuna, compute-matched). Claim 2.

Models the validation-loss landscape over the SAME Theta to propose promising
configurations, under an equal inner-loop-epoch budget as CVGM / Random Search.
Final retrain follows the CVGM v2 protocol (100 source epochs, stock trainer).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from _common import (budget, cvgm_protocol, evaluate_on_targets, log, make_inner_evaluator,
                     run_final_retrain, save_result, search_space, set_seed, source_epochs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_seed(args.seed)

    import optuna

    ss = search_space()
    b = budget()
    n_trials = 2 * int(b["meta_epochs"])     # match CVGM total inner epochs
    evaluate = make_inner_evaluator(args.seed, int(b["inner_epochs"]), tag="tpe")

    def objective(trial: "optuna.Trial") -> float:
        raw = {}
        for name in ss.names:
            s = ss.spec[name]
            if s.get("log"):
                raw[name] = trial.suggest_float(name, float(s["low"]), float(s["high"]), log=True)
            else:
                raw[name] = trial.suggest_float(name, float(s["low"]), float(s["high"]))
        hp = ss.from_normalized(ss.to_normalized(raw))  # repair (beta>alpha) + clip
        return evaluate(hp)

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=args.seed))
    study.optimize(objective, n_trials=n_trials)

    best_hp = ss.from_normalized(ss.to_normalized(study.best_params))
    log.info("E6 best V_val=%.4f", study.best_value)

    final_epochs = source_epochs()
    final = run_final_retrain(
        best_hp, args.seed,
        project="runs/e6", name=f"tpe_final_seed{args.seed}",
    )
    targets = {}
    w = final.get("weights")
    if w and Path(w).exists():
        targets = evaluate_on_targets(w, args.seed, split="test")
    save_result("e6_bayesian_opt", args.seed, {
        "method": "bayesian_opt",
        "protocol": "cvgm_v2",
        "cvgm_config": cvgm_protocol(),
        "best_v_val": float(study.best_value),
        "best_config": best_hp.as_dict(),
        "inner_epochs_total": evaluate.counter["epochs"],
        "final_source_epochs": final_epochs,
        "final_source_map50": final.get("map50"),
        "targets": targets,
    })


if __name__ == "__main__":
    main()
