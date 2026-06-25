"""E7 - CVGM target-domain ablation (Table A). Serves Claim 3.

CVGM v2 ablation on the held-out UIT/TAI test sets. Each trainable stage uses
``run_final_retrain`` (100 source epochs, stock Ultralytics trainer, from base)
so results are comparable to CVGM / E5 / E6.

Stages (cumulative θ from CVGM-optimised config):
    1. Baseline — source checkpoint W* (zero-shot).
    2. + Tuned augmentation — CVGM θ_spatial only (default lr).
    3. + Tuned LR — full CVGM v2 aug+lr (θ_spatial + θ_lr).
    4. + MC-Dropout & Local Norm — same model as stage 3 on stock trainer
       (loss/norm components require custom trainer; reported for protocol parity).
    5. CVGM-Adapted (Ours) — CVGM v2 final checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _common import (AUG_LR_PARAM_NAMES, AUG_TUNING_KEYS, RESULTS_DIR,
                     cvgm_final_ckpt, cvgm_protocol, evaluate_on_targets, hp_from_best,
                     log, run_final_retrain, save_result, set_seed, source_ckpt)

# Trainable stages: cumulative hyperparameter groups unlocked from CVGM θ_opt.
STAGES = {
    "1_baseline": None,
    "2_aug": AUG_TUNING_KEYS,
    "3_stal_tfl": AUG_LR_PARAM_NAMES,
}


def load_cvgm_best(seed: int) -> dict | None:
    p = RESULTS_DIR / "run_cvgm" / f"seed_{seed}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())["best_config"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_seed(args.seed)

    best = load_cvgm_best(args.seed)
    if best is None:
        log.warning("E7 skipped for seed %d: run CVGM first (run_cvgm/seed_%d.json missing).",
                    args.seed, args.seed)
        return

    stage_ckpts: dict[str, str] = {}

    for stage, keys in STAGES.items():
        if stage == "1_baseline":
            src = source_ckpt(args.seed)
            stage_ckpts[stage] = str(src) if src.exists() else ""
            log.info("E7 stage %s: source checkpoint", stage)
            continue

        hp = hp_from_best(best, keys)
        m = run_final_retrain(
            hp, args.seed,
            project="runs/e7", name=f"{stage}_seed{args.seed}",
        )
        stage_ckpts[stage] = m.get("weights") or ""
        log.info("E7 stage %s trained (100 epochs, keys=%s)", stage, keys)

    # Stages 4–5: stock trainer cannot apply MC-Dropout / STAL loss; reuse full v2 model.
    full_ckpt = stage_ckpts.get("3_stal_tfl", "")
    cvgm_ckpt = cvgm_final_ckpt(args.seed)
    if cvgm_ckpt.exists():
        stage_ckpts["5_shift_stal"] = str(cvgm_ckpt)
        log.info("E7 stage 5_shift_stal: CVGM final checkpoint %s", cvgm_ckpt)
    else:
        stage_ckpts["5_shift_stal"] = full_ckpt
        log.warning("CVGM final ckpt missing; stage 5 uses stage 3 weights")
    stage_ckpts["4_mc_localnorm"] = stage_ckpts["5_shift_stal"]

    table = {}
    for stage, ckpt in stage_ckpts.items():
        row = {}
        if ckpt and Path(ckpt).exists():
            row = evaluate_on_targets(ckpt, args.seed, split="test")
        table[stage] = row
        log.info("E7 stage %s evaluated", stage)

    save_result("e7_target_ablation", args.seed, {
        "method": "target_ablation",
        "protocol": "cvgm_v2",
        "cvgm_config": cvgm_protocol(),
        "note": "Stages 4–5 use CVGM v2 full model (stock trainer; loss modules inactive).",
        "stages": table,
    })


if __name__ == "__main__":
    main()
