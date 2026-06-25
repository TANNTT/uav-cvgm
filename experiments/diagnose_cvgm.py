"""Quick CVGM root-cause diagnostics (component ablation).

Compares target-val mAP@0.5 after a short inner-loop train under:
  A) stock Ultralytics trainer (no CVGM components)
  B) CVGM trainer + default init hyperparameters
  C) CVGM trainer + CVGM-optimised hyperparameters (seed_0.json)
  D) source checkpoint (zero-shot reference, no retrain)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _common import (RESULTS_DIR, SOURCE_YAML, TARGET_VAL_COMBINED_YAML,
                     compute_delta_scale, eval_batch, eval_device, evaluate_model,
                     imgsz, log, search_space, set_seed, source_ckpt, train_kwargs)
from uav_cvgm.cvgm.hparams import HParams
from uav_cvgm.train.inner_loop import train_inner_loop

EPOCHS = 3  # keep short for diagnosis; scale conclusions qualitatively


def _target_map50(weights: str, seed: int) -> float:
    r = evaluate_model(
        weights, str(TARGET_VAL_COMBINED_YAML), dataset_name="target_val",
        imgsz=imgsz(), device=eval_device(), batch=eval_batch(),
        seed=seed, split="val",
    )
    return float(r.map50)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    set_seed(args.seed)

    try:
        delta = compute_delta_scale()
    except Exception:
        delta = 0.0

    ss = search_space()
    defaults = ss.from_normalized(ss.init_vector())
    cvgm_path = RESULTS_DIR / "run_cvgm" / f"seed_{args.seed}.json"
    cvgm_hp = HParams(json.loads(cvgm_path.read_text())["best_config"]) if cvgm_path.exists() else defaults

    tk = train_kwargs()
    tag = f"diag_s{args.seed}"

    rows = {}

    # D) reference
    src = str(source_ckpt(args.seed))
    rows["D_source_zero_shot"] = {"weights": src, "target_val_map50": _target_map50(src, args.seed)}

    def _run(label: str, hp: HParams, custom: bool):
        log.info("=== %s (custom=%s) ===", label, custom)
        m = train_inner_loop(
            hp, str(SOURCE_YAML), args.epochs,
            base_model=None, from_base=True,
            seed=args.seed, project="runs/diag", name=f"{tag}_{label}",
            use_custom_trainer=custom, delta_scale=delta, **tk,
        )
        w = m.get("weights") or ""
        rows[label] = {
            "visdrone_map50": m.get("map50"),
            "target_val_map50": _target_map50(w, args.seed) if w and Path(w).exists() else 0.0,
            "weights": w,
        }

    _run("A_stock_defaults", defaults, custom=False)
    _run("B_cvgm_defaults", defaults, custom=True)
    _run("C_cvgm_optimised", cvgm_hp, custom=True)

    out = RESULTS_DIR / "diagnostics" / f"cvgm_ablation_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    log.info("Wrote %s", out)
    for k, v in rows.items():
        log.info("%s -> target_val mAP50=%.4f  (visdrone=%s)",
                 k, v.get("target_val_map50", 0), v.get("visdrone_map50", "n/a"))


if __name__ == "__main__":
    main()
