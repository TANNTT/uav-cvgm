"""Smoke-test CVGM v2 inner loop (warm-start W*, stock trainer, aug+lr only)."""
from __future__ import annotations

import argparse
import json

from _common import (RESULTS_DIR, TARGET_VAL_COMBINED_YAML, budget, eval_batch,
                     eval_device, evaluate_model, imgsz, inner_search_space,
                     inner_train_flags, log, make_inner_evaluator, search_space,
                     set_seed)
from uav_cvgm.cvgm.cvgm import CVGMOptimizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--meta-epochs", type=int, default=1)
    args = ap.parse_args()
    set_seed(args.seed)

    b = budget()
    inner_ep = min(3, int(b["inner_epochs"]))
    evaluate = make_inner_evaluator(args.seed, inner_ep, tag="cvgm_v2_smoke")
    ss = inner_search_space()

    # Baseline: default aug+lr at same budget
    defaults = ss.from_normalized(ss.init_vector())
    v_default = evaluate(defaults)
    log.info("Default theta V_val=%.4f (target mAP50=%.4f)", v_default, 1 - v_default)

    cvgm = CVGMOptimizer(ss, evaluate, meta_epochs=args.meta_epochs, seed=args.seed)
    result = cvgm.run()
    log.info("CVGM v2 smoke: best V_val=%.4f (target mAP50=%.4f)",
             result.v_best, 1 - result.v_best)

    out = RESULTS_DIR / "diagnostics" / f"cvgm_v2_smoke_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    full = search_space().merge_defaults(result.theta_opt)
    out.write_text(json.dumps({
        "v_default": v_default,
        "v_best": result.v_best,
        "best_config": full.as_dict(),
        "inner_epochs": inner_ep,
        "meta_epochs": args.meta_epochs,
    }, indent=2))
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()
