"""Train the source-domain network weights W on VisDrone (baseline YOLOv26s).

This produces the source checkpoint reused by every target-domain experiment
(E1-E7 and CVGM). Run once per seed.
"""
from __future__ import annotations

import argparse

from _common import (CFG, RESULTS_DIR, SOURCE_YAML, log, save_result, set_seed,
                     source_run_name, train_kwargs)
from uav_cvgm.train.inner_loop import load_base_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    st = CFG.protocol["source_training"]
    epochs = args.epochs or int(st["epochs"])
    set_seed(args.seed)

    tk = train_kwargs()
    tk["close_mosaic"] = min(tk["close_mosaic"], max(0, epochs - 1))
    tk["patience"] = tk["patience"] if tk["patience"] > 0 else epochs + 1

    run_name = source_run_name(args.seed)
    model = load_base_model(st.get("model"))
    results = model.train(
        data=str(SOURCE_YAML),
        epochs=epochs,
        seed=args.seed,
        project=str(RESULTS_DIR / "source"),
        name=run_name,
        exist_ok=True,
        optimizer=CFG.protocol["training"].get("optimizer", "auto"),
        **tk,
    )
    rd = getattr(results, "results_dict", {}) or {}
    box = getattr(results, "box", None)

    def _metric(key: str, attr: str) -> float:
        if key in rd:
            return float(rd[key])
        if box is not None and hasattr(box, attr):
            return float(getattr(box, attr))
        return 0.0

    save_result("source_training", args.seed, {
        "epochs": epochs,
        "map50": _metric("metrics/mAP50(B)", "map50"),
        "map5095": _metric("metrics/mAP50-95(B)", "map"),
        "weights": str(RESULTS_DIR / "source" / run_name / "weights" / "best.pt"),
    })
    log.info("Source training complete.")


if __name__ == "__main__":
    main()
