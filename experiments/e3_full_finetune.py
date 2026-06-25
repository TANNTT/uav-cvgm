"""E3 - Full fine-tuning on D_val_target (compute-matched). Serves Claim 1.

Fine-tune ALL 9.5M YOLOv26s weights on the small target validation subset, using
a gradient-update-step budget matched to the CVGM outer loop, then evaluate on
the held-out test sets. Tests whether adapting ~10 hyperparameters (CVGM) can
rival adapting 9.5M weights.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import yaml

from _common import (RESULTS_DIR, TARGET_VAL_COMBINED_YAML,
                     TARGET_YAMLS, budget, eval_batch, eval_device,
                     evaluate_model, imgsz, log, save_result, set_seed,
                     source_ckpt, train_kwargs)


def _count_split_images(val_yaml: Path) -> int:
    doc = yaml.safe_load(Path(val_yaml).read_text())
    sf = Path(doc["path"]) / doc["val"]
    return sum(1 for ln in sf.read_text().splitlines() if ln.strip())


def matched_epochs(n_target_imgs: int, batch: int, n_source_imgs: int = 6471) -> int:
    """Epochs on D_val_target that match CVGM's total gradient-update steps.

    CVGM (SPSA) performs 2 * meta_epochs * inner_epochs source epochs. We equate
    total optimiser steps: ft_epochs * ceil(N_val/B) == cvgm_epochs * ceil(N_src/B).
    """
    b = budget()
    cvgm_src_epochs = 2 * int(b["meta_epochs"]) * int(b["inner_epochs"])
    src_steps = cvgm_src_epochs * math.ceil(n_source_imgs / batch)
    per_epoch = max(1, math.ceil(n_target_imgs / batch))
    return max(1, round(src_steps / per_epoch))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="override matched epochs")
    args = ap.parse_args()
    set_seed(args.seed)

    from ultralytics import YOLO

    tk = train_kwargs()
    n_val = _count_split_images(TARGET_VAL_COMBINED_YAML)
    epochs = args.epochs or matched_epochs(n_val, tk["batch"])
    tk["close_mosaic"] = min(tk["close_mosaic"], max(0, epochs - 1))
    tk["patience"] = tk["patience"] if tk["patience"] > 0 else epochs + 1
    log.info("E3 full fine-tune: %d epochs on %d target-val images (batch=%d)",
             epochs, n_val, tk["batch"])

    model = YOLO(str(source_ckpt(args.seed)))
    model.train(data=str(TARGET_VAL_COMBINED_YAML), epochs=epochs, seed=args.seed,
                project=str(RESULTS_DIR / "e3_full_finetune"),
                name=f"ft_seed{args.seed}", exist_ok=True, verbose=False, **tk)
    ckpt = Path(model.trainer.save_dir) / "weights" / "best.pt"

    targets = {}
    for name, yamls in TARGET_YAMLS.items():
        res = evaluate_model(str(ckpt), str(yamls["test"]), dataset_name=name,
                             imgsz=imgsz(), device=eval_device(), batch=eval_batch(),
                             seed=args.seed, split="val")
        targets[name] = res.to_row()
    save_result("e3_full_finetune", args.seed,
                {"method": "full_finetune", "epochs": epochs, "n_val": n_val,
                 "trainable_params": "9.5M (100%)", "targets": targets})


if __name__ == "__main__":
    main()
