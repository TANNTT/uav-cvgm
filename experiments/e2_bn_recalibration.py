"""E2 - BatchNorm / statistics recalibration (AdaBN-style). Serves Claim 1.

The classic, near-free domain-adaptation baseline: re-estimate BatchNorm running
mean/var with forward passes over D_val_target (no backprop), then evaluate on
the held-out test set. If CVGM clearly beats this, the value of *learned*
adaptation is established.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from _common import (RESULTS_DIR, TARGET_YAMLS, eval_batch, eval_device,
                     evaluate_model, imgsz, log, save_result, set_seed,
                     source_ckpt)


def _read_split_images(val_yaml: Path):
    import yaml
    doc = yaml.safe_load(Path(val_yaml).read_text())
    split_file = Path(doc["path"]) / doc["val"]
    return [Path(p) for p in split_file.read_text().splitlines() if p.strip()]


def _load_batch(paths, imgsz, dev):
    imgs = []
    for p in paths:
        im = cv2.imread(str(p))
        if im is None:
            continue
        im = cv2.resize(im, (imgsz, imgsz))
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        imgs.append(torch.from_numpy(im).permute(2, 0, 1))
    if not imgs:
        return None
    return torch.stack(imgs).to(dev)


def recalibrate_bn(weights, val_yaml, imgsz=640, batch=16, dev=0, max_imgs=200):
    from ultralytics import YOLO
    yolo = YOLO(weights)
    m = yolo.model
    dev = dev if torch.cuda.is_available() and dev != "cpu" else "cpu"
    m.to(dev).eval()

    n_bn = 0
    for mod in m.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.reset_running_stats()
            mod.momentum = None      # cumulative moving average
            mod.train()              # update running stats on forward
            n_bn += 1
    log.info("Recalibrating %d BN layers on %s", n_bn, val_yaml)

    paths = _read_split_images(val_yaml)[:max_imgs]
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            x = _load_batch(paths[i:i + batch], imgsz, dev)
            if x is not None:
                m(x)

    out = Path(RESULTS_DIR / "e2_bn_recalibration" / (Path(val_yaml).stem + "_adabn.pt"))
    out.parent.mkdir(parents=True, exist_ok=True)
    yolo.save(str(out))
    return str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", default=None)
    args = ap.parse_args()
    set_seed(args.seed)
    args.weights = args.weights or str(source_ckpt(args.seed))

    targets = {}
    for name, yamls in TARGET_YAMLS.items():
        ckpt = recalibrate_bn(args.weights, yamls["val"], imgsz=imgsz(), dev=eval_device())
        res = evaluate_model(ckpt, str(yamls["test"]), dataset_name=name,
                             imgsz=imgsz(), device=eval_device(), batch=eval_batch(),
                             seed=args.seed, split="val")
        targets[name] = res.to_row()
    save_result("e2_bn_recalibration", args.seed, {"method": "bn_recalibration", "targets": targets})


if __name__ == "__main__":
    main()
