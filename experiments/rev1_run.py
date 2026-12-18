"""Revision 1 (PeerJ CS cs-143686) experiments.

Adds, on top of the original protocol (fold 0 = the published split):
  * video-disjoint target folds 1-3 (R1-2, R2-3, R2-4),
  * nested smaller supervision budgets on fold 0 (R2-4),
  * Random Search / TPE restricted to the 8 parameters the stock trainer uses (Sec. 3),
  * parameter-efficient and short fine-tuning baselines (R1-3, R2-8),
  * BN recalibration with Ultralytics-style letterboxing, on the 200 labelled
    images and on the unlabelled test frames (R1-4),
  * wall-clock timing of every job (R1-8, R2-6, R2-11),
  * "tpe5" (16 Dec 2026): TPE with n_startup_trials=5. With Optuna's default of 10 start-up
    trials and a budget of 10 trials, "tpe" samples every candidate at random.

Run from the project root, e.g.
    python experiments/rev1_run.py folds
    python experiments/rev1_run.py hpo --method cvgm --fold 1 --seed 0
Every job writes results/rev1/<method>/fold<k>_seed<s>[_n<N>].json and is
skipped if that file already exists (use --force to redo).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import _common as C
from uav_cvgm.cvgm.cvgm import CVGMOptimizer
from uav_cvgm.data.build_target_splits import _pool_images, _video_id
from uav_cvgm.data.class_mapping import build_data_yaml
from uav_cvgm.data.fsutils import write_split_list

log = C.log
DOMAINS = ("uit", "tai")
FOLD_SEED = 2026          # pre-registered before any revision run
N_NEW_FOLDS = 3
VIDEOS_PER_FOLD = 3       # same minimum as the original split (MIN_VAL_VIDEOS)
FOLDS_DIR = C.PROCESSED / "folds"
REV_DIR = C.RESULTS_DIR / "rev1"
N_GPUS_TRAIN = len(C.train_devices()) if isinstance(C.train_devices(), (list, tuple)) else 1

# Pre-specified short fine-tuning schedule (R1-3, R2-8). Fixed BEFORE any run.
FT_SHORT = dict(epochs=30, optimizer="AdamW", lr0=1e-4, warmup_epochs=1, warmup_bias_lr=0.0)


# ----------------------------------------------------------------------------- folds
def _read_list(p: Path):
    return [Path(x) for x in p.read_text(encoding="utf-8").split() if x.strip()]


def _fold_paths(k: int, n_per_domain: int | None = None):
    """Return (combined_val_yaml, {domain: {'val': yaml, 'test': yaml}}) for fold k."""
    if k == 0 and not n_per_domain:
        return C.PROCESSED / "target_val_combined.yaml", {
            d: {"val": C.PROCESSED / d / f"{d}_val.yaml",
                "test": C.PROCESSED / d / f"{d}_test.yaml"} for d in DOMAINS}
    if k == 0:
        root = FOLDS_DIR / f"fold0_n{n_per_domain}"
        return root / "target_val_combined.yaml", {
            d: {"val": root / f"{d}_val.yaml",
                "test": C.PROCESSED / d / f"{d}_test.yaml"} for d in DOMAINS}
    root = FOLDS_DIR / f"fold{k}"
    return root / "target_val_combined.yaml", {
        d: {"val": root / f"{d}_val.yaml", "test": root / f"{d}_test.yaml"} for d in DOMAINS}


def build_folds(n_val: int, max_test: int):
    names = C.CFG.unified_names
    manifest = {"fold_seed": FOLD_SEED, "videos_per_fold": VIDEOS_PER_FOLD,
                "n_val_per_domain": n_val, "max_test_per_domain": max_test, "folds": {}}
    fold_lists = defaultdict(dict)
    for d in DOMAINS:
        pool = C.PROCESSED / d
        groups = defaultdict(list)
        for p in _pool_images(pool):
            groups[_video_id(p.name)].append(p)
        fold0_val = _read_list(pool / "splits" / "val.txt")
        fold0_videos = sorted({_video_id(p.name) for p in fold0_val})
        rest = sorted(v for v in groups if v not in set(fold0_videos))
        random.Random(f"{FOLD_SEED}-{d}").shuffle(rest)
        need = N_NEW_FOLDS * VIDEOS_PER_FOLD
        if len(rest) < need:
            raise SystemExit(f"{d}: only {len(rest)} videos outside fold 0, need {need}")
        fold_videos = {0: fold0_videos}
        for k in range(1, N_NEW_FOLDS + 1):
            fold_videos[k] = sorted(rest[(k - 1) * VIDEOS_PER_FOLD: k * VIDEOS_PER_FOLD])
        for k in range(1, N_NEW_FOLDS + 1):
            vids = set(fold_videos[k])
            val_pool = [p for v in fold_videos[k] for p in sorted(groups[v])]
            test_pool = [p for v in sorted(groups) if v not in vids for p in sorted(groups[v])]
            if len(val_pool) < n_val:
                raise SystemExit(f"{d} fold {k}: val pool {len(val_pool)} < {n_val}")
            random.Random(f"{FOLD_SEED}-{d}-{k}-val").shuffle(val_pool)
            random.Random(f"{FOLD_SEED}-{d}-{k}-test").shuffle(test_pool)
            val, test = val_pool[:n_val], test_pool[:max_test]
            assert not ({_video_id(p.name) for p in val} & {_video_id(p.name) for p in test})
            fold_lists[k][d] = (val, test)
            manifest["folds"].setdefault(str(k), {})[d] = {
                "val_videos": fold_videos[k],
                "val_video_frames": [len(groups[v]) for v in fold_videos[k]],
                "n_val": len(val), "n_test": len(test),
                "n_test_videos": len(groups) - len(vids)}
        manifest["folds"].setdefault("0", {})[d] = {
            "val_videos": fold0_videos, "note": "original published split (smallest videos)"}
        all_val = [v for k in range(N_NEW_FOLDS + 1) for v in fold_videos[k]]
        assert len(all_val) == len(set(all_val)), f"{d}: val videos overlap across folds"

    for k, per_dom in fold_lists.items():
        root = FOLDS_DIR / f"fold{k}"
        combined = []
        for d, (val, test) in per_dom.items():
            write_split_list(root / f"{d}_val.txt", [p.absolute() for p in val])
            write_split_list(root / f"{d}_test.txt", [p.absolute() for p in test])
            build_data_yaml(root / f"{d}_val.yaml", C.PROCESSED, names, val=str(root / f"{d}_val.txt"))
            build_data_yaml(root / f"{d}_test.yaml", C.PROCESSED, names, val=str(root / f"{d}_test.txt"))
            combined += val
        write_split_list(root / "target_val_combined.txt", [p.absolute() for p in combined])
        build_data_yaml(root / "target_val_combined.yaml", C.PROCESSED, names,
                        train=str(root / "target_val_combined.txt"),
                        val=str(root / "target_val_combined.txt"))

    # Nested smaller budgets on fold 0 (prefixes of the already-shuffled val lists).
    for n in (50, 100):
        root = FOLDS_DIR / f"fold0_n{n}"
        combined = []
        for d in DOMAINS:
            val = _read_list(C.PROCESSED / d / "splits" / "val.txt")[:n]
            write_split_list(root / f"{d}_val.txt", val)
            build_data_yaml(root / f"{d}_val.yaml", C.PROCESSED, names, val=str(root / f"{d}_val.txt"))
            combined += val
        write_split_list(root / "target_val_combined.txt", combined)
        build_data_yaml(root / "target_val_combined.yaml", C.PROCESSED, names,
                        train=str(root / "target_val_combined.txt"),
                        val=str(root / "target_val_combined.txt"))
        manifest.setdefault("budgets_fold0", []).append(n)

    REV_DIR.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(manifest, indent=2, ensure_ascii=False)
    (FOLDS_DIR / "manifest.json").write_text(txt, encoding="utf-8")
    (REV_DIR / "folds_manifest.json").write_text(txt, encoding="utf-8")
    print(txt)


# ----------------------------------------------------------------------------- helpers
def _use_fold(k: int, n_per_domain: int | None = None):
    """Point the shared evaluators of _common at fold k (module globals are read at call time)."""
    combined, yamls = _fold_paths(k, n_per_domain)
    for p in [combined] + [y for v in yamls.values() for y in v.values()]:
        if not Path(p).exists():
            raise SystemExit(f"Missing {p}. Run: python experiments/rev1_run.py folds")
    C.TARGET_VAL_COMBINED_YAML = combined
    C.TARGET_YAMLS = yamls
    return combined, yamls


def _out(method: str, k: int, s: int, n: int | None = None) -> Path:
    tag = f"fold{k}_seed{s}" + (f"_n{n}" if n else "")
    return REV_DIR / method / f"{tag}.json"


def _save(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(C._jsonable(payload), indent=2), encoding="utf-8")
    log.info("Saved %s", path)


def _timed(fn):
    t0 = time.time()
    out = fn()
    return out, (time.time() - t0) / 3600.0


def _tag(k, n):
    return f"f{k}" + (f"n{n}" if n else "")


# ----------------------------------------------------------------------------- HPO family
def run_hpo(method: str, k: int, seed: int, n: int | None):
    C.set_seed(seed)
    combined, _ = _use_fold(k, n)
    b = C.budget()
    ss8 = C.inner_search_space()          # the 8 aug+lr parameters the stock trainer reads
    assert ss8.dim == 8, ss8.names
    tag = f"{_tag(k, n)}_{method}"
    evaluate = C.make_inner_evaluator(seed, int(b["inner_epochs"]), tag=tag)
    n_trials = 2 * int(b["meta_epochs"])
    history = []
    t0 = time.time()
    if method == "cvgm":
        res = CVGMOptimizer(ss8, evaluate, meta_epochs=int(b["meta_epochs"]), seed=seed).run()
        best_hp, best_v, history = res.theta_opt, res.v_best, res.history
    elif method == "rs":
        rng = np.random.default_rng(seed)
        best_v, best_hp = math.inf, None
        for t in range(n_trials):
            hp = ss8.sample(rng)
            v = evaluate(hp)
            history.append({"trial": t, "v_val": v, "config": hp.as_dict()})
            if v < best_v:
                best_v, best_hp = v, hp
    elif method in ("tpe", "tpe5"):
        import optuna

        def objective(trial):
            raw = {}
            for name in ss8.names:
                s = ss8.spec[name]
                raw[name] = trial.suggest_float(name, float(s["low"]), float(s["high"]),
                                                log=bool(s.get("log", False)))
            hp = ss8.from_normalized(ss8.to_normalized(raw))
            v = evaluate(hp)
            history.append({"trial": trial.number, "v_val": v, "config": hp.as_dict()})
            return v

        study = optuna.create_study(direction="minimize",
                                    sampler=optuna.samplers.TPESampler(
                                        seed=seed, n_startup_trials=5 if method == "tpe5" else 10))
        study.optimize(objective, n_trials=n_trials)
        best_hp = ss8.from_normalized(ss8.to_normalized(study.best_params))
        best_v = float(study.best_value)
    else:
        raise SystemExit(method)
    search_h = (time.time() - t0) / 3600.0

    final, final_h = _timed(lambda: C.run_final_retrain(
        best_hp, seed, project="runs/rev1", name=f"{tag}_final_seed{seed}"))
    targets = {}
    w = final.get("weights")
    if w and Path(w).exists():
        targets = C.evaluate_on_targets(w, seed, split="test")
    _save(_out(method, k, seed, n), {
        "method": method, "fold": k, "seed": seed, "n_val_per_domain": n or 200,
        "search_space": ss8.names,
        "tpe_n_startup_trials": ({"tpe": 10, "tpe5": 5}.get(method)), "best_config": best_hp.as_dict(), "best_v_val": best_v,
        "val_map50_selected": 1.0 - best_v, "n_inner_runs": evaluate.counter["runs"],
        "inner_epochs_total": evaluate.counter["epochs"], "final_source_epochs": C.source_epochs(),
        "history": history, "targets": targets,
        "timing": {"search_h": search_h, "final_h": final_h, "n_gpus": N_GPUS_TRAIN,
                   "note": "wall-clock; excludes the shared source model W* (warm start)"}})


# ----------------------------------------------------------------------------- fine-tuning family
def _n_images(yaml_path: Path) -> int:
    import yaml
    doc = yaml.safe_load(Path(yaml_path).read_text())
    p = Path(doc["val"])
    p = p if p.is_absolute() else Path(doc["path"]) / p
    return len(_read_list(p))


def run_ft(mode: str, k: int, seed: int):
    """mode: e3 (original compute-matched protocol), full_short, freeze_backbone, head_only."""
    from ultralytics import YOLO
    C.set_seed(seed)
    combined, yamls = _use_fold(k)
    tk = C.train_kwargs()
    model = YOLO(str(C.source_ckpt(seed)))
    n_layers = len(model.model.model)
    n_backbone = len(model.model.yaml["backbone"])
    extra, pick = {}, "last.pt"
    if mode == "e3":
        from e3_full_finetune import matched_epochs
        epochs = matched_epochs(_n_images(combined), tk["batch"])
        tk["close_mosaic"] = min(tk["close_mosaic"], max(0, epochs - 1))
        tk["patience"] = tk["patience"] if tk["patience"] > 0 else epochs + 1
        pick, trainable = "best.pt", "all"     # identical to the published E3
    else:
        sched = dict(FT_SHORT)
        epochs = sched.pop("epochs")
        extra.update(sched, val=False)
        tk["close_mosaic"] = min(tk["close_mosaic"], max(0, epochs - 1))
        if mode == "full_short":
            trainable = "all"
        elif mode == "freeze_backbone":
            extra["freeze"] = n_backbone
            trainable = f"neck+head (layers {n_backbone}..{n_layers - 1})"
        elif mode == "head_only":
            extra["freeze"] = n_layers - 1
            trainable = f"Detect head only (layer {n_layers - 1})"
        else:
            raise SystemExit(mode)
    name = f"{_tag(k, None)}_{mode}_seed{seed}"
    _, train_h = _timed(lambda: model.train(
        data=str(combined), epochs=epochs, seed=seed, project=str(REV_DIR / "ft_runs"),
        name=name, exist_ok=True, verbose=False, **tk, **extra))
    ckpt = Path(model.trainer.save_dir) / "weights" / pick
    targets = C.evaluate_on_targets(str(ckpt), seed, split="test")
    _save(_out(f"ft_{mode}", k, seed), {
        "method": f"ft_{mode}", "fold": k, "seed": seed, "epochs": epochs,
        "train_overrides": extra, "checkpoint": pick, "trainable": trainable,
        "n_layers": n_layers, "n_backbone_layers": n_backbone, "targets": targets,
        "timing": {"train_h": train_h, "n_gpus": N_GPUS_TRAIN,
                   "note": "wall-clock; excludes the shared source model W*"}})


# ----------------------------------------------------------------------------- BN recalibration
def _letterbox(im, new: int, stride: int = 32):
    """Ultralytics-style rect letterbox: keep aspect, long side = new, pad to stride, colour 114."""
    import cv2
    h, w = im.shape[:2]
    r = new / max(h, w)
    nh, nw = int(round(h * r)), int(round(w * r))
    im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    H, W = math.ceil(nh / stride) * stride, math.ceil(nw / stride) * stride
    top, left = (H - nh) // 2, (W - nw) // 2
    return cv2.copyMakeBorder(im, top, H - nh - top, left, W - nw - left,
                              cv2.BORDER_CONSTANT, value=(114, 114, 114))


def recalibrate_bn(weights: str, image_list, out_path: Path, batch: int = 16, dev=0):
    """AdaBN: re-estimate BN running stats with forward passes, inputs prepared like
    Ultralytics validation (RGB, /255, rect letterbox). Images are grouped by shape so
    every batch is a real batch (no square stretching, unlike the published E2)."""
    import cv2
    import torch
    from ultralytics import YOLO
    yolo = YOLO(weights)
    m = yolo.model
    dev = dev if torch.cuda.is_available() else "cpu"
    m.to(dev).float().eval()
    n_bn = 0
    for mod in m.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.reset_running_stats()
            mod.momentum = None
            mod.train()
            n_bn += 1
    buffers = defaultdict(list)     # streamed per input shape, so RAM stays small
    counts = defaultdict(int)

    def flush(chunk):
        x = np.stack([c[:, :, ::-1].transpose(2, 0, 1) for c in chunk]).astype(np.float32) / 255.0
        m(torch.from_numpy(np.ascontiguousarray(x)).to(dev))

    with torch.no_grad():
        for p in image_list:
            im = cv2.imread(str(p))
            if im is None:
                continue
            im = _letterbox(im, C.imgsz())
            buffers[im.shape].append(im)
            counts[im.shape] += 1
            if len(buffers[im.shape]) == batch:
                flush(buffers.pop(im.shape))
        for chunk in buffers.values():
            if chunk:
                flush(chunk)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    yolo.save(str(out_path))
    return {"n_bn_layers": n_bn, "n_images": sum(counts.values()),
            "shapes": {str(list(s)): c for s, c in counts.items()}}


def run_bn(mode: str, k: int, seed: int):
    """mode: val200 (the 200 labelled images, labels unused) or testtime (unlabelled test frames)."""
    import yaml
    C.set_seed(seed)
    _, yamls = _use_fold(k)
    targets, info = {}, {}
    t0 = time.time()
    for d, y in yamls.items():
        src = y["val"] if mode == "val200" else y["test"]
        doc = yaml.safe_load(Path(src).read_text())
        lst = Path(doc["val"]) if Path(doc["val"]).is_absolute() else Path(doc["path"]) / doc["val"]
        imgs = _read_list(lst)
        ck = REV_DIR / "bn_ckpt" / f"{_tag(k, None)}_{mode}_{d}_seed{seed}.pt"
        info[d] = recalibrate_bn(str(C.source_ckpt(seed)), imgs, ck, dev=C.eval_device())
        res = C.evaluate_model(str(ck), str(y["test"]), dataset_name=d, imgsz=C.imgsz(),
                               device=C.eval_device(), batch=C.eval_batch(), seed=seed, split="val")
        targets[d] = res.to_row()
    _save(_out(f"bn_{mode}", k, seed), {
        "method": f"bn_{mode}", "fold": k, "seed": seed, "preprocess": "rect letterbox, RGB/255",
        "recal": info, "targets": targets,
        "timing": {"total_h": (time.time() - t0) / 3600.0, "n_gpus": 1}})


# ----------------------------------------------------------------------------- eval-only methods
def run_evalonly(method: str, k: int, seed: int):
    C.set_seed(seed)
    _use_fold(k)
    if method == "zero_shot":
        w = C.source_ckpt(seed)
    elif method == "fixed_aug":
        w = C.ROOT / "runs" / "detect" / "runs" / "e4" / f"fixedaug_seed{seed}" / "weights" / "best.pt"
    else:
        raise SystemExit(method)
    if not Path(w).exists():
        raise SystemExit(f"Missing checkpoint {w}")
    targets, h = _timed(lambda: C.evaluate_on_targets(str(w), seed, split="test"))
    _save(_out(method, k, seed), {"method": method, "fold": k, "seed": seed,
                                  "weights": str(w), "targets": targets,
                                  "timing": {"eval_h": h, "n_gpus": 1}})


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("folds")
    for name in ("hpo", "ft", "bn", "evalonly"):
        p = sub.add_parser(name)
        p.add_argument("--fold", type=int, required=True)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--force", action="store_true")
        if name == "hpo":
            p.add_argument("--method", choices=["cvgm", "rs", "tpe", "tpe5"], required=True)
            p.add_argument("--n-per-domain", type=int, default=None, choices=[50, 100])
        if name == "ft":
            p.add_argument("--mode", choices=["e3", "full_short", "freeze_backbone", "head_only"],
                           required=True)
        if name == "bn":
            p.add_argument("--mode", choices=["val200", "testtime"], required=True)
        if name == "evalonly":
            p.add_argument("--method", choices=["zero_shot", "fixed_aug"], required=True)
    a = ap.parse_args()

    if a.cmd == "folds":
        ts = C.CFG.protocol["target_splits"]
        build_folds(int(ts["val_per_domain"]), int(ts["max_test_per_domain"]))
        return
    if a.cmd == "hpo" and a.n_per_domain and a.fold != 0:
        raise SystemExit("--n-per-domain is defined on fold 0 only")
    meth = {"hpo": lambda: a.method, "ft": lambda: f"ft_{a.mode}",
            "bn": lambda: f"bn_{a.mode}", "evalonly": lambda: a.method}[a.cmd]()
    out = _out(meth, a.fold, a.seed, getattr(a, "n_per_domain", None))
    if out.exists() and not a.force:
        log.info("Skip (exists): %s", out)
        return
    if a.cmd == "hpo":
        run_hpo(a.method, a.fold, a.seed, a.n_per_domain)
    elif a.cmd == "ft":
        run_ft(a.mode, a.fold, a.seed)
    elif a.cmd == "bn":
        run_bn(a.mode, a.fold, a.seed)
    else:
        run_evalonly(a.method, a.fold, a.seed)


if __name__ == "__main__":
    main()
