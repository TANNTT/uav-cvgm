"""Shared helpers for the experiment runners (E1-E7, CVGM, aggregation).

Adds ``src`` to the path, exposes config/paths, builds the inner-loop evaluator
shared by CVGM / Random Search / Bayesian Opt, and standardises result I/O so
``aggregate_results.py`` can assemble Tables A/B/C.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Callable, Dict

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
# Ensure the DDP subprocesses Ultralytics spawns for multi-GPU training can
# import our package (they inherit this env, not the parent's sys.path).
os.environ["PYTHONPATH"] = os.pathsep.join(
    p for p in [str(SRC), os.environ.get("PYTHONPATH", "")] if p)

from uav_cvgm.cvgm.hparams import HParams, SearchSpace, AUG_LR_PARAM_NAMES          # noqa: E402
from uav_cvgm.eval.metrics import evaluate_model               # noqa: E402
from uav_cvgm.train.inner_loop import train_inner_loop         # noqa: E402
from uav_cvgm.utils import get_logger, load_all_configs, set_seed  # noqa: E402

# Augmentation-only keys (CVGM v2 meta-search subspace minus lr).
AUG_TUNING_KEYS = [k for k in AUG_LR_PARAM_NAMES if k != "lr"]

# Fixed strong-augmentation policy for E4 (not searched).
FIXED_AUG_HP = HParams({
    "mosaic": 1.0, "mixup": 0.15, "flipud": 0.5, "fliplr": 0.5,
    "hsv_h": 0.05, "hsv_s": 0.9, "hsv_v": 0.6, "clahe_clip": 3.0,
    "lr": 1e-3, "mc_dropout_p": 0.0,
})

log = get_logger("experiments")

CFG = load_all_configs()
PROCESSED = CFG.processed_root
RESULTS_DIR = ROOT / "results"

# Canonical data-yaml locations produced by the data-prep stage.
SOURCE_YAML = PROCESSED / "visdrone" / "visdrone.yaml"
TARGET_VAL_COMBINED_YAML = PROCESSED / "target_val_combined.yaml"
TARGET_YAMLS = {
    "uit": {"val": PROCESSED / "uit" / "uit_val.yaml",
            "test": PROCESSED / "uit" / "uit_test.yaml"},
    "tai": {"val": PROCESSED / "tai" / "tai_val.yaml",
            "test": PROCESSED / "tai" / "tai_test.yaml"},
}

# Legacy / shared source checkpoint (used as a fallback when a per-seed model
# has not been trained, e.g. when all adaptation seeds reuse one source network).
SOURCE_CKPT = RESULTS_DIR / "source" / "yolo26s_visdrone" / "weights" / "best.pt"


def source_run_name(seed: int) -> str:
    """Ultralytics run name for the per-seed source model."""
    return f"yolo26s_visdrone_seed{seed}"


def source_ckpt(seed: int) -> Path:
    """Resolve the source checkpoint for ``seed``.

    Prefers a per-seed model (``yolo26s_visdrone_seed{seed}``) so the multi-seed
    protocol gets genuinely independent source networks; falls back to the shared
    ``yolo26s_visdrone`` checkpoint when only one source model was trained.
    """
    per_seed = RESULTS_DIR / "source" / source_run_name(seed) / "weights" / "best.pt"
    return per_seed if per_seed.exists() else SOURCE_CKPT


def train_devices():
    """List of GPU ids for TRAINING jobs (DDP if >1)."""
    return CFG.protocol["hardware"]["train_devices"]


def eval_device():
    """Single GPU id for validation (Ultralytics val is single-device)."""
    return CFG.protocol["hardware"]["eval_device"]


def budget():
    return CFG.protocol["budget"]


def train_kwargs():
    """Shared Ultralytics training knobs from protocol.training (multi-GPU aware)."""
    t = CFG.protocol["training"]
    return dict(
        imgsz=int(t["imgsz"]),
        batch=int(t["batch"]),
        device=train_devices(),
        workers=int(t["workers"]),
        cache=t.get("cache", False),
        amp=bool(t.get("amp", True)),
        patience=int(t.get("patience", 0)),
        close_mosaic=int(t.get("close_mosaic", 10)),
    )


def eval_batch():
    return int(CFG.protocol["training"].get("eval_batch", 32))


def imgsz():
    """Evaluation/inference image size (MUST match training imgsz)."""
    return int(CFG.protocol["training"]["imgsz"])


def source_epochs() -> int:
    return int(CFG.protocol["source_training"]["epochs"])


def base_model_name() -> str:
    return str(CFG.protocol["source_training"].get("model", "yolo26s.pt"))


def compute_delta_scale() -> float:
    """Δ_scale = KL(p_s || p_t) over relative box-scale histograms (Eq. 2'')."""
    from uav_cvgm.modules.stal import (labels_dir_files, relative_scale_histogram,
                                       scale_distribution_shift)
    src = relative_scale_histogram(labels_dir_files(PROCESSED / "visdrone" / "labels" / "train"))
    tgt_files = (labels_dir_files(PROCESSED / "uit" / "labels")
                 + labels_dir_files(PROCESSED / "tai" / "labels"))
    tgt = relative_scale_histogram(tgt_files)
    return scale_distribution_shift(src, tgt)


def search_space() -> SearchSpace:
    return SearchSpace.from_config(CFG.search_space)


def cvgm_protocol() -> Dict:
    return dict(CFG.protocol.get("cvgm", {}))


def inner_search_space() -> SearchSpace:
    """Search space used during meta-search / HPO inner loops (CVGM v2 default: aug+lr)."""
    ss = search_space()
    cp = cvgm_protocol()
    if cp.get("inner_tune_loss_params", False):
        return ss
    return ss.subspace(AUG_LR_PARAM_NAMES)


def inner_train_flags(seed: int) -> Dict:
    """Shared inner-loop kwargs derived from ``protocol.cvgm``."""
    cp = cvgm_protocol()
    warm = bool(cp.get("warm_start_source", True))
    src = str(source_ckpt(seed)) if warm else None
    return dict(
        warm_start_source=warm and src is not None,
        source_weights=src,
        use_custom_trainer=bool(cp.get("inner_use_custom_trainer", False)),
        from_base=not (warm and src is not None),
    )


def final_retrain_flags(seed: int) -> Dict:
    """Kwargs for the full-length final source retrain (CVGM v2 held-out eval protocol)."""
    cp = cvgm_protocol()
    flags = dict(inner_train_flags(seed))
    flags["from_base"] = True
    flags["warm_start_source"] = False
    flags["use_custom_trainer"] = bool(cp.get("final_use_custom_trainer", False))
    return flags


def run_final_retrain(hp: HParams, seed: int, *, project: str, name: str) -> Dict:
    """Train the final model on VisDrone for ``source_epochs`` with θ_opt (CVGM v2)."""
    try:
        delta = compute_delta_scale()
    except Exception:
        delta = 0.0
    final_epochs = source_epochs()
    tk = train_kwargs()
    tk["close_mosaic"] = min(tk["close_mosaic"], max(0, final_epochs - 1))
    theta_final = search_space().merge_defaults(hp)
    log.info("Final retrain: %d epochs, project=%s/%s", final_epochs, project, name)
    return train_inner_loop(
        theta_final, str(SOURCE_YAML), final_epochs,
        base_model=base_model_name(),
        seed=seed, project=project, name=name,
        delta_scale=delta if delta == delta else 0.0,
        **final_retrain_flags(seed), **tk,
    )


def hp_from_best(best: dict, keys: list[str]) -> HParams:
    """Build a full ``HParams`` by overlaying ``keys`` from a CVGM best config."""
    ss = search_space()
    cfg = ss.from_normalized(ss.init_vector()).as_dict()
    for k in keys:
        if k in best:
            cfg[k] = best[k]
    return ss.merge_defaults(HParams(cfg))


def cvgm_final_ckpt(seed: int) -> Path:
    """Path to the CVGM v2 final checkpoint (Table B/C model)."""
    return ROOT / "runs" / "detect" / "runs" / "cvgm" / f"cvgm_final_seed{seed}" / "weights" / "best.pt"


def save_result(experiment: str, seed: int, payload: Dict) -> Path:
    out = RESULTS_DIR / experiment / f"seed_{seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8")
    log.info("Saved %s", out)
    return out


def _jsonable(obj):
    if is_dataclass(obj):
        return _jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def evaluate_on_targets(weights: str, seed: int, split: str = "test") -> Dict[str, Dict]:
    """Evaluate a checkpoint on every target domain's held-out split."""
    out = {}
    for name, yamls in TARGET_YAMLS.items():
        res = evaluate_model(str(weights), str(yamls[split]), dataset_name=name,
                             imgsz=imgsz(), device=eval_device(), batch=eval_batch(),
                             seed=seed, split="val")
        out[name] = res.to_row()
        out[name]["per_class_map50"] = res.per_class_map50
    return out


def make_inner_evaluator(seed: int, inner_epochs: int, tag: str) -> Callable[[HParams], float]:
    """Return ``evaluate(HParams) -> V_val`` used by CVGM / HPO baselines.

    CVGM v2: by default fine-tunes the source checkpoint ``W*`` for
    ``inner_epochs`` with a **stock** Ultralytics trainer (aug + lr only),
    then scores ``1 - mAP@0.5`` on ``D_val_target``.
    """
    counter = {"runs": 0, "epochs": 0}
    try:
        delta = compute_delta_scale()
        log.info("Delta_scale for inner evaluator = %.4f", delta)
    except Exception as exc:  # pragma: no cover
        delta = 0.0
        log.warning("Delta_scale unavailable: %s", exc)

    tk = train_kwargs()
    inner_flags = inner_train_flags(seed)
    full_ss = search_space()

    def evaluate(hp: HParams) -> float:
        counter["runs"] += 1
        counter["epochs"] += inner_epochs
        name = f"{tag}_seed{seed}_run{counter['runs']}"
        # Merge aug+lr probe with fixed loss defaults when using a subspace.
        hp_full = full_ss.merge_defaults(hp)
        metrics = train_inner_loop(
            hp_full, str(SOURCE_YAML), inner_epochs,
            base_model=base_model_name(),
            seed=seed, project="runs/hpo", name=name,
            delta_scale=delta, **inner_flags, **tk,
        )
        # Score on the *target* validation subset (the CVGM objective).
        if metrics.get("weights") and Path(metrics["weights"]).exists():
            val = evaluate_model(metrics["weights"], str(TARGET_VAL_COMBINED_YAML),
                                 dataset_name="target_val", imgsz=imgsz(),
                                 device=eval_device(), batch=eval_batch(),
                                 seed=seed, split="val")
            return 1.0 - val.map50
        return float(metrics.get("val_loss", 1.0))

    evaluate.counter = counter  # type: ignore[attr-defined]
    return evaluate
