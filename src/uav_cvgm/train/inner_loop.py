"""Inner-loop training (Algorithm 2): train YOLOv26 weights on the source domain
under a fixed hyperparameter configuration theta, then evaluate.

Algorithm 1 (CVGM outer loop):
  * meta-search: each candidate θ trains from the **base** pretrained weights
    (``yolo26s.pt``) for ``inner_epochs`` on 𝒟ₛ, then 𝒱_val is measured on
    𝒟_val_target.
  * final model: retrain from base for ``source_training.epochs`` with θ_opt.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from ..cvgm.hparams import HParams
from ..utils import get_logger

log = get_logger("inner_loop")

_MODEL_CANDIDATES = ["yolo26s.pt", "yolo26s.yaml", "yolov26s.pt", "yolo11s.pt"]


def load_base_model(preferred: Optional[str] = None):
    from ultralytics import YOLO

    candidates = ([preferred] if preferred else []) + _MODEL_CANDIDATES
    last_err = None
    for cand in candidates:
        try:
            model = YOLO(cand)
            log.info("Loaded base model: %s", cand)
            return model
        except Exception as exc:  # pragma: no cover
            last_err = exc
            continue
    raise RuntimeError(f"Could not load any base model from {candidates}: {last_err}")


def build_source_model(weights_path: str):
    """Load a previously source-trained checkpoint (W*)."""
    from ultralytics import YOLO

    return YOLO(weights_path)


def train_inner_loop(
    hparams: HParams,
    data_yaml: str,
    epochs: int,
    *,
    base_model: Optional[str] = None,
    imgsz: int = 640,
    batch: int = 16,
    device=0,
    seed: int = 0,
    project: str = "runs/inner",
    name: str = "exp",
    resume_weights: Optional[str] = None,
    from_base: bool = False,
    warm_start_source: bool = False,
    source_weights: Optional[str] = None,
    use_custom_trainer: bool = True,
    workers: int = 8,
    cache=False,
    amp: bool = True,
    patience: int = 0,
    close_mosaic: int = 10,
    delta_scale: float = 0.0,
    extra_overrides: Optional[Dict] = None,
) -> Dict:
    """Run one inner-loop training and return a metrics dict.

    ``from_base=True`` (Algorithm 1): start from the pretrained base checkpoint.

    ``warm_start_source=True``: fine-tune an existing source checkpoint ``W*``
    (recommended for meta-search — much stronger 12-epoch signal than retraining
    from COCO weights each probe).
    """
    from ultralytics import YOLO

    if warm_start_source and source_weights:
        model = YOLO(source_weights)
        log.info("Inner loop warm-starting from source W* (%s)", source_weights)
    elif from_base or not resume_weights:
        model = load_base_model(base_model)
        log.info("Inner loop starting from base model (Algorithm 1/2)")
    else:
        model = YOLO(resume_weights)
        log.info("Inner loop warm-starting from %s", resume_weights)

    overrides = {
        "data": data_yaml,
        "epochs": int(epochs),
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "seed": seed,
        "project": project,
        "name": name,
        "exist_ok": True,
        "verbose": False,
        "workers": workers,
        "cache": cache,
        "amp": amp,
        "patience": patience if patience and patience > 0 else int(epochs) + 1,
        "close_mosaic": min(close_mosaic, max(0, int(epochs) - 1)),
    }
    overrides.update(hparams.ultralytics_overrides())
    overrides.pop("dropout", None)
    if extra_overrides:
        overrides.update(extra_overrides)

    trainer_cls = None
    if use_custom_trainer:
        try:
            from .cvgm_env import set_cvgm_hparams, set_use_musgd
            from .custom_trainer import CVGMDetectionTrainer, HAVE_TRAINER

            if HAVE_TRAINER:
                trainer_cls = CVGMDetectionTrainer
                set_cvgm_hparams(hparams, delta_scale=delta_scale)
                set_use_musgd(True)
        except Exception as exc:  # pragma: no cover
            log.warning("Falling back to stock trainer: %s", exc)

    if trainer_cls is not None:
        results = model.train(trainer=trainer_cls, **overrides)
    else:
        results = model.train(**overrides)

    metrics = _extract_metrics(results, model)
    metrics["weights"] = str(Path(model.trainer.save_dir) / "weights" / "best.pt") \
        if getattr(model, "trainer", None) else None
    return metrics


def _extract_metrics(results, model) -> Dict:
    out = {"map50": 0.0, "map5095": 0.0, "precision": 0.0, "recall": 0.0}
    try:
        rd = getattr(results, "results_dict", {}) or {}
        box = getattr(results, "box", None)

        def _get(key: str, attr: str) -> float:
            if key in rd:
                return float(rd[key])
            if box is not None and hasattr(box, attr):
                return float(getattr(box, attr))
            return 0.0

        out["map50"] = _get("metrics/mAP50(B)", "map50")
        out["map5095"] = _get("metrics/mAP50-95(B)", "map")
        out["precision"] = _get("metrics/precision(B)", "mp")
        out["recall"] = _get("metrics/recall(B)", "mr")
    except Exception:  # pragma: no cover
        pass

    # Ultralytics sometimes omits box metrics on the Results object; read trainer.
    if out["map50"] <= 0 and getattr(model, "trainer", None):
        try:
            tm = getattr(model.trainer, "metrics", None) or {}
            out["map50"] = float(tm.get("metrics/mAP50(B)", out["map50"]))
            out["map5095"] = float(tm.get("metrics/mAP50-95(B)", out["map5095"]))
        except Exception:
            pass

    # Last resort: read the last row of results.csv (reliable after 100-epoch runs).
    if out["map50"] <= 0 and getattr(model, "trainer", None):
        try:
            csv_path = Path(model.trainer.save_dir) / "results.csv"
            if csv_path.exists():
                import csv
                with csv_path.open(newline="") as fh:
                    rows = list(csv.DictReader(fh))
                if rows:
                    last = rows[-1]
                    out["map50"] = float(last.get("metrics/mAP50(B)", out["map50"]))
                    out["map5095"] = float(last.get("metrics/mAP50-95(B)", out["map5095"]))
                    out["precision"] = float(last.get("metrics/precision(B)", out["precision"]))
                    out["recall"] = float(last.get("metrics/recall(B)", out["recall"]))
        except Exception:
            pass

    out["val_loss"] = 1.0 - out["map50"]
    return out
