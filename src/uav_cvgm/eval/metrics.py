"""Detection evaluation: mAP@0.5, mAP@0.5:0.95, precision, recall, and
size-stratified AP_small / AP_medium / AP_large (VisDrone/COCO convention).

``evaluate_model`` wraps Ultralytics' validator. Size-stratified AP is reported
when available from the validator; the COCO-style fallback via pycocotools is
documented in ``scripts`` for datasets with COCO annotations.
"""
from __future__ import annotations

import contextlib
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

from ..utils import get_logger

log = get_logger("metrics")


@contextlib.contextmanager
def _preserve_cuda_visible_devices():
    """Restore ``CUDA_VISIBLE_DEVICES`` after the block.

    Ultralytics' single-GPU validator pins ``CUDA_VISIBLE_DEVICES`` to the eval
    device and never restores it. If a later step in the same process launches a
    multi-GPU (DDP) training run (e.g. E7's eval-before-train ordering), it then
    sees only one GPU and raises "Invalid CUDA device=0,1". Saving/restoring the
    env var around evaluation keeps all GPUs visible for subsequent training.
    """
    saved = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved


@dataclass
class MetricResult:
    dataset: str
    map50: float = 0.0
    map5095: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    ap_small: float = float("nan")
    ap_medium: float = float("nan")
    ap_large: float = float("nan")
    per_class_map50: Dict[str, float] = None
    seed: Optional[int] = None
    extra: Dict = None

    def to_row(self) -> Dict:
        d = asdict(self)
        d.pop("per_class_map50", None)
        d.pop("extra", None)
        return d


def evaluate_model(
    weights: str,
    data_yaml: str,
    *,
    dataset_name: str = "target",
    imgsz: int = 640,
    batch: int = 16,
    device=0,
    seed: Optional[int] = None,
    split: str = "val",
) -> MetricResult:
    """Evaluate a checkpoint on ``data_yaml`` (the split is taken from the yaml's
    ``val:`` entry, which our split files point at)."""
    from ultralytics import YOLO

    model = YOLO(weights)
    with _preserve_cuda_visible_devices():
        res = model.val(data=data_yaml, imgsz=imgsz, batch=batch, device=device,
                        split=split, verbose=False, plots=False)

    out = MetricResult(dataset=dataset_name, seed=seed, per_class_map50={}, extra={})
    try:
        box = res.box
        out.map50 = float(box.map50)
        out.map5095 = float(box.map)
        out.precision = float(box.mp)
        out.recall = float(box.mr)
        names = getattr(res, "names", {}) or {}
        if hasattr(box, "maps") and len(box.maps):
            for i, ap in enumerate(box.maps):
                out.per_class_map50[names.get(i, str(i))] = float(ap)
    except Exception as exc:  # pragma: no cover
        log.warning("Could not parse validator output: %s", exc)

    # size-stratified AP if the validator exposed it
    try:
        speed_or_size = getattr(res, "results_dict", {})
        for k_src, k_dst in [("metrics/APs(B)", "ap_small"),
                             ("metrics/APm(B)", "ap_medium"),
                             ("metrics/APl(B)", "ap_large")]:
            if k_src in speed_or_size:
                setattr(out, k_dst, float(speed_or_size[k_src]))
    except Exception:  # pragma: no cover
        pass
    return out


def results_to_dataframe(results: List[MetricResult]):
    import pandas as pd

    return pd.DataFrame([r.to_row() for r in results])
