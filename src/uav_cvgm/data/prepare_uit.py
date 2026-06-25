"""Prepare the UIT-ADrone (Vietnam, target domain 1) dataset.

Two equivalent sources are supported:

* ``converted`` (default): reuse the pre-converted YOLO labels under
  ``converted_test/yolo`` (fast; just remap class ids onto the unified
  taxonomy and symlink the images).
* ``coco``: rebuild from the COCO ``test.json`` + ``test/frames`` that the
  user supplied (slower, but self-contained / reproducible from raw).

Output pool (used later by ``build_target_splits``):
    data/processed/uit/images/*.jpg
    data/processed/uit/labels/*.txt
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from ..utils import get_logger, load_all_configs
from .class_mapping import remap_label_line
from .fsutils import symlink

log = get_logger("prepare_uit")


def _flat_name(file_name: str) -> str:
    """COCO file_name like '<seq>/000000.jpg' -> flat '<seq>__000000.jpg'."""
    return file_name.replace("/", "__")


def _from_converted(cfg, src_root: Path, out_root: Path, mapping) -> None:
    yolo = src_root / cfg.paths["raw"]["uit"]["converted_test"]
    img_src = yolo / "images" / "test"
    lbl_src = yolo / "labels" / "test"
    img_out, lbl_out = out_root / "images", out_root / "labels"
    n_img, n_box = 0, 0
    for img in tqdm(sorted(img_src.glob("*.jpg")), desc="uit:converted"):
        symlink(img, img_out / img.name)
        src_txt = lbl_src / (img.stem + ".txt")
        lines = []
        if src_txt.exists():
            for ln in src_txt.read_text(encoding="utf-8").splitlines():
                out = remap_label_line(ln.strip(), mapping)
                if out:
                    lines.append(out)
        lbl_out.mkdir(parents=True, exist_ok=True)
        (lbl_out / (img.stem + ".txt")).write_text("".join(lines), encoding="utf-8")
        n_img += 1
        n_box += len(lines)
    log.info("UIT pool (converted): %d images, %d boxes", n_img, n_box)


def _from_coco(cfg, src_root: Path, out_root: Path, mapping) -> None:
    uit = cfg.paths["raw"]["uit"]
    json_path = src_root / uit["test_json"]
    frames_root = src_root / uit["test_frames"]
    img_out, lbl_out = out_root / "images", out_root / "labels"

    log.info("Loading %s ...", json_path)
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    images = {im["id"]: im for im in data["images"]}
    anns_by_img = defaultdict(list)
    for a in data["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    n_img, n_box = 0, 0
    for img_id, im in tqdm(images.items(), desc="uit:coco"):
        src_img = frames_root / im["file_name"]
        if not src_img.exists():
            continue
        flat = _flat_name(im["file_name"])
        symlink(src_img, img_out / flat)
        W, H = im["width"], im["height"]
        lines = []
        for a in anns_by_img.get(img_id, []):
            x, y, w, h = a["bbox"]            # COCO xywh (absolute, top-left)
            if w <= 0 or h <= 0:
                continue
            xc, yc = (x + w / 2) / W, (y + h / 2) / H
            yolo = f"{a['category_id']} {xc:.6f} {yc:.6f} {w / W:.6f} {h / H:.6f}"
            out = remap_label_line(yolo, mapping)
            if out:
                lines.append(out)
        lbl_out.mkdir(parents=True, exist_ok=True)
        (lbl_out / (Path(flat).stem + ".txt")).write_text("".join(lines), encoding="utf-8")
        n_img += 1
        n_box += len(lines)
    log.info("UIT pool (coco): %d images, %d boxes", n_img, n_box)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["converted", "coco"], default="converted")
    args = parser.parse_args()

    cfg = load_all_configs()
    src_root = Path(cfg.paths["raw"]["uit"]["root"])
    out_root = cfg.processed_root / "uit"
    mapping = {int(k): int(v) for k, v in cfg.class_mapping["uit"].items()}

    if args.source == "converted":
        _from_converted(cfg, src_root, out_root, mapping)
    else:
        _from_coco(cfg, src_root, out_root, mapping)


if __name__ == "__main__":
    main()
