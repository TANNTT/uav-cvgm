"""Prepare VisDrone-DET2019 (source domain) as a unified-taxonomy YOLO dataset.

VisDrone raw annotations are CSV rows:
    <bbox_left>,<bbox_top>,<width>,<height>,<score>,<category>,<trunc>,<occ>
where score==0 marks ignored regions and category is 1-indexed (0 = ignored).
We convert to normalised YOLO xywh, drop ignored regions, then remap the
0-indexed VisDrone class (category-1) onto the unified taxonomy.

Output layout (under data/processed/visdrone):
    images/{train,val,test}/*.jpg   (symlinks to raw images)
    labels/{train,val,test}/*.txt   (unified-taxonomy YOLO labels)
    visdrone.yaml                    (Ultralytics data config)
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from tqdm import tqdm

from ..utils import get_logger, load_all_configs
from .class_mapping import build_data_yaml, remap_label_line
from .fsutils import symlink

log = get_logger("prepare_visdrone")

_SPLITS = ("train", "val", "test")


def _convert_split(src_root: Path, split_dir: str, out_root: Path, mapping) -> int:
    src = src_root / split_dir
    img_src = src / "images"
    ann_src = src / "annotations"
    if not img_src.exists():
        log.warning("Missing %s, skipping", img_src)
        return 0

    split = {"VisDrone2019-DET-train": "train",
             "VisDrone2019-DET-val": "val",
             "VisDrone2019-DET-test-dev": "test"}.get(split_dir, split_dir)

    img_out = out_root / "images" / split
    lbl_out = out_root / "labels" / split
    n = 0
    for img_path in tqdm(sorted(img_src.glob("*.jpg")), desc=f"visdrone:{split}"):
        symlink(img_path, img_out / img_path.name)
        ann_path = ann_src / (img_path.stem + ".txt")
        lines = []
        if ann_path.exists():
            w, h = Image.open(img_path).size
            dw, dh = 1.0 / w, 1.0 / h
            for row in ann_path.read_text(encoding="utf-8").splitlines():
                f = row.strip().split(",")
                if len(f) < 6 or f[4] == "0":   # ignored region
                    continue
                try:
                    x, y, bw, bh = (int(v) for v in f[:4])
                    cls = int(f[5]) - 1          # to 0-indexed VisDrone class
                except ValueError:
                    continue
                if bw <= 0 or bh <= 0:
                    continue
                xc, yc = (x + bw / 2) * dw, (y + bh / 2) * dh
                yolo = f"{cls} {xc:.6f} {yc:.6f} {bw * dw:.6f} {bh * dh:.6f}"
                remapped = remap_label_line(yolo, mapping)
                if remapped:
                    lines.append(remapped)
        (lbl_out).mkdir(parents=True, exist_ok=True)
        (lbl_out / (img_path.stem + ".txt")).write_text("".join(lines), encoding="utf-8")
        n += 1
    return n


def main() -> None:
    cfg = load_all_configs()
    vd = cfg.paths["raw"]["visdrone"]
    src_root = Path(vd["root"])
    out_root = cfg.processed_root / "visdrone"
    mapping = {int(k): int(v) for k, v in cfg.class_mapping["visdrone"].items()}

    counts = {}
    for key in ("train", "val", "test"):
        counts[key] = _convert_split(src_root, vd[key], out_root, mapping)
    log.info("VisDrone converted: %s", counts)

    build_data_yaml(
        out_root / "visdrone.yaml",
        out_root,
        cfg.unified_names,
        train="images/train",
        val="images/val",
        test="images/test",
    )
    log.info("Wrote %s", out_root / "visdrone.yaml")


if __name__ == "__main__":
    main()
