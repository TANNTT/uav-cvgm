"""Prepare the TAI (Spain, target domain 2) dataset.

The raw TAI dataset stores YOLO-format ``.txt`` next to each ``.png`` frame
inside sequence folders ``sec1 .. secc``. We consolidate every frame into a
single flat pool with unified-taxonomy labels:

    data/processed/tai/images/<seq>_<frame>.png   (symlinks)
    data/processed/tai/labels/<seq>_<frame>.txt   (unified labels)

The val/test split over this pool is created later by ``build_target_splits``.
"""
from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from ..utils import get_logger, load_all_configs
from .class_mapping import remap_label_line
from .fsutils import symlink

log = get_logger("prepare_tai")


def main() -> None:
    cfg = load_all_configs()
    tai = cfg.paths["raw"]["tai"]
    src_root = Path(tai["root"])
    out_root = cfg.processed_root / "tai"
    img_out = out_root / "images"
    lbl_out = out_root / "labels"
    mapping = {int(k): int(v) for k, v in cfg.class_mapping["tai"].items()}

    seq_dirs = sorted([d for d in src_root.iterdir() if d.is_dir() and d.name.startswith("sec")])
    n_img, n_box = 0, 0
    for seq in seq_dirs:
        for png in tqdm(sorted(seq.glob("*.png")), desc=f"tai:{seq.name}"):
            # filenames already carry the sequence prefix (sec1_frame_xxxxxx.png)
            symlink(png, img_out / png.name)
            txt = png.with_suffix(".txt")
            lines = []
            if txt.exists():
                for ln in txt.read_text(encoding="utf-8").splitlines():
                    out = remap_label_line(ln.strip(), mapping)
                    if out:
                        lines.append(out)
            lbl_out.mkdir(parents=True, exist_ok=True)
            (lbl_out / (png.stem + ".txt")).write_text("".join(lines), encoding="utf-8")
            n_img += 1
            n_box += len(lines)
    log.info("TAI pool: %d images, %d boxes -> %s", n_img, n_box, out_root)


if __name__ == "__main__":
    main()
