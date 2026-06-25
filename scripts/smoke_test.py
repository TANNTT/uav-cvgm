"""End-to-end smoke test on a tiny real subset of all three datasets.

Proves the full pipeline runs on GPU without committing to the (large) full
data-prep + training. Builds ~tens of images per dataset under
``data/processed_smoke/``, trains YOLO26 for 1 epoch on the tiny VisDrone source,
evaluates zero-shot on the tiny UIT/TAI targets, and runs a 1-meta-epoch CVGM
loop. NOT a scientific run - purely an integration check.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image

from uav_cvgm.cvgm.cvgm import CVGMOptimizer
from uav_cvgm.cvgm.hparams import SearchSpace
from uav_cvgm.data.class_mapping import build_data_yaml, remap_label_line
from uav_cvgm.data.fsutils import symlink, write_split_list
from uav_cvgm.eval.metrics import evaluate_model
from uav_cvgm.train.inner_loop import train_inner_loop
from uav_cvgm.utils import get_logger, load_all_configs, set_seed

log = get_logger("smoke")
cfg = load_all_configs()
SMOKE = ROOT / "data" / "processed_smoke"
NAMES = cfg.unified_names
N_SRC, N_TGT = 40, 16


def _visdrone(n_train, n_val):
    raw = Path(cfg.paths["raw"]["visdrone"]["root"])
    vd_map = {int(k): int(v) for k, v in cfg.class_mapping["visdrone"].items()}
    for split, src_dir, n in [("train", "VisDrone2019-DET-train", n_train),
                              ("val", "VisDrone2019-DET-val", n_val)]:
        img_src = raw / src_dir / "images"
        ann_src = raw / src_dir / "annotations"
        imgs = sorted(img_src.glob("*.jpg"))[:n]
        for ip in imgs:
            symlink(ip, SMOKE / "visdrone" / "images" / split / ip.name)
            w, h = Image.open(ip).size
            dw, dh = 1.0 / w, 1.0 / h
            lines = []
            ap = ann_src / (ip.stem + ".txt")
            if ap.exists():
                for row in ap.read_text().splitlines():
                    f = row.strip().split(",")
                    if len(f) < 6 or f[4] == "0":
                        continue
                    x, y, bw, bh = (int(v) for v in f[:4])
                    if bw <= 0 or bh <= 0:
                        continue
                    yolo = f"{int(f[5])-1} {(x+bw/2)*dw:.6f} {(y+bh/2)*dh:.6f} {bw*dw:.6f} {bh*dh:.6f}"
                    r = remap_label_line(yolo, vd_map)
                    if r:
                        lines.append(r)
            out = SMOKE / "visdrone" / "labels" / split / (ip.stem + ".txt")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("".join(lines))
    build_data_yaml(SMOKE / "visdrone" / "visdrone.yaml", SMOKE / "visdrone", NAMES,
                    train="images/train", val="images/val")


def _target_from_yolo(name, img_src, lbl_src, ext, mapping, n):
    imgs = sorted(Path(img_src).glob(f"*{ext}"))[:n]
    for ip in imgs:
        symlink(ip, SMOKE / name / "images" / ip.name)
        lp = Path(lbl_src) / (ip.stem + ".txt")
        lines = []
        if lp.exists():
            for ln in lp.read_text().splitlines():
                r = remap_label_line(ln.strip(), mapping)
                if r:
                    lines.append(r)
        out = SMOKE / name / "labels" / (ip.stem + ".txt")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(lines))
    res = [p.resolve() for p in (SMOKE / name / "images").glob(f"*{ext}")]
    val, test = res[: n // 2], res[n // 2:]
    write_split_list(SMOKE / name / "splits" / "val.txt", val)
    write_split_list(SMOKE / name / "splits" / "test.txt", test)
    build_data_yaml(SMOKE / name / f"{name}_val.yaml", SMOKE / name, NAMES, val="splits/val.txt")
    build_data_yaml(SMOKE / name / f"{name}_test.yaml", SMOKE / name, NAMES, val="splits/test.txt")
    return val


def main():
    set_seed(0)
    log.info("Building tiny smoke datasets under %s", SMOKE)
    _visdrone(N_SRC, N_TGT)

    raw = cfg.paths["raw"]
    tai_root = Path(raw["tai"]["root"])
    _target_from_yolo("tai", tai_root / "sec1", tai_root / "sec1", ".png",
                       {int(k): int(v) for k, v in cfg.class_mapping["tai"].items()}, N_TGT)
    uit_yolo = Path(raw["uit"]["root"]) / raw["uit"]["converted_test"]
    uit_val = _target_from_yolo("uit", uit_yolo / "images" / "test", uit_yolo / "labels" / "test",
                                ".jpg", {int(k): int(v) for k, v in cfg.class_mapping["uit"].items()}, N_TGT)

    # combined target val yaml
    write_split_list(SMOKE / "splits" / "target_val_combined.txt", uit_val)
    build_data_yaml(SMOKE / "target_val_combined.yaml", SMOKE, NAMES,
                    val="splits/target_val_combined.txt")

    src_yaml = str(SMOKE / "visdrone" / "visdrone.yaml")

    # 1) Source train (1 epoch) ------------------------------------------------
    log.info("=== [1] source train (1 epoch) ===")
    m = train_inner_loop(
        SearchSpace.from_config(cfg.search_space).from_normalized(
            SearchSpace.from_config(cfg.search_space).init_vector()),
        src_yaml, epochs=1, base_model="yolo26s.pt", batch=8, imgsz=320,
        device=0, seed=0, project="runs/smoke", name="src")
    log.info("source metrics: map50=%.4f weights=%s", m["map50"], m["weights"])
    ckpt = m["weights"]

    # 2) Zero-shot eval on tiny targets ---------------------------------------
    log.info("=== [2] target eval ===")
    for name in ("uit", "tai"):
        r = evaluate_model(ckpt, str(SMOKE / name / f"{name}_test.yaml"),
                           dataset_name=name, device=0, imgsz=320, split="val")
        log.info("  %s test: map50=%.4f map5095=%.4f P=%.3f R=%.3f",
                 name, r.map50, r.map5095, r.precision, r.recall)

    # 3) One CVGM meta-epoch ---------------------------------------------------
    log.info("=== [3] CVGM (1 meta-epoch, inner=1) ===")
    ss = SearchSpace.from_config(cfg.search_space)

    def evaluate(hp):
        mm = train_inner_loop(hp, src_yaml, epochs=1, resume_weights=ckpt, batch=8,
                              imgsz=320, device=0, seed=0, project="runs/smoke",
                              name="cvgm_inner")
        rr = evaluate_model(mm["weights"], str(SMOKE / "target_val_combined.yaml"),
                            dataset_name="tval", device=0, imgsz=320, split="val")
        return 1.0 - rr.map50

    cvgm = CVGMOptimizer(ss, evaluate, meta_epochs=1, seed=0)
    res = cvgm.run()
    log.info("CVGM best V_val=%.4f over %d inner runs", res.v_best, res.n_inner_runs)
    log.info("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
