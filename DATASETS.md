# Datasets — download, licenses, and preparation

This project uses three public UAV traffic detection datasets. **We do not host raw images** in the GitHub repository. We provide:

- Fixed **train/val/test split lists** (`data/processed/*/splits/`)
- **Remapped YOLO labels** in a unified 8-class taxonomy (`data/processed/*/labels/`)
- Precomputed **experimental metrics** (`results/**/seed_*.json`)

You must obtain raw images from the original sources and point `configs/paths.yaml` to them.

---

## 1. VisDrone-DET2019 (source domain)

| Item | Detail |
|------|--------|
| Role | Source training domain \(D_s\) — China |
| Website | [VisDrone benchmark](https://github.com/VisDrone/VisDrone-Dataset) |
| License | Academic / research use — read the official VisDrone terms before use |
| Layout expected | `VisDrone2019-DET-train`, `-val`, `-test-dev` with `images/` and `annotations/` |

After download, set in `configs/paths.yaml`:

```yaml
raw:
  visdrone:
    root: /your/path/VisDrone-Dataset
```

---

## 2. UIT-ADrone (target — Vietnam)

| Item | Detail |
|------|--------|
| Role | Target domain 1 — dense Southeast Asian traffic |
| Paper | UIT-ADrone dataset (see dataset authors’ publication page) |
| Format | COCO JSON (`train.json`, `test.json`) + frame folders |
| License | Follow the dataset authors’ license on the official distribution |

Expected under `raw.uit.root`:

- `train.json`, `test.json`
- `train/frames/`, `test/frames/`
- Optional: `converted_test/yolo/` for pre-converted test split

---

## 3. TAI (target — Spain)

| Item | Detail |
|------|--------|
| Role | Target domain 2 — Spanish road traffic (roundabouts, an urban intersection, regional and rural roads) |
| Format | Per-sequence folders `sec1`…`secc` with `.png` + YOLO `.txt` |
| Classes in raw data | Only ids `{0, 1}` — we map `0→car`, `1→motorcycle` (see `configs/class_mapping.yaml`) |
| License | Follow the TAI dataset license from the original publication |

**Important:** Verify the class-id mapping against the official TAI README before publishing new results.

---

## 4. Unified 8-class taxonomy

All datasets are mapped to:

`pedestrian, bicycle, motorcycle, car, van, truck, bus, tricycle`

Mapping rules: `configs/class_mapping.yaml`.

---

## 5. Fixed evaluation protocol

| Split | Size | Use |
|-------|------|-----|
| Target val (per domain) | 200 images | Adaptation / meta-objective / BN recal / full FT |
| Target test (per domain) | 3000 images (capped) | Held-out evaluation only |
| Combined target val | 400 images | E3 full fine-tuning |

Splits are **video-disjoint** and built once with `split_seed=0` (`configs/protocol.yaml`). Files:

- `data/processed/uit/splits/val.txt`, `test.txt`
- `data/processed/tai/splits/val.txt`, `test.txt`
- `data/processed/splits/target_val_combined.txt`

---

## 6. Processed data layout

```
data/processed/
├── visdrone/
│   ├── labels/          # remapped YOLO txt (included in labels archive)
│   ├── visdrone.yaml
│   └── images/          # symlinks — created by 00_prepare_data.sh
├── uit/
│   ├── labels/
│   ├── splits/
│   └── uit_*.yaml
├── tai/
│   ├── labels/
│   ├── splits/
│   └── tai_*.yaml
└── splits/target_val_combined.txt
```

---

## 7. Supplementary archives (Zenodo / GitHub Releases)

| Archive | Contents | Approx. size |
|---------|----------|--------------|
| `uav-cvgm-code.tar.gz` | Code + splits + results JSON | ~5 MB |
| `uav-cvgm-data-labels.tar.gz` | All `labels/` directories | ~314 MB |
| `uav-cvgm-full.tar.gz` | Code + labels + results | ~320 MB |

Model checkpoints (`*.pt`) are **not** included by default (download via training or separate checkpoint release). YOLO26s backbone weights are auto-downloaded by Ultralytics on first use.

---

## 8. Data availability statement (for the paper)

> VisDrone, UIT-ADrone, and TAI images remain subject to their original licenses. We release the complete source code, fixed split indices, remapped YOLO labels, and all per-seed experimental result files required to reproduce the reported tables. Raw images must be obtained from the respective dataset providers.
