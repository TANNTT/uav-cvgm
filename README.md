# CVGM — Cross-Geographical UAV Traffic Detection

**Repository:** [https://github.com/TANNTT/uav-cvgm](https://github.com/TANNTT/uav-cvgm)

Official **source code and experimental artifacts** for:

> *Enhancing Cross-Geographical Generalization in UAV Traffic Monitoring via CVGM-Driven Hyperparameter and Augmentation Ablation*

We train **YOLOv26s** on **VisDrone** (source) and adapt to **UIT-ADrone** (Vietnam) and **TAI** (Spain) under a few-label protocol (200 labelled target images per domain). The proposed **CVGM** method optimises ~8 augmentation and learning-rate hyperparameters via SPSA bi-level search instead of fine-tuning 9.5M weights.

---

## What is in this repository

| Component | Location | Notes |
|-----------|----------|-------|
| Source code | `src/uav_cvgm/` | CVGM, data prep, evaluation |
| Experiments E1–E7 + CVGM | `experiments/` | Reproducible runners |
| Protocol & configs | `configs/` | Seeds, budgets, search space |
| **Fixed splits** | `data/processed/**/splits/` | Video-disjoint val/test (200 / 3000 per domain) |
| **Remapped labels** | `data/processed/**/labels/` | Unified 8-class YOLO labels (see bundle note below) |
| **Reported metrics** | `results/**/seed_*.json` | All 3 seeds per experiment |
| Aggregated tables | `results/tables/` | Aggregated metrics |

**Raw images are not redistributed** (dataset licenses). See [DATASETS.md](DATASETS.md).

### Label bundle

Processed labels (~314 MB) may be shipped in this repo or as a separate archive:

- **With labels in clone:** run `python scripts/build_submission_release.py --with-labels` on the maintainer machine, or download `uav-cvgm-data-labels.tar.gz` from the paper’s Zenodo / GitHub Release and extract into `data/processed/`.

---

## Experiment numbering

| ID | Role | Paper table |
|----|------|-------------|
| E1–E6 | Baselines | Table VI |
| **CVGM** | Proposed method | Table VI |
| **E7** | Target ablation (diagnostic) | Table IX |

---

## Quick start

### 1. Environment

```bash
conda create -n uavcvgm python=3.11 -y
conda activate uavcvgm
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
export PYTHONPATH="$(pwd)/src"
```

### 2. Datasets

1. Download **VisDrone-DET2019**, **UIT-ADrone**, and **TAI** (links in [DATASETS.md](DATASETS.md)).
2. Copy `configs/paths.example.yaml` → `configs/paths.yaml` and set absolute paths to your raw data roots.
3. Prepare symlinks + splits (if starting from raw data):

```bash
bash scripts/00_prepare_data.sh
```

If you already extracted our **labels archive**, step 3 only needs to recreate image symlinks from your raw roots.

### 3. Reproduce paper numbers (metrics only, no retraining)

All per-seed JSON results are included:

```bash
python experiments/aggregate_results.py
# → results/tables/
```

### 4. Full reproduction

See [REPRODUCE.md](REPRODUCE.md) for source training, E1–E7, and CVGM.

```bash
bash scripts/01_train_source.sh
bash scripts/03_run_multiseed.sh
```

---

## Citation

If you use this code, please cite our paper (BibTeX in [CITATION.cff](CITATION.cff)).

---

## License

- **Code:** MIT — see [LICENSE](LICENSE).
- **Datasets:** VisDrone, UIT-ADrone, and TAI remain under their original licenses; we provide processed split lists and remapped labels only.
- **Ultralytics YOLO:** subject to [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE); ensure compliance if you redistribute trained weights.
