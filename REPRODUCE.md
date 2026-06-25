# Reproducing paper experiments

This guide matches the protocol in `configs/protocol.yaml` and the manuscript.

**Seeds:** `{0, 42, 2024}`  
**Primary metric:** mAP@0.5 on held-out target **test** sets  
**Hardware used in paper:** 2× NVIDIA RTX 4090 (24 GB), DDP training

---

## Level 0 — Verify environment (no full data)

```bash
conda activate uavcvgm
export PYTHONPATH="$(pwd)/src"
python tests/test_core.py
python scripts/smoke_test.py    # tiny subset, ~30 s GPU
```

---

## Level 1 — Reproduce tables from included JSON (minutes)

All experiment outputs are committed under `results/<experiment>/seed_*.json`.

```bash
python experiments/aggregate_results.py
```

Outputs:

- `results/tables/tableA_target_ablation.*` → Paper **Table IX** (E7)
- `results/tables/tableB_cvgm_vs_finetune.*` → subset of **Table VI**
- `results/tables/tableC_hpo.*` → **Table VIII**
- `results/tables/significance.md` → **Table XI**
- `results/tables/significance.md`

---

## Level 2 — Re-run evaluation only (requires images + labels)

Prerequisites: raw images symlinked, labels present, source checkpoints trained or downloaded.

```bash
# Example: zero-shot baseline for seed 0
python experiments/e1_zero_shot.py --seed 0
```

Each script writes `results/<name>/seed_<s>.json`.

---

## Level 3 — Full training reproduction (days, multi-GPU)

### Step A — Data preparation (once)

```bash
# Edit configs/paths.yaml with your raw dataset roots
bash scripts/00_prepare_data.sh
```

### Step B — Source model (VisDrone, 100 epochs × 3 seeds)

```bash
bash scripts/01_train_source.sh
# Checkpoints: results/source/yolo26s_visdrone_seed*/weights/best.pt (not in git)
```

### Step C — All experiments (E1–E7 + CVGM)

```bash
bash scripts/03_run_multiseed.sh
# Or subset:
SEEDS="0 42 2024" EXPS="e1 e2 e3 e4 e5 e6 e7 cvgm" bash scripts/03_run_multiseed.sh
```

**Order constraint:** `e7` requires `cvgm` for the same seed (ablation reads CVGM θ).

### Step D — Aggregate

```bash
python experiments/aggregate_results.py
```

---

## Experiment map

| ID | Script | Output dir |
|----|--------|------------|
| E1 | `e1_zero_shot.py` | `results/e1_zero_shot/` |
| E2 | `e2_bn_recalibration.py` | `results/e2_bn_recalibration/` |
| E3 | `e3_full_finetune.py` | `results/e3_full_finetune/` |
| E4 | `e4_fixed_augmentation.py` | `results/e4_fixed_augmentation/` |
| E5 | `e5_random_search.py` | `results/e5_random_search/` |
| E6 | `e6_bayesian_opt.py` | `results/e6_bayesian_opt/` |
| CVGM | `run_cvgm.py` | `results/run_cvgm/` |
| E7 | `e7_target_ablation.py` | `results/e7_target_ablation/` |

---

## Expected main results (mean ± std, mAP@0.5 %)

| Method | UIT-ADrone | TAI |
|--------|------------|-----|
| Zero-shot (E1) | 30.6 ± 0.4 | 64.2 ± 3.5 |
| AdaBN / BN (E2) | 21.0 ± 0.3 | 58.5 ± 6.3 |
| Full FT (E3) | 13.9 ± 1.3 | 35.4 ± 2.3 |
| Fixed aug (E4) | 32.2 ± 0.6 | 65.5 ± 2.0 |
| Random search (E5) | 32.2 ± 0.7 | 67.0 ± 2.6 |
| Bayesian opt (E6) | 31.3 ± 1.4 | 63.3 ± 5.1 |
| **CVGM** | **32.2 ± 0.6** | **65.9 ± 1.9** |

---

## What is not required to verify the paper claims

- Intermediate Ultralytics runs under `runs/` (excluded; regenerable)
- Optional STAL/TFL custom-trainer paths (inactive in CVGM v2 reported results)
- Re-downloading 380 GB of raw UIT frames if you only verify metrics from JSON (Level 1)

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `paths.yaml` not found | `cp configs/paths.example.yaml configs/paths.yaml` |
| CUDA / torch mismatch | See README — use torch 2.6+cu126 for CUDA 12.x drivers |
| Missing images | Run `00_prepare_data.sh` after setting raw paths |
| E7 fails | Run `cvgm` for the same seed first |
